#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "esp_adc/adc_continuous.h"
#include "esp_adc/adc_cali.h"
#include "esp_adc/adc_cali_scheme.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "driver/ledc.h"
#include "adc_ring.h"
#include "clock_map.h"
#include "edge_estimator.h"
#include "fft_task.h"

static const char *TAG = "adc_ring";

#define ADC_UNIT            ADC_UNIT_1
// Set by the ADC_RING_INPUT choice in menuconfig. On the ESP32-C6, ADC1 channel N is GPIO N.
#define ADC_CHANNEL         ((adc_channel_t)CONFIG_ADC_RING_CHANNEL)
#define ADC_ATTEN           ADC_ATTEN_DB_12 // ~0-3.3 V input range
#define FRAME_SAMPLES       ADC_RING_FRAME_SAMPLES
#define FRAME_BYTES         (FRAME_SAMPLES * SOC_ADC_DIGI_RESULT_BYTES)
#define POOL_BYTES          (8 * FRAME_BYTES) // driver-side slack if the reader is delayed
#define MIN_RING_SAMPLES    1000
#define TEST_SIGNAL_HZ      10
// Results ring sizing: the FFT adds ~39 records/s and edges up to ~33/s at 2000 rpm.
#define RESULTS_PER_SECOND  80

static adc_continuous_handle_t s_adc;
static SemaphoreHandle_t s_lock;

// Ring storage. `s_total` counts every sample recorded since boot; the ring holds the
// newest `s_count` of them, ending just before s_total.
static uint16_t *s_samples;
static size_t s_cap;
static size_t s_count;
static uint32_t s_total;

static adc_ring_block_t *s_blocks;
static size_t s_blk_cap;
static size_t s_blk_head;   // next write position
static size_t s_blk_count;

// Estimator records, kept like the sample ring: the newest s_res_count of them.
static est_record_t *s_results;
static size_t s_res_cap;
static size_t s_res_head;   // next write position
static size_t s_res_count;

static volatile uint32_t s_overflows;
static uint32_t s_invalid;
static bool s_frozen;
static adc_ring_snapshot_t s_snap;

static edge_est_t s_edges;
static bool s_paused = true;  // the next recorded batch follows a gap (boot, or a dump)

static uint16_t s_raw_to_mv[1 << SOC_ADC_DIGI_MAX_BITWIDTH];
static bool s_cal_valid;

static bool on_pool_ovf(adc_continuous_handle_t handle, const adc_continuous_evt_data_t *edata,
                        void *user_data)
{
    s_overflows++;
    return false;
}

// Builds a raw-code -> mV table from the chip's eFuse calibration, so samples can be
// stored raw (lossless) and converted on the laptop.
static void build_cal_table(void)
{
    adc_cali_handle_t cali;
    adc_cali_curve_fitting_config_t cfg = {
        .unit_id = ADC_UNIT,
        .chan = ADC_CHANNEL,
        .atten = ADC_ATTEN,
        .bitwidth = SOC_ADC_DIGI_MAX_BITWIDTH,
    };
    if (adc_cali_create_scheme_curve_fitting(&cfg, &cali) != ESP_OK) {
        ESP_LOGW(TAG, "ADC calibration unavailable, dumps will contain raw values only");
        return;
    }
    for (int raw = 0; raw < (1 << SOC_ADC_DIGI_MAX_BITWIDTH); raw++) {
        int mv = 0;
        adc_cali_raw_to_voltage(cali, raw, &mv);
        s_raw_to_mv[raw] = (uint16_t)mv;
    }
    adc_cali_delete_scheme_curve_fitting(cali);
    s_cal_valid = true;
}

// Sizes the rings from free memory, leaving CONFIG_ADC_RING_HEAP_RESERVE_KB for Wi-Fi and the
// tasks started after this. Samples, batch timestamps and results all grow with ring length.
static void alloc_ring(void)
{
    const size_t caps = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
    const size_t free_bytes = heap_caps_get_free_size(caps);
    const size_t reserve = CONFIG_ADC_RING_HEAP_RESERVE_KB * 1024;
    const size_t bytes_per_frame = FRAME_SAMPLES * sizeof(uint16_t) + sizeof(adc_ring_block_t) +
                                   FRAME_SAMPLES * RESULTS_PER_SECOND * sizeof(est_record_t) /
                                       CONFIG_ADC_RING_SAMPLE_HZ + 1;
    size_t want = free_bytes > reserve ? (free_bytes - reserve) / bytes_per_frame * FRAME_SAMPLES : 0;
    if (want > CONFIG_ADC_RING_SAMPLES) {
        want = CONFIG_ADC_RING_SAMPLES;
    }

    while (want >= MIN_RING_SAMPLES) {
        size_t blk_cap = want / FRAME_SAMPLES + 2;
        size_t res_cap = want * RESULTS_PER_SECOND / CONFIG_ADC_RING_SAMPLE_HZ + 16;
        s_samples = heap_caps_malloc(want * sizeof(uint16_t), caps);
        s_blocks = heap_caps_malloc(blk_cap * sizeof(adc_ring_block_t), caps);
        s_results = heap_caps_malloc(res_cap * sizeof(est_record_t), caps);
        if (s_samples && s_blocks && s_results) {
            s_cap = want;
            s_blk_cap = blk_cap;
            s_res_cap = res_cap;
            return;
        }
        free(s_samples);
        free(s_blocks);
        free(s_results);
        s_samples = NULL;
        s_blocks = NULL;
        s_results = NULL;
        want = want * 9 / 10;  // free memory may be split into pieces; try a little smaller
        ESP_LOGW(TAG, "ring allocation failed, retrying with %u samples", (unsigned)want);
    }
    ESP_LOGE(TAG, "could not allocate ring buffer (%u B free, %u B reserved)",
             (unsigned)free_bytes, (unsigned)reserve);
    abort();
}

// Appends one frame of samples plus its block record. Caller holds s_lock.
static void ring_append(const uint16_t *vals, size_t n, int64_t t_us)
{
    size_t write = (s_total) % s_cap;
    for (size_t i = 0; i < n; i++) {
        s_samples[write] = vals[i];
        if (++write == s_cap) {
            write = 0;
        }
    }
    s_total += n;
    s_count = (s_count + n > s_cap) ? s_cap : s_count + n;

    s_blocks[s_blk_head] = (adc_ring_block_t){ .end_sample = s_total, .t_us = t_us };
    s_blk_head = (s_blk_head + 1) % s_blk_cap;
    if (s_blk_count < s_blk_cap) {
        s_blk_count++;
    }
}

// Runs outside s_lock: the estimators take it themselves when they add results.
static void run_estimators(const uint16_t *vals, size_t n, uint32_t first_idx, int64_t t_us, bool after_gap)
{
    clock_map_update(first_idx + n, t_us, after_gap);
#ifdef CONFIG_EST_ENABLE_EDGES
    edge_push(&s_edges, vals, n, first_idx, after_gap);
#endif
#ifdef CONFIG_EST_ENABLE_FFT
    fft_task_submit(vals, n, first_idx, after_gap);
#endif
}

static void adc_reader_task(void *arg)
{
    static uint8_t raw[FRAME_BYTES];
    static adc_continuous_data_t parsed[FRAME_SAMPLES];
    static uint16_t vals[FRAME_SAMPLES];

    while (1) {
        uint32_t len = 0;
        esp_err_t err = adc_continuous_read(s_adc, raw, sizeof(raw), &len, ADC_MAX_DELAY);
        int64_t t_us = esp_timer_get_time(); // hardware timer, records when a frame reaches code (not when samples taken)
        if (err != ESP_OK || len == 0) {
            // Never busy-loop on errors: yield so lower-priority tasks keep running.
            ESP_LOGW(TAG, "adc_continuous_read failed: %s", esp_err_to_name(err));
            vTaskDelay(pdMS_TO_TICKS(100));
            continue;
        }

        uint32_t n = 0;
        if (adc_continuous_parse_data(s_adc, raw, len, parsed, &n) != ESP_OK) {
            continue;
        }
        for (uint32_t i = 0; i < n; i++) {
            if (parsed[i].valid) {
                vals[i] = (uint16_t)parsed[i].raw_data;
            } else {
                // Keep the slot so sample timing stays aligned.
                vals[i] = 0xFFFF;
                s_invalid++;
            }
        }

        xSemaphoreTake(s_lock, portMAX_DELAY);
        bool frozen = s_frozen;
        uint32_t first_idx = s_total;  // sample index of vals[0]
        if (!frozen) {
            ring_append(vals, n, t_us);
        }
        xSemaphoreGive(s_lock);

        if (frozen) {
            // A dump is being sent. The sample count stops while batches are discarded, so the
            // estimators skip them too and start fresh afterwards.
            s_paused = true;
            continue;
        }
        bool after_gap = s_paused;
        s_paused = false;
        run_estimators(vals, n, first_idx, t_us, after_gap);
    }
}

// Optional 10 Hz square wave for verifying gap-free capture: jumper this pin to the ADC input GPIO.
static void start_test_signal(int gpio)
{
    ledc_timer_config_t timer = {
        .speed_mode = LEDC_LOW_SPEED_MODE,
        .timer_num = LEDC_TIMER_0,
        .duty_resolution = LEDC_TIMER_13_BIT,
        .freq_hz = TEST_SIGNAL_HZ,
        .clk_cfg = LEDC_AUTO_CLK,
    };
    ESP_ERROR_CHECK(ledc_timer_config(&timer));
    ledc_channel_config_t chan = {
        .gpio_num = gpio,
        .speed_mode = LEDC_LOW_SPEED_MODE,
        .channel = LEDC_CHANNEL_0,
        .timer_sel = LEDC_TIMER_0,
        .duty = 1 << 12, // 50% of 13-bit
    };
    ESP_ERROR_CHECK(ledc_channel_config(&chan));
    ESP_LOGI(TAG, "test signal: %d Hz square wave on GPIO%d", TEST_SIGNAL_HZ, gpio);
}

void adc_ring_start(void)
{
    s_lock = xSemaphoreCreateMutex();
    build_cal_table();
    alloc_ring();

    adc_continuous_handle_cfg_t handle_cfg = {
        .max_store_buf_size = POOL_BYTES,
        .conv_frame_size = FRAME_BYTES,
    };
    ESP_ERROR_CHECK(adc_continuous_new_handle(&handle_cfg, &s_adc));

    adc_digi_pattern_config_t pattern = {
        .atten = ADC_ATTEN,
        .channel = ADC_CHANNEL,
        .unit = ADC_UNIT,
        .bit_width = SOC_ADC_DIGI_MAX_BITWIDTH,
    };
    adc_continuous_config_t cfg = {
        .pattern_num = 1,
        .adc_pattern = &pattern,
        .sample_freq_hz = CONFIG_ADC_RING_SAMPLE_HZ,
        .conv_mode = ADC_CONV_SINGLE_UNIT_1,
    };
    ESP_ERROR_CHECK(adc_continuous_config(s_adc, &cfg));

    adc_continuous_evt_cbs_t cbs = {
        .on_pool_ovf = on_pool_ovf,
    };
    ESP_ERROR_CHECK(adc_continuous_register_event_callbacks(s_adc, &cbs, NULL));

    if (CONFIG_ADC_RING_TEST_GPIO >= 0) {
        start_test_signal(CONFIG_ADC_RING_TEST_GPIO);
    }

    // Start the driver before the reader task exists: reads on a stopped driver fail
    // instantly, and the high-priority reader would spin and starve this task.
    ESP_ERROR_CHECK(adc_continuous_start(s_adc));
    // Above the default task priorities so frames are timestamped promptly.
    xTaskCreate(adc_reader_task, "adc_reader", 4096, NULL, 10, NULL);

    ESP_LOGI(TAG, "sampling ADC1 CH%d (GPIO%d) at %d Hz into %u samples (%u KB, %.1f s), %u result slots; free heap %u B",
             CONFIG_ADC_RING_CHANNEL, CONFIG_ADC_RING_CHANNEL,
             CONFIG_ADC_RING_SAMPLE_HZ, (unsigned)s_cap, (unsigned)(s_cap * 2 / 1024),
             (double)s_cap / CONFIG_ADC_RING_SAMPLE_HZ, (unsigned)s_res_cap,
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
}

void adc_ring_add_result(const est_record_t *r)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    if (!s_frozen) {
        s_results[s_res_head] = *r;
        s_res_head = (s_res_head + 1) % s_res_cap;
        if (s_res_count < s_res_cap) {
            s_res_count++;
        }
    }
    xSemaphoreGive(s_lock);
}

const adc_ring_snapshot_t *adc_ring_freeze(void)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    if (!s_frozen) {
        s_frozen = true;

        uint32_t first = s_total - s_count;
        size_t start = first % s_cap;
        size_t n0 = (start + s_count > s_cap) ? s_cap - start : s_count;
        s_snap.samples[0] = &s_samples[start];
        s_snap.n_samples[0] = n0;
        s_snap.samples[1] = s_samples;
        s_snap.n_samples[1] = s_count - n0;

        // Keep only blocks whose timestamp refers to a sample still in the ring.
        size_t oldest = (s_blk_head + s_blk_cap - s_blk_count) % s_blk_cap;
        size_t nblk = s_blk_count;
        while (nblk > 0 && s_blocks[oldest].end_sample <= first) {
            oldest = (oldest + 1) % s_blk_cap;
            nblk--;
        }
        size_t b0 = (oldest + nblk > s_blk_cap) ? s_blk_cap - oldest : nblk;
        s_snap.blocks[0] = &s_blocks[oldest];
        s_snap.n_blocks[0] = b0;
        s_snap.blocks[1] = s_blocks;
        s_snap.n_blocks[1] = nblk - b0;

        size_t r_oldest = (s_res_head + s_res_cap - s_res_count) % s_res_cap;
        size_t r0 = (r_oldest + s_res_count > s_res_cap) ? s_res_cap - r_oldest : s_res_count;
        s_snap.results[0] = &s_results[r_oldest];
        s_snap.n_results[0] = r0;
        s_snap.results[1] = s_results;
        s_snap.n_results[1] = s_res_count - r0;

        s_snap.first_sample = first;
        s_snap.sample_hz = CONFIG_ADC_RING_SAMPLE_HZ;
        s_snap.overflows = s_overflows;
        s_snap.invalid = s_invalid;
        s_snap.cal_valid = s_cal_valid;
        s_snap.raw_to_mv = s_raw_to_mv;
        s_snap.frozen_at_us = esp_timer_get_time();
        ESP_LOGI(TAG, "frozen: %u samples, %u blocks, %u results",
                 (unsigned)s_count, (unsigned)nblk, (unsigned)s_res_count);
    }
    xSemaphoreGive(s_lock);
    return &s_snap;
}

void adc_ring_reset_and_resume(void)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    s_count = 0;
    s_blk_count = 0;
    s_res_count = 0;
    s_frozen = false;
    xSemaphoreGive(s_lock);
    ESP_LOGI(TAG, "ring cleared, recording resumed");
}

bool adc_ring_is_frozen(int64_t *frozen_at_us)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    bool frozen = s_frozen;
    if (frozen && frozen_at_us) {
        *frozen_at_us = s_snap.frozen_at_us;
    }
    xSemaphoreGive(s_lock);
    return frozen;
}

void adc_ring_status(char *buf, size_t len)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    snprintf(buf, len, "rate_hz=%d samples=%u capacity=%u results=%u/%u overflows=%lu invalid=%lu "
             "fft_drops=%lu frozen=%d free_heap=%u\n",
             CONFIG_ADC_RING_SAMPLE_HZ, (unsigned)s_count, (unsigned)s_cap,
             (unsigned)s_res_count, (unsigned)s_res_cap,
             (unsigned long)s_overflows, (unsigned long)s_invalid,
             (unsigned long)fft_task_dropped(), s_frozen,
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    xSemaphoreGive(s_lock);
}
