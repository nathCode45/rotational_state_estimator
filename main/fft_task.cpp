#include "fft_task.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include "esp_cpu.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "sdkconfig.h"
#include "adc_ring.h"
#include "clock_map.h"
#include "est_record.h"
#include "led_task.h"

namespace {

constexpr const char *TAG = "fft_task";
constexpr int N = CONFIG_EST_FFT_N;
constexpr int FS_HZ = CONFIG_ADC_RING_SAMPLE_HZ;
constexpr int HOP_FRAMES = CONFIG_EST_FFT_HOP_FRAMES;
constexpr float F_MIN_HZ = 2.0f;
constexpr float F_MAX_HZ = 200.0f;
constexpr float MIN_PEAK_COUNTS = 10.0f;  // smallest fundamental amplitude treated as a signal
constexpr float PI = 3.14159265358979f;
constexpr int QUEUE_DEPTH = 8;            // 8 batches = 204.8 ms of slack

static_assert(N >= 64 && (N & (N - 1)) == 0, "CONFIG_EST_FFT_N must be a power of two");

struct FrameMsg {
    int64_t t_first_us;  // esp_timer time of s[0]; fft_task can't call clock_map itself
    uint32_t first_idx;
    uint16_t n;
    uint8_t after_gap;
    uint8_t pad;
    uint16_t s[ADC_RING_FRAME_SAMPLES];
};

// Keeps the newest N samples and estimates frequency and phase from them
// Uses only past samples
class FftEstimator {
public:
    void init()
    {
        for (int n = 0; n < N; n++) {
            hann_[n] = 0.5f - 0.5f * cosf(2.0f * PI * n / (N - 1));  // same as numpy.hanning
            window_sum_ += hann_[n];
        }
        for (int m = 0; m < N / 2; m++) {
            cos_[m] = cosf(2.0f * PI * m / N);
            sin_[m] = sinf(2.0f * PI * m / N);
        }
        reset();
    }

    void reset()
    {
        std::memset(ring_, 0, sizeof(ring_));
        head_ = 0;
        filled_ = 0;
        sum_ = 0;
        has_bad_ = false;
    }

    // Adds one batch. Restarts after a gap, because the window would join samples that
    // weren't taken back to back.
    void append(const uint16_t *s, size_t n, uint32_t first_idx, bool after_gap)
    {
        if (after_gap || first_idx != next_idx_) {
            reset();
        }
        for (size_t i = 0; i < n; i++) {
            uint16_t v = s[i];
            if (v == 0xFFFF) {
                v = last_valid_;
                has_bad_ = true;
                bad_until_ = first_idx + i + N;  // windows that contain this sample
            } else {
                last_valid_ = v;
            }
            sum_ += v;
            sum_ -= ring_[head_];
            ring_[head_] = v;
            head_ = (head_ + 1) % N;
            if (filled_ < N) {
                filled_++;
            }
        }
        next_idx_ = first_idx + n;
    }

    bool ready() const { return filled_ == N; }

    // One estimate from the newest N samples.
    est_record_t update()
    {
        // 1. Copy out in time order, remove the mean, apply the Hann window.
        const float mean = static_cast<float>(sum_) / N;
        for (int i = 0, j = head_; i < N; i++) {
            re_[i] = (ring_[j] - mean) * hann_[i];
            im_[i] = 0.0f;
            if (++j == N) {
                j = 0;
            }
        }

        // 2. Transform.
        fft();

        // 3. Strongest bin between F_MIN and F_MAX.
        const int k_lo = std::max(1, static_cast<int>(std::ceil(F_MIN_HZ * N / FS_HZ)));
        const int k_hi = std::min(static_cast<int>(F_MAX_HZ * N / FS_HZ), N / 2 - 2);
        int k = k_lo;
        float best = -1.0f;
        for (int kk = k_lo; kk <= k_hi; kk++) {
            float p = power(kk);
            if (p > best) {
                best = p;
                k = kk;
            }
        }

        // 4. Refine the frequency with a parabola through the logs of the three bins.
        float a = logf(power(k - 1) + 1e-12f);
        float b = logf(best + 1e-12f);
        float c = logf(power(k + 1) + 1e-12f);
        float denom = a - 2.0f * b + c;
        float delta = denom < 0.0f ? std::clamp(0.5f * (a - c) / denom, -0.5f, 0.5f) : 0.0f;

        // 5. Phase, moved from the window's first sample to its middle.
        float phase = atan2f(im_[k], re_[k]) + PI * k * (N - 1) / N;
        phase = fmodf(phase, 2.0f * PI);
        if (phase < 0.0f) {
            phase += 2.0f * PI;
        }

        est_record_t r = {};
        r.idx = next_idx_ - N;
        r.method = EST_METHOD_FFT;
        r.frac = static_cast<float>(k);
        r.freq_hz = (k + delta) * FS_HZ / N;
        r.phase_deg = phase * (180.0f / PI);
        float amplitude = 2.0f * sqrtf(best) / window_sum_;
        if (amplitude < MIN_PEAK_COUNTS) {
            r.flags |= EST_FLAG_LOW_PEAK;
        } else {
            r.flags |= EST_FLAG_VALID;
        }
        if (has_bad_ && static_cast<int32_t>(bad_until_ - next_idx_) >= 0) {
            r.flags |= EST_FLAG_BAD_SAMPLES;
        }
        return r;
    }

private:
    float power(int k) const { return re_[k] * re_[k] + im_[k] * im_[k]; }

    // In-place radix-2 FFT of re_ + j*im_, computing X[k] = sum x[n] e^(-j 2 pi k n / N).
    void fft()
    {
        for (int i = 1, j = 0; i < N; i++) {
            int bit = N >> 1;
            for (; j & bit; bit >>= 1) {
                j ^= bit;
            }
            j ^= bit;
            if (i < j) {
                std::swap(re_[i], re_[j]);
                std::swap(im_[i], im_[j]);
            }
        }
        for (int len = 2; len <= N; len <<= 1) {
            const int half = len / 2;
            const int step = N / len;
            for (int i = 0; i < N; i += len) {
                for (int m = 0; m < half; m++) {
                    const float wr = cos_[m * step];
                    const float wi = -sin_[m * step];
                    const int p = i + m;
                    const int q = p + half;
                    const float tr = re_[q] * wr - im_[q] * wi;
                    const float ti = re_[q] * wi + im_[q] * wr;
                    re_[q] = re_[p] - tr;
                    im_[q] = im_[p] - ti;
                    re_[p] += tr;
                    im_[p] += ti;
                }
            }
        }
    }

    uint16_t ring_[N];
    float re_[N];
    float im_[N];
    float hann_[N];
    float cos_[N / 2];
    float sin_[N / 2];
    float window_sum_ = 0.0f;
    int head_ = 0;
    int filled_ = 0;
    uint32_t sum_ = 0;
    uint32_t next_idx_ = 0;
    uint16_t last_valid_ = 0;
    bool has_bad_ = false;
    uint32_t bad_until_ = 0;
};

FftEstimator s_fft;
QueueHandle_t s_queue;
std::atomic<uint32_t> s_dropped;

void fft_task(void *)
{
    FrameMsg m;
    int frames_since_update = 0;
    while (true) {
        xQueueReceive(s_queue, &m, portMAX_DELAY);
        s_fft.append(m.s, m.n, m.first_idx, m.after_gap);
        frames_since_update++;
        if (!s_fft.ready() || frames_since_update < HOP_FRAMES) {
            continue;
        }
        // If more batches are already waiting, take them first. The FFT then runs as often as
        // the CPU allows without the queue overflowing.
        if (uxQueueMessagesWaiting(s_queue) > 0) {
            continue;
        }
        frames_since_update = 0;

        uint32_t c0 = esp_cpu_get_cycle_count();
        est_record_t r = s_fft.update();
        uint32_t kcycles = (esp_cpu_get_cycle_count() - c0) / 1000;
        r.kcycles = static_cast<uint16_t>(std::min<uint32_t>(kcycles, 65535));
        adc_ring_add_result(&r);

        // phase_deg is measured at the window's middle sample, so that is the time the LED task
        // needs. Count from the newest batch's first sample, whose time came with the batch.
        const float mid_after_batch = static_cast<float>(static_cast<int32_t>(r.idx - m.first_idx)) + 0.5f * (N - 1);
        const int64_t t_mid_us = m.t_first_us + static_cast<int64_t>(mid_after_batch * (1e6f / FS_HZ));
        led_task_on_estimate(&r, t_mid_us);
    }
}

} // namespace

extern "C" void fft_task_start(void)
{
    s_fft.init();
    s_queue = xQueueCreate(QUEUE_DEPTH, sizeof(FrameMsg));
    xTaskCreate(fft_task, "fft", 4096, nullptr, 4, nullptr);
    ESP_LOGI(TAG, "FFT estimator: N=%d (%.1f ms window), every %d batch(es)", N, 1000.0 * N / FS_HZ, HOP_FRAMES);
}

extern "C" void fft_task_submit(const uint16_t *samples, size_t n, uint32_t first_idx, bool after_gap)
{
    if (!s_queue) {
        return;
    }
    FrameMsg m;
    // Called from adc_reader_task right after clock_map_update, which is where clock_map may be used.
    m.t_first_us = clock_map_idx_to_us(first_idx, 0.0f);
    m.first_idx = first_idx;
    m.n = static_cast<uint16_t>(std::min<size_t>(n, ADC_RING_FRAME_SAMPLES));
    m.after_gap = after_gap ? 1 : 0;
    m.pad = 0;
    std::memcpy(m.s, samples, m.n * sizeof(uint16_t));
    if (xQueueSend(s_queue, &m, 0) != pdTRUE) {
        s_dropped++;  // the next batch's index won't follow on, so the estimator restarts
    }
}

extern "C" uint32_t fft_task_dropped(void)
{
    return s_dropped;
}
