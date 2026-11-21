#include <stdio.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_chip_info.h"
#include "esp_log.h"
#include "esp_adc/adc_oneshot.h"
#include "esp_adc/adc_cali.h"
#include "esp_adc/adc_cali_scheme.h"
#include "adc_ring.h"
#include "fft_task.h"
#include "led_task.h"
#include "wifi_link.h"

// 1: print ADC1 CH2 readings to the serial monitor (no Wi-Fi link, no ADC ring).
// 0: normal operation (ADC ring + Wi-Fi link).
#define MONITOR_MODE        0

#define MONITOR_UNIT        ADC_UNIT_1
#define MONITOR_CHANNEL     ADC_CHANNEL_2   // GPIO2 on ESP32-C6
#define MONITOR_ATTEN       ADC_ATTEN_DB_12 // ~0-3.3 V input range
#define MONITOR_PERIOD_MS   100

static const char *TAG = "main";

// Reads ADC1 channel 2 forever, printing the raw count and calibrated millivolts.
static void adc_monitor_loop(void)
{
    adc_oneshot_unit_handle_t adc_handle;
    adc_oneshot_unit_init_cfg_t unit_cfg = {
        .unit_id = MONITOR_UNIT,
    };
    ESP_ERROR_CHECK(adc_oneshot_new_unit(&unit_cfg, &adc_handle));

    adc_oneshot_chan_cfg_t chan_cfg = {
        .atten = MONITOR_ATTEN,
        .bitwidth = ADC_BITWIDTH_DEFAULT,
    };
    ESP_ERROR_CHECK(adc_oneshot_config_channel(adc_handle, MONITOR_CHANNEL, &chan_cfg));

    // Calibration converts raw counts to millivolts using the chip's eFuse data.
    adc_cali_handle_t cali_handle = NULL;
    adc_cali_curve_fitting_config_t cali_cfg = {
        .unit_id = MONITOR_UNIT,
        .chan = MONITOR_CHANNEL,
        .atten = MONITOR_ATTEN,
        .bitwidth = ADC_BITWIDTH_DEFAULT,
    };
    if (adc_cali_create_scheme_curve_fitting(&cali_cfg, &cali_handle) != ESP_OK) {
        ESP_LOGW(TAG, "ADC calibration unavailable, printing raw values only");
        cali_handle = NULL;
    }

    while (1) {
        int raw;
        ESP_ERROR_CHECK(adc_oneshot_read(adc_handle, MONITOR_CHANNEL, &raw));

        if (cali_handle) {
            int mv;
            ESP_ERROR_CHECK(adc_cali_raw_to_voltage(cali_handle, raw, &mv));
            ESP_LOGI(TAG, "ADC1 CH2: raw=%d, %d mV", raw, mv);
        } else {
            ESP_LOGI(TAG, "ADC1 CH2: raw=%d", raw);
        }

        vTaskDelay(pdMS_TO_TICKS(MONITOR_PERIOD_MS));
    }
}

void app_main(void)
{
    esp_chip_info_t chip_info;
    esp_chip_info(&chip_info);
    ESP_LOGI(TAG, "Hello world from %s with %d core(s), revision v%d.%d",
             CONFIG_IDF_TARGET, chip_info.cores,
             chip_info.revision / 100, chip_info.revision % 100);

#if MONITOR_MODE
    adc_monitor_loop();
#else
    // Start recording first so data is captured even before Wi-Fi connects.
    // The estimator tasks first, so they exist before the ADC sends them batches and their
    // memory is taken before the rings are sized from what's left.
    led_task_start();
    fft_task_start();
    adc_ring_start();
    wifi_link_start();
#endif
}
