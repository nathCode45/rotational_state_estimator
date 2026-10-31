#include "led_task.h"
#include "driver/gpio.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"

namespace {

constexpr gpio_num_t LED_GPIO = GPIO_NUM_15;
constexpr int PERIODS_AVERAGED = 5;
constexpr int64_t BLINK_US = 20000;

QueueHandle_t detect_q;

// Mean of the last PERIODS_AVERAGED intervals between detections.
class PeriodAverager {
public:
    void add(int64_t t_us)
    {
        if (have_prev_) {
            int64_t period = t_us - prev_us_;
            sum_ += period - periods_[next_];
            periods_[next_] = period;
            next_ = (next_ + 1) % PERIODS_AVERAGED;
            if (count_ < PERIODS_AVERAGED) {
                count_++;
            }
        }
        prev_us_ = t_us;
        have_prev_ = true;
    }

    // 0 until at least one full period has been seen.
    int64_t mean_us() const { return count_ ? sum_ / count_ : 0; }

private:
    int64_t periods_[PERIODS_AVERAGED] = {};
    int64_t sum_ = 0;
    int64_t prev_us_ = 0;
    int next_ = 0;
    int count_ = 0;
    bool have_prev_ = false;
};

void blink()
{
    gpio_set_level(LED_GPIO, 1);
    vTaskDelay(pdMS_TO_TICKS(BLINK_US / 1000));
    gpio_set_level(LED_GPIO, 0);
}

void led_task(void *)
{
    PeriodAverager period;
    int64_t next_blink_us = 0; // 0 = period not known yet, so nothing to schedule

    while (true) {
        TickType_t wait = portMAX_DELAY;
        if (next_blink_us) {
            int64_t dt_us = next_blink_us - esp_timer_get_time();
            wait = dt_us > 0 ? pdMS_TO_TICKS(dt_us / 1000) : 0;
        }

        int64_t t_us;
        if (xQueueReceive(detect_q, &t_us, wait)) {
            // Phase 0 is the detection, so the blink goes at phase 180 deg (half a period later).
            period.add(t_us);
            if (period.mean_us()) {
                next_blink_us = t_us + period.mean_us() / 2;
            }
        } else {
            // Blink time reached. Keep free-running at the averaged period until the next detection re-anchors us.
            blink();
            next_blink_us += period.mean_us();
        }
    }
}

} // namespace

extern "C" void led_task_on_detect(int64_t t_us)
{
    xQueueSend(detect_q, &t_us, 0);
}

extern "C" void led_task_start(void)
{
    gpio_reset_pin(LED_GPIO);
    gpio_set_direction(LED_GPIO, GPIO_MODE_OUTPUT);
    gpio_set_level(LED_GPIO, 0);

    detect_q = xQueueCreate(8, sizeof(int64_t));
    xTaskCreate(led_task, "led", 2048, nullptr, 5, nullptr);
}
