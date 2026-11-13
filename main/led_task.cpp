#include "led_task.h"
#include <atomic>
#include <climits>
#include <cstdio>
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "led_output.hpp"

namespace {

constexpr const char *TAG = "led_task";
constexpr int PERIODS_AVERAGED = 5;
constexpr int MISSED_PERIODS_BEFORE_OFF = 3;
constexpr int64_t STALE_FIRE_US = 50;  // a timer firing this much before its target is stale

// The POV image: angle ranges where the LED is on, in degrees from the falling edge (phase 0).
// Keep them in increasing order, within 0..360, and not touching each other.
struct Segment {
    float start_deg;
    float end_deg;
};
constexpr Segment PATTERN[] = {
    {175.0f, 185.0f},  // one 10-degree flash per revolution, half a turn after the edge
};

struct EdgeEvent {
    int64_t t_edge_us;
    uint32_t period_us;
};

// Mean of the last PERIODS_AVERAGED periods.
class PeriodAverager {
public:
    void add(uint32_t period_us)
    {
        sum_ += static_cast<int64_t>(period_us) - periods_[next_];
        periods_[next_] = period_us;
        next_ = (next_ + 1) % PERIODS_AVERAGED;
        if (count_ < PERIODS_AVERAGED) {
            count_++;
        }
    }

    void reset() { *this = PeriodAverager(); }

    uint32_t mean_us() const { return count_ ? static_cast<uint32_t>(sum_ / count_) : 0; }

private:
    uint32_t periods_[PERIODS_AVERAGED] = {};
    int64_t sum_ = 0;
    int next_ = 0;
    int count_ = 0;
};

// Where the rotor is: phase 0 at t0_us, one revolution every period_us.
struct PhaseModel {
    int64_t t0_us = 0;
    uint32_t period_us = 0;
    bool valid = false;
};

QueueHandle_t s_edges;
SemaphoreHandle_t s_lock;  // guards everything below; taken by led_task and the timer callback
esp_timer_handle_t s_timer;
PhaseModel s_model;
int64_t s_fire_at_us;      // when the next boundary is reached (the light should change then)
bool s_next_on;            // LED state from that boundary on

// Counters since boot, reported in the STATUS line, to see where the edge -> LED chain stops.
struct Counters {
    std::atomic<uint32_t> edges{0};       // edges queued for led_task
    std::atomic<uint32_t> edge_drops{0};  // edges dropped because the queue was full
    std::atomic<uint32_t> timeouts{0};    // times the model was dropped after no edges for a while
    std::atomic<uint32_t> switches{0};    // timer firings that switched the LED
};
Counters s_count;

int64_t floor_div(int64_t a, int64_t b)
{
    int64_t q = a / b;
    return (a % b != 0 && (a < 0) != (b < 0)) ? q - 1 : q;
}

float phase_deg(int64_t t_us)
{
    int64_t T = s_model.period_us;
    int64_t into = (t_us - s_model.t0_us) - floor_div(t_us - s_model.t0_us, T) * T;
    return 360.0f * static_cast<float>(into) / static_cast<float>(T);
}

bool on_at(float deg)
{
    for (const Segment &s : PATTERN) {
        if (deg >= s.start_deg && deg < s.end_deg) {
            return true;
        }
    }
    return false;
}

// Arms the timer for the first segment boundary the rotor reaches after `after_us`. The timer
// goes off early by the LED's switching delay, so the light changes at the boundary itself.
// Caller holds s_lock and has checked that the model is valid.
void arm_after(int64_t after_us)
{
    const int64_t T = s_model.period_us;
    const int64_t rev_start = s_model.t0_us + floor_div(after_us - s_model.t0_us, T) * T;

    int64_t best = INT64_MAX;
    bool on = false;
    for (const Segment &s : PATTERN) {
        const float angles[2] = {s.start_deg, s.end_deg};
        for (int i = 0; i < 2; i++) {
            int64_t t = rev_start + static_cast<int64_t>(angles[i] / 360.0f * T);
            if (t <= after_us) {
                t += T;
            }
            if (t < best) {
                best = t;
                on = (i == 0);
            }
        }
    }

    s_fire_at_us = best;
    s_next_on = on;
    esp_timer_stop(s_timer);  // fails harmlessly if it isn't running
    int64_t delay = best - led_output().latency_us() - esp_timer_get_time();
    esp_timer_start_once(s_timer, delay > 1 ? delay : 1);
}

void on_timer(void *)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    // led_task may have re-armed the timer while this firing was waiting for the lock.
    int64_t due_us = s_fire_at_us - led_output().latency_us();
    if (s_model.valid && esp_timer_get_time() + STALE_FIRE_US >= due_us) {
        led_output().set(s_next_on);
        s_count.switches++;
        arm_after(s_fire_at_us);
    }
    xSemaphoreGive(s_lock);
}

void led_off_locked()
{
    s_model.valid = false;
    esp_timer_stop(s_timer);
    led_output().set(false);
}

void led_task(void *)
{
    PeriodAverager average;
    while (true) {
        TickType_t wait = portMAX_DELAY;
        xSemaphoreTake(s_lock, portMAX_DELAY);
        if (s_model.valid) {
            wait = pdMS_TO_TICKS(MISSED_PERIODS_BEFORE_OFF * s_model.period_us / 1000) + 1;
        }
        xSemaphoreGive(s_lock);

        EdgeEvent ev;
        if (xQueueReceive(s_edges, &ev, wait) == pdTRUE) {
            average.add(ev.period_us);
            xSemaphoreTake(s_lock, portMAX_DELAY);
            s_model.t0_us = ev.t_edge_us;
            s_model.period_us = average.mean_us();
            s_model.valid = s_model.period_us > 0;
            if (s_model.valid) {
                int64_t now = esp_timer_get_time();
                led_output().set(on_at(phase_deg(now)));
                arm_after(now);
            }
            xSemaphoreGive(s_lock);
        } else {
            // No edge for a few revolutions: the rotor stopped or the signal was lost.
            xSemaphoreTake(s_lock, portMAX_DELAY);
            led_off_locked();
            xSemaphoreGive(s_lock);
            average.reset();
            s_count.timeouts++;
        }
    }
}

} // namespace

extern "C" void led_task_on_edge(int64_t t_edge_us, uint32_t period_us)
{
    if (s_edges) {
        EdgeEvent ev = {t_edge_us, period_us};
        if (xQueueSend(s_edges, &ev, 0) == pdTRUE) {
            s_count.edges++;
        } else {
            s_count.edge_drops++;
        }
    }
}

extern "C" void led_task_start(void)
{
    led_output().init();

    s_lock = xSemaphoreCreateMutex();
    esp_timer_create_args_t args = {};
    args.callback = on_timer;
    args.dispatch_method = ESP_TIMER_TASK;
    args.name = "led";
    ESP_ERROR_CHECK(esp_timer_create(&args, &s_timer));

    s_edges = xQueueCreate(8, sizeof(EdgeEvent));
    xTaskCreate(led_task, "led", 3072, nullptr, 9, nullptr);
    ESP_LOGI(TAG, "POV pattern: %d segment(s)", static_cast<int>(sizeof(PATTERN) / sizeof(PATTERN[0])));
}

extern "C" void led_task_status(char *buf, size_t len)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    const bool valid = s_model.valid;
    const uint32_t period_us = s_model.period_us;
    xSemaphoreGive(s_lock);
    const LedOutput::Stats led = led_output().stats();
    snprintf(buf, len, "led_edges=%lu led_edge_drops=%lu led_model=%d led_period_us=%lu led_timeouts=%lu "
             "led_switches=%lu led_tx=%lu led_tx_fail=%lu",
             static_cast<unsigned long>(s_count.edges), static_cast<unsigned long>(s_count.edge_drops),
             valid ? 1 : 0, static_cast<unsigned long>(period_us), static_cast<unsigned long>(s_count.timeouts),
             static_cast<unsigned long>(s_count.switches), static_cast<unsigned long>(led.sent),
             static_cast<unsigned long>(led.failed));
}
