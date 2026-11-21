#include "led_task.h"
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "led_output.hpp"
#include "sdkconfig.h"

// Each channel turns one method's estimates into a phase model (a Predictor), then times an
// LED from that model (a PovChannel). The predictor is the only method-specific part; it is the
// firmware twin of lab/rse_lab/causal.py:realtime(), so accuracy computed there is what the
// LED shows.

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

// One estimate as led_task receives it: the results-ring record and the time its phase refers to.
struct Estimate {
    est_record_t r;
    int64_t t_us;
};

// Where the rotor is: phase 0 at t0_us, one revolution every period_us.
struct PhaseModel {
    int64_t t0_us = 0;
    uint32_t period_us = 0;
    bool valid = false;
};

// Turns one method's estimates into a PhaseModel.
class Predictor {
public:
    virtual ~Predictor() = default;

    // Builds the model from one estimate. Returns false if the estimate isn't usable; the
    // current model is then kept until the channel's timeout. Returning true with
    // out.valid = false turns the LED off at once (the estimate says the rotor stopped).
    virtual bool predict(const Estimate &e, PhaseModel &out) = 0;

    // Forgets history, after the LED timed out.
    virtual void reset() = 0;

    // How long without a usable estimate before the LED goes off.
    virtual int64_t timeout_us(const PhaseModel &m) const = 0;
};

// Edges: phase 0 at each edge, period = mean of the last PERIODS_AVERAGED periods
// (causal.realtime(..., "edge", average=PERIODS_AVERAGED)).
class EdgePredictor final : public Predictor {
public:
    bool predict(const Estimate &e, PhaseModel &out) override
    {
        if (!(e.r.flags & EST_FLAG_VALID) || e.r.freq_hz <= 0.0f) {
            return false;  // the first edge after a reset, or a gap too long to be a period
        }
        add(static_cast<uint32_t>(1e6f / e.r.freq_hz));
        out.t0_us = e.t_us;
        out.period_us = mean_us();
        out.valid = out.period_us > 0;
        return out.valid;
    }

    void reset() override { *this = EdgePredictor(); }

    int64_t timeout_us(const PhaseModel &m) const override
    {
        return static_cast<int64_t>(MISSED_PERIODS_BEFORE_OFF) * m.period_us;
    }

private:
    void add(uint32_t period_us)
    {
        sum_ += static_cast<int64_t>(period_us) - periods_[next_];
        periods_[next_] = period_us;
        next_ = (next_ + 1) % PERIODS_AVERAGED;
        if (count_ < PERIODS_AVERAGED) {
            count_++;
        }
    }

    uint32_t mean_us() const { return count_ ? static_cast<uint32_t>(sum_ / count_) : 0; }

    uint32_t periods_[PERIODS_AVERAGED] = {};
    int64_t sum_ = 0;
    int next_ = 0;
    int count_ = 0;
};

#ifdef CONFIG_EST_ENABLE_FFT
constexpr int64_t FFT_MIN_TIMEOUT_US = 250000;  // ~10 FFT updates; covers skipped updates at low speed

// FFT: each record gives the phase at the window's middle (t_us), and the frequency. Rotor angle
// there is phase_deg - phi0, so phase 0 was that fraction of a turn earlier
// (causal.realtime(..., "fft", phi0)). No averaging: each window already spans several turns.
class FftPredictor final : public Predictor {
public:
    bool predict(const Estimate &e, PhaseModel &out) override
    {
        if (e.r.flags & EST_FLAG_LOW_PEAK) {
            out.valid = false;  // no clear peak: the rotor is probably stopped
            return true;
        }
        if (!(e.r.flags & EST_FLAG_VALID) || (e.r.flags & EST_FLAG_BAD_SAMPLES) || e.r.freq_hz <= 0.0f) {
            return false;
        }
        const double period_us = 1e6 / e.r.freq_hz;
        double angle = std::fmod(static_cast<double>(e.r.phase_deg) - CONFIG_EST_FFT_PHI0_DEG, 360.0);
        if (angle < 0.0) {
            angle += 360.0;
        }
        out.t0_us = e.t_us - static_cast<int64_t>(angle / 360.0 * period_us);
        out.period_us = static_cast<uint32_t>(period_us);
        out.valid = out.period_us > 0;
        return true;
    }

    void reset() override {}

    int64_t timeout_us(const PhaseModel &m) const override
    {
        return std::max<int64_t>(static_cast<int64_t>(MISSED_PERIODS_BEFORE_OFF) * m.period_us, FFT_MIN_TIMEOUT_US);
    }
};
#endif

int64_t floor_div(int64_t a, int64_t b)
{
    int64_t q = a / b;
    return (a % b != 0 && (a < 0) != (b < 0)) ? q - 1 : q;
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

// One LED, timed from the phase model its predictor builds.
class PovChannel {
public:
    PovChannel(const char *name, LedOutput &led, Predictor &predictor)
        : name_(name), led_(led), predictor_(predictor)
    {
    }

    void start()
    {
        led_.init();
        lock_ = xSemaphoreCreateMutex();
        esp_timer_create_args_t args = {};
        args.callback = on_timer;
        args.arg = this;
        args.dispatch_method = ESP_TIMER_TASK;
        args.name = name_;
        ESP_ERROR_CHECK(esp_timer_create(&args, &timer_));
        queue_ = xQueueCreate(8, sizeof(Estimate));
        xTaskCreate(task, name_, 3072, this, 9, nullptr);
    }

    void submit(const est_record_t &r, int64_t t_us)
    {
        if (!queue_) {
            return;
        }
        Estimate e = {r, t_us};
        if (xQueueSend(queue_, &e, 0) == pdTRUE) {
            count_.received++;
        } else {
            count_.drops++;
        }
    }

    // Appends this channel's counters, each prefixed with "led_<name>_". Returns chars written.
    int status(char *buf, size_t len)
    {
        xSemaphoreTake(lock_, portMAX_DELAY);
        const bool valid = model_.valid;
        const uint32_t period_us = model_.period_us;
        xSemaphoreGive(lock_);
        const LedOutput::Stats led = led_.stats();
        const char *n = name_;
        return snprintf(buf, len,
                        "%s_rx=%lu %s_drops=%lu %s_used=%lu %s_model=%d %s_period_us=%lu %s_timeouts=%lu "
                        "%s_switches=%lu %s_tx=%lu %s_tx_fail=%lu",
                        n, ul(count_.received), n, ul(count_.drops), n, ul(count_.used), n, valid ? 1 : 0,
                        n, ul(period_us), n, ul(count_.timeouts), n, ul(count_.switches), n, ul(led.sent),
                        n, ul(led.failed));
    }

private:
    static unsigned long ul(uint32_t v) { return static_cast<unsigned long>(v); }

    float phase_deg(int64_t t_us) const
    {
        int64_t T = model_.period_us;
        int64_t into = (t_us - model_.t0_us) - floor_div(t_us - model_.t0_us, T) * T;
        return 360.0f * static_cast<float>(into) / static_cast<float>(T);
    }

    // Arms the timer for the first segment boundary the rotor reaches after `after_us`. The timer
    // goes off early by the LED's switching delay, so the light changes at the boundary itself.
    // Caller holds lock_ and has checked that the model is valid.
    void arm_after(int64_t after_us)
    {
        const int64_t T = model_.period_us;
        const int64_t rev_start = model_.t0_us + floor_div(after_us - model_.t0_us, T) * T;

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

        fire_at_us_ = best;
        next_on_ = on;
        esp_timer_stop(timer_);  // fails harmlessly if it isn't running
        int64_t delay = best - led_.latency_us() - esp_timer_get_time();
        esp_timer_start_once(timer_, delay > 1 ? delay : 1);
    }

    static void on_timer(void *arg)
    {
        auto *self = static_cast<PovChannel *>(arg);
        xSemaphoreTake(self->lock_, portMAX_DELAY);
        // The task may have re-armed the timer while this firing was waiting for the lock.
        int64_t due_us = self->fire_at_us_ - self->led_.latency_us();
        if (self->model_.valid && esp_timer_get_time() + STALE_FIRE_US >= due_us) {
            self->led_.set(self->next_on_);
            self->count_.switches++;
            self->arm_after(self->fire_at_us_);
        }
        xSemaphoreGive(self->lock_);
    }

    static void task(void *arg) { static_cast<PovChannel *>(arg)->run(); }

    void run()
    {
        while (true) {
            TickType_t wait = portMAX_DELAY;
            xSemaphoreTake(lock_, portMAX_DELAY);
            if (model_.valid) {
                wait = pdMS_TO_TICKS(predictor_.timeout_us(model_) / 1000) + 1;
            }
            xSemaphoreGive(lock_);

            Estimate e;
            if (xQueueReceive(queue_, &e, wait) == pdTRUE) {
                PhaseModel next;
                if (!predictor_.predict(e, next)) {
                    continue;  // keep the current model; the timeout turns the LED off if this lasts
                }
                count_.used++;
                xSemaphoreTake(lock_, portMAX_DELAY);
                if (next.valid) {
                    model_ = next;
                    int64_t now = esp_timer_get_time();
                    led_.set(on_at(phase_deg(now)));
                    arm_after(now);
                } else {
                    off_locked();
                }
                xSemaphoreGive(lock_);
            } else {
                // No usable estimate for a while: the rotor stopped or the signal was lost.
                xSemaphoreTake(lock_, portMAX_DELAY);
                off_locked();
                xSemaphoreGive(lock_);
                predictor_.reset();
                count_.timeouts++;
            }
        }
    }

    // Caller holds lock_.
    void off_locked()
    {
        model_.valid = false;
        esp_timer_stop(timer_);
        led_.set(false);
    }

    // Counters since boot, reported in the STATUS line, to see where the estimate -> LED chain stops.
    struct Counters {
        std::atomic<uint32_t> received{0};  // estimates queued for this channel
        std::atomic<uint32_t> drops{0};     // estimates dropped because the queue was full
        std::atomic<uint32_t> used{0};      // estimates the predictor turned into a model
        std::atomic<uint32_t> timeouts{0};  // times the model was dropped after no usable estimate
        std::atomic<uint32_t> switches{0};  // timer firings that switched the LED
    };

    const char *name_;
    LedOutput &led_;
    Predictor &predictor_;
    QueueHandle_t queue_ = nullptr;
    SemaphoreHandle_t lock_ = nullptr;  // guards everything below; taken by the task and the timer callback
    esp_timer_handle_t timer_ = nullptr;
    PhaseModel model_;
    int64_t fire_at_us_ = 0;  // when the next boundary is reached (the light should change then)
    bool next_on_ = false;    // LED state from that boundary on
    Counters count_;
};

EdgePredictor s_edge_predictor;
PovChannel s_edge("led_edge", edge_led(), s_edge_predictor);
#ifdef CONFIG_EST_ENABLE_FFT
FftPredictor s_fft_predictor;
PovChannel s_fft("led_fft", fft_led(), s_fft_predictor);
#endif
bool s_started = false;

} // namespace

extern "C" void led_task_on_estimate(const est_record_t *r, int64_t t_us)
{
    if (r->method == EST_METHOD_EDGE) {
        s_edge.submit(*r, t_us);
    }
#ifdef CONFIG_EST_ENABLE_FFT
    if (r->method == EST_METHOD_FFT) {
        s_fft.submit(*r, t_us);
    }
#endif
}

extern "C" void led_task_start(void)
{
    s_edge.start();
#ifdef CONFIG_EST_ENABLE_FFT
    s_fft.start();
    ESP_LOGI(TAG, "FFT LED: phi0 = %d deg", CONFIG_EST_FFT_PHI0_DEG);
#endif
    s_started = true;
    ESP_LOGI(TAG, "POV pattern: %d segment(s)", static_cast<int>(sizeof(PATTERN) / sizeof(PATTERN[0])));
}

extern "C" void led_task_status(char *buf, size_t len)
{
    if (!s_started) {
        snprintf(buf, len, "led_started=0");
        return;
    }
    int n = s_edge.status(buf, len);
#ifdef CONFIG_EST_ENABLE_FFT
    if (n >= 0 && static_cast<size_t>(n) + 1 < len) {
        buf[n] = ' ';
        s_fft.status(buf + n + 1, len - n - 1);
    }
#else
    (void)n;
#endif
}
