#include "led_output.hpp"
#include <atomic>
#include "driver/gpio.h"
#include "driver/rmt_encoder.h"
#include "driver/rmt_tx.h"
#include "esp_log.h"
#include "sdkconfig.h"

namespace {

constexpr const char *TAG = "led_output";

// A plain LED wired GPIO -> resistor -> LED -> GND, so high = on.
class GpioLed final : public LedOutput {
public:
    explicit GpioLed(int gpio) : gpio_(static_cast<gpio_num_t>(gpio)) {}

    void init() override
    {
        gpio_reset_pin(gpio_);
        gpio_set_direction(gpio_, GPIO_MODE_OUTPUT);
        gpio_set_level(gpio_, 0);
        ESP_LOGI(TAG, "plain LED on GPIO%d", static_cast<int>(gpio_));
    }

    void set(bool on) override
    {
        gpio_set_level(gpio_, on ? 1 : 0);
        sent_++;
    }

    int64_t latency_us() const override { return 0; }

    Stats stats() const override { return {sent_, 0}; }

private:
    gpio_num_t gpio_;
    std::atomic<uint32_t> sent_{0};
};

#ifdef CONFIG_EST_LED_TYPE_RGB  // the RGB settings only exist when it is selected
// One RMT symbol (rmt_symbol_word_t::val): `ticks0` at `level0`, then `ticks1` at `level1`.
constexpr uint32_t rmt_symbol(uint32_t level0, uint32_t ticks0, uint32_t level1, uint32_t ticks1)
{
    return ticks0 | (level0 << 15) | (ticks1 << 16) | (level1 << 31);
}

// The onboard WS2812-type RGB LED. It reads 24 bits (green, red, blue, 8 bits each, most
// significant bit first) as pulses at 800 kHz, and shows the new colour once the data line has
// stayed low for its reset time. The RMT peripheral produces the pulses in hardware, so set()
// only queues a transmission and returns.
class RgbLed final : public LedOutput {
public:
    explicit RgbLed(int gpio) : gpio_(static_cast<gpio_num_t>(gpio)) {}

    void init() override
    {
        rmt_tx_channel_config_t channel_cfg = {};
        channel_cfg.gpio_num = gpio_;
        channel_cfg.clk_src = RMT_CLK_SRC_DEFAULT;
        channel_cfg.resolution_hz = RESOLUTION_HZ;
        channel_cfg.mem_block_symbols = 48;  // one block on the C6; a frame needs 25
        channel_cfg.trans_queue_depth = QUEUE_DEPTH;
        ESP_ERROR_CHECK(rmt_new_tx_channel(&channel_cfg, &channel_));

        rmt_simple_encoder_config_t encoder_cfg = {};
        encoder_cfg.callback = encode;
        encoder_cfg.min_chunk_size = SYMBOLS_PER_FRAME;
        ESP_ERROR_CHECK(rmt_new_simple_encoder(&encoder_cfg, &encoder_));
        ESP_ERROR_CHECK(rmt_enable(channel_));

        send(false);
        ESP_LOGI(TAG, "RGB LED on GPIO%d, switching delay %lld us", static_cast<int>(gpio_),
                 static_cast<long long>(latency_us()));
    }

    void set(bool on) override
    {
        // Only send changes. This also keeps transmissions far apart, so each one's reset
        // period is respected.
        if (have_sent_ && on == last_on_) {
            return;
        }
        send(on);
    }

    int64_t latency_us() const override { return CONFIG_EST_RGB_LED_LATENCY_US; }

    Stats stats() const override { return {sent_, failed_}; }

private:
    static constexpr uint32_t RESOLUTION_HZ = 10'000'000;  // 0.1 us per RMT tick
    static constexpr int QUEUE_DEPTH = 4;
    static constexpr size_t SYMBOLS_PER_FRAME = 24 + 1;    // 24 data bits, then the reset
    static constexpr uint8_t BRIGHTNESS = 255;             // full scale, so the LED's own PWM never gaps an arc

    static constexpr uint32_t ZERO_BIT = rmt_symbol(1, 3, 0, 9);        // 0.3 us high, 0.9 us low
    static constexpr uint32_t ONE_BIT = rmt_symbol(1, 9, 0, 3);         // 0.9 us high, 0.3 us low
    static constexpr uint32_t RESET = rmt_symbol(0, 1500, 0, 1500);     // 300 us low: enough for every WS2812 variant

    // Turns one 3-byte frame into RMT symbols. Called by the RMT driver, possibly from its interrupt.
    static size_t encode(const void *data, size_t data_size, size_t /*symbols_written*/, size_t symbols_free,
                         rmt_symbol_word_t *symbols, bool *done, void * /*arg*/)
    {
        if (symbols_free < SYMBOLS_PER_FRAME) {
            return 0;  // the driver calls again with more space
        }
        const auto *grb = static_cast<const uint8_t *>(data);
        size_t n = 0;
        for (size_t byte = 0; byte < data_size; byte++) {
            for (int bit = 7; bit >= 0; bit--) {
                symbols[n++].val = ((grb[byte] >> bit) & 1) ? ONE_BIT : ZERO_BIT;
            }
        }
        symbols[n++].val = RESET;
        *done = true;
        return n;
    }

    void send(bool on)
    {
        // The driver reads the frame while it transmits, so each queued frame needs its own buffer.
        uint8_t *frame = frames_[next_frame_];
        next_frame_ = (next_frame_ + 1) % (QUEUE_DEPTH + 1);
        const uint8_t v = on ? BRIGHTNESS : 0;
        frame[0] = v;  // green
        frame[1] = v;  // red
        frame[2] = v;  // blue

        rmt_transmit_config_t cfg = {};
        cfg.flags.eot_level = 0;
        cfg.flags.queue_nonblocking = 1;
        if (rmt_transmit(channel_, encoder_, frame, 3, &cfg) == ESP_OK) {
            last_on_ = on;
            have_sent_ = true;
            sent_++;
        } else {
            failed_++;
        }
    }

    gpio_num_t gpio_;
    rmt_channel_handle_t channel_ = nullptr;
    rmt_encoder_handle_t encoder_ = nullptr;
    uint8_t frames_[QUEUE_DEPTH + 1][3] = {};
    int next_frame_ = 0;
    bool last_on_ = false;
    bool have_sent_ = false;
    std::atomic<uint32_t> sent_{0};
    std::atomic<uint32_t> failed_{0};
};
#endif // CONFIG_EST_LED_TYPE_RGB

#ifdef CONFIG_EST_LED_TYPE_RGB
RgbLed s_led(CONFIG_EST_RGB_LED_GPIO);
#else
GpioLed s_led(CONFIG_EST_LED_GPIO);
#endif

#ifdef CONFIG_EST_ENABLE_FFT
GpioLed s_fft_led(CONFIG_EST_FFT_LED_GPIO);
#endif

} // namespace

LedOutput &edge_led()
{
    return s_led;
}

#ifdef CONFIG_EST_ENABLE_FFT
LedOutput &fft_led()
{
    return s_fft_led;
}
#endif
