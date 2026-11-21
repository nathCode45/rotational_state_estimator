#pragma once
#include <cstdint>

// A POV LED as led_task sees it: on or off. Which LED is used is chosen in menuconfig
// (Estimators > POV LED type): the onboard addressable RGB LED, or a plain LED on a GPIO.
// Callers must not call set() from two tasks at once; each led_task channel does this under its lock.
class LedOutput {
public:
    virtual ~LedOutput() = default;

    // Sets up the hardware and turns the LED off.
    virtual void init() = 0;

    // Turns the LED on or off. Never blocks, so it is safe in the esp_timer callback.
    virtual void set(bool on) = 0;

    // Microseconds between set() and the light actually changing. led_task switches this early.
    virtual int64_t latency_us() const = 0;

    // Changes sent to the LED since boot, and sends that failed (a plain GPIO never fails).
    struct Stats {
        uint32_t sent;
        uint32_t failed;
    };
    virtual Stats stats() const = 0;
};

// The LED the edge channel flashes, chosen in menuconfig (Estimators > POV LED type).
LedOutput &edge_led();

// The plain LED the FFT channel flashes (Estimators > FFT POV LED GPIO). Only with CONFIG_EST_ENABLE_FFT.
LedOutput &fft_led();
