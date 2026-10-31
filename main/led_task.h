#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Starts the task that blinks the LED half a period after each IR detection.
void led_task_start(void);

// Reports an IR detection (esp_timer time, us). Safe to call from any task; never blocks.
void led_task_on_detect(int64_t t_us);

#ifdef __cplusplus
}
#endif
