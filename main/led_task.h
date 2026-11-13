#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Starts the task that drives the rotor-mounted LED from a model of the rotor's phase.
void led_task_start(void);

// Reports one falling edge: when it happened (esp_timer us, not when it was detected) and the
// time since the previous edge. Safe to call from any task; never blocks.
void led_task_on_edge(int64_t t_edge_us, uint32_t period_us);

// Counters for the STATUS line, as space-separated name=value pairs (no newline).
void led_task_status(char *buf, size_t len);

#ifdef __cplusplus
}
#endif
