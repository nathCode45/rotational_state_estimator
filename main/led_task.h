#pragma once
#include <stddef.h>
#include <stdint.h>
#include "est_record.h"

#ifdef __cplusplus
extern "C" {
#endif

// Starts the tasks that drive the rotor-mounted LEDs from a model of the rotor's phase.
// Each estimation method has its own LED (channel).
void led_task_start(void);

// Reports one estimate: the same record the estimator puts in the results ring, and the
// esp_timer time (us) its phase refers to:
//   edge: the time of the falling edge (phase 0 there)
//   fft:  the time of the window's middle sample (where phase_deg is measured)
// Routed to the channel for r->method. Safe to call from any task; never blocks.
void led_task_on_estimate(const est_record_t *r, int64_t t_us);

// Counters for the STATUS line, as space-separated name=value pairs (no newline).
void led_task_status(char *buf, size_t len);

#ifdef __cplusplus
}
#endif
