#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// State of the edge estimator. Zero-initialize, or call edge_reset().
typedef struct {
    float z1, z2;          // low-pass filter memory
    float hi, lo;          // tracked high and low signal levels
    float prev_y;          // previous filtered sample
    float last_x;          // last valid raw sample, used in place of invalid readings
    bool started;          // false until the first valid sample after a reset
    bool armed;            // ready to accept the next falling edge
    bool have_edge;        // an edge has been seen since the last reset
    uint32_t last_idx;     // previous edge position: whole samples
    float last_frac;       // previous edge position: fraction of a sample
} edge_est_t;

void edge_reset(edge_est_t *e);

// Runs the estimator over one batch. For each falling edge it adds a record to the results
// ring and, if the period is known, tells the LED task. Called from adc_reader_task.
void edge_push(edge_est_t *e, const uint16_t *samples, size_t n, uint32_t first_idx, bool after_gap);

#ifdef __cplusplus
}
#endif
