#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Starts the task that runs the FFT estimator and adds its records to the results ring.
void fft_task_start(void);

// Copies one batch of raw samples to the FFT task. Never blocks: if the task's queue is full,
// the batch is dropped and counted. Called from adc_reader_task.
void fft_task_submit(const uint16_t *samples, size_t n, uint32_t first_idx, bool after_gap);

// Number of batches dropped because the FFT task was behind.
uint32_t fft_task_dropped(void);

#ifdef __cplusplus
}
#endif
