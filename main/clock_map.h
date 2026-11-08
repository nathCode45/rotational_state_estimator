#pragma once
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Converts sample indices to esp_timer microseconds. Only adc_reader_task calls these.

// Call once per batch. end_idx = index one past the batch's last sample; t_us = esp_timer
// time when the batch reached code. reset = true discards earlier batches (after a gap).
void clock_map_update(uint32_t end_idx, int64_t t_us, bool reset);

// esp_timer time at which sample (idx + frac) was taken.
int64_t clock_map_idx_to_us(uint32_t idx, float frac);

#ifdef __cplusplus
}
#endif
