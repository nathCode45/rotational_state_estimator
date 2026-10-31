#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

// One timestamp per DMA frame: when the reader task received the frame, `end_sample`
// samples (absolute stream index) had been recorded. The laptop fits t = a + b*idx
// over these to get exact per-sample times.
typedef struct __attribute__((packed)) {
    uint32_t end_sample;
    int64_t t_us;
} adc_ring_block_t;

// A frozen, read-only view of the ring. Each array may wrap, so it is given as two spans
// (the second is empty when no wrap). Valid until adc_ring_reset_and_resume().
typedef struct {
    const uint16_t *samples[2];
    size_t n_samples[2];
    const adc_ring_block_t *blocks[2];
    size_t n_blocks[2];
    uint32_t first_sample;      // absolute stream index of samples[0][0]
    uint32_t sample_hz;
    uint32_t overflows;         // DMA pool overflows since boot (non-zero => data was lost)
    uint32_t invalid;           // samples the driver flagged invalid (stored as 0xFFFF)
    bool cal_valid;
    const uint16_t *raw_to_mv;  // 4096-entry calibration table, raw code -> mV
    int64_t frozen_at_us;
} adc_ring_snapshot_t;

// Starts continuous ADC sampling on ADC1 CH2 (GPIO2) into a RAM ring buffer.
void adc_ring_start(void);

// Stops recording into the ring (the ADC keeps running; frames are discarded) and returns
// the snapshot. Calling it again while frozen returns the same snapshot.
const adc_ring_snapshot_t *adc_ring_freeze(void);

// Discards the ring contents and resumes recording, so every dump is one contiguous run.
void adc_ring_reset_and_resume(void);

// Returns true and the freeze time if the ring is currently frozen.
bool adc_ring_is_frozen(int64_t *frozen_at_us);

// One-line human-readable status into buf.
void adc_ring_status(char *buf, size_t len);
