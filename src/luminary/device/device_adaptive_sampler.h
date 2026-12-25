#ifndef LUMINARY_DEVICE_ADAPTIVE_SAMPLER_H
#define LUMINARY_DEVICE_ADAPTIVE_SAMPLER_H

#include "device_memory.h"
#include "device_utils.h"

struct Device typedef Device;
struct DeviceRenderer typedef DeviceRenderer;

struct AdaptiveSamplerSetupInfo {
  bool enabled;
  float error_threshold;
  uint32_t width;
  uint32_t height;
  uint32_t render_width;
  uint32_t render_height;
  uint32_t update_interval;
} typedef AdaptiveSamplerSetupInfo;

struct AdaptiveSampler {
  uint32_t width;
  uint32_t height;
  uint32_t render_width;
  uint32_t render_height;
  DeviceSampleAllocation allocator;

  uint32_t update_interval;
  bool enabled;
  float error_threshold;

  Mutex* error_threshold_mutex;
  uint32_t* error_threshold_hilbert_pixels;
  uint32_t error_threshold_hilbert_pixels_count;
  uint32_t error_threshold_hilbert_pixels_width;
  uint32_t error_threshold_hilbert_pixels_height;
  uint32_t error_threshold_next_pixel_index;
  uint8_t* error_threshold_block_devices;
  uint32_t error_threshold_block_devices_count;
  uint32_t error_threshold_block_devices_version;
  uint32_t error_threshold_converged_pixels[LUMINARY_MAX_NUM_DEVICES];
  uint32_t error_threshold_last_total_converged_pixels;
  double error_threshold_estimated_total_time;
  double error_threshold_finish_elapsed_time;
  bool error_threshold_device_active[LUMINARY_MAX_NUM_DEVICES];
  bool error_threshold_device_finished[LUMINARY_MAX_NUM_DEVICES];
  bool error_threshold_device_flushed[LUMINARY_MAX_NUM_DEVICES];
} typedef AdaptiveSampler;

LuminaryResult adaptive_sampler_create(AdaptiveSampler** sampler);
LuminaryResult adaptive_sampler_setup(AdaptiveSampler* sampler, const AdaptiveSamplerSetupInfo* info);
LuminaryResult adaptive_sampler_allocate_sample(AdaptiveSampler* sampler, DeviceSampleAllocation* allocation, uint32_t num_samples);
LuminaryResult adaptive_sampler_reset_error_threshold(AdaptiveSampler* sampler);
LuminaryResult adaptive_sampler_set_error_threshold_device_active(AdaptiveSampler* sampler, uint32_t device_index, bool active);
LuminaryResult adaptive_sampler_claim_error_threshold_blocks(
  AdaptiveSampler* sampler, uint32_t device_index, uint32_t max_claim_count, uint32_t* dst_claimed_block_ids, uint32_t* claimed_count);
LuminaryResult adaptive_sampler_update_error_threshold_device_progress(
  AdaptiveSampler* sampler, uint32_t device_index, uint32_t converged_pixels, uint32_t total_pixels, double elapsed_time,
  uint32_t* total_converged_pixels);
LuminaryResult adaptive_sampler_mark_error_threshold_device_finished(
  AdaptiveSampler* sampler, uint32_t device_index, uint32_t converged_pixels, uint32_t total_pixels, double elapsed_time,
  uint32_t* total_converged_pixels, bool* all_finished);
LuminaryResult adaptive_sampler_get_error_threshold_progress(
  AdaptiveSampler* sampler, uint32_t* total_converged_pixels, bool* all_finished, double* estimated_total_time,
  double* finish_elapsed_time);
LuminaryResult adaptive_sampler_mark_error_threshold_device_flushed(
  AdaptiveSampler* sampler, uint32_t device_index, bool* main_finished_and_all_flushed);
LuminaryResult adaptive_sampler_error_threshold_all_flushed(AdaptiveSampler* sampler, bool* all_flushed);
DEVICE_CTX_FUNC LuminaryResult adaptive_sampler_unload(AdaptiveSampler* sampler);
LuminaryResult adaptive_sampler_destroy(AdaptiveSampler** sampler);

struct DeviceAdaptiveSamplerDeviceBufferPtrs {
  CUdeviceptr adaptive_sampling_block_task_offsets;
  CUdeviceptr adaptive_sampling_subtile_block_index;
  CUdeviceptr adaptive_sampling_block_sample_counts;
  CUdeviceptr adaptive_sampling_block_device_ids;
  CUdeviceptr adaptive_sampling_slot_block_ids;
  CUdeviceptr adaptive_sampling_chunk_block_sample_offsets;
} typedef DeviceAdaptiveSamplerDeviceBufferPtrs;

struct DeviceAdaptiveSampler {
  uint32_t width;
  uint32_t height;
  uint32_t render_width;
  uint32_t render_height;
  uint32_t num_prefix_mips;
  DEVICE uint32_t** stage_prefix_mips;
  uint32_t num_allocated_subtiles;
  DEVICE uint32_t* subtile_last_blocks;
  uint32_t allocated_block_sample_counts_count;
  DEVICE uint32_t* block_sample_counts;
  DEVICE uint32_t* secondary_block_sample_counts;
  DEVICE uint8_t* block_device_ids;
  STAGING uint8_t* block_device_ids_staging;
  uint32_t allocated_block_device_ids_count;
  uint32_t uploaded_block_device_ids_version;
  uint32_t allocated_chunk_blocks_count;
  DEVICE uint32_t* slot_block_ids;
  DEVICE uint32_t* claimed_block_ids;
  STAGING uint32_t* slot_block_ids_staging;
  DEVICE uint32_t* chunk_block_sample_offsets;
  DEVICE uint32_t* chunk_stats;
  STAGING uint32_t* chunk_stats_staging;
  bool has_occupied_slots;
} typedef DeviceAdaptiveSampler;

LuminaryResult device_adaptive_sampler_create(DeviceAdaptiveSampler** sampler);
LuminaryResult device_adaptive_sampler_reset(DeviceAdaptiveSampler* sampler);
DEVICE_CTX_FUNC LuminaryResult device_adaptive_sampler_update(
  DeviceAdaptiveSampler* sampler, Device* device, AdaptiveSampler* shared_sampler, bool* buffers_have_changed);
DEVICE_CTX_FUNC LuminaryResult
  device_adaptive_sampler_get_device_buffer_ptrs(DeviceAdaptiveSampler* sampler, DeviceAdaptiveSamplerDeviceBufferPtrs* ptrs);
DEVICE_CTX_FUNC LuminaryResult device_adaptive_sampler_reset_error_threshold(DeviceAdaptiveSampler* sampler, CUstream stream);
DEVICE_CTX_FUNC LuminaryResult device_adaptive_sampler_sync_block_devices(
  DeviceAdaptiveSampler* sampler, AdaptiveSampler* shared_sampler, Device* device, CUstream stream);
DEVICE_CTX_FUNC LuminaryResult device_adaptive_sampler_prepare_error_threshold_chunk(
  DeviceAdaptiveSampler* sampler, AdaptiveSampler* shared_sampler, Device* device, uint32_t initial_samples, float error_threshold,
  CUstream stream, uint32_t* total_tasks, uint32_t* converged_pixels, bool* buffers_have_changed);
DEVICE_CTX_FUNC LuminaryResult device_adaptive_sampler_destroy(DeviceAdaptiveSampler** sampler);

LuminaryResult device_sample_allocation_step_next(DeviceSampleAllocation* allocation);

#endif /* LUMINARY_DEVICE_ADAPTIVE_SAMPLER_H */
