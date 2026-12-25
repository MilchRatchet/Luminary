#include "device_adaptive_sampler.h"

#include "device.h"
#include "device_nv_includes.h"
#include "internal_error.h"
#include "kernel.h"
#include "kernel_args.h"

static void _adaptive_sampler_hilbert_d2xy(uint32_t dim, uint32_t d, uint32_t* x, uint32_t* y) {
  uint32_t rx_out = 0;
  uint32_t ry_out = 0;

  for (uint32_t s = 1; s < dim; s <<= 1) {
    const uint32_t rx = 1u & (d >> 1);
    const uint32_t ry = 1u & (d ^ rx);

    if (ry == 0) {
      if (rx == 1) {
        rx_out = s - 1u - rx_out;
        ry_out = s - 1u - ry_out;
      }
      const uint32_t t = rx_out;
      rx_out           = ry_out;
      ry_out           = t;
    }

    rx_out += s * rx;
    ry_out += s * ry;
    d >>= 2;
  }

  *x = rx_out;
  *y = ry_out;
}

LuminaryResult adaptive_sampler_create(AdaptiveSampler** sampler) {
  __CHECK_NULL_ARGUMENT(sampler);

  __FAILURE_HANDLE(host_malloc(sampler, sizeof(AdaptiveSampler)));
  memset(*sampler, 0, sizeof(AdaptiveSampler));

  __FAILURE_HANDLE(mutex_create(&(*sampler)->error_threshold_mutex));

  return LUMINARY_SUCCESS;
}

LuminaryResult adaptive_sampler_setup(AdaptiveSampler* sampler, const AdaptiveSamplerSetupInfo* info) {
  __CHECK_NULL_ARGUMENT(sampler);

  if (info->enabled) {
    sampler->width         = info->width;
    sampler->height        = info->height;
    sampler->render_width  = info->render_width;
    sampler->render_height = info->render_height;
  }
  else {
    sampler->width         = 0;
    sampler->height        = 0;
    sampler->render_width  = 0;
    sampler->render_height = 0;
  }

  sampler->update_interval = max(info->update_interval, 4u);
  sampler->enabled         = info->enabled;
  sampler->error_threshold = info->error_threshold;

  memset(&sampler->allocator, 0, sizeof(DeviceSampleAllocation));

  sampler->allocator.upper_bound_tasks_per_sample = sampler->render_width * sampler->render_height;

  __FAILURE_HANDLE(adaptive_sampler_reset_error_threshold(sampler));

  return LUMINARY_SUCCESS;
}

LuminaryResult adaptive_sampler_reset_error_threshold(AdaptiveSampler* sampler) {
  __CHECK_NULL_ARGUMENT(sampler);

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(sampler->error_threshold_mutex));

  const uint32_t total_blocks = sampler->render_width * sampler->render_height;
  if (
    sampler->render_width != sampler->error_threshold_hilbert_pixels_width
    || sampler->render_height != sampler->error_threshold_hilbert_pixels_height
    || total_blocks != sampler->error_threshold_hilbert_pixels_count) {
    if (sampler->error_threshold_hilbert_pixels) {
      __FAILURE_HANDLE_CRITICAL(host_free(&sampler->error_threshold_hilbert_pixels));
    }
    if (total_blocks > 0) {
      __FAILURE_HANDLE_CRITICAL(host_malloc(&sampler->error_threshold_hilbert_pixels, total_blocks * sizeof(uint32_t)));

      const uint32_t max_dim = max(sampler->render_width, sampler->render_height);
      uint32_t hilbert_dim   = 1u;
      while (hilbert_dim < max_dim) {
        hilbert_dim <<= 1;
      }

      const uint32_t hilbert_total = hilbert_dim * hilbert_dim;
      uint32_t out_idx             = 0u;
      for (uint32_t d = 0u; d < hilbert_total && out_idx < total_blocks; d++) {
        uint32_t bx;
        uint32_t by;
        _adaptive_sampler_hilbert_d2xy(hilbert_dim, d, &bx, &by);
        if (bx < sampler->render_width && by < sampler->render_height) {
          sampler->error_threshold_hilbert_pixels[out_idx++] = bx + by * sampler->render_width;
        }
      }
    }
    sampler->error_threshold_hilbert_pixels_count  = total_blocks;
    sampler->error_threshold_hilbert_pixels_width  = sampler->render_width;
    sampler->error_threshold_hilbert_pixels_height = sampler->render_height;
  }

  sampler->error_threshold_next_pixel_index = 0u;

  if (total_blocks != sampler->error_threshold_block_devices_count) {
    if (sampler->error_threshold_block_devices) {
      __FAILURE_HANDLE_CRITICAL(host_free(&sampler->error_threshold_block_devices));
    }
    if (total_blocks > 0) {
      __FAILURE_HANDLE_CRITICAL(host_malloc(&sampler->error_threshold_block_devices, total_blocks * sizeof(uint8_t)));
    }
    sampler->error_threshold_block_devices_count = total_blocks;
  }

  if (sampler->error_threshold_block_devices && total_blocks > 0) {
    memset(sampler->error_threshold_block_devices, ADAPTIVE_SAMPLING_BLOCK_DEVICE_INVALID, total_blocks * sizeof(uint8_t));
  }
  sampler->error_threshold_block_devices_version++;

  memset(sampler->error_threshold_converged_pixels, 0, sizeof(sampler->error_threshold_converged_pixels));
  sampler->error_threshold_last_total_converged_pixels = 0;
  sampler->error_threshold_estimated_total_time        = 0.0;
  sampler->error_threshold_finish_elapsed_time         = 0.0;
  memset(sampler->error_threshold_device_active, 0, sizeof(sampler->error_threshold_device_active));
  memset(sampler->error_threshold_device_finished, 0, sizeof(sampler->error_threshold_device_finished));
  memset(sampler->error_threshold_device_flushed, 0, sizeof(sampler->error_threshold_device_flushed));

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(sampler->error_threshold_mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  return LUMINARY_SUCCESS;
}

LuminaryResult adaptive_sampler_set_error_threshold_device_active(AdaptiveSampler* sampler, uint32_t device_index, bool active) {
  __CHECK_NULL_ARGUMENT(sampler);
  __DEBUG_ASSERT(device_index < LUMINARY_MAX_NUM_DEVICES);

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(sampler->error_threshold_mutex));

  sampler->error_threshold_device_active[device_index] = active;
  if (active == false) {
    sampler->error_threshold_device_finished[device_index] = true;
    sampler->error_threshold_device_flushed[device_index]  = true;
  }

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(sampler->error_threshold_mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  return LUMINARY_SUCCESS;
}

LuminaryResult adaptive_sampler_claim_error_threshold_blocks(
  AdaptiveSampler* sampler, uint32_t device_index, uint32_t max_claim_count, uint32_t* dst_claimed_block_ids, uint32_t* claimed_count) {
  __CHECK_NULL_ARGUMENT(sampler);
  __CHECK_NULL_ARGUMENT(dst_claimed_block_ids);
  __CHECK_NULL_ARGUMENT(claimed_count);
  __DEBUG_ASSERT(device_index < LUMINARY_MAX_NUM_DEVICES);

  *claimed_count = 0;

  if (max_claim_count == 0 || sampler->render_width == 0 || sampler->render_height == 0)
    return LUMINARY_SUCCESS;

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(sampler->error_threshold_mutex));

  const uint32_t total_blocks = sampler->error_threshold_hilbert_pixels_count;
  const uint32_t start        = sampler->error_threshold_next_pixel_index;
  const uint32_t remaining    = (start < total_blocks) ? (total_blocks - start) : 0u;
  const uint32_t claimed      = min(max_claim_count, remaining);

  if (claimed > 0) {
    const uint32_t* src_pixels = sampler->error_threshold_hilbert_pixels + start;
    memcpy(dst_claimed_block_ids, src_pixels, sizeof(uint32_t) * claimed);
    sampler->error_threshold_next_pixel_index = start + claimed;

    if (sampler->error_threshold_block_devices) {
      uint8_t* block_devices = sampler->error_threshold_block_devices;
      for (uint32_t i = 0; i < claimed; i++) {
        block_devices[src_pixels[i]] = (uint8_t) device_index;
      }
      sampler->error_threshold_block_devices_version++;
    }
  }

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(sampler->error_threshold_mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  *claimed_count = claimed;

  return LUMINARY_SUCCESS;
}

LuminaryResult adaptive_sampler_update_error_threshold_device_progress(
  AdaptiveSampler* sampler, uint32_t device_index, uint32_t converged_pixels, uint32_t total_pixels, double elapsed_time,
  uint32_t* total_converged_pixels) {
  __CHECK_NULL_ARGUMENT(sampler);
  __CHECK_NULL_ARGUMENT(total_converged_pixels);
  __DEBUG_ASSERT(device_index < LUMINARY_MAX_NUM_DEVICES);

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(sampler->error_threshold_mutex));

  sampler->error_threshold_converged_pixels[device_index] = converged_pixels;

  uint32_t sum = 0;
  for (uint32_t i = 0; i < LUMINARY_MAX_NUM_DEVICES; i++) {
    if (sampler->error_threshold_device_active[i]) {
      sum += sampler->error_threshold_converged_pixels[i];
    }
  }

  if (sum > sampler->error_threshold_last_total_converged_pixels) {
    if (elapsed_time > 0.0) {
      if (sum < total_pixels) {
        sampler->error_threshold_estimated_total_time = elapsed_time * (double) total_pixels / (double) sum;
      }
      else {
        sampler->error_threshold_estimated_total_time = elapsed_time;
      }
    }
    sampler->error_threshold_last_total_converged_pixels = sum;
  }

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(sampler->error_threshold_mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  *total_converged_pixels = sum;

  return LUMINARY_SUCCESS;
}

LuminaryResult adaptive_sampler_mark_error_threshold_device_finished(
  AdaptiveSampler* sampler, uint32_t device_index, uint32_t converged_pixels, uint32_t total_pixels, double elapsed_time,
  uint32_t* total_converged_pixels, bool* all_finished) {
  __CHECK_NULL_ARGUMENT(sampler);
  __CHECK_NULL_ARGUMENT(total_converged_pixels);
  __CHECK_NULL_ARGUMENT(all_finished);
  __DEBUG_ASSERT(device_index < LUMINARY_MAX_NUM_DEVICES);

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(sampler->error_threshold_mutex));

  sampler->error_threshold_converged_pixels[device_index] = converged_pixels;
  sampler->error_threshold_device_finished[device_index]  = true;

  uint32_t sum = 0;
  bool done    = true;
  for (uint32_t i = 0; i < LUMINARY_MAX_NUM_DEVICES; i++) {
    if (sampler->error_threshold_device_active[i]) {
      sum += sampler->error_threshold_converged_pixels[i];
      if (sampler->error_threshold_device_finished[i] == false) {
        done = false;
      }
    }
  }

  if (done) {
    sampler->error_threshold_finish_elapsed_time         = elapsed_time;
    sampler->error_threshold_estimated_total_time        = elapsed_time;
    sampler->error_threshold_last_total_converged_pixels = sum;
  }
  else if (sum > sampler->error_threshold_last_total_converged_pixels) {
    if (elapsed_time > 0.0 && sum < total_pixels) {
      sampler->error_threshold_estimated_total_time = elapsed_time * (double) total_pixels / (double) sum;
    }
    sampler->error_threshold_last_total_converged_pixels = sum;
  }

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(sampler->error_threshold_mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  *total_converged_pixels = sum;
  *all_finished           = done;

  return LUMINARY_SUCCESS;
}

LuminaryResult adaptive_sampler_get_error_threshold_progress(
  AdaptiveSampler* sampler, uint32_t* total_converged_pixels, bool* all_finished, double* estimated_total_time,
  double* finish_elapsed_time) {
  __CHECK_NULL_ARGUMENT(sampler);
  __CHECK_NULL_ARGUMENT(total_converged_pixels);
  __CHECK_NULL_ARGUMENT(all_finished);
  __CHECK_NULL_ARGUMENT(estimated_total_time);
  __CHECK_NULL_ARGUMENT(finish_elapsed_time);

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(sampler->error_threshold_mutex));

  uint32_t sum    = 0;
  bool any_active = false;
  bool done       = true;
  for (uint32_t i = 0; i < LUMINARY_MAX_NUM_DEVICES; i++) {
    if (sampler->error_threshold_device_active[i]) {
      any_active = true;
      sum += sampler->error_threshold_converged_pixels[i];
      if (sampler->error_threshold_device_finished[i] == false) {
        done = false;
      }
    }
  }

  *total_converged_pixels = sum;
  *all_finished           = any_active && done;
  *estimated_total_time   = sampler->error_threshold_estimated_total_time;
  *finish_elapsed_time    = sampler->error_threshold_finish_elapsed_time;

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(sampler->error_threshold_mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  return LUMINARY_SUCCESS;
}

LuminaryResult adaptive_sampler_mark_error_threshold_device_flushed(AdaptiveSampler* sampler, uint32_t device_index, bool* all_flushed) {
  __CHECK_NULL_ARGUMENT(sampler);
  __CHECK_NULL_ARGUMENT(all_flushed);
  __DEBUG_ASSERT(device_index < LUMINARY_MAX_NUM_DEVICES);

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(sampler->error_threshold_mutex));

  sampler->error_threshold_device_flushed[device_index] = true;

  bool done = true;
  for (uint32_t i = 0; i < LUMINARY_MAX_NUM_DEVICES; i++) {
    if (sampler->error_threshold_device_active[i] && sampler->error_threshold_device_flushed[i] == false) {
      done = false;
      break;
    }
  }

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(sampler->error_threshold_mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  *all_flushed = done;

  return LUMINARY_SUCCESS;
}

LuminaryResult adaptive_sampler_error_threshold_all_flushed(AdaptiveSampler* sampler, bool* all_flushed) {
  __CHECK_NULL_ARGUMENT(sampler);
  __CHECK_NULL_ARGUMENT(all_flushed);

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(sampler->error_threshold_mutex));

  bool done = true;
  for (uint32_t i = 0; i < LUMINARY_MAX_NUM_DEVICES; i++) {
    if (sampler->error_threshold_device_active[i] && sampler->error_threshold_device_flushed[i] == false) {
      done = false;
      break;
    }
  }

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(sampler->error_threshold_mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  *all_flushed = done;

  return LUMINARY_SUCCESS;
}

LuminaryResult adaptive_sampler_allocate_sample(AdaptiveSampler* sampler, DeviceSampleAllocation* allocation, uint32_t num_samples) {
  __CHECK_NULL_ARGUMENT(sampler);
  __CHECK_NULL_ARGUMENT(allocation);

  __DEBUG_ASSERT(num_samples <= MAX_NUM_GLOBAL_SAMPLES);

  memcpy(allocation, &sampler->allocator, sizeof(DeviceSampleAllocation));

  allocation->num_samples = num_samples;

  sampler->allocator.stage_sample_offsets[sampler->allocator.stage_id] += num_samples;

  return LUMINARY_SUCCESS;
}

LuminaryResult adaptive_sampler_unload(AdaptiveSampler* sampler) {
  __CHECK_NULL_ARGUMENT(sampler);

  sampler->width         = 0;
  sampler->height        = 0;
  sampler->render_width  = 0;
  sampler->render_height = 0;

  return LUMINARY_SUCCESS;
}

LuminaryResult adaptive_sampler_destroy(AdaptiveSampler** sampler) {
  __CHECK_NULL_ARGUMENT(sampler);

  if ((*sampler)->error_threshold_hilbert_pixels) {
    __FAILURE_HANDLE(host_free(&(*sampler)->error_threshold_hilbert_pixels));
    (*sampler)->error_threshold_hilbert_pixels_count  = 0;
    (*sampler)->error_threshold_hilbert_pixels_width  = 0;
    (*sampler)->error_threshold_hilbert_pixels_height = 0;
  }

  if ((*sampler)->error_threshold_block_devices) {
    __FAILURE_HANDLE(host_free(&(*sampler)->error_threshold_block_devices));
    (*sampler)->error_threshold_block_devices_count = 0;
  }

  if ((*sampler)->error_threshold_mutex) {
    __FAILURE_HANDLE(mutex_destroy(&(*sampler)->error_threshold_mutex));
  }

  __FAILURE_HANDLE(host_free(sampler));

  return LUMINARY_SUCCESS;
}

static uint32_t _device_adaptive_sampler_compute_prefix_mip_count(const uint32_t count) {
  if (count == 0)
    return 1;

  uint32_t remaining = count;
  uint32_t i         = 0;

  while (remaining > 0) {
    i++;
    remaining = remaining >> WARP_SIZE_LOG;
  }

  return i + 1;
}

static LuminaryResult _device_adaptive_sampler_free_prefix_mips(DeviceAdaptiveSampler* sampler) {
  for (uint32_t mip_id = 0; mip_id < sampler->num_prefix_mips; mip_id++) {
    __FAILURE_HANDLE(device_free(&sampler->stage_prefix_mips[mip_id]));
  }

  if (sampler->stage_prefix_mips) {
    __FAILURE_HANDLE(host_free(&sampler->stage_prefix_mips));
  }

  sampler->num_prefix_mips = 0;

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_adaptive_sampler_free(DeviceAdaptiveSampler* sampler) {
  __CHECK_NULL_ARGUMENT(sampler);

  __FAILURE_HANDLE(_device_adaptive_sampler_free_prefix_mips(sampler));

  if (sampler->subtile_last_blocks) {
    __FAILURE_HANDLE(device_free(&sampler->subtile_last_blocks));
  }

  if (sampler->block_sample_counts) {
    __FAILURE_HANDLE(device_free(&sampler->block_sample_counts));
  }

  if (sampler->secondary_block_sample_counts) {
    __FAILURE_HANDLE(device_free(&sampler->secondary_block_sample_counts));
  }

  if (sampler->block_device_ids) {
    __FAILURE_HANDLE(device_free(&sampler->block_device_ids));
  }

  if (sampler->block_device_ids_staging) {
    __FAILURE_HANDLE(device_free_staging(&sampler->block_device_ids_staging));
  }

  if (sampler->slot_block_ids) {
    __FAILURE_HANDLE(device_free(&sampler->slot_block_ids));
  }

  if (sampler->claimed_block_ids) {
    __FAILURE_HANDLE(device_free(&sampler->claimed_block_ids));
  }

  if (sampler->slot_block_ids_staging) {
    __FAILURE_HANDLE(device_free_staging(&sampler->slot_block_ids_staging));
  }

  if (sampler->chunk_block_sample_offsets) {
    __FAILURE_HANDLE(device_free(&sampler->chunk_block_sample_offsets));
  }

  if (sampler->chunk_stats) {
    __FAILURE_HANDLE(device_free(&sampler->chunk_stats));
  }

  if (sampler->chunk_stats_staging) {
    __FAILURE_HANDLE(device_free_staging(&sampler->chunk_stats_staging));
  }

  sampler->width                               = 0;
  sampler->height                              = 0;
  sampler->render_width                        = 0;
  sampler->render_height                       = 0;
  sampler->num_allocated_subtiles              = 0;
  sampler->allocated_block_sample_counts_count = 0;
  sampler->allocated_block_device_ids_count    = 0;
  sampler->uploaded_block_device_ids_version   = 0;
  sampler->allocated_chunk_blocks_count        = 0;

  return LUMINARY_SUCCESS;
}

LuminaryResult device_adaptive_sampler_create(DeviceAdaptiveSampler** sampler) {
  __CHECK_NULL_ARGUMENT(sampler);

  __FAILURE_HANDLE(host_malloc(sampler, sizeof(DeviceAdaptiveSampler)));
  memset(*sampler, 0, sizeof(DeviceAdaptiveSampler));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_adaptive_sampler_reset(DeviceAdaptiveSampler* sampler) {
  __CHECK_NULL_ARGUMENT(sampler);

  return LUMINARY_SUCCESS;
}

LuminaryResult device_adaptive_sampler_update(
  DeviceAdaptiveSampler* sampler, Device* device, AdaptiveSampler* shared_sampler, bool* buffers_have_changed) {
  __CHECK_NULL_ARGUMENT(sampler);
  __CHECK_NULL_ARGUMENT(device);
  __CHECK_NULL_ARGUMENT(shared_sampler);

  *buffers_have_changed = false;

  sampler->width         = shared_sampler->width;
  sampler->height        = shared_sampler->height;
  sampler->render_width  = shared_sampler->render_width;
  sampler->render_height = shared_sampler->render_height;

  if (shared_sampler->enabled == false) {
    if (
      sampler->allocated_block_sample_counts_count != 0 || sampler->allocated_chunk_blocks_count != 0 || sampler->num_prefix_mips != 0
      || sampler->num_allocated_subtiles != 0) {
      __FAILURE_HANDLE(_device_adaptive_sampler_free(sampler));
      *buffers_have_changed = true;
    }
    return LUMINARY_SUCCESS;
  }

  const uint32_t total_blocks = sampler->render_width * sampler->render_height;
  if (total_blocks != sampler->allocated_block_sample_counts_count) {
    if (sampler->block_sample_counts) {
      __FAILURE_HANDLE(device_free(&sampler->block_sample_counts));
    }
    if (sampler->secondary_block_sample_counts) {
      __FAILURE_HANDLE(device_free(&sampler->secondary_block_sample_counts));
    }
    if (total_blocks > 0) {
      __FAILURE_HANDLE(device_malloc(&sampler->block_sample_counts, sizeof(uint32_t) * total_blocks));
      if (device->is_main_device) {
        __FAILURE_HANDLE(device_malloc(&sampler->secondary_block_sample_counts, sizeof(uint32_t) * total_blocks));
      }
    }
    sampler->allocated_block_sample_counts_count = total_blocks;
    *buffers_have_changed                        = true;
  }
  else if (device->is_main_device && total_blocks > 0 && sampler->secondary_block_sample_counts == (uint32_t*) 0) {
    __FAILURE_HANDLE(device_malloc(&sampler->secondary_block_sample_counts, sizeof(uint32_t) * total_blocks));
  }
  else if (device->is_main_device == false && sampler->secondary_block_sample_counts != (uint32_t*) 0) {
    __FAILURE_HANDLE(device_free(&sampler->secondary_block_sample_counts));
  }

  if (device->is_main_device) {
    if (total_blocks != sampler->allocated_block_device_ids_count) {
      if (sampler->block_device_ids) {
        __FAILURE_HANDLE(device_free(&sampler->block_device_ids));
      }
      if (sampler->block_device_ids_staging) {
        __FAILURE_HANDLE(device_free_staging(&sampler->block_device_ids_staging));
      }
      if (total_blocks > 0) {
        __FAILURE_HANDLE(device_malloc(&sampler->block_device_ids, sizeof(uint8_t) * total_blocks));
        __FAILURE_HANDLE(
          device_malloc_staging(&sampler->block_device_ids_staging, sizeof(uint8_t) * total_blocks, DEVICE_MEMORY_STAGING_FLAG_NONE));
      }
      sampler->allocated_block_device_ids_count = total_blocks;
      *buffers_have_changed                     = true;
    }
  }
  else if (sampler->block_device_ids != (uint8_t*) 0 || sampler->block_device_ids_staging != (uint8_t*) 0) {
    if (sampler->block_device_ids) {
      __FAILURE_HANDLE(device_free(&sampler->block_device_ids));
    }
    if (sampler->block_device_ids_staging) {
      __FAILURE_HANDLE(device_free_staging(&sampler->block_device_ids_staging));
    }
    sampler->allocated_block_device_ids_count = 0;
    *buffers_have_changed                     = true;
  }

  uint32_t allocated_tasks;
  __FAILURE_HANDLE(device_get_allocated_task_count(device, &allocated_tasks));
  const uint32_t initial_samples   = min(max(shared_sampler->update_interval, 4u), MAX_NUM_GLOBAL_SAMPLES);
  const uint64_t target_tasks      = (uint64_t) allocated_tasks;
  const uint32_t target_blocks     = (uint32_t) max(1ull, target_tasks / (uint64_t) initial_samples);
  const uint32_t needed_chunk_blks = min(total_blocks, target_blocks * 2u);

  if (needed_chunk_blks != sampler->allocated_chunk_blocks_count) {
    if (sampler->slot_block_ids) {
      __FAILURE_HANDLE(device_free(&sampler->slot_block_ids));
    }
    if (sampler->claimed_block_ids) {
      __FAILURE_HANDLE(device_free(&sampler->claimed_block_ids));
    }
    if (sampler->slot_block_ids_staging) {
      __FAILURE_HANDLE(device_free_staging(&sampler->slot_block_ids_staging));
    }
    if (sampler->chunk_block_sample_offsets) {
      __FAILURE_HANDLE(device_free(&sampler->chunk_block_sample_offsets));
    }
    __FAILURE_HANDLE(_device_adaptive_sampler_free_prefix_mips(sampler));

    if (needed_chunk_blks > 0) {
      __FAILURE_HANDLE(device_malloc(&sampler->slot_block_ids, sizeof(uint32_t) * needed_chunk_blks));
      __FAILURE_HANDLE(device_malloc(&sampler->claimed_block_ids, sizeof(uint32_t) * needed_chunk_blks));
      __FAILURE_HANDLE(
        device_malloc_staging(&sampler->slot_block_ids_staging, sizeof(uint32_t) * needed_chunk_blks, DEVICE_MEMORY_STAGING_FLAG_NONE));
      __FAILURE_HANDLE(device_malloc(&sampler->chunk_block_sample_offsets, sizeof(uint32_t) * needed_chunk_blks));

      // Size prefix-sum hierarchy only to active slots rather than the full image.
      sampler->num_prefix_mips = _device_adaptive_sampler_compute_prefix_mip_count(needed_chunk_blks);
      __FAILURE_HANDLE(host_malloc(&sampler->stage_prefix_mips, sizeof(uint32_t*) * sampler->num_prefix_mips));
      memset(sampler->stage_prefix_mips, 0, sizeof(uint32_t*) * sampler->num_prefix_mips);

      uint32_t num_entries_mip = needed_chunk_blks;
      for (uint32_t mip_id = 0; mip_id < sampler->num_prefix_mips; mip_id++) {
        __FAILURE_HANDLE(device_malloc(&sampler->stage_prefix_mips[mip_id], sizeof(uint32_t) * num_entries_mip));
        num_entries_mip = (num_entries_mip + WARP_SIZE - 1) >> WARP_SIZE_LOG;
      }
    }
    sampler->allocated_chunk_blocks_count = needed_chunk_blks;
    *buffers_have_changed                 = true;
  }

  uint32_t tile_count;
  __FAILURE_HANDLE(device_renderer_get_tile_count(device->context->renderer, device, 0, &tile_count));
  const uint32_t subtile_count = tile_count * WARP_SIZE;
  if (subtile_count > sampler->num_allocated_subtiles) {
    if (sampler->subtile_last_blocks) {
      __FAILURE_HANDLE(device_free(&sampler->subtile_last_blocks));
    }
    __FAILURE_HANDLE(device_malloc(&sampler->subtile_last_blocks, sizeof(uint32_t) * subtile_count));
    sampler->num_allocated_subtiles = subtile_count;
    *buffers_have_changed           = true;
  }

  if (sampler->chunk_stats == (uint32_t*) 0) {
    __FAILURE_HANDLE(device_malloc(&sampler->chunk_stats, sizeof(uint32_t) * 4));
  }

  if (sampler->chunk_stats_staging == (uint32_t*) 0) {
    __FAILURE_HANDLE(device_malloc_staging(&sampler->chunk_stats_staging, sizeof(uint32_t) * 4, DEVICE_MEMORY_STAGING_FLAG_NONE));
  }

  __FAILURE_HANDLE(device_adaptive_sampler_reset_error_threshold(sampler, device->stream_main));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_adaptive_sampler_get_device_buffer_ptrs(DeviceAdaptiveSampler* sampler, DeviceAdaptiveSamplerDeviceBufferPtrs* ptrs) {
  __CHECK_NULL_ARGUMENT(sampler);
  __CHECK_NULL_ARGUMENT(ptrs);

  ptrs->adaptive_sampling_block_task_offsets =
    (sampler->stage_prefix_mips && sampler->num_prefix_mips > 0) ? DEVICE_CUPTR(sampler->stage_prefix_mips[0]) : (CUdeviceptr) 0;
  ptrs->adaptive_sampling_subtile_block_index        = DEVICE_CUPTR(sampler->subtile_last_blocks);
  ptrs->adaptive_sampling_block_sample_counts        = DEVICE_CUPTR(sampler->block_sample_counts);
  ptrs->adaptive_sampling_block_device_ids           = DEVICE_CUPTR(sampler->block_device_ids);
  ptrs->adaptive_sampling_slot_block_ids             = DEVICE_CUPTR(sampler->slot_block_ids);
  ptrs->adaptive_sampling_chunk_block_sample_offsets = DEVICE_CUPTR(sampler->chunk_block_sample_offsets);

  return LUMINARY_SUCCESS;
}

LuminaryResult device_adaptive_sampler_reset_error_threshold(DeviceAdaptiveSampler* sampler, CUstream stream) {
  __CHECK_NULL_ARGUMENT(sampler);

  if (sampler->block_sample_counts && sampler->allocated_block_sample_counts_count > 0) {
    CUDA_FAILURE_HANDLE(
      cuMemsetD32Async(DEVICE_CUPTR(sampler->block_sample_counts), 0, sampler->allocated_block_sample_counts_count, stream));
  }

  if (sampler->slot_block_ids && sampler->allocated_chunk_blocks_count > 0) {
    CUDA_FAILURE_HANDLE(
      cuMemsetD32Async(DEVICE_CUPTR(sampler->slot_block_ids), 0xFFFFFFFFu, sampler->allocated_chunk_blocks_count, stream));
  }

  if (sampler->slot_block_ids_staging && sampler->allocated_chunk_blocks_count > 0) {
    memset(sampler->slot_block_ids_staging, 0xFF, sizeof(uint32_t) * sampler->allocated_chunk_blocks_count);
  }

  if (sampler->block_device_ids && sampler->allocated_block_device_ids_count > 0) {
    CUDA_FAILURE_HANDLE(cuMemsetD8Async(
      DEVICE_CUPTR(sampler->block_device_ids), ADAPTIVE_SAMPLING_BLOCK_DEVICE_INVALID, sampler->allocated_block_device_ids_count, stream));
  }
  sampler->uploaded_block_device_ids_version = 0;

  if (sampler->chunk_stats) {
    CUDA_FAILURE_HANDLE(cuMemsetD32Async(DEVICE_CUPTR(sampler->chunk_stats), 0, 4, stream));
  }

  sampler->has_occupied_slots = false;

  return LUMINARY_SUCCESS;
}

LuminaryResult device_adaptive_sampler_sync_block_devices(
  DeviceAdaptiveSampler* sampler, AdaptiveSampler* shared_sampler, Device* device, CUstream stream) {
  __CHECK_NULL_ARGUMENT(sampler);
  __CHECK_NULL_ARGUMENT(shared_sampler);
  __CHECK_NULL_ARGUMENT(device);

  if (device->is_main_device == false || shared_sampler->enabled == false)
    return LUMINARY_SUCCESS;

  if (
    sampler->block_device_ids == (uint8_t*) 0 || sampler->block_device_ids_staging == (uint8_t*) 0
    || sampler->allocated_block_device_ids_count == 0) {
    return LUMINARY_SUCCESS;
  }

  uint32_t copy_count = 0;
  uint32_t version    = 0;

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(shared_sampler->error_threshold_mutex));

  version = shared_sampler->error_threshold_block_devices_version;
  if (
    version != sampler->uploaded_block_device_ids_version && shared_sampler->error_threshold_block_devices
    && shared_sampler->error_threshold_block_devices_count == sampler->allocated_block_device_ids_count) {
    copy_count                     = sampler->allocated_block_device_ids_count;
    const uint32_t main_device_idx = device->index;
    const uint8_t* src_device_ids  = shared_sampler->error_threshold_block_devices;
    uint8_t* dst_color_slots       = sampler->block_device_ids_staging;
    for (uint32_t i = 0; i < copy_count; i++) {
      const uint8_t owner = src_device_ids[i];
      if (owner == ADAPTIVE_SAMPLING_BLOCK_DEVICE_INVALID) {
        dst_color_slots[i] = ADAPTIVE_SAMPLING_BLOCK_DEVICE_INVALID;
      }
      else if (owner == main_device_idx) {
        dst_color_slots[i] = 0u;
      }
      else {
        dst_color_slots[i] = (uint8_t) ((owner < main_device_idx) ? (owner + 1u) : owner);
      }
    }
  }

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(shared_sampler->error_threshold_mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  if (copy_count > 0) {
    __FAILURE_HANDLE(device_upload(sampler->block_device_ids, sampler->block_device_ids_staging, 0, copy_count * sizeof(uint8_t), stream));
    sampler->uploaded_block_device_ids_version = version;
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult device_adaptive_sampler_prepare_error_threshold_chunk(
  DeviceAdaptiveSampler* sampler, AdaptiveSampler* shared_sampler, Device* device, uint32_t initial_samples, float error_threshold,
  CUstream stream, uint32_t* total_tasks, uint32_t* converged_pixels, bool* buffers_have_changed) {
  __CHECK_NULL_ARGUMENT(sampler);
  __CHECK_NULL_ARGUMENT(shared_sampler);
  __CHECK_NULL_ARGUMENT(device);
  __CHECK_NULL_ARGUMENT(total_tasks);
  __CHECK_NULL_ARGUMENT(converged_pixels);
  __CHECK_NULL_ARGUMENT(buffers_have_changed);

  *buffers_have_changed = false;
  *total_tasks          = 0;
  *converged_pixels     = 0;

  const uint32_t total_blocks = sampler->render_width * sampler->render_height;
  const uint32_t slot_count   = sampler->allocated_chunk_blocks_count;

  if (total_blocks == 0 || slot_count == 0)
    return LUMINARY_SUCCESS;

  uint32_t tasks_per_tile;
  __FAILURE_HANDLE(device_get_allocated_task_count(device, &tasks_per_tile));

  CUDA_FAILURE_HANDLE(cuMemsetD32Async(DEVICE_CUPTR_OFFSET(sampler->chunk_stats, sizeof(uint32_t)), 0, 3, stream));

  const uint32_t clamped_initial_samples = min(max(initial_samples, 4u), MAX_NUM_GLOBAL_SAMPLES);
  // One thread per active 1x1 pixel slot
  const uint32_t chunk_grid_dim = (slot_count + MAX_THREADS_PER_BLOCK - 1) / MAX_THREADS_PER_BLOCK;

  uint32_t chunk_tasks = 0;
  uint32_t empty_slots = slot_count;

  // Step 1: evaluate currently occupying slots (skipped on the very first chunk when all slots are empty).
  if (sampler->has_occupied_slots) {
    KernelArgsAdaptiveSamplingComputeErrorThresholdChunk args;
    args.slot_count            = slot_count;
    args.block_grid_width      = sampler->render_width;
    args.initial_samples       = clamped_initial_samples;
    args.init_only             = 0;
    args.claimed_count         = 0;
    args.error_threshold       = error_threshold;
    args.src_claimed_block_ids = (const uint32_t*) 0;
    args.dst_block_task_counts = DEVICE_PTR(sampler->stage_prefix_mips[0]);
    args.chunk_stats           = DEVICE_PTR(sampler->chunk_stats);

    __FAILURE_HANDLE(kernel_execute_custom(
      device->cuda_kernels[CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_COMPUTE_ERROR_THRESHOLD_CHUNK], MAX_THREADS_PER_BLOCK, 1, 1, chunk_grid_dim,
      1, 1, &args, stream));

    // Single 12-byte readback for converged pixels, remaining task count, and empty slot count.
    __FAILURE_HANDLE(device_download(sampler->chunk_stats_staging, sampler->chunk_stats, 0, sizeof(uint32_t) * 3, stream));
    CUDA_FAILURE_HANDLE(cuStreamSynchronize(stream));

    *converged_pixels = sampler->chunk_stats_staging[0];
    chunk_tasks       = sampler->chunk_stats_staging[1];
    empty_slots       = sampler->chunk_stats_staging[2];
  }

  // Step 2: dynamically assign fresh pixels from the shared global Hilbert queue into any vacated/empty slots,
  // capped so chunk_tasks stays within tasks_per_tile and avoids mid-chunk requeues that mix ray depths.
  uint32_t claimed_count = 0;
  if (empty_slots > 0 && chunk_tasks < tasks_per_tile) {
    const uint32_t remaining_tasks = tasks_per_tile - chunk_tasks;
    const uint32_t claim_fit       = remaining_tasks / clamped_initial_samples;
    const uint32_t max_claim_count = min(empty_slots, (chunk_tasks > 0) ? claim_fit : max(1u, claim_fit));
    if (max_claim_count > 0) {
      __FAILURE_HANDLE(adaptive_sampler_claim_error_threshold_blocks(
        shared_sampler, device->index, max_claim_count, sampler->slot_block_ids_staging, &claimed_count));
    }
  }

  if (claimed_count > 0) {
    sampler->has_occupied_slots = true;
    __FAILURE_HANDLE(
      device_upload(sampler->claimed_block_ids, sampler->slot_block_ids_staging, 0, sizeof(uint32_t) * claimed_count, stream));

    KernelArgsAdaptiveSamplingComputeErrorThresholdChunk args;
    args.slot_count            = slot_count;
    args.block_grid_width      = sampler->render_width;
    args.initial_samples       = clamped_initial_samples;
    args.init_only             = 1;
    args.claimed_count         = claimed_count;
    args.error_threshold       = error_threshold;
    args.src_claimed_block_ids = DEVICE_PTR(sampler->claimed_block_ids);
    args.dst_block_task_counts = DEVICE_PTR(sampler->stage_prefix_mips[0]);
    args.chunk_stats           = DEVICE_PTR(sampler->chunk_stats);

    // Queue asynchronously with no second stream synchronize; exact added task count is known on the host.
    __FAILURE_HANDLE(kernel_execute_custom(
      device->cuda_kernels[CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_COMPUTE_ERROR_THRESHOLD_CHUNK], MAX_THREADS_PER_BLOCK, 1, 1, chunk_grid_dim,
      1, 1, &args, stream));

    chunk_tasks += claimed_count * clamped_initial_samples;
  }

  if (chunk_tasks == 0) {
    sampler->has_occupied_slots = false;
    return LUMINARY_SUCCESS;
  }

  const uint32_t tile_count    = (chunk_tasks + tasks_per_tile - 1) / tasks_per_tile;
  const uint32_t subtile_count = tile_count * WARP_SIZE;

  if (subtile_count > sampler->num_allocated_subtiles) {
    if (sampler->subtile_last_blocks != (uint32_t*) 0) {
      __FAILURE_HANDLE(device_free(&sampler->subtile_last_blocks));
    }

    __FAILURE_HANDLE(device_malloc(&sampler->subtile_last_blocks, sizeof(uint32_t) * subtile_count));

    sampler->num_allocated_subtiles = subtile_count;
    *buffers_have_changed           = true;
  }

  for (uint32_t mip_id = 0; mip_id < sampler->num_prefix_mips - 1; mip_id++) {
    KernelArgsAdaptiveSamplingComputeBlockSum args;
    args.thread_prefix_sum = DEVICE_PTR(sampler->stage_prefix_mips[mip_id]);
    args.warp_prefix_sum   = DEVICE_PTR(sampler->stage_prefix_mips[mip_id + 1]);
    args.thread_count      = (slot_count + (1u << WARP_SIZE_LOG * mip_id) - 1) >> (WARP_SIZE_LOG * mip_id);
    args.warp_count        = (slot_count + (1u << WARP_SIZE_LOG * (mip_id + 1)) - 1) >> (WARP_SIZE_LOG * (mip_id + 1));

    if (args.thread_count == 0)
      break;

    const uint32_t grid_dim = (args.thread_count + MAX_THREADS_PER_BLOCK - 1) / MAX_THREADS_PER_BLOCK;

    __FAILURE_HANDLE(kernel_execute_custom(
      device->cuda_kernels[CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_COMPUTE_BLOCK_SUM], MAX_THREADS_PER_BLOCK, 1, 1, grid_dim, 1, 1, &args,
      stream));
  }

  for (uint32_t mip_id = sampler->num_prefix_mips - 1; mip_id > 0; mip_id--) {
    KernelArgsAdaptiveSamplingComputePrefixSum args;
    args.thread_prefix_sum = DEVICE_PTR(sampler->stage_prefix_mips[mip_id - 1]);
    args.warp_prefix_sum   = DEVICE_PTR(sampler->stage_prefix_mips[mip_id]);
    args.thread_count      = (slot_count + (1u << WARP_SIZE_LOG * (mip_id - 1)) - 1) >> (WARP_SIZE_LOG * (mip_id - 1));
    args.warp_count        = (slot_count + (1u << WARP_SIZE_LOG * mip_id) - 1) >> (WARP_SIZE_LOG * mip_id);

    if (args.thread_count == 0)
      continue;

    const uint32_t grid_dim = (args.thread_count + MAX_THREADS_PER_BLOCK - 1) / MAX_THREADS_PER_BLOCK;

    __FAILURE_HANDLE(kernel_execute_custom(
      device->cuda_kernels[CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_COMPUTE_PREFIX_SUM], MAX_THREADS_PER_BLOCK, 1, 1, grid_dim, 1, 1, &args,
      stream));
  }

  {
    KernelArgsAdaptiveSamplingComputeTileBlockRanges args;
    args.block_count      = slot_count;
    args.block_prefix_sum = DEVICE_PTR(sampler->stage_prefix_mips[0]);
    args.dst              = DEVICE_PTR(sampler->subtile_last_blocks);
    args.tasks_per_tile   = tasks_per_tile;
    args.tile_count       = tile_count;

    const uint32_t grid_dim = (subtile_count + MAX_THREADS_PER_BLOCK - 1) / MAX_THREADS_PER_BLOCK;

    __FAILURE_HANDLE(kernel_execute_custom(
      device->cuda_kernels[CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_COMPUTE_TILE_BLOCK_RANGES], MAX_THREADS_PER_BLOCK, 1, 1, grid_dim, 1, 1,
      &args, stream));
  }

  *total_tasks = chunk_tasks;

  return LUMINARY_SUCCESS;
}

LuminaryResult device_adaptive_sampler_destroy(DeviceAdaptiveSampler** sampler) {
  __CHECK_NULL_ARGUMENT(sampler);

  __FAILURE_HANDLE(_device_adaptive_sampler_free(*sampler));

  __FAILURE_HANDLE(host_free(sampler));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_sample_allocation_step_next(DeviceSampleAllocation* allocation) {
  __CHECK_NULL_ARGUMENT(allocation);

  if (allocation->num_samples) {
    allocation->stage_sample_offsets[allocation->stage_id]++;

    allocation->num_samples--;
  }

  return LUMINARY_SUCCESS;
}
