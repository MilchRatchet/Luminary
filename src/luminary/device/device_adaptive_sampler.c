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

LuminaryResult adaptive_sampler_get_buffer_sizes(AdaptiveSampler* sampler, DeviceAdaptiveSamplerBufferSizes* sizes) {
  __CHECK_NULL_ARGUMENT(sampler);
  __CHECK_NULL_ARGUMENT(sizes);

  sizes->stage_sample_counts_size     = sizeof(uint32_t) * sampler->width * sampler->height;
  sizes->stage_total_task_counts_size = sizeof(uint32_t) * ADAPTIVE_SAMPLER_NUM_STAGES;
  sizes->variance_buffer_size         = sizeof(float) * sampler->render_width * sampler->render_height;

  return LUMINARY_SUCCESS;
}

LuminaryResult adaptive_sampler_setup(AdaptiveSampler* sampler, const AdaptiveSamplerSetupInfo* info) {
  __CHECK_NULL_ARGUMENT(sampler);

  if (info->enabled) {
    sampler->width         = (info->width + ((1 << ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG) - 1)) >> ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG;
    sampler->height        = (info->height + ((1 << ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG) - 1)) >> ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG;
    sampler->render_width  = (info->render_width + ((1 << ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG) - 1)) >> ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG;
    sampler->render_height = (info->render_height + ((1 << ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG) - 1)) >> ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG;
  }
  else {
    sampler->width         = 0;
    sampler->height        = 0;
    sampler->render_width  = 0;
    sampler->render_height = 0;
  }

  sampler->max_sampling_rate   = min(max(info->max_sampling_rate, 1), ADAPTIVE_SAMPLING_MAX_SAMPLING_RATE);
  sampler->avg_sampling_rate   = min(max(info->avg_sampling_rate, 1), sampler->max_sampling_rate);
  sampler->update_interval     = max(info->update_interval, 4u);
  sampler->use_error_threshold = info->enabled && info->use_error_threshold;
  sampler->error_threshold     = info->error_threshold;

  memset(&sampler->allocator, 0, sizeof(DeviceSampleAllocation));

  const uint32_t initial_num_tasks = (sampler->render_width * sampler->render_height) << (2 * ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG);

  sampler->allocator.upper_bound_tasks_per_sample = initial_num_tasks;
  sampler->queued_stage_build                     = ADAPTIVE_SAMPLING_STAGE_INVALID;

  __FAILURE_HANDLE(adaptive_sampler_reset_error_threshold(sampler));

  return LUMINARY_SUCCESS;
}

LuminaryResult adaptive_sampler_reset_error_threshold(AdaptiveSampler* sampler) {
  __CHECK_NULL_ARGUMENT(sampler);

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(sampler->error_threshold_mutex));

  const uint32_t max_dim = max(sampler->render_width, sampler->render_height);
  uint32_t hilbert_dim   = 1u;
  while (hilbert_dim < max_dim) {
    hilbert_dim <<= 1;
  }

  sampler->error_threshold_hilbert_dim     = hilbert_dim;
  sampler->error_threshold_next_hilbert_id = 0;

  const uint32_t total_blocks = sampler->render_width * sampler->render_height;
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
  AdaptiveSampler* sampler, uint32_t device_index, uint32_t* slot_block_ids, uint32_t slot_count, uint32_t* claimed_count) {
  __CHECK_NULL_ARGUMENT(sampler);
  __CHECK_NULL_ARGUMENT(slot_block_ids);
  __CHECK_NULL_ARGUMENT(claimed_count);
  __DEBUG_ASSERT(device_index < LUMINARY_MAX_NUM_DEVICES);

  *claimed_count = 0;

  if (slot_count == 0 || sampler->render_width == 0 || sampler->render_height == 0)
    return LUMINARY_SUCCESS;

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(sampler->error_threshold_mutex));

  const uint32_t hilbert_dim   = sampler->error_threshold_hilbert_dim;
  const uint32_t hilbert_total = hilbert_dim * hilbert_dim;
  uint32_t claimed             = 0;

  for (uint32_t slot = 0; slot < slot_count; slot++) {
    if (slot_block_ids[slot] != UINT32_MAX)
      continue;

    while (sampler->error_threshold_next_hilbert_id < hilbert_total) {
      const uint32_t d = sampler->error_threshold_next_hilbert_id++;
      uint32_t bx;
      uint32_t by;
      _adaptive_sampler_hilbert_d2xy(hilbert_dim, d, &bx, &by);

      if (bx < sampler->render_width && by < sampler->render_height) {
        const uint32_t block_id = bx + by * sampler->render_width;
        slot_block_ids[slot]    = block_id;
        if (sampler->error_threshold_block_devices && block_id < sampler->error_threshold_block_devices_count) {
          sampler->error_threshold_block_devices[block_id] = (uint8_t) device_index;
        }
        claimed++;
        break;
      }
    }

    if (sampler->error_threshold_next_hilbert_id >= hilbert_total)
      break;
  }

  if (claimed > 0) {
    sampler->error_threshold_block_devices_version++;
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

  __DEBUG_ASSERT(num_samples < 256);

  memcpy(allocation, &sampler->allocator, sizeof(DeviceSampleAllocation));

  allocation->num_samples = num_samples;

  sampler->allocator.stage_sample_offsets[sampler->allocator.stage_id] += num_samples;

  return LUMINARY_SUCCESS;
}

static LuminaryResult _adaptive_sampler_finalize_build(AdaptiveSampler* sampler, Device* device) {
  __CHECK_NULL_ARGUMENT(sampler);
  __CHECK_NULL_ARGUMENT(device);

  CUresult result = cuEventQuery(sampler->stage_build_event);

  if (result == CUDA_ERROR_NOT_READY)
    return LUMINARY_SUCCESS;

  CUDA_FAILURE_HANDLE(result);

  sampler->allocator.upper_bound_tasks_per_sample = sampler->stage_total_task_counts[sampler->allocator.stage_id];
  sampler->allocator.stage_id++;

  sampler->queued_stage_build = ADAPTIVE_SAMPLING_STAGE_INVALID;

  return LUMINARY_SUCCESS;
}

LuminaryResult adaptive_sampler_compute_next_stage(AdaptiveSampler* sampler, Device* device, uint8_t stage_id) {
  __CHECK_NULL_ARGUMENT(sampler);
  __CHECK_NULL_ARGUMENT(device);

  __DEBUG_ASSERT(device->is_main_device);

  if (sampler->allocator.stage_id == stage_id)
    return LUMINARY_SUCCESS;

  if (sampler->queued_stage_build == stage_id) {
    __FAILURE_HANDLE(_adaptive_sampler_finalize_build(sampler, device));
    return LUMINARY_SUCCESS;
  }

  __DEBUG_ASSERT(sampler->queued_stage_build == ADAPTIVE_SAMPLING_STAGE_INVALID);

  sampler->queued_stage_build = stage_id;

  DeviceAdaptiveSamplerBufferSizes buffer_sizes;
  __FAILURE_HANDLE(adaptive_sampler_get_buffer_sizes(sampler, &buffer_sizes));

  if (buffer_sizes.stage_sample_counts_size != sampler->allocated_stage_sample_counts_size) {
    if (sampler->stage_sample_counts)
      __FAILURE_HANDLE(device_free_staging(&sampler->stage_sample_counts));

    __FAILURE_HANDLE(device_malloc_staging(
      &sampler->stage_sample_counts, buffer_sizes.stage_sample_counts_size,
      DEVICE_MEMORY_STAGING_FLAG_PCIE_TRANSFER_ONLY | DEVICE_MEMORY_STAGING_FLAG_SHARED));

    memset(sampler->stage_sample_counts, 0, buffer_sizes.stage_sample_counts_size);

    sampler->allocated_stage_sample_counts_size = buffer_sizes.stage_sample_counts_size;
  }

  if (sampler->render_width > 0 && sampler->render_height > 0
      && (sampler->optix_denoiser == NULL || sampler->denoiser_setup_width != sampler->render_width
          || sampler->denoiser_setup_height != sampler->render_height)) {
    if (sampler->optix_denoiser) {
      optixDenoiserDestroy(sampler->optix_denoiser);
      sampler->optix_denoiser = NULL;
    }

    if (sampler->render_width > 0 && sampler->render_height > 0) {
      OptixDenoiserOptions denoiser_options;
      memset(&denoiser_options, 0, sizeof(OptixDenoiserOptions));

      OPTIX_FAILURE_HANDLE(
        optixDenoiserCreate(device->optix_ctx, OPTIX_DENOISER_MODEL_KIND_AOV, &denoiser_options, &sampler->optix_denoiser));

      OptixDenoiserSizes denoiser_sizes;
      OPTIX_FAILURE_HANDLE(
        optixDenoiserComputeMemoryResources(sampler->optix_denoiser, sampler->render_width, sampler->render_height, &denoiser_sizes));

      if (sampler->allocated_denoiser_state_size != denoiser_sizes.stateSizeInBytes) {
        if (sampler->denoiser_state)
          device_free((void**) &sampler->denoiser_state);
        __FAILURE_HANDLE(device_malloc((void**) &sampler->denoiser_state, denoiser_sizes.stateSizeInBytes));
        sampler->allocated_denoiser_state_size = denoiser_sizes.stateSizeInBytes;
      }

      const size_t max_scratch = max(denoiser_sizes.withoutOverlapScratchSizeInBytes, denoiser_sizes.withOverlapScratchSizeInBytes);
      if (sampler->allocated_denoiser_scratch_size != max_scratch) {
        if (sampler->denoiser_scratch)
          device_free((void**) &sampler->denoiser_scratch);
        __FAILURE_HANDLE(device_malloc((void**) &sampler->denoiser_scratch, max_scratch));
        sampler->allocated_denoiser_scratch_size = max_scratch;
      }

      const size_t io_buffer_size = sizeof(float) * 4 * sampler->render_width * sampler->render_height;
      if (sampler->allocated_optix_denoiser_io_buffer_size != io_buffer_size) {
        if (sampler->optix_denoiser_input_buffer)
          device_free((void**) &sampler->optix_denoiser_input_buffer);
        if (sampler->optix_denoiser_output_buffer)
          device_free((void**) &sampler->optix_denoiser_output_buffer);
        __FAILURE_HANDLE(device_malloc((void**) &sampler->optix_denoiser_input_buffer, io_buffer_size));
        __FAILURE_HANDLE(device_malloc((void**) &sampler->optix_denoiser_output_buffer, io_buffer_size));
        sampler->allocated_optix_denoiser_io_buffer_size = io_buffer_size;
      }

      OPTIX_FAILURE_HANDLE(optixDenoiserSetup(
        sampler->optix_denoiser, device->stream_main, sampler->render_width, sampler->render_height, DEVICE_CUPTR(sampler->denoiser_state),
        sampler->allocated_denoiser_state_size, DEVICE_CUPTR(sampler->denoiser_scratch), sampler->allocated_denoiser_scratch_size));

      sampler->denoiser_setup_width  = sampler->render_width;
      sampler->denoiser_setup_height = sampler->render_height;
    }
  }

  if (sampler->stage_total_task_counts == (uint32_t*) 0) {
    __FAILURE_HANDLE(device_malloc_staging(
      &sampler->stage_total_task_counts, buffer_sizes.stage_total_task_counts_size, DEVICE_MEMORY_STAGING_FLAG_SHARED));
  }

  if (sampler->stage_total_task_counts_buffer == (uint32_t*) 0) {
    __FAILURE_HANDLE(device_malloc(&sampler->stage_total_task_counts_buffer, buffer_sizes.stage_total_task_counts_size));
  }

  if (buffer_sizes.variance_buffer_size != sampler->allocated_variance_buffer_size) {
    if (sampler->variance_buffer)
      __FAILURE_HANDLE(device_free(&sampler->variance_buffer));

    __FAILURE_HANDLE(device_malloc(&sampler->variance_buffer, buffer_sizes.variance_buffer_size));

    sampler->allocated_variance_buffer_size = buffer_sizes.variance_buffer_size;
  }

  if (sampler->variance_sum_buffer == (float*) 0) {
    __FAILURE_HANDLE(device_malloc(&sampler->variance_sum_buffer, sizeof(float)));
  }

  if (sampler->stage_build_event == (CUevent) 0) {
    CUDA_FAILURE_HANDLE(cuEventCreate(&sampler->stage_build_event, CU_EVENT_DISABLE_TIMING));
  }

  const uint32_t num_adaptive_sampling_blocks = sampler->render_width * sampler->render_height;
  const uint32_t warps_per_block              = MAX_THREADS_PER_BLOCK >> WARP_SIZE_LOG;

  CUDA_FAILURE_HANDLE(cuMemsetD32Async(DEVICE_CUPTR(sampler->variance_sum_buffer), 0, 1, device->stream_main));

  {
    KernelArgsAdaptiveSamplingBlockReduceVariance args;
    args.num_adaptive_sampling_blocks = num_adaptive_sampling_blocks;
    args.dst_block_variance           = DEVICE_PTR(sampler->variance_buffer);
    args.current_stage_id             = sampler->allocator.stage_id;
    args.width                        = sampler->render_width;

    // Half a warp per adaptive sampler block
    const uint32_t num_blocks = ((num_adaptive_sampling_blocks << (WARP_SIZE_LOG - 1)) + MAX_THREADS_PER_BLOCK - 1) / MAX_THREADS_PER_BLOCK;

    __FAILURE_HANDLE(kernel_execute_custom(
      device->cuda_kernels[CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_BLOCK_REDUCE_VARIANCE], MAX_THREADS_PER_BLOCK, 1, 1, num_blocks, 1, 1, &args,
      device->stream_main));
  }

  {
    KernelArgsAdaptiveSamplingInflateVariance args;
    args.src_block_variance    = DEVICE_PTR(sampler->variance_buffer);
    args.dst_inflated_variance = (float4*) DEVICE_PTR(sampler->optix_denoiser_input_buffer);
    args.count                 = num_adaptive_sampling_blocks;

    const uint32_t num_blocks = (num_adaptive_sampling_blocks + MAX_THREADS_PER_BLOCK - 1) / MAX_THREADS_PER_BLOCK;

    __FAILURE_HANDLE(kernel_execute_custom(
      device->cuda_kernels[CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_INFLATE_VARIANCE], MAX_THREADS_PER_BLOCK, 1, 1, num_blocks, 1, 1, &args,
      device->stream_main));
  }

  if (sampler->optix_denoiser && num_adaptive_sampling_blocks > 0) {
    OptixDenoiserLayer layer;
    memset(&layer, 0, sizeof(OptixDenoiserLayer));
    layer.input.data               = DEVICE_CUPTR(sampler->optix_denoiser_input_buffer);
    layer.input.width              = sampler->render_width;
    layer.input.height             = sampler->render_height;
    layer.input.rowStrideInBytes   = sampler->render_width * sizeof(float) * 4;
    layer.input.pixelStrideInBytes = sizeof(float) * 4;
    layer.input.format             = OPTIX_PIXEL_FORMAT_FLOAT4;

    layer.output.data               = DEVICE_CUPTR(sampler->optix_denoiser_output_buffer);
    layer.output.width              = sampler->render_width;
    layer.output.height             = sampler->render_height;
    layer.output.rowStrideInBytes   = sampler->render_width * sizeof(float) * 4;
    layer.output.pixelStrideInBytes = sizeof(float) * 4;
    layer.output.format             = OPTIX_PIXEL_FORMAT_FLOAT4;

    OptixDenoiserGuideLayer guide_layer;
    memset(&guide_layer, 0, sizeof(OptixDenoiserGuideLayer));

    OptixDenoiserParams params;
    memset(&params, 0, sizeof(OptixDenoiserParams));
    params.blendFactor = 0.0f;

    OPTIX_FAILURE_HANDLE(optixDenoiserInvoke(
      sampler->optix_denoiser, device->stream_main, &params, DEVICE_CUPTR(sampler->denoiser_state), sampler->allocated_denoiser_state_size,
      &guide_layer, &layer, 1, 0, 0, DEVICE_CUPTR(sampler->denoiser_scratch), sampler->allocated_denoiser_scratch_size));
  }
  else {
    CUDA_FAILURE_HANDLE(cuMemcpyAsync(
      DEVICE_CUPTR(sampler->optix_denoiser_output_buffer), DEVICE_CUPTR(sampler->optix_denoiser_input_buffer),
      sizeof(float) * 4 * num_adaptive_sampling_blocks, device->stream_main));
  }

  {
    KernelArgsAdaptiveSamplingDeflateAndSumVariance args;
    args.src_inflated_variance = (float4*) DEVICE_PTR(sampler->optix_denoiser_output_buffer);
    args.dst_filtered_variance = DEVICE_PTR(sampler->variance_buffer);
    args.dst_sum_variance      = DEVICE_PTR(sampler->variance_sum_buffer);
    args.count                 = num_adaptive_sampling_blocks;

    // Use full warps for sum reduce
    const uint32_t num_blocks = (((num_adaptive_sampling_blocks + WARP_SIZE - 1) >> WARP_SIZE_LOG) + warps_per_block - 1) / warps_per_block;

    __FAILURE_HANDLE(kernel_execute_custom(
      device->cuda_kernels[CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_DEFLATE_AND_SUM_VARIANCE], MAX_THREADS_PER_BLOCK, 1, 1, num_blocks, 1, 1,
      &args, device->stream_main));
  }

  {
    KernelArgsAdaptiveSamplingComputeStageSampleCounts args;
    args.src_block_variance           = DEVICE_PTR(sampler->variance_buffer);
    args.src_sum_variance             = DEVICE_PTR(sampler->variance_sum_buffer);
    args.num_adaptive_sampling_blocks = num_adaptive_sampling_blocks;
    args.current_stage_id             = sampler->allocator.stage_id;
    args.max_sampling_rate            = sampler->max_sampling_rate;
    args.avg_sampling_rate            = sampler->avg_sampling_rate;

    const uint32_t num_blocks = (num_adaptive_sampling_blocks + MAX_THREADS_PER_BLOCK - 1) / MAX_THREADS_PER_BLOCK;

    __FAILURE_HANDLE(kernel_execute_custom(
      device->cuda_kernels[CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_COMPUTE_STAGE_SAMPLE_COUNTS], MAX_THREADS_PER_BLOCK, 1, 1, num_blocks, 1, 1,
      &args, device->stream_main));
  }

  {
    CUdeviceptr dst_stage_total_task_counts =
      DEVICE_CUPTR_OFFSET(sampler->stage_total_task_counts_buffer, sizeof(uint32_t) * (stage_id - 1));

    CUDA_FAILURE_HANDLE(cuMemsetD32Async(dst_stage_total_task_counts, 0, 1, device->stream_main));

    KernelArgsAdaptiveSamplingComputeStageTotalTaskCounts args;
    args.num_adaptive_sampling_blocks = num_adaptive_sampling_blocks;
    args.stage_id                     = stage_id;
    args.dst                          = (uint32_t*) dst_stage_total_task_counts;

    const uint32_t num_blocks = (((num_adaptive_sampling_blocks + WARP_SIZE - 1) >> WARP_SIZE_LOG) + warps_per_block - 1) / warps_per_block;

    __FAILURE_HANDLE(kernel_execute_custom(
      device->cuda_kernels[CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_COMPUTE_STAGE_TOTAL_TASK_COUNTS], MAX_THREADS_PER_BLOCK, 1, 1, num_blocks, 1,
      1, &args, device->stream_main));
  }

  __FAILURE_HANDLE(device_download(
    sampler->stage_sample_counts, device->adaptive_sampler->stage_sample_counts, 0, buffer_sizes.stage_sample_counts_size,
    device->stream_main));
  __FAILURE_HANDLE(device_download(
    sampler->stage_total_task_counts, sampler->stage_total_task_counts_buffer, 0, buffer_sizes.stage_total_task_counts_size,
    device->stream_main));

  CUDA_FAILURE_HANDLE(cuEventRecord(sampler->stage_build_event, device->stream_main));

  return LUMINARY_SUCCESS;
}

LuminaryResult adaptive_sampler_unload(AdaptiveSampler* sampler) {
  __CHECK_NULL_ARGUMENT(sampler);

  if (sampler->stage_sample_counts)
    __FAILURE_HANDLE(device_free_staging(&sampler->stage_sample_counts));

  if (sampler->stage_total_task_counts)
    __FAILURE_HANDLE(device_free_staging(&sampler->stage_total_task_counts));

  if (sampler->stage_total_task_counts_buffer)
    __FAILURE_HANDLE(device_free(&sampler->stage_total_task_counts_buffer));

  if (sampler->variance_buffer)
    __FAILURE_HANDLE(device_free(&sampler->variance_buffer));

  if (sampler->variance_sum_buffer)
    __FAILURE_HANDLE(device_free(&sampler->variance_sum_buffer));

  if (sampler->optix_denoiser_input_buffer)
    __FAILURE_HANDLE(device_free((void**) &sampler->optix_denoiser_input_buffer));

  if (sampler->optix_denoiser_output_buffer)
    __FAILURE_HANDLE(device_free((void**) &sampler->optix_denoiser_output_buffer));

  if (sampler->denoiser_scratch)
    __FAILURE_HANDLE(device_free((void**) &sampler->denoiser_scratch));

  if (sampler->denoiser_state)
    __FAILURE_HANDLE(device_free((void**) &sampler->denoiser_state));

  if (sampler->optix_denoiser) {
    optixDenoiserDestroy(sampler->optix_denoiser);
    sampler->optix_denoiser = NULL;
  }

  if (sampler->stage_build_event != (CUevent) 0) {
    CUDA_FAILURE_HANDLE(cuEventDestroy(sampler->stage_build_event));
    sampler->stage_build_event = (CUevent) 0;
  }

  sampler->allocated_stage_sample_counts_size      = 0;
  sampler->allocated_variance_buffer_size          = 0;
  sampler->allocated_optix_denoiser_io_buffer_size = 0;
  sampler->allocated_denoiser_state_size           = 0;
  sampler->allocated_denoiser_scratch_size         = 0;
  sampler->denoiser_setup_width                    = 0;
  sampler->denoiser_setup_height                   = 0;
  sampler->width                                   = 0;
  sampler->height                                  = 0;
  sampler->render_width                            = 0;
  sampler->render_height                           = 0;
  sampler->queued_stage_build                      = ADAPTIVE_SAMPLING_STAGE_INVALID;

  return LUMINARY_SUCCESS;
}

LuminaryResult adaptive_sampler_destroy(AdaptiveSampler** sampler) {
  __CHECK_NULL_ARGUMENT(sampler);

  __DEBUG_ASSERT((*sampler)->stage_sample_counts == (uint32_t*) 0);
  __DEBUG_ASSERT((*sampler)->stage_total_task_counts == (uint32_t*) 0);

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

static uint32_t _device_adaptive_sampler_compute_prefix_mip_count(const uint32_t width, const uint32_t height) {
  uint32_t count = width * height;

  if (count == 0)
    return 1;

  uint32_t i = 0;

  while (count > 0) {
    i++;
    count = count >> WARP_SIZE_LOG;
  }

  return i + 1;
}

static LuminaryResult _device_adaptive_sampler_free(DeviceAdaptiveSampler* sampler) {
  __CHECK_NULL_ARGUMENT(sampler);

  if (sampler->stage_sample_counts) {
    __FAILURE_HANDLE(device_free(&sampler->stage_sample_counts));
  }

  for (uint32_t mip_id = 0; mip_id < sampler->num_prefix_mips; mip_id++) {
    __FAILURE_HANDLE(device_free(&sampler->stage_prefix_mips[mip_id]));
  }

  if (sampler->stage_prefix_mips) {
    __FAILURE_HANDLE(host_free(&sampler->stage_prefix_mips));
  }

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

  if (sampler->slot_block_ids_staging) {
    __FAILURE_HANDLE(device_free_staging(&sampler->slot_block_ids_staging));
  }

  if (sampler->chunk_block_sample_counts) {
    __FAILURE_HANDLE(device_free(&sampler->chunk_block_sample_counts));
  }

  if (sampler->chunk_block_sample_offsets) {
    __FAILURE_HANDLE(device_free(&sampler->chunk_block_sample_offsets));
  }

  if (sampler->converged_pixels) {
    __FAILURE_HANDLE(device_free(&sampler->converged_pixels));
  }

  if (sampler->converged_pixels_staging) {
    __FAILURE_HANDLE(device_free_staging(&sampler->converged_pixels_staging));
  }

  if (sampler->chunk_total_tasks) {
    __FAILURE_HANDLE(device_free(&sampler->chunk_total_tasks));
  }

  if (sampler->chunk_total_tasks_staging) {
    __FAILURE_HANDLE(device_free_staging(&sampler->chunk_total_tasks_staging));
  }

  sampler->width                               = 0;
  sampler->height                              = 0;
  sampler->num_prefix_mips                     = 0;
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

  sampler->allocated_stage_id = 0;

  return LUMINARY_SUCCESS;
}

LuminaryResult device_adaptive_sampler_update(
  DeviceAdaptiveSampler* sampler, Device* device, AdaptiveSampler* shared_sampler, bool* buffers_have_changed) {
  __CHECK_NULL_ARGUMENT(sampler);
  __CHECK_NULL_ARGUMENT(device);
  __CHECK_NULL_ARGUMENT(shared_sampler);

  *buffers_have_changed = false;

  uint32_t tile_count;
  __FAILURE_HANDLE(device_renderer_get_tile_count(device->context->renderer, device, 0, &tile_count));

  const uint32_t subtile_count = tile_count * WARP_SIZE;

  sampler->render_width  = shared_sampler->render_width;
  sampler->render_height = shared_sampler->render_height;

  DeviceAdaptiveSamplerBufferSizes buffer_sizes;
  __FAILURE_HANDLE(adaptive_sampler_get_buffer_sizes(shared_sampler, &buffer_sizes));

  if (sampler->width != shared_sampler->width || sampler->height != shared_sampler->height) {
    __FAILURE_HANDLE(_device_adaptive_sampler_free(sampler));

    sampler->width  = shared_sampler->width;
    sampler->height = shared_sampler->height;

    __FAILURE_HANDLE(device_malloc(&sampler->stage_sample_counts, buffer_sizes.stage_sample_counts_size));

    sampler->num_prefix_mips = _device_adaptive_sampler_compute_prefix_mip_count(sampler->width, sampler->height);

    __FAILURE_HANDLE(host_malloc(&sampler->stage_prefix_mips, sizeof(uint32_t*) * sampler->num_prefix_mips));
    memset(sampler->stage_prefix_mips, 0, sizeof(uint32_t*) * sampler->num_prefix_mips);

    uint32_t num_entries_mip = sampler->width * sampler->height;

    for (uint32_t mip_id = 0; mip_id < sampler->num_prefix_mips; mip_id++) {
      __FAILURE_HANDLE(device_malloc(&sampler->stage_prefix_mips[mip_id], sizeof(uint32_t) * num_entries_mip));

      num_entries_mip = (num_entries_mip + WARP_SIZE - 1) >> WARP_SIZE_LOG;
    }

    __FAILURE_HANDLE(device_malloc(&sampler->subtile_last_blocks, sizeof(uint32_t) * subtile_count));

    sampler->num_allocated_subtiles = subtile_count;
    *buffers_have_changed           = true;
  }

  if (sampler->stage_sample_counts && buffer_sizes.stage_sample_counts_size > 0) {
    __FAILURE_HANDLE(device_memset(sampler->stage_sample_counts, 0, 0, buffer_sizes.stage_sample_counts_size, device->stream_main));
  }

  if (shared_sampler->use_error_threshold) {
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
    const uint32_t block_pixels      = 1u << (2 * ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG);
    const uint32_t initial_samples   = max(shared_sampler->update_interval, 4u);
    const uint32_t tasks_per_block   = block_pixels * initial_samples;
    const uint32_t target_blocks     = max(1u, allocated_tasks / tasks_per_block);
    const uint32_t needed_chunk_blks = min(total_blocks, target_blocks);

    if (needed_chunk_blks != sampler->allocated_chunk_blocks_count) {
      if (sampler->slot_block_ids) {
        __FAILURE_HANDLE(device_free(&sampler->slot_block_ids));
      }
      if (sampler->slot_block_ids_staging) {
        __FAILURE_HANDLE(device_free_staging(&sampler->slot_block_ids_staging));
      }
      if (sampler->chunk_block_sample_counts) {
        __FAILURE_HANDLE(device_free(&sampler->chunk_block_sample_counts));
      }
      if (sampler->chunk_block_sample_offsets) {
        __FAILURE_HANDLE(device_free(&sampler->chunk_block_sample_offsets));
      }
      if (needed_chunk_blks > 0) {
        __FAILURE_HANDLE(device_malloc(&sampler->slot_block_ids, sizeof(uint32_t) * needed_chunk_blks));
        __FAILURE_HANDLE(
          device_malloc_staging(&sampler->slot_block_ids_staging, sizeof(uint32_t) * needed_chunk_blks, DEVICE_MEMORY_STAGING_FLAG_NONE));
        __FAILURE_HANDLE(device_malloc(&sampler->chunk_block_sample_counts, sizeof(uint32_t) * needed_chunk_blks));
        __FAILURE_HANDLE(device_malloc(&sampler->chunk_block_sample_offsets, sizeof(uint32_t) * needed_chunk_blks));
      }
      sampler->allocated_chunk_blocks_count = needed_chunk_blks;
      *buffers_have_changed                 = true;
    }

    if (sampler->converged_pixels == (uint32_t*) 0) {
      __FAILURE_HANDLE(device_malloc(&sampler->converged_pixels, sizeof(uint32_t)));
    }

    if (sampler->converged_pixels_staging == (uint32_t*) 0) {
      __FAILURE_HANDLE(device_malloc_staging(&sampler->converged_pixels_staging, sizeof(uint32_t), DEVICE_MEMORY_STAGING_FLAG_NONE));
    }

    if (sampler->chunk_total_tasks == (uint32_t*) 0) {
      __FAILURE_HANDLE(device_malloc(&sampler->chunk_total_tasks, sizeof(uint32_t)));
    }

    if (sampler->chunk_total_tasks_staging == (uint32_t*) 0) {
      __FAILURE_HANDLE(device_malloc_staging(&sampler->chunk_total_tasks_staging, sizeof(uint32_t), DEVICE_MEMORY_STAGING_FLAG_NONE));
    }

    __FAILURE_HANDLE(device_adaptive_sampler_reset_error_threshold(sampler, device->stream_main));
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult device_adaptive_sampler_get_device_buffer_ptrs(DeviceAdaptiveSampler* sampler, DeviceAdaptiveSamplerDeviceBufferPtrs* ptrs) {
  __CHECK_NULL_ARGUMENT(sampler);
  __CHECK_NULL_ARGUMENT(ptrs);

  ptrs->stage_sample_counts                          = DEVICE_CUPTR(sampler->stage_sample_counts);
  ptrs->adaptive_sampling_block_task_offsets         = DEVICE_CUPTR(sampler->stage_prefix_mips[0]);
  ptrs->adaptive_sampling_subtile_block_index        = DEVICE_CUPTR(sampler->subtile_last_blocks);
  ptrs->adaptive_sampling_block_sample_counts        = DEVICE_CUPTR(sampler->block_sample_counts);
  ptrs->adaptive_sampling_block_device_ids           = DEVICE_CUPTR(sampler->block_device_ids);
  ptrs->adaptive_sampling_slot_block_ids             = DEVICE_CUPTR(sampler->slot_block_ids);
  ptrs->adaptive_sampling_chunk_block_sample_counts  = DEVICE_CUPTR(sampler->chunk_block_sample_counts);
  ptrs->adaptive_sampling_chunk_block_sample_offsets = DEVICE_CUPTR(sampler->chunk_block_sample_offsets);

  return LUMINARY_SUCCESS;
}

LuminaryResult device_adaptive_sampler_ensure_stage(
  DeviceAdaptiveSampler* sampler, Device* device, DeviceRenderer* renderer, AdaptiveSampler* shared_sampler, bool* buffers_have_changed) {
  __CHECK_NULL_ARGUMENT(sampler);
  __CHECK_NULL_ARGUMENT(device);

  *buffers_have_changed = false;

  const uint8_t stage_id = renderer->sample_allocation.stage_id;

  if (sampler->allocated_stage_id >= stage_id)
    return LUMINARY_SUCCESS;

  uint32_t tile_count;
  __FAILURE_HANDLE(device_renderer_get_tile_count(renderer, device, 0, &tile_count));

  const uint32_t subtile_count = tile_count * WARP_SIZE;

  if (subtile_count > sampler->num_allocated_subtiles) {
    if (sampler->subtile_last_blocks != (uint32_t*) 0) {
      __FAILURE_HANDLE(device_free(&sampler->subtile_last_blocks));
    }

    __FAILURE_HANDLE(device_malloc(&sampler->subtile_last_blocks, sizeof(uint32_t) * subtile_count));

    sampler->num_allocated_subtiles = subtile_count;
    *buffers_have_changed           = true;
  }

  const uint32_t num_adaptive_sampling_blocks = sampler->render_width * sampler->render_height;

  if (num_adaptive_sampling_blocks == 0 || tile_count == 0) {
    sampler->allocated_stage_id = stage_id;
    return LUMINARY_SUCCESS;
  }

  if (device->is_main_device == false) {
    DeviceAdaptiveSamplerBufferSizes buffer_sizes;
    __FAILURE_HANDLE(adaptive_sampler_get_buffer_sizes(shared_sampler, &buffer_sizes));

    __FAILURE_HANDLE(device_upload(
      sampler->stage_sample_counts, shared_sampler->stage_sample_counts, 0, buffer_sizes.stage_sample_counts_size, device->stream_main));
  }

  {
    KernelArgsAdaptiveSamplingComputeTasksPerBlock args;
    args.num_adaptive_sampling_blocks = num_adaptive_sampling_blocks;
    args.stage_id                     = stage_id;
    args.dst                          = DEVICE_PTR(sampler->stage_prefix_mips[0]);

    const uint32_t num_blocks = (num_adaptive_sampling_blocks + MAX_THREADS_PER_BLOCK - 1) / MAX_THREADS_PER_BLOCK;

    __FAILURE_HANDLE(kernel_execute_custom(
      device->cuda_kernels[CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_COMPUTE_TASKS_PER_BLOCK], MAX_THREADS_PER_BLOCK, 1, 1, num_blocks, 1, 1,
      &args, device->stream_main));
  }

  for (uint32_t mip_id = 0; mip_id < sampler->num_prefix_mips - 1; mip_id++) {
    KernelArgsAdaptiveSamplingComputeBlockSum args;
    args.thread_prefix_sum = DEVICE_PTR(sampler->stage_prefix_mips[mip_id]);
    args.warp_prefix_sum   = DEVICE_PTR(sampler->stage_prefix_mips[mip_id + 1]);
    args.thread_count      = (num_adaptive_sampling_blocks + (1u << WARP_SIZE_LOG * mip_id) - 1) >> (WARP_SIZE_LOG * mip_id);
    args.warp_count        = (num_adaptive_sampling_blocks + (1u << WARP_SIZE_LOG * (mip_id + 1)) - 1) >> (WARP_SIZE_LOG * (mip_id + 1));

    const uint32_t num_blocks = (args.thread_count + MAX_THREADS_PER_BLOCK - 1) / MAX_THREADS_PER_BLOCK;

    __FAILURE_HANDLE(kernel_execute_custom(
      device->cuda_kernels[CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_COMPUTE_BLOCK_SUM], MAX_THREADS_PER_BLOCK, 1, 1, num_blocks, 1, 1, &args,
      device->stream_main));
  }

  for (uint32_t mip_id = sampler->num_prefix_mips - 1; mip_id > 0; mip_id--) {
    KernelArgsAdaptiveSamplingComputePrefixSum args;
    args.thread_prefix_sum = DEVICE_PTR(sampler->stage_prefix_mips[mip_id - 1]);
    args.warp_prefix_sum   = DEVICE_PTR(sampler->stage_prefix_mips[mip_id]);
    args.thread_count      = (num_adaptive_sampling_blocks + (1u << WARP_SIZE_LOG * (mip_id - 1)) - 1) >> (WARP_SIZE_LOG * (mip_id - 1));
    args.warp_count        = (num_adaptive_sampling_blocks + (1u << WARP_SIZE_LOG * mip_id) - 1) >> (WARP_SIZE_LOG * mip_id);

    const uint32_t num_blocks = (args.thread_count + MAX_THREADS_PER_BLOCK - 1) / MAX_THREADS_PER_BLOCK;

    __FAILURE_HANDLE(kernel_execute_custom(
      device->cuda_kernels[CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_COMPUTE_PREFIX_SUM], MAX_THREADS_PER_BLOCK, 1, 1, num_blocks, 1, 1, &args,
      device->stream_main));
  }

  {
    uint32_t tasks_per_tile;
    __FAILURE_HANDLE(device_get_allocated_task_count(device, &tasks_per_tile));

    KernelArgsAdaptiveSamplingComputeTileBlockRanges args;
    args.block_count      = num_adaptive_sampling_blocks;
    args.block_prefix_sum = DEVICE_PTR(sampler->stage_prefix_mips[0]);
    args.dst              = DEVICE_PTR(sampler->subtile_last_blocks);
    args.tasks_per_tile   = tasks_per_tile;
    args.tile_count       = tile_count;

    const uint32_t num_blocks = (subtile_count + MAX_THREADS_PER_BLOCK - 1) / MAX_THREADS_PER_BLOCK;

    __FAILURE_HANDLE(kernel_execute_custom(
      device->cuda_kernels[CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_COMPUTE_TILE_BLOCK_RANGES], MAX_THREADS_PER_BLOCK, 1, 1, num_blocks, 1, 1,
      &args, device->stream_main));
  }

  sampler->allocated_stage_id = stage_id;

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

  if (sampler->converged_pixels) {
    CUDA_FAILURE_HANDLE(cuMemsetD32Async(DEVICE_CUPTR(sampler->converged_pixels), 0, 1, stream));
  }

  sampler->has_occupied_slots = false;

  return LUMINARY_SUCCESS;
}

LuminaryResult device_adaptive_sampler_sync_block_devices(
  DeviceAdaptiveSampler* sampler, AdaptiveSampler* shared_sampler, Device* device, CUstream stream) {
  __CHECK_NULL_ARGUMENT(sampler);
  __CHECK_NULL_ARGUMENT(shared_sampler);
  __CHECK_NULL_ARGUMENT(device);

  if (device->is_main_device == false || shared_sampler->use_error_threshold == false)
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

  CUDA_FAILURE_HANDLE(cuMemsetD32Async(DEVICE_CUPTR(sampler->chunk_total_tasks), 0, 1, stream));

  const uint32_t clamped_initial_samples = min(max(initial_samples, 4u), MAX_NUM_GLOBAL_SAMPLES);
  // Half a warp per active slot
  const uint32_t chunk_grid_dim = ((slot_count << (WARP_SIZE_LOG - 1)) + MAX_THREADS_PER_BLOCK - 1) / MAX_THREADS_PER_BLOCK;

  uint32_t chunk_tasks = 0;

  // Step 1: evaluate currently occupying slots (skipped on the very first chunk when all slots are empty).
  if (sampler->has_occupied_slots) {
    KernelArgsAdaptiveSamplingComputeErrorThresholdChunk args;
    args.slot_count            = slot_count;
    args.block_grid_width      = sampler->render_width;
    args.block_grid_height     = sampler->render_height;
    args.initial_samples       = clamped_initial_samples;
    args.init_only             = 0;
    args.error_threshold       = error_threshold;
    args.dst_block_task_counts = DEVICE_PTR(sampler->stage_prefix_mips[0]);
    args.dst_total_tasks       = DEVICE_PTR(sampler->chunk_total_tasks);
    args.dst_converged_pixels  = DEVICE_PTR(sampler->converged_pixels);

    __FAILURE_HANDLE(kernel_execute_custom(
      device->cuda_kernels[CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_COMPUTE_ERROR_THRESHOLD_CHUNK], MAX_THREADS_PER_BLOCK, 1, 1, chunk_grid_dim,
      1, 1, &args, stream));

    // Single combined readback and sync for slot state, task count, and converged pixels.
    __FAILURE_HANDLE(device_download(sampler->slot_block_ids_staging, sampler->slot_block_ids, 0, sizeof(uint32_t) * slot_count, stream));
    __FAILURE_HANDLE(device_download(sampler->chunk_total_tasks_staging, sampler->chunk_total_tasks, 0, sizeof(uint32_t), stream));
    __FAILURE_HANDLE(device_download(sampler->converged_pixels_staging, sampler->converged_pixels, 0, sizeof(uint32_t), stream));
    CUDA_FAILURE_HANDLE(cuStreamSynchronize(stream));

    chunk_tasks       = *sampler->chunk_total_tasks_staging;
    *converged_pixels = *sampler->converged_pixels_staging;

    // Single combined readback and sync for slot state, task count, and converged pixels.
    __FAILURE_HANDLE(device_download(sampler->slot_block_ids_staging, sampler->slot_block_ids, 0, sizeof(uint32_t) * slot_count, stream));
    __FAILURE_HANDLE(device_download(sampler->chunk_total_tasks_staging, sampler->chunk_total_tasks, 0, sizeof(uint32_t), stream));
    __FAILURE_HANDLE(device_download(sampler->converged_pixels_staging, sampler->converged_pixels, 0, sizeof(uint32_t), stream));
    CUDA_FAILURE_HANDLE(cuStreamSynchronize(stream));

    chunk_tasks       = *sampler->chunk_total_tasks_staging;
    *converged_pixels = *sampler->converged_pixels_staging;
  }

  // Step 2: dynamically assign fresh blocks from the shared global Hilbert queue into any vacated/empty slots.
  uint32_t claimed_count = 0;
  __FAILURE_HANDLE(adaptive_sampler_claim_error_threshold_blocks(
    shared_sampler, device->index, sampler->slot_block_ids_staging, slot_count, &claimed_count));

  if (claimed_count > 0) {
    sampler->has_occupied_slots = true;
    __FAILURE_HANDLE(device_upload(sampler->slot_block_ids, sampler->slot_block_ids_staging, 0, sizeof(uint32_t) * slot_count, stream));

    KernelArgsAdaptiveSamplingComputeErrorThresholdChunk args;
    args.slot_count            = slot_count;
    args.block_grid_width      = sampler->render_width;
    args.block_grid_height     = sampler->render_height;
    args.initial_samples       = clamped_initial_samples;
    args.init_only             = 1;
    args.error_threshold       = error_threshold;
    args.dst_block_task_counts = DEVICE_PTR(sampler->stage_prefix_mips[0]);
    args.dst_total_tasks       = DEVICE_PTR(sampler->chunk_total_tasks);
    args.dst_converged_pixels  = DEVICE_PTR(sampler->converged_pixels);

    // Queue asynchronously with no second stream synchronize; exact added task count is known on the host.
    __FAILURE_HANDLE(kernel_execute_custom(
      device->cuda_kernels[CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_COMPUTE_ERROR_THRESHOLD_CHUNK], MAX_THREADS_PER_BLOCK, 1, 1, chunk_grid_dim,
      1, 1, &args, stream));

    chunk_tasks += claimed_count * (clamped_initial_samples << (2 * ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG));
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
