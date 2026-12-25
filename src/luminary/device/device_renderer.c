#include "device_renderer.h"

#include "device.h"
#include "device_adaptive_sampler.h"
#include "internal_error.h"
#include "internal_walltime.h"
#include "kernel_args.h"

static LuminaryResult _device_renderer_create(DeviceRenderer** renderer, Device* device) {
  __CHECK_NULL_ARGUMENT(renderer);
  __CHECK_NULL_ARGUMENT(device);

  __FAILURE_HANDLE(host_malloc(renderer, sizeof(DeviceRenderer)));
  memset(*renderer, 0, sizeof(DeviceRenderer));

  CUDA_FAILURE_HANDLE(cuStreamCreateWithPriority(&(*renderer)->stream, CU_STREAM_NON_BLOCKING, 2));
  CUDA_FAILURE_HANDLE(cuEventCreate(&(*renderer)->manager_ready, CU_EVENT_DISABLE_TIMING));
  CUDA_FAILURE_HANDLE(cuEventCreate(&(*renderer)->renderer_ready, CU_EVENT_DISABLE_TIMING));
  CUDA_FAILURE_HANDLE(cuEventCreate(&(*renderer)->abort_flag_uploaded, CU_EVENT_DISABLE_TIMING));
  CUDA_FAILURE_HANDLE(cuEventCreate(&(*renderer)->abort_complete, CU_EVENT_DISABLE_TIMING));
  __FAILURE_HANDLE(device_malloc_staging(&(*renderer)->work_pending, sizeof(uint32_t), DEVICE_MEMORY_STAGING_FLAG_NONE));
  __FAILURE_HANDLE(device_malloc_staging(&(*renderer)->resident_task_count, sizeof(uint32_t) * 3, DEVICE_MEMORY_STAGING_FLAG_NONE));

  for (uint32_t event_id = 0; event_id < DEVICE_RENDERER_TIMING_EVENTS_COUNT; event_id++) {
    __FAILURE_HANDLE(cuEventCreate(&(*renderer)->time_start[event_id], 0));
    __FAILURE_HANDLE(cuEventCreate(&(*renderer)->time_end[event_id], 0));
  }

  (*renderer)->device = device;

  return LUMINARY_SUCCESS;
}

LuminaryResult device_renderer_handle_callback(DeviceRenderer* renderer, DeviceRenderCallbackData* data, bool* is_valid) {
  __CHECK_NULL_ARGUMENT(renderer);
  __CHECK_NULL_ARGUMENT(data);
  __CHECK_NULL_ARGUMENT(is_valid);

  *is_valid =
    (renderer->device->context->shutdown == false) && (renderer->device->state_abort == false) && renderer->render_id == data->render_id;

  return LUMINARY_SUCCESS;
}

LuminaryResult device_renderer_register_callback(
  DeviceRenderer* renderer, CUhostFn callback_continue_func, CUhostFn callback_finished_func, DeviceCommonCallbackData callback_data) {
  __CHECK_NULL_ARGUMENT(renderer);
  __CHECK_NULL_ARGUMENT(callback_continue_func);
  __CHECK_NULL_ARGUMENT(callback_finished_func);

  renderer->registered_callback_continue_func = callback_continue_func;
  renderer->registered_callback_finished_func = callback_finished_func;

  renderer->common_callback_data = callback_data;

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_renderer_init_new_render(DeviceRenderer* renderer, const DeviceRendererQueueArgs* args) {
  __CHECK_NULL_ARGUMENT(renderer);
  __CHECK_NULL_ARGUMENT(args);

  memset(renderer->executed_aggregate_sample_counts, 0, sizeof(renderer->executed_aggregate_sample_counts));

  renderer->pass_id            = 0;
  renderer->work_pending_valid = false;
  renderer->args               = *args;
  renderer->render_id++;

  renderer->error_threshold.total_tasks          = 0;
  renderer->error_threshold.converged_pixels     = 0;
  renderer->error_threshold.total_pixels         = 0;
  renderer->error_threshold.finish_elapsed_time  = 0.0;
  renderer->error_threshold.estimated_total_time = 0.0;
  renderer->error_threshold.initialized          = false;
  renderer->error_threshold.finished             = false;
  if (args->enable_error_threshold) {
    uint64_t start_ts = 0;
    _thread_status_get_timestamp(&start_ts);
    renderer->error_threshold.start_timestamp = start_ts;

    uint32_t width  = 0;
    uint32_t height = 0;
    __FAILURE_HANDLE(device_get_internal_render_resolution(renderer->device, &width, &height));
    renderer->error_threshold.total_pixels = width * height;
    renderer->error_threshold.active       = true;
  }
  else {
    renderer->error_threshold.start_timestamp = 0;
    renderer->error_threshold.active          = false;
  }

  for (uint32_t event_id = 0; event_id < DEVICE_RENDERER_TIMING_EVENTS_COUNT; event_id++) {
    renderer->total_render_time[event_id] = 0.0f;
  }

  renderer->status_flags = DEVICE_RENDERER_STATUS_FLAG_READY;

  return LUMINARY_SUCCESS;
}

#ifdef DEVICE_RENDERER_DO_PER_KERNEL_TIMING
static LuminaryResult _device_renderer_collect_kernel_timing(DeviceRendererKernelTimer* timer, uint32_t slot_id) {
  DeviceRendererKernelTimingSlot* slot = timer->slots + slot_id;
  if (slot->pending) {
    float elapsed_ms;
    CUDA_FAILURE_HANDLE(cuEventElapsedTime(&elapsed_ms, slot->start, slot->end));
    timer->total_ms += elapsed_ms;
    slot->pending = false;
  }
  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_renderer_start_kernel_timing(
  DeviceRenderer* renderer, uint32_t kernel_id, const char* name, DeviceRendererKernelTimingSlot** slot) {
  const uint32_t event_id          = renderer->event_id & DEVICE_RENDERER_TIMING_EVENTS_MASK;
  DeviceRendererKernelTimer* timer = renderer->kernel_times[event_id].kernels + kernel_id;
  const uint32_t slot_id           = renderer->pass_id % DEVICE_RENDERER_KERNEL_TIMING_SLOTS;
  *slot                            = timer->slots + slot_id;
  timer->name                      = name;

  __FAILURE_HANDLE(_device_renderer_collect_kernel_timing(timer, slot_id));
  if ((*slot)->start == 0) {
    CUDA_FAILURE_HANDLE(cuEventCreate(&(*slot)->start, 0));
    CUDA_FAILURE_HANDLE(cuEventCreate(&(*slot)->end, 0));
  }
  CUDA_FAILURE_HANDLE(cuEventRecord((*slot)->start, renderer->stream));
  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_renderer_end_kernel_timing(DeviceRenderer* renderer, DeviceRendererKernelTimingSlot* slot) {
  CUDA_FAILURE_HANDLE(cuEventRecord(slot->end, renderer->stream));
  slot->pending = true;
  return LUMINARY_SUCCESS;
}
#endif /* DEVICE_RENDERER_DO_PER_KERNEL_TIMING */

static LuminaryResult _device_renderer_queue_cuda_kernel(DeviceRenderer* renderer, Device* device, CUDAKernelType type) {
  __CHECK_NULL_ARGUMENT(renderer);
  __CHECK_NULL_ARGUMENT(device);

#ifdef DEVICE_RENDERER_DO_PER_KERNEL_TIMING
  const char* name;
  DeviceRendererKernelTimingSlot* slot;
  __FAILURE_HANDLE(kernel_get_name(device->cuda_kernels[type], &name));
  __FAILURE_HANDLE(_device_renderer_start_kernel_timing(renderer, type, name, &slot));
#endif /* DEVICE_RENDERER_DO_PER_KERNEL_TIMING */

  __FAILURE_HANDLE(kernel_execute(device->cuda_kernels[type], renderer->stream));

#ifdef DEVICE_RENDERER_DO_PER_KERNEL_TIMING
  __FAILURE_HANDLE(_device_renderer_end_kernel_timing(renderer, slot));
#endif /* DEVICE_RENDERER_DO_PER_KERNEL_TIMING */
  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_renderer_queue_optix_kernel(
  DeviceRenderer* renderer, Device* device, OptixKernelType type, uint32_t max_tasks_per_thread) {
  __CHECK_NULL_ARGUMENT(renderer);
  __CHECK_NULL_ARGUMENT(device);

#ifdef DEVICE_RENDERER_DO_PER_KERNEL_TIMING
  static const char* const names[OPTIX_KERNEL_TYPE_COUNT] = {
    [OPTIX_KERNEL_TYPE_RAYTRACE]      = "OptiX raytrace",
    [OPTIX_KERNEL_TYPE_SHADOW]        = "OptiX shadow",
    [OPTIX_KERNEL_TYPE_SHADOW_VOLUME] = "OptiX volume shadow",
  };
  DeviceRendererKernelTimingSlot* slot;
  __FAILURE_HANDLE(_device_renderer_start_kernel_timing(renderer, CUDA_KERNEL_TYPE_COUNT + type, names[type], &slot));
#endif /* DEVICE_RENDERER_DO_PER_KERNEL_TIMING */

  __FAILURE_HANDLE(optix_kernel_execute(device->optix_kernels[type], device, max_tasks_per_thread));

#ifdef DEVICE_RENDERER_DO_PER_KERNEL_TIMING
  __FAILURE_HANDLE(_device_renderer_end_kernel_timing(renderer, slot));
#endif /* DEVICE_RENDERER_DO_PER_KERNEL_TIMING */
  return LUMINARY_SUCCESS;
}

static bool _device_renderer_is_first_sample(const DeviceRenderer* renderer) {
  for (uint32_t stage_id = 0; stage_id <= ADAPTIVE_SAMPLER_NUM_STAGES; stage_id++) {
    if (renderer->executed_aggregate_sample_counts[stage_id] != 0)
      return false;
  }

  return true;
}

static LuminaryResult _device_renderer_queue_sample_start(DeviceRenderer* renderer, Device* device, uint32_t event_id) {
  CUDA_FAILURE_HANDLE(cuEventRecord(renderer->time_start[event_id], renderer->stream));

  const uint32_t thread_count = device->work_buffers->allocated_thread_count;
  __FAILURE_HANDLE(device_memset(device->work_buffers->task_queues, 0, 0, sizeof(DeviceTaskQueue) * thread_count, renderer->stream));
  __FAILURE_HANDLE(device_memset(device->work_buffers->trace_counts, 0, 0, sizeof(uint16_t) * thread_count, renderer->stream));

  if (renderer->args.enable_error_threshold && renderer->error_threshold.initialized == false) {
    renderer->error_threshold.initialized = true;
    const size_t moment_buffer_size       = sizeof(float) * device->work_buffers->allocated_internal_pixel_count;
    for (uint32_t channel_id = 0; channel_id < FRAME_CHANNEL_COUNT; channel_id++) {
      __FAILURE_HANDLE(device_memset(device->work_buffers->frame_first_moment[channel_id], 0, 0, moment_buffer_size, renderer->stream));
    }

    __FAILURE_HANDLE(device_memset(device->work_buffers->frame_second_moment_luminance, 0, 0, moment_buffer_size, renderer->stream));
    __FAILURE_HANDLE(device_adaptive_sampler_reset_error_threshold(device->adaptive_sampler, renderer->stream));
  }
  else if (renderer->sample_allocation.stage_id > 0 && _device_renderer_is_first_sample(renderer)) {
    const size_t moment_buffer_size = sizeof(float) * device->work_buffers->allocated_internal_pixel_count;
    for (uint32_t channel_id = 0; channel_id < FRAME_CHANNEL_COUNT; channel_id++) {
      __FAILURE_HANDLE(device_memset(device->work_buffers->frame_first_moment[channel_id], 0, 0, moment_buffer_size, renderer->stream));
    }

    __FAILURE_HANDLE(device_memset(device->work_buffers->frame_second_moment_luminance, 0, 0, moment_buffer_size, renderer->stream));
  }

  return device_update_dynamic_const_mem(device, renderer->sample_allocation, renderer->executed_aggregate_sample_counts);
}

static LuminaryResult _device_renderer_queue_continue_callback(
  DeviceRenderer* renderer, Device* device, DeviceRenderCallbackData* callback_data) {
  CUDA_FAILURE_HANDLE(cuEventRecord(device->event_queue_render, renderer->stream));
  CUDA_FAILURE_HANDLE(cuStreamWaitEvent(device->stream_callbacks, device->event_queue_render, CU_EVENT_WAIT_DEFAULT));
  CUDA_FAILURE_HANDLE(cuLaunchHostFunc(device->stream_callbacks, renderer->registered_callback_continue_func, callback_data));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_renderer_queue_collect_results_kernel(DeviceRenderer* renderer, Device* device) {
  const CUDAKernelType collect_results = (renderer->args.enable_error_threshold == false && renderer->sample_allocation.stage_id == 0
                                          && _device_renderer_is_first_sample(renderer))
                                           ? CUDA_KERNEL_TYPE_ACCUMULATION_COLLECT_RESULTS_FIRST_SAMPLE
                                           : CUDA_KERNEL_TYPE_ACCUMULATION_COLLECT_RESULTS;
  return _device_renderer_queue_cuda_kernel(renderer, device, collect_results);
}

static LuminaryResult _device_renderer_queue_collect_results(DeviceRenderer* renderer, Device* device, uint32_t event_id) {
  __FAILURE_HANDLE(_device_renderer_queue_collect_results_kernel(renderer, device));
  CUDA_FAILURE_HANDLE(cuEventRecord(renderer->time_end[event_id], renderer->stream));
  CUDA_FAILURE_HANDLE(cuStreamWaitEvent(device->stream_callbacks, renderer->time_end[event_id], CU_EVENT_WAIT_DEFAULT));
  __FAILURE_HANDLE(
    device_download(renderer->work_pending, device->work_buffers->task_work_pending, 0, sizeof(uint32_t), device->stream_callbacks));
  renderer->work_pending_valid = true;

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_renderer_queue_main_pass(
  DeviceRenderer* renderer, Device* device, DeviceRenderCallbackData* callback_data, bool single_pass, uint32_t optix_max_tpt,
  uint32_t shadow_max_tpt) {
  const DeviceRendererQueueArgs* args = &renderer->args;

  __FAILURE_HANDLE(_device_renderer_queue_optix_kernel(renderer, device, OPTIX_KERNEL_TYPE_RAYTRACE, optix_max_tpt));

  if (args->render_volumes) {
    __FAILURE_HANDLE(_device_renderer_queue_cuda_kernel(renderer, device, CUDA_KERNEL_TYPE_VOLUME_PROCESS_INSCATTERING));
    __FAILURE_HANDLE(_device_renderer_queue_optix_kernel(renderer, device, OPTIX_KERNEL_TYPE_SHADOW_VOLUME, optix_max_tpt));
  }

  __FAILURE_HANDLE(_device_renderer_queue_cuda_kernel(renderer, device, CUDA_KERNEL_TYPE_VOLUME_PROCESS_EVENTS));

  if (args->render_clouds) {
    __FAILURE_HANDLE(_device_renderer_queue_cuda_kernel(renderer, device, CUDA_KERNEL_TYPE_CLOUD_PROCESS_TASKS));
  }

  if (args->render_inscattering) {
    __FAILURE_HANDLE(_device_renderer_queue_cuda_kernel(renderer, device, CUDA_KERNEL_TYPE_SKY_PROCESS_INSCATTERING_EVENTS));
  }

  __FAILURE_HANDLE(_device_renderer_queue_cuda_kernel(renderer, device, CUDA_KERNEL_TYPE_TASKS_SORT));

  if (single_pass == false) {
    CUDA_FAILURE_HANDLE(cuEventRecord(device->event_queue_render, renderer->stream));
    CUDA_FAILURE_HANDLE(cuStreamWaitEvent(device->stream_callbacks, device->event_queue_render, CU_EVENT_WAIT_DEFAULT));
    __FAILURE_HANDLE(device_download(
      renderer->resident_task_count, device->work_buffers->resident_task_count, 0, sizeof(uint32_t) * 3, device->stream_callbacks));
    CUDA_FAILURE_HANDLE(cuLaunchHostFunc(device->stream_callbacks, renderer->registered_callback_continue_func, callback_data));
  }

  __FAILURE_HANDLE(_device_renderer_queue_cuda_kernel(renderer, device, CUDA_KERNEL_TYPE_GEOMETRY_PROCESS_TASKS));

  if (args->render_particles) {
    __FAILURE_HANDLE(_device_renderer_queue_cuda_kernel(renderer, device, CUDA_KERNEL_TYPE_PARTICLE_PROCESS_TASKS));
  }

  if (args->render_ocean) {
    __FAILURE_HANDLE(_device_renderer_queue_cuda_kernel(renderer, device, CUDA_KERNEL_TYPE_OCEAN_PROCESS_TASKS));
  }

  __FAILURE_HANDLE(_device_renderer_queue_optix_kernel(renderer, device, OPTIX_KERNEL_TYPE_SHADOW, shadow_max_tpt));

  if (args->render_volumes && args->max_depth != 0) {
    __FAILURE_HANDLE(_device_renderer_queue_cuda_kernel(renderer, device, CUDA_KERNEL_TYPE_VOLUME_PROCESS_TASKS));
  }

  if (args->render_procedural_sky) {
    __FAILURE_HANDLE(_device_renderer_queue_cuda_kernel(renderer, device, CUDA_KERNEL_TYPE_SKY_PROCESS_TASKS));
  }

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_renderer_queue_debug_pass(DeviceRenderer* renderer, Device* device) {
  const DeviceRendererQueueArgs* args = &renderer->args;

  __FAILURE_HANDLE(_device_renderer_queue_optix_kernel(renderer, device, OPTIX_KERNEL_TYPE_RAYTRACE, 0));
  __FAILURE_HANDLE(_device_renderer_queue_cuda_kernel(renderer, device, CUDA_KERNEL_TYPE_VOLUME_PROCESS_EVENTS));

  if (args->render_inscattering) {
    __FAILURE_HANDLE(_device_renderer_queue_cuda_kernel(renderer, device, CUDA_KERNEL_TYPE_SKY_PROCESS_INSCATTERING_EVENTS));
  }

  __FAILURE_HANDLE(_device_renderer_queue_cuda_kernel(renderer, device, CUDA_KERNEL_TYPE_TASKS_SORT));
  __FAILURE_HANDLE(_device_renderer_queue_cuda_kernel(renderer, device, CUDA_KERNEL_TYPE_GEOMETRY_PROCESS_TASKS_DEBUG));

  if (args->render_ocean) {
    __FAILURE_HANDLE(_device_renderer_queue_cuda_kernel(renderer, device, CUDA_KERNEL_TYPE_OCEAN_PROCESS_TASKS_DEBUG));
  }

  if (args->render_particles) {
    __FAILURE_HANDLE(_device_renderer_queue_cuda_kernel(renderer, device, CUDA_KERNEL_TYPE_PARTICLE_PROCESS_TASKS_DEBUG));
  }

  return _device_renderer_queue_cuda_kernel(renderer, device, CUDA_KERNEL_TYPE_SKY_PROCESS_TASKS_DEBUG);
}

static LuminaryResult _device_renderer_continue(DeviceRenderer* renderer, Device* device) {
  __CHECK_NULL_ARGUMENT(renderer);
  __CHECK_NULL_ARGUMENT(device);

  if (device->state_abort)
    return LUMINARY_SUCCESS;

  // Renderer has no samples allocated.
  if (renderer->sample_allocation.num_samples == 0)
    return LUMINARY_SUCCESS;

  if (renderer->args.enable_error_threshold && renderer->error_threshold.finished)
    return LUMINARY_SUCCESS;

  if ((renderer->status_flags & DEVICE_RENDERER_STATUS_FLAG_FINISHED) != 0)
    return LUMINARY_SUCCESS;

  const bool starts_sample = (renderer->status_flags & DEVICE_RENDERER_STATUS_FLAG_READY) != 0;

  if (starts_sample) {
    renderer->status_flags &= ~DEVICE_RENDERER_STATUS_FLAG_READY;
    renderer->status_flags |= DEVICE_RENDERER_STATUS_FLAG_IN_PROGRESS;

    if ((device->undersampling_state & UNDERSAMPLING_FIRST_SAMPLE_MASK) != 0)
      renderer->status_flags |= DEVICE_RENDERER_STATUS_FLAG_FIRST_SAMPLE;

    __FAILURE_HANDLE(device_constant_memory_manager_ensure_synced(device->constant_memory, device, device->stream_main));
  }

  ////////////////////////////////////////////////////////////////////
  // Gather data
  ////////////////////////////////////////////////////////////////////

  uint32_t event_id = renderer->event_id & DEVICE_RENDERER_TIMING_EVENTS_MASK;

  const uint32_t undersampling_stage = (device->undersampling_state & UNDERSAMPLING_STAGE_MASK) >> UNDERSAMPLING_STAGE_SHIFT;

  if (starts_sample)
    renderer->callback_id++;

  DeviceRenderCallbackData* shared_callback_data = renderer->callback_data + (renderer->callback_id & DEVICE_RENDERER_TIMING_EVENTS_MASK);

  if (starts_sample) {
    shared_callback_data->common          = renderer->common_callback_data;
    shared_callback_data->render_id       = renderer->render_id;
    shared_callback_data->render_event_id = renderer->event_id;
#ifdef DEVICE_RENDERER_DO_PER_KERNEL_TIMING
    for (uint32_t kernel_id = 0; kernel_id < DEVICE_RENDERER_TIMED_KERNEL_TYPES; kernel_id++) {
      DeviceRendererKernelTimer* timer = renderer->kernel_times[event_id].kernels + kernel_id;
      timer->name                      = (const char*) 0;
      timer->total_ms                  = 0.0;
      for (uint32_t slot_id = 0; slot_id < DEVICE_RENDERER_KERNEL_TIMING_SLOTS; slot_id++) {
        timer->slots[slot_id].pending = false;
      }
    }
#endif /* DEVICE_RENDERER_DO_PER_KERNEL_TIMING */
  }

  const DeviceConstantMemory* constant_memory;
  __FAILURE_HANDLE(device_constant_memory_manager_get_host_buffer(device->constant_memory, &constant_memory));

  // Query only during the first sample and if enough samples have been computed after this iteration.
  const bool allow_gbuffer_meta_query = undersampling_stage <= (1 + constant_memory->settings.supersampling);

  ////////////////////////////////////////////////////////////////////
  // Setup work
  ////////////////////////////////////////////////////////////////////

  bool debug_pass;
  switch (renderer->args.shading_mode) {
    case LUMINARY_SHADING_MODE_ALBEDO:
    case LUMINARY_SHADING_MODE_DEPTH:
    case LUMINARY_SHADING_MODE_NORMAL:
    case LUMINARY_SHADING_MODE_IDENTIFICATION:
    case LUMINARY_SHADING_MODE_LIGHTS:
      debug_pass = true;
      break;
    default:
      debug_pass = false;
      break;
  }

  const uint32_t pass_id = renderer->pass_id;
  const bool single_pass = debug_pass || renderer->args.max_depth == 0;

  const uint32_t total_resident   = (single_pass == false && pass_id > 0) ? renderer->resident_task_count[0] : 0u;
  const uint32_t max_warp_tasks   = (single_pass == false && pass_id > 0) ? renderer->resident_task_count[1] : 0u;
  const uint32_t pass_flags       = (single_pass == false && pass_id > 0) ? renderer->resident_task_count[2] : 0u;
  const bool has_pending_splits   = (pass_flags & 1u) != 0u;
  const bool has_unspawned        = (pass_id == 0) || ((pass_flags & 2u) != 0u);
  const bool has_resident         = (total_resident != 0u) || has_pending_splits;
  const bool multi_pass_finished  = (single_pass == false && pass_id > 0 && has_unspawned == false && has_resident == false);
  const bool single_pass_finished = renderer->work_pending_valid && *renderer->work_pending == 0;

  if (single_pass_finished || multi_pass_finished) {
    if (multi_pass_finished) {
      __FAILURE_HANDLE(_device_renderer_queue_collect_results_kernel(renderer, device));
      CUDA_FAILURE_HANDLE(cuEventRecord(renderer->time_end[event_id], renderer->stream));
    }

    const bool is_last_undersampling_iteration =
      undersampling_stage == 1 && (device->undersampling_state & UNDERSAMPLING_ITERATION_MASK) == 0;
    if (
      allow_gbuffer_meta_query
      && (device->gbuffer_meta_state == GBUFFER_META_STATE_NOT_READY || (is_last_undersampling_iteration && device->gbuffer_meta_state == GBUFFER_META_STATE_READY))) {
      __FAILURE_HANDLE(device_query_gbuffer_meta(device));
    }

    CUDA_FAILURE_HANDLE(cuEventRecord(renderer->renderer_ready, renderer->stream));
    CUDA_FAILURE_HANDLE(cuStreamWaitEvent(device->stream_main, renderer->renderer_ready, CU_EVENT_WAIT_DEFAULT));
    CUDA_FAILURE_HANDLE(cuEventRecord(device->event_queue_render, renderer->stream));
    CUDA_FAILURE_HANDLE(cuStreamWaitEvent(device->stream_callbacks, device->event_queue_render, CU_EVENT_WAIT_DEFAULT));
    CUDA_FAILURE_HANDLE(cuLaunchHostFunc(device->stream_callbacks, renderer->registered_callback_finished_func, shared_callback_data));
    CUDA_FAILURE_HANDLE(cuLaunchHostFunc(device->stream_callbacks, renderer->registered_callback_continue_func, shared_callback_data));

    renderer->event_id++;
    renderer->status_flags &= ~DEVICE_RENDERER_STATUS_FLAG_IN_PROGRESS;
    renderer->status_flags |= DEVICE_RENDERER_STATUS_FLAG_FINISHED;

    return LUMINARY_SUCCESS;
  }

  uint32_t allocated_tasks;
  __FAILURE_HANDLE(device_get_allocated_task_count(device, &allocated_tasks));

  const bool requeue = single_pass == false && pass_id > 0 && has_unspawned && (total_resident < (allocated_tasks >> 2));

  if (starts_sample) {
    CUDA_FAILURE_HANDLE(cuEventRecord(renderer->manager_ready, device->stream_main));
    CUDA_FAILURE_HANDLE(cuStreamWaitEvent(renderer->stream, renderer->manager_ready, CU_EVENT_WAIT_DEFAULT));

    renderer->prev_pass_spawned_tasks = false;
    __FAILURE_HANDLE(_device_renderer_queue_sample_start(renderer, device, event_id));

    if (renderer->args.enable_error_threshold) {
      bool buffers_have_changed = false;
      uint32_t converged_pixels = 0;
      __FAILURE_HANDLE(device_adaptive_sampler_prepare_error_threshold_chunk(
        device->adaptive_sampler, renderer->args.shared_sampler, device, renderer->args.adaptive_sampling_update_interval,
        renderer->args.error_threshold, renderer->stream, &renderer->error_threshold.total_tasks, &converged_pixels,
        &buffers_have_changed));

      if (buffers_have_changed) {
        CUdeviceptr adaptive_sampling_subtile_block_index_ptr = DEVICE_CUPTR(device->adaptive_sampler->subtile_last_blocks);
        __FAILURE_HANDLE(device_constant_memory_manager_set_data(
          device->constant_memory, offsetof(DeviceConstantMemory, ptrs.adaptive_sampling_subtile_block_index),
          sizeof(device->constant_memory->data.ptrs.adaptive_sampling_subtile_block_index),
          (const void*) &adaptive_sampling_subtile_block_index_ptr));
        __FAILURE_HANDLE(device_constant_memory_manager_ensure_synced(device->constant_memory, device, renderer->stream));
      }

      if (renderer->error_threshold.total_tasks == 0) {
        const double finish_elapsed_time = (renderer->error_threshold.start_timestamp != 0)
                                             ? _thread_status_get_elapsed_time(renderer->error_threshold.start_timestamp)
                                             : 0.0;
        uint32_t total_converged_pixels  = converged_pixels;
        bool all_finished                = true;
        __FAILURE_HANDLE(adaptive_sampler_mark_error_threshold_device_finished(
          renderer->args.shared_sampler, device->index, converged_pixels, renderer->error_threshold.total_pixels, finish_elapsed_time,
          &total_converged_pixels, &all_finished));

        if (all_finished) {
          renderer->error_threshold.estimated_total_time = finish_elapsed_time;
        }
        renderer->error_threshold.converged_pixels    = total_converged_pixels;
        renderer->error_threshold.finish_elapsed_time = finish_elapsed_time;
        renderer->error_threshold.finished            = true;
        renderer->status_flags &= ~DEVICE_RENDERER_STATUS_FLAG_IN_PROGRESS;
        renderer->status_flags |= DEVICE_RENDERER_STATUS_FLAG_FINISHED;

        __FAILURE_HANDLE(_device_renderer_queue_continue_callback(renderer, device, shared_callback_data));
        CUDA_FAILURE_HANDLE(cuEventRecord(renderer->renderer_ready, renderer->stream));
        CUDA_FAILURE_HANDLE(cuStreamWaitEvent(device->stream_main, renderer->renderer_ready, CU_EVENT_WAIT_DEFAULT));
        return LUMINARY_SUCCESS;
      }

      const double elapsed_time =
        (renderer->error_threshold.start_timestamp != 0) ? _thread_status_get_elapsed_time(renderer->error_threshold.start_timestamp) : 0.0;
      uint32_t total_converged_pixels = converged_pixels;
      __FAILURE_HANDLE(adaptive_sampler_update_error_threshold_device_progress(
        renderer->args.shared_sampler, device->index, converged_pixels, renderer->error_threshold.total_pixels, elapsed_time,
        &total_converged_pixels));

      const uint32_t prev_converged_pixels = renderer->error_threshold.converged_pixels;
      if (total_converged_pixels > prev_converged_pixels) {
        const uint32_t total_pixels = renderer->error_threshold.total_pixels;
        if (elapsed_time > 0.0) {
          if (total_converged_pixels < total_pixels) {
            renderer->error_threshold.estimated_total_time = elapsed_time * (double) total_pixels / (double) total_converged_pixels;
          }
          else {
            renderer->error_threshold.estimated_total_time = elapsed_time;
          }
        }
        else {
          renderer->error_threshold.estimated_total_time = 0.0;
        }
      }
      renderer->error_threshold.converged_pixels = total_converged_pixels;
    }
  }

  renderer->work_pending_valid = false;

  if (requeue) {
    __FAILURE_HANDLE(_device_renderer_queue_collect_results_kernel(renderer, device));
  }

  const bool spawn_tasks = single_pass || pass_id == 0 || requeue;
  if (spawn_tasks) {
    if (renderer->args.enable_error_threshold) {
      KernelArgsTasksCreateErrorThreshold task_args;
      task_args.slot_count       = device->adaptive_sampler->allocated_chunk_blocks_count;
      task_args.block_grid_width = device->adaptive_sampler->render_width;
      task_args.total_tasks      = renderer->error_threshold.total_tasks;

      __FAILURE_HANDLE(
        kernel_execute_with_args(device->cuda_kernels[CUDA_KERNEL_TYPE_TASKS_CREATE_ERROR_THRESHOLD], &task_args, renderer->stream));
    }
    else {
      __FAILURE_HANDLE(_device_renderer_queue_cuda_kernel(renderer, device, CUDA_KERNEL_TYPE_TASKS_CREATE));
    }
  }

  const uint32_t optix_max_tpt = (spawn_tasks == false && pass_id > 0) ? max(1u, max_warp_tasks) : 0u;
  const bool can_bound_shadow =
    (spawn_tasks == false && pass_id > 0 && has_pending_splits == false)
    && ((constant_memory->settings.first_hit_split_count_minus_one == 0) || (renderer->prev_pass_spawned_tasks == false));
  const uint32_t shadow_max_tpt = can_bound_shadow ? optix_max_tpt : 0u;

  if (debug_pass) {
    __FAILURE_HANDLE(_device_renderer_queue_debug_pass(renderer, device));
  }
  else {
    __FAILURE_HANDLE(_device_renderer_queue_main_pass(renderer, device, shared_callback_data, single_pass, optix_max_tpt, shadow_max_tpt));
  }

  if (single_pass) {
    __FAILURE_HANDLE(_device_renderer_queue_collect_results(renderer, device, event_id));
    __FAILURE_HANDLE(_device_renderer_queue_continue_callback(renderer, device, shared_callback_data));
    CUDA_FAILURE_HANDLE(cuEventRecord(renderer->renderer_ready, renderer->stream));
    CUDA_FAILURE_HANDLE(cuStreamWaitEvent(device->stream_main, renderer->renderer_ready, CU_EVENT_WAIT_DEFAULT));
  }

  renderer->prev_pass_spawned_tasks = spawn_tasks;
  renderer->pass_id++;

  return LUMINARY_SUCCESS;
}

LuminaryResult device_renderer_finish_iteration(DeviceRenderer* renderer, bool is_undersampling) {
  __CHECK_NULL_ARGUMENT(renderer);

  renderer->status_flags &= ~(DEVICE_RENDERER_STATUS_FLAG_FINISHED | DEVICE_RENDERER_STATUS_FLAG_FIRST_SAMPLE);
  renderer->status_flags |= DEVICE_RENDERER_STATUS_FLAG_READY;

  renderer->pass_id            = 0;
  renderer->work_pending_valid = false;

  if (is_undersampling == false) {
    renderer->executed_aggregate_sample_counts[renderer->sample_allocation.stage_id]++;
    __FAILURE_HANDLE(device_sample_allocation_step_next(&renderer->sample_allocation));
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult device_renderer_update_render_time(DeviceRenderer* renderer, uint32_t target_event_id) {
  __CHECK_NULL_ARGUMENT(renderer);

  if (target_event_id >= renderer->event_id) {
    __RETURN_ERROR(
      LUMINARY_ERROR_API_EXCEPTION, "Renderer tried to update time for event %u when the next event is %u", target_event_id,
      renderer->event_id);
  }

  while (target_event_id >= renderer->timing_event_id) {
    uint32_t event_id = renderer->timing_event_id & DEVICE_RENDERER_TIMING_EVENTS_MASK;

    float event_time;
    CUDA_FAILURE_HANDLE(cuEventElapsedTime(&event_time, renderer->time_start[event_id], renderer->time_end[event_id]));

#ifdef DEVICE_RENDERER_DO_PER_KERNEL_TIMING
    info_message("[EventIdx: %05u] ------- Kernel Times -------", event_id);

    double total_render_time = 0.0;

    for (uint32_t kernel_id = 0; kernel_id < DEVICE_RENDERER_TIMED_KERNEL_TYPES; kernel_id++) {
      DeviceRendererKernelTimer* timer = renderer->kernel_times[event_id].kernels + kernel_id;
      if (timer->name == (const char*) 0)
        continue;

      for (uint32_t slot_id = 0; slot_id < DEVICE_RENDERER_KERNEL_TIMING_SLOTS; slot_id++) {
        __FAILURE_HANDLE(_device_renderer_collect_kernel_timing(timer, slot_id));
      }

      info_message("%32s | %07.2fms (%05.2f%%)", timer->name, timer->total_ms, 100.0 * timer->total_ms / event_time);
      total_render_time += timer->total_ms;
    }

    info_message("Total Time spent in Kernels: %07.2fms (%05.2f%%)", total_render_time, 100.0 * total_render_time / event_time);
#endif /* DEVICE_RENDERER_DO_PER_KERNEL_TIMING */

    // Convert from milliseconds to seconds.
    event_time *= 0.001f;

    renderer->total_render_time[event_id] = renderer->total_render_time[(event_id - 1) & DEVICE_RENDERER_TIMING_EVENTS_MASK] + event_time;

    renderer->last_time = event_time;

    renderer->timing_event_id++;
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult device_renderer_allocate_sample(DeviceRenderer* renderer, AdaptiveSampler* sampler) {
  __CHECK_NULL_ARGUMENT(renderer);

  if (renderer->sample_allocation.num_samples == 0)
    __FAILURE_HANDLE(adaptive_sampler_allocate_sample(sampler, &renderer->sample_allocation, 4));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_renderer_externalize_samples(
  DeviceRenderer* renderer, uint32_t num_stage_executions[ADAPTIVE_SAMPLER_NUM_STAGES + 1]) {
  __CHECK_NULL_ARGUMENT(renderer);

  for (uint32_t stage_id = 0; stage_id < ADAPTIVE_SAMPLER_NUM_STAGES + 1; stage_id++) {
    num_stage_executions[stage_id] = renderer->executed_aggregate_sample_counts[stage_id];
  }

  memset(renderer->executed_aggregate_sample_counts, 0, sizeof(renderer->executed_aggregate_sample_counts));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_renderer_register_external_samples(
  DeviceRenderer* renderer, uint32_t num_stage_executions[ADAPTIVE_SAMPLER_NUM_STAGES + 1]) {
  __CHECK_NULL_ARGUMENT(renderer);

  for (uint32_t stage_id = 0; stage_id < ADAPTIVE_SAMPLER_NUM_STAGES + 1; stage_id++) {
    renderer->executed_aggregate_sample_counts[stage_id] += num_stage_executions[stage_id];
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult device_renderer_get_render_time(DeviceRenderer* renderer, uint32_t event_id, float* time) {
  __CHECK_NULL_ARGUMENT(renderer);

  if (event_id >= renderer->event_id) {
    __RETURN_ERROR(
      LUMINARY_ERROR_API_EXCEPTION, "Renderer tried to update time for event %u when the next event is %u", event_id, renderer->event_id);
  }

  __FAILURE_HANDLE(device_renderer_update_render_time(renderer, event_id));

  if (event_id + DEVICE_RENDERER_TIMING_EVENTS_MASK < renderer->event_id) {
    warn_message("Returned render time is stale.");
  }

  *time = renderer->total_render_time[event_id & DEVICE_RENDERER_TIMING_EVENTS_MASK];

  return LUMINARY_SUCCESS;
}

LuminaryResult device_renderer_get_final_frame_stats(DeviceRenderer* renderer, LuminaryFinalFrameStats* stats) {
  __CHECK_NULL_ARGUMENT(renderer);
  __CHECK_NULL_ARGUMENT(stats);

  memset(stats, 0, sizeof(LuminaryFinalFrameStats));

  if (renderer->error_threshold.active == false)
    return LUMINARY_SUCCESS;

  const uint32_t total_pixels    = renderer->error_threshold.total_pixels;
  uint32_t converged_pixels      = renderer->error_threshold.converged_pixels;
  bool finished                  = renderer->error_threshold.finished;
  double estimated_total_time    = renderer->error_threshold.estimated_total_time;
  double finish_elapsed_time     = renderer->error_threshold.finish_elapsed_time;
  const uint64_t start_timestamp = renderer->error_threshold.start_timestamp;

  if (renderer->args.shared_sampler) {
    __FAILURE_HANDLE(adaptive_sampler_get_error_threshold_progress(
      renderer->args.shared_sampler, &converged_pixels, &finished, &estimated_total_time, &finish_elapsed_time));
  }

  if (finished || converged_pixels > total_pixels) {
    converged_pixels = total_pixels;
  }

  stats->active           = true;
  stats->converged_pixels = converged_pixels;
  stats->total_pixels     = total_pixels;
  stats->progress         = (total_pixels > 0) ? (100.0f * (float) converged_pixels / (float) total_pixels) : 100.0f;

  if (finished) {
    stats->elapsed_time         = finish_elapsed_time;
    stats->estimated_total_time = finish_elapsed_time;
  }
  else if (start_timestamp != 0) {
    stats->elapsed_time = _thread_status_get_elapsed_time(start_timestamp);
    if (converged_pixels > 0) {
      stats->estimated_total_time = estimated_total_time;
    }
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult device_renderer_get_latest_event_id(DeviceRenderer* renderer, uint32_t* event_id) {
  __CHECK_NULL_ARGUMENT(renderer);
  __CHECK_NULL_ARGUMENT(event_id);

  if (renderer->event_id == 0) {
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Renderer has not been executed yet.");
  }

  // Event ID is the ID of the next event so we need to decrement.
  *event_id = renderer->event_id - 1;

  return LUMINARY_SUCCESS;
}

LuminaryResult device_renderer_get_status(DeviceRenderer* renderer, DeviceRendererStatusFlags* status) {
  __CHECK_NULL_ARGUMENT(renderer);
  __CHECK_NULL_ARGUMENT(status);

  *status = renderer->status_flags;

  return LUMINARY_SUCCESS;
}

LuminaryResult device_renderer_get_tile_count(
  DeviceRenderer* renderer, Device* device, uint32_t undersampling_stage, uint32_t* tile_count) {
  __CHECK_NULL_ARGUMENT(renderer);
  __CHECK_NULL_ARGUMENT(tile_count);

  uint32_t upper_bounds_total_tasks;
  if (undersampling_stage || renderer->sample_allocation.stage_id == 0) {
    __DEBUG_ASSERT(renderer->sample_allocation.stage_id == 0);

    uint32_t width;
    uint32_t height;
    __FAILURE_HANDLE(device_get_internal_render_resolution(device, &width, &height));

    const uint32_t internal_width_this_sample  = (width + (1 << undersampling_stage) - 1) >> undersampling_stage;
    const uint32_t internal_height_this_sample = (height + (1 << undersampling_stage) - 1) >> undersampling_stage;
    const uint32_t internal_pixels_this_sample = internal_width_this_sample * internal_height_this_sample;

    upper_bounds_total_tasks = internal_pixels_this_sample;
  }
  else {
    upper_bounds_total_tasks = renderer->sample_allocation.upper_bound_tasks_per_sample;
  }

  uint32_t allocated_tasks;
  __FAILURE_HANDLE(device_get_allocated_task_count(device, &allocated_tasks));

  *tile_count = (upper_bounds_total_tasks + allocated_tasks - 1) / allocated_tasks;

  return LUMINARY_SUCCESS;
}

LuminaryResult device_renderer_get_total_executed_samples(DeviceRenderer* renderer, uint32_t* aggregate_sample_count) {
  __CHECK_NULL_ARGUMENT(renderer);
  __CHECK_NULL_ARGUMENT(aggregate_sample_count);

  uint32_t sample_count = 0;

  for (uint32_t stage_id = 0; stage_id < ADAPTIVE_SAMPLER_NUM_STAGES + 1; stage_id++) {
    sample_count += renderer->executed_aggregate_sample_counts[stage_id];
  }

  *aggregate_sample_count = sample_count;

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_renderer_abort(DeviceRenderer* renderer) {
  Device* device = renderer->device;

  if (device->state != DEVICE_STATE_UNAVAILABLE && device->state_abort == false) {
    __FAILURE_HANDLE(device_abort_set(device->abort, device, true));
    device->state_abort = true;
  }

  CUDA_FAILURE_HANDLE(cuEventRecord(renderer->abort_flag_uploaded, device->stream_abort));
  CUDA_FAILURE_HANDLE(cuStreamWaitEvent(renderer->stream, renderer->abort_flag_uploaded, CU_EVENT_WAIT_DEFAULT));
  CUDA_FAILURE_HANDLE(cuEventRecord(renderer->abort_complete, renderer->stream));

  renderer->status_flags = DEVICE_RENDERER_STATUS_FLAG_NONE;

  return LUMINARY_SUCCESS;
}

enum DeviceContextCommandType {
  DEVICE_CONTEXT_COMMAND_START,
  DEVICE_CONTEXT_COMMAND_CONTINUE,
  DEVICE_CONTEXT_COMMAND_OUTPUT_SAMPLE,
  DEVICE_CONTEXT_COMMAND_REFRESH_OUTPUT,
  DEVICE_CONTEXT_COMMAND_ABORT_RENDER,
  DEVICE_CONTEXT_COMMAND_SHUTDOWN
} typedef DeviceContextCommandType;

struct DeviceContextCommand {
  DeviceContextCommandType type;
  DeviceRendererQueueArgs args;
  uint32_t render_event_id;
} typedef DeviceContextCommand;

struct DeviceContextReply {
  DeviceContextCommandType type;
  LuminaryResult result;
} typedef DeviceContextReply;

static LuminaryResult _device_context_generate_output(
  DeviceContext* context, Device* device, DeviceOutputFrame frame, DeviceOutputPixel* snapshot, bool replay) {
  __FAILURE_HANDLE(device_output_wait_for_completion(context->output, device->stream_main));
  if (device->is_main_device && context->renderer->args.enable_error_threshold) {
    __FAILURE_HANDLE(device_adaptive_sampler_sync_block_devices(
      device->adaptive_sampler, context->renderer->args.shared_sampler, device, device->stream_main));
  }
  __FAILURE_HANDLE(device_constant_memory_manager_ensure_synced(device->constant_memory, device, device->stream_main));

  const CUDAKernelType type                 = (frame.undersampling & UNDERSAMPLING_STAGE_MASK) != 0
                                                ? CUDA_KERNEL_TYPE_ACCUMULATION_GENERATE_RESULT_UNDERSAMPLING
                                                : CUDA_KERNEL_TYPE_ACCUMULATION_GENERATE_RESULT;
  KernelArgsAccumulationGenerateResult args = {.snapshot = snapshot, .undersampling = frame.undersampling, .replay = replay};
  __FAILURE_HANDLE(kernel_execute_with_args(device->cuda_kernels[type], &args, device->stream_main));
  __FAILURE_HANDLE(device_post_apply(context->post, device, frame.undersampling));
  __FAILURE_HANDLE(device_output_generate_output(context->output, device, frame, replay));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_context_output_sample(DeviceContext* context, Device* device, uint32_t render_event_id) {
  DeviceOutputFrame frame = {.render_event_id = render_event_id, .undersampling = device->undersampling_state};
  __FAILURE_HANDLE(device_renderer_get_total_executed_samples(context->renderer, &frame.sample_count));

  bool does_output;
  __FAILURE_HANDLE(device_output_will_output(context->output, frame.sample_count, &does_output));

  if (does_output == false)
    return LUMINARY_SUCCESS;

  DeviceOutputPixel* snapshot = NULL;
  if (context->output->recurring_outputs_enabled) {
    const uint32_t stage = (frame.undersampling & UNDERSAMPLING_STAGE_MASK) >> UNDERSAMPLING_STAGE_SHIFT;
    uint32_t width, height;
    if (stage == 0) {
      __FAILURE_HANDLE(device_get_internal_render_resolution(device, &width, &height));
    }
    else {
      __FAILURE_HANDLE(device_get_internal_resolution(device, &width, &height));
      const uint32_t scale = 1u << stage;
      width                = (width + scale - 1) >> stage;
      height               = (height + scale - 1) >> stage;
    }

    const size_t size = (size_t) width * height * sizeof(DeviceOutputPixel);

    if (size > context->output_snapshot_size) {
      if (context->output_snapshot)
        __FAILURE_HANDLE(device_free(&context->output_snapshot));

      __FAILURE_HANDLE(device_malloc(&context->output_snapshot, size));
      context->output_snapshot_size = size;
    }

    snapshot = DEVICE_PTR(context->output_snapshot);
  }

  __FAILURE_HANDLE(_device_context_generate_output(context, device, frame, snapshot, false));
  context->last_output_frame       = frame;
  context->last_output_frame_valid = snapshot != NULL;

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_context_refresh_output(DeviceContext* context, Device* device) {
  if (context->last_output_frame_valid == false || device->state_abort || context->output->recurring_outputs_enabled == false)
    return LUMINARY_SUCCESS;

  DeviceRenderer* renderer = context->renderer;
  CUDA_FAILURE_HANDLE(cuEventRecord(renderer->renderer_ready, renderer->stream));
  CUDA_FAILURE_HANDLE(cuStreamWaitEvent(device->stream_main, renderer->renderer_ready, CU_EVENT_WAIT_DEFAULT));

  __FAILURE_HANDLE(
    _device_context_generate_output(context, device, context->last_output_frame, DEVICE_PTR(context->output_snapshot), true));

  CUDA_FAILURE_HANDLE(cuEventRecord(renderer->manager_ready, device->stream_main));
  CUDA_FAILURE_HANDLE(cuStreamWaitEvent(renderer->stream, renderer->manager_ready, CU_EVENT_WAIT_DEFAULT));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_context_execute_command(DeviceContext* context, const DeviceContextCommand* command) {
  DeviceRenderer* renderer = context->renderer;
  Device* device           = renderer->device;
  CUDA_FAILURE_HANDLE(cuCtxPushCurrent(device->cuda_ctx));

  LuminaryResult result = LUMINARY_SUCCESS;
  switch (command->type) {
    case DEVICE_CONTEXT_COMMAND_START:
      context->last_output_frame_valid = false;
      result                           = _device_renderer_init_new_render(renderer, &command->args);
      if (result == LUMINARY_SUCCESS)
        result = _device_renderer_continue(renderer, device);
      break;
    case DEVICE_CONTEXT_COMMAND_CONTINUE:
      result = _device_renderer_continue(renderer, device);
      break;
    case DEVICE_CONTEXT_COMMAND_OUTPUT_SAMPLE:
      result = _device_context_output_sample(context, device, command->render_event_id);
      break;
    case DEVICE_CONTEXT_COMMAND_REFRESH_OUTPUT:
      result = _device_context_refresh_output(context, device);
      break;
    case DEVICE_CONTEXT_COMMAND_ABORT_RENDER:
    case DEVICE_CONTEXT_COMMAND_SHUTDOWN:
      context->last_output_frame_valid = false;
      result                           = _device_renderer_abort(renderer);
      if (result == LUMINARY_SUCCESS && command->type == DEVICE_CONTEXT_COMMAND_SHUTDOWN) {
        CUDA_FAILURE_HANDLE(cuEventSynchronize(renderer->abort_complete));
        result = device_output_wait_for_completion(context->output, device->stream_main);
        CUDA_FAILURE_HANDLE(cuStreamSynchronize(device->stream_callbacks));
      }
      break;
  }

  CUcontext cuda_context;
  CUDA_FAILURE_HANDLE(cuCtxPopCurrent(&cuda_context));

  return result;
}

static LuminaryResult _device_context_process_commands(DeviceContext* context) {
  for (;;) {
    DeviceContextCommand command;
    bool received;
    __FAILURE_HANDLE(queue_pop_blocking(context->commands, &command, &received));
    if (received == false)
      return LUMINARY_SUCCESS;

    DeviceContextReply reply;
    reply.type   = command.type;
    reply.result = _device_context_execute_command(context, &command);
    __FAILURE_HANDLE(queue_push(context->replies, &reply));

    if (command.type == DEVICE_CONTEXT_COMMAND_SHUTDOWN)
      return LUMINARY_SUCCESS;
  }
}

static LuminaryResult _device_context_thread_main(void* args) {
  DeviceContext* context = args;
  error_registry_make_host_current(context->host_id);

  const LuminaryResult result       = _device_context_process_commands(context);
  const LuminaryResult close_result = queue_set_is_blocking(context->replies, false);

  return (result == LUMINARY_SUCCESS) ? close_result : result;
}

LuminaryResult device_context_create(DeviceContext** context, Device* device, uint64_t host_id) {
  __CHECK_NULL_ARGUMENT(context);
  __CHECK_NULL_ARGUMENT(device);

  __FAILURE_HANDLE(host_malloc(context, sizeof(DeviceContext)));
  memset(*context, 0, sizeof(DeviceContext));

  (*context)->host_id = host_id;
  __FAILURE_HANDLE(_device_renderer_create(&(*context)->renderer, device));
  __FAILURE_HANDLE(device_output_create(&(*context)->output));
  __FAILURE_HANDLE(device_post_create(&(*context)->post));
  __FAILURE_HANDLE(queue_create(&(*context)->commands, sizeof(DeviceContextCommand), 1));
  __FAILURE_HANDLE(queue_create(&(*context)->replies, sizeof(DeviceContextReply), 1));
  __FAILURE_HANDLE(thread_create(&(*context)->thread));
  __FAILURE_HANDLE(thread_start((*context)->thread, _device_context_thread_main, *context));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_context_wait_for_reply(DeviceContext* context, DeviceContextCommandType expected) {
  DeviceContextReply reply;
  bool received;
  __FAILURE_HANDLE(queue_pop_blocking(context->replies, &reply, &received));

  if (received == false || reply.type != expected) {
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Unexpected device context reply.");
  }

  return reply.result;
}

LuminaryResult device_context_start(DeviceContext* context, const DeviceRendererQueueArgs* args) {
  __CHECK_NULL_ARGUMENT(context);
  __CHECK_NULL_ARGUMENT(args);

  if (context->shutdown)
    return LUMINARY_SUCCESS;

  DeviceContextCommand command = {.type = DEVICE_CONTEXT_COMMAND_START, .args = *args};
  __FAILURE_HANDLE(queue_push(context->commands, &command));

  return _device_context_wait_for_reply(context, command.type);
}

LuminaryResult device_context_continue(DeviceContext* context) {
  __CHECK_NULL_ARGUMENT(context);

  if (context->shutdown)
    return LUMINARY_SUCCESS;

  DeviceContextCommand command = {.type = DEVICE_CONTEXT_COMMAND_CONTINUE};
  __FAILURE_HANDLE(queue_push(context->commands, &command));

  return _device_context_wait_for_reply(context, command.type);
}

LuminaryResult device_context_output_sample(DeviceContext* context, uint32_t render_event_id) {
  __CHECK_NULL_ARGUMENT(context);

  if (context->shutdown)
    return LUMINARY_SUCCESS;

  DeviceContextCommand command = {.type = DEVICE_CONTEXT_COMMAND_OUTPUT_SAMPLE, .render_event_id = render_event_id};
  __FAILURE_HANDLE(queue_push(context->commands, &command));

  return _device_context_wait_for_reply(context, command.type);
}

LuminaryResult device_context_refresh_output(DeviceContext* context) {
  __CHECK_NULL_ARGUMENT(context);

  if (context->shutdown)
    return LUMINARY_SUCCESS;

  DeviceContextCommand command = {.type = DEVICE_CONTEXT_COMMAND_REFRESH_OUTPUT};
  __FAILURE_HANDLE(queue_push(context->commands, &command));

  return _device_context_wait_for_reply(context, command.type);
}

LuminaryResult device_context_set_output_properties(DeviceContext* context, LuminaryOutputProperties properties) {
  __CHECK_NULL_ARGUMENT(context);

  __FAILURE_HANDLE(device_output_set_properties(context->output, properties));

  if (properties.enabled == false && context->output_snapshot) {
    __FAILURE_HANDLE(device_free(&context->output_snapshot));
    context->output_snapshot_size    = 0;
    context->last_output_frame_valid = false;
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult device_context_request_abort(DeviceContext* context) {
  __CHECK_NULL_ARGUMENT(context);

  if (context->shutdown)
    return LUMINARY_SUCCESS;

  DeviceContextCommand command = {.type = DEVICE_CONTEXT_COMMAND_ABORT_RENDER};

  return queue_push(context->commands, &command);
}

LuminaryResult device_context_wait_for_abort_submission(DeviceContext* context) {
  __CHECK_NULL_ARGUMENT(context);

  if (context->shutdown)
    return LUMINARY_SUCCESS;

  __FAILURE_HANDLE(_device_context_wait_for_reply(context, DEVICE_CONTEXT_COMMAND_ABORT_RENDER));

  DeviceRenderer* renderer = context->renderer;
  Device* device           = renderer->device;
  CUDA_FAILURE_HANDLE(cuCtxPushCurrent(device->cuda_ctx));
  CUDA_FAILURE_HANDLE(cuStreamWaitEvent(device->stream_main, renderer->abort_complete, CU_EVENT_WAIT_DEFAULT));
  __FAILURE_HANDLE(device_output_wait_for_completion(context->output, device->stream_main));

  CUcontext cuda_context;
  CUDA_FAILURE_HANDLE(cuCtxPopCurrent(&cuda_context));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_context_shutdown(DeviceContext* context) {
  __CHECK_NULL_ARGUMENT(context);

  if (context->shutdown)
    return LUMINARY_SUCCESS;

  DeviceContextCommand command = {.type = DEVICE_CONTEXT_COMMAND_SHUTDOWN};
  __FAILURE_HANDLE(queue_push(context->commands, &command));
  const LuminaryResult result = _device_context_wait_for_reply(context, command.type);
  __FAILURE_HANDLE(thread_join(context->thread));
  context->shutdown = true;
  __FAILURE_HANDLE(thread_get_last_result(context->thread));

  return result;
}

static LuminaryResult _device_renderer_destroy(DeviceRenderer** renderer) {
  __CHECK_NULL_ARGUMENT(renderer);
  __CHECK_NULL_ARGUMENT(*renderer);

  CUDA_FAILURE_HANDLE(cuStreamDestroy((*renderer)->stream));
  CUDA_FAILURE_HANDLE(cuEventDestroy((*renderer)->manager_ready));
  CUDA_FAILURE_HANDLE(cuEventDestroy((*renderer)->renderer_ready));
  CUDA_FAILURE_HANDLE(cuEventDestroy((*renderer)->abort_flag_uploaded));
  CUDA_FAILURE_HANDLE(cuEventDestroy((*renderer)->abort_complete));
  __FAILURE_HANDLE(device_free_staging(&(*renderer)->work_pending));
  __FAILURE_HANDLE(device_free_staging(&(*renderer)->resident_task_count));

  for (uint32_t event_id = 0; event_id < DEVICE_RENDERER_TIMING_EVENTS_COUNT; event_id++) {
    __FAILURE_HANDLE(cuEventDestroy((*renderer)->time_start[event_id]));
    __FAILURE_HANDLE(cuEventDestroy((*renderer)->time_end[event_id]));

#ifdef DEVICE_RENDERER_DO_PER_KERNEL_TIMING
    for (uint32_t kernel_id = 0; kernel_id < DEVICE_RENDERER_TIMED_KERNEL_TYPES; kernel_id++) {
      DeviceRendererKernelTimer* timer = (*renderer)->kernel_times[event_id].kernels + kernel_id;
      for (uint32_t slot_id = 0; slot_id < DEVICE_RENDERER_KERNEL_TIMING_SLOTS; slot_id++) {
        DeviceRendererKernelTimingSlot* slot = timer->slots + slot_id;
        if (slot->start != 0) {
          CUDA_FAILURE_HANDLE(cuEventDestroy(slot->start));
          CUDA_FAILURE_HANDLE(cuEventDestroy(slot->end));
        }
      }
    }
#endif /* DEVICE_RENDERER_DO_PER_KERNEL_TIMING */
  }

  __FAILURE_HANDLE(host_free(renderer));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_context_destroy(DeviceContext** context) {
  __CHECK_NULL_ARGUMENT(context);
  __CHECK_NULL_ARGUMENT(*context);

  __FAILURE_HANDLE(device_context_shutdown(*context));
  __FAILURE_HANDLE(thread_destroy(&(*context)->thread));
  __FAILURE_HANDLE(queue_destroy(&(*context)->commands));
  __FAILURE_HANDLE(queue_destroy(&(*context)->replies));
  if ((*context)->output_snapshot)
    __FAILURE_HANDLE(device_free(&(*context)->output_snapshot));

  __FAILURE_HANDLE(device_output_destroy(&(*context)->output));
  __FAILURE_HANDLE(device_post_destroy(&(*context)->post));
  __FAILURE_HANDLE(_device_renderer_destroy(&(*context)->renderer));
  __FAILURE_HANDLE(host_free(context));

  return LUMINARY_SUCCESS;
}
