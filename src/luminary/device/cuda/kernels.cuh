#ifndef CU_KERNELS_H
#define CU_KERNELS_H

#include "adaptive_sampling.cuh"
#include "bsdf_utils.cuh"
#include "bvh.cuh"
#include "camera.cuh"
#include "cloud.cuh"
#include "medium_stack.cuh"
#include "ocean_utils.cuh"
#include "post_common.cuh"
#include "purkinje.cuh"
#include "sky_integration.cuh"
#include "sky_utils.cuh"
#include "tonemap.cuh"
#include "utils.cuh"
#include "volume.cuh"

//
// Undersampling pattern:
// The lowest undersampling pass is used 4 times
// while the others are done 3 times.
// Once all undersampling passes have been performed,
// each pixel has exactly one sample and we continue
// without undersampling. Example for 3 passes with
// a 8x8 resolution.
//
//  3 | 1 | 2 | 1 | 3 | 1 | 2 | 1
// ---+---+---+---+---+---+---+---
//  1 | 1 | 1 | 1 | 1 | 1 | 1 | 1
// ---+---+---+---+---+---+---+---
//  2 | 1 | 2 | 1 | 2 | 1 | 2 | 1
// ---+---+---+---+---+---+---+---
//  1 | 1 | 1 | 1 | 1 | 1 | 1 | 1
// ---+---+---+---+---+---+---+---
//  3 | 1 | 2 | 1 | 3 | 1 | 2 | 1
// ---+---+---+---+---+---+---+---
//  1 | 1 | 1 | 1 | 1 | 1 | 1 | 1
// ---+---+---+---+---+---+---+---
//  2 | 1 | 2 | 1 | 2 | 1 | 2 | 1
// ---+---+---+---+---+---+---+---
//  1 | 1 | 1 | 1 | 1 | 1 | 1 | 1
//

LUMINARY_KERNEL void tasks_create() {
  HANDLE_DEVICE_ABORT();

  DeviceTaskQueue queue = device.ptrs.task_queues[THREAD_ID];
  if (queue.next_task == UINT32_MAX || queue.pending_splits != 0)
    return;

  uint32_t task_count = device.ptrs.trace_counts[THREAD_ID];

  const uint32_t undersampling_stage     = (device.state.undersampling & UNDERSAMPLING_STAGE_MASK) >> UNDERSAMPLING_STAGE_SHIFT;
  const uint32_t undersampling_iteration = device.state.undersampling & UNDERSAMPLING_ITERATION_MASK;

  const uint32_t undersampling_scale = 1 << undersampling_stage;

  const uint32_t undersampling_width  = (device.settings.window_width + (1 << undersampling_stage) - 1) >> undersampling_stage;
  const uint32_t undersampling_height = (device.settings.window_height + (1 << undersampling_stage) - 1) >> undersampling_stage;

  const uint32_t amount = undersampling_width * undersampling_height;

  const uint32_t window_offset_x = (device.settings.window_x >> undersampling_stage) << undersampling_stage;
  const uint32_t window_offset_y = (device.settings.window_y >> undersampling_stage) << undersampling_stage;

  const uint32_t num_threads = NUM_THREADS;
  const uint32_t capacity    = device.config.num_tasks_per_thread;
  const uint32_t task_end    = amount > THREAD_ID ? amount - THREAD_ID : 0;
  uint32_t free_results      = (UINT32_MAX >> (32 - capacity)) & ~queue.occupied_results;

  for (; queue.next_task < task_end && task_count < capacity && free_results != 0;
       queue.next_task += min(num_threads, task_end - queue.next_task)) {
    HANDLE_DEVICE_ABORT();

    const uint32_t pixel_id = queue.next_task + THREAD_ID;
    uint16_t y              = (uint16_t) (pixel_id / undersampling_width);
    uint16_t x              = (uint16_t) (pixel_id - y * undersampling_width);

    if (undersampling_scale > 1) {
      x *= undersampling_scale;
      y *= undersampling_scale;

      x += (undersampling_iteration & 0b01) ? 0 : undersampling_scale >> 1;
      y += (undersampling_iteration & 0b10) ? 0 : undersampling_scale >> 1;
    }

    x += window_offset_x;
    y += window_offset_y;

    if (x >= device.settings.width || y >= device.settings.height)
      continue;

    if (x < device.settings.window_x || x >= device.settings.window_x + device.settings.window_width)
      continue;

    if (y < device.settings.window_y || y >= device.settings.window_y + device.settings.window_height)
      continue;

    ////////////////////////////////////////////////////////////////////
    // Sample ID
    ////////////////////////////////////////////////////////////////////

    const uint32_t sample_id = adapative_sampling_get_sample_offset<true>(x, y);

    // Skip rays that are beyond the valid sample range. They would just be duplicates of already computed samples.
    if (sample_id >= MAX_NUM_GLOBAL_SAMPLES)
      continue;

    DeviceTask task;
    task.path_id = path_id_get(x, y, sample_id);

    CameraSampleResult camera_result = camera_sample(task.path_id);

    const bool ray_is_valid = color_any(camera_result.weight);

    // Skip rays that haven't managed to leave the camera. During the first sample we need to write out a 0 result though.
    if (sample_id != 0 && ray_is_valid == false)
      continue;

    const uint32_t thread_result_id         = __ffs(free_results) - 1;
    const uint32_t task_result_base_address = task_get_base_address<DeviceTaskResult>(thread_result_id, TASK_STATE_BUFFER_INDEX_RESULT);
    free_results &= free_results - 1;
    queue.occupied_results |= 1u << thread_result_id;
    device.ptrs.task_result_live[task_result_base_address] = 0;

    ////////////////////////////////////////////////////////////////////
    // Task Result
    ////////////////////////////////////////////////////////////////////

    const uint32_t index = path_id_get_pixel_index(task.path_id);

    DeviceTaskResult result;

    result.color = splat_color(0.0f);
    result.index = index;

    task_result_store(task_result_base_address, result);

    // We have written out a 0 result, we can now safely skip this ray if it is not valid.
    if (ray_is_valid == false)
      continue;

    const uint32_t thread_task_id = task_count++;

    ////////////////////////////////////////////////////////////////////
    // Task
    ////////////////////////////////////////////////////////////////////

    task.origin = camera_result.origin;
    task.ray    = camera_result.ray;

    const float ambient_ior = bsdf_refraction_index_ambient(task.origin, task.ray);

    const uint32_t task_base_address = task_get_base_address(thread_task_id, TASK_STATE_BUFFER_INDEX_PRESORT);

    task_store(task_base_address, task);

    ////////////////////////////////////////////////////////////////////
    // Task Trace Result
    ////////////////////////////////////////////////////////////////////

    // Trace result does not need to be initialized

    ////////////////////////////////////////////////////////////////////
    // Task Throughput
    ////////////////////////////////////////////////////////////////////

    DeviceTaskThroughput throughput;

    throughput.record        = record_pack(camera_result.weight);
    throughput.results_index = task_result_base_address;
    throughput.flags         = STATE_FLAG_DELTA_PATH | STATE_FLAG_CAMERA_DIRECTION
                               | ((device.settings.first_hit_split_count_minus_one != 0) ? STATE_FLAG_SPLIT_ALLOWED : 0u);

    task_throughput_store(task_base_address, throughput);

    ////////////////////////////////////////////////////////////////////
    // Task Medium Stack
    ////////////////////////////////////////////////////////////////////

    DeviceTaskMediumStack medium = {};

    medium_stack_ior_modify(medium, ambient_ior, true);

    if (device.fog.active) {
      medium_stack_volume_modify(medium, VOLUME_TYPE_FOG, true);
    }

    if (device.ocean.active) {
      const bool camera_is_underwater = ocean_is_underwater(task.origin);

      if (camera_is_underwater)
        medium_stack_volume_modify(medium, VOLUME_TYPE_OCEAN, true);
    }

    task_medium_store(task_base_address, medium);
  }

  if (queue.next_task == task_end)
    queue.next_task = UINT32_MAX;

  device.ptrs.trace_counts[THREAD_ID] = task_count;
  device.ptrs.task_queues[THREAD_ID]  = queue;
}

LUMINARY_KERNEL void tasks_create_adaptive_sampling() {
  HANDLE_DEVICE_ABORT();

  DeviceTaskQueue queue = device.ptrs.task_queues[THREAD_ID];
  if (queue.next_task == UINT32_MAX || queue.pending_splits != 0)
    return;

  uint32_t task_count = device.ptrs.trace_counts[THREAD_ID];

  const uint32_t adaptive_sampling_width =
    (device.settings.window_width + (1u << ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG) - 1) >> ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG;

  const uint32_t num_threads       = NUM_THREADS;
  const uint32_t capacity          = device.config.num_tasks_per_thread;
  const uint32_t tasks_per_tile    = capacity * num_threads;
  const uint32_t tasks_per_subtile = (tasks_per_tile + WARP_SIZE - 1) >> WARP_SIZE_LOG;
  const uint32_t amount            = device.state.sample_allocation.upper_bound_tasks_per_sample;
  const uint32_t task_end          = amount > THREAD_ID ? amount - THREAD_ID : 0;
  uint32_t free_results            = (UINT32_MAX >> (32 - capacity)) & ~queue.occupied_results;

  for (; queue.next_task < task_end && task_count < capacity && free_results != 0;
       queue.next_task += min(num_threads, task_end - queue.next_task)) {
    HANDLE_DEVICE_ABORT();

    const uint32_t task_id = queue.next_task + THREAD_ID;
    ////////////////////////////////////////////////////////////////////
    // Adaptive Sampling Block
    ////////////////////////////////////////////////////////////////////
    const uint32_t subtile_id = task_id / tasks_per_subtile;

    const uint32_t adaptive_sampling_block_start = (subtile_id > 0) ? device.ptrs.adaptive_sampling_subtile_block_index[subtile_id - 1] : 0;
    const uint32_t adaptive_sampling_block_end   = device.ptrs.adaptive_sampling_subtile_block_index[subtile_id];

    uint32_t task_base_id;
    const uint32_t adaptive_sampling_block =
      adaptive_sampling_find_block(task_id, adaptive_sampling_block_start, adaptive_sampling_block_end, task_base_id);

    const uint32_t local_task_id = task_id - task_base_id;

    const uint32_t stage_sample_counts = device.ptrs.stage_sample_counts[adaptive_sampling_block];
    const uint32_t tasks_per_pixel =
      adaptive_sampling_get_stage_sample_count(stage_sample_counts, device.state.sample_allocation.stage_id - 1);

    const uint32_t local_pixel_id  = local_task_id / tasks_per_pixel;
    const uint32_t local_sample_id = local_task_id % tasks_per_pixel;

    const uint32_t local_x = local_pixel_id & ADAPTIVE_SAMPLING_BLOCK_SIZE_MASK;
    const uint32_t local_y = local_pixel_id >> ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG;

    const uint32_t block_y = adaptive_sampling_block / adaptive_sampling_width;
    const uint32_t block_x = adaptive_sampling_block - block_y * adaptive_sampling_width;

    uint16_t x = (uint16_t) ((block_x << ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG) + local_x);
    uint16_t y = (uint16_t) ((block_y << ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG) + local_y);

    x += device.settings.window_x;
    y += device.settings.window_y;

    if (x >= device.settings.width || y >= device.settings.height)
      continue;

    if (x < device.settings.window_x || x >= device.settings.window_x + device.settings.window_width)
      continue;

    if (y < device.settings.window_y || y >= device.settings.window_y + device.settings.window_height)
      continue;

    ////////////////////////////////////////////////////////////////////
    // Sample ID
    ////////////////////////////////////////////////////////////////////

    const uint32_t sample_id = adapative_sampling_get_sample_offset<false>(x, y) + local_sample_id;

    // Skip rays that are beyond the valid sample range. They would just be duplicates of already computed samples.
    if (sample_id >= MAX_NUM_GLOBAL_SAMPLES)
      continue;

    DeviceTask task;
    task.path_id = path_id_get(x, y, sample_id);

    CameraSampleResult camera_result = camera_sample(task.path_id);

    const bool ray_is_valid = color_any(camera_result.weight);

    // Skip rays that haven't managed to leave the camera. During the first sample we need to write out a 0 result though.
    if (sample_id != 0 && ray_is_valid == false)
      continue;

    const uint32_t thread_result_id         = __ffs(free_results) - 1;
    const uint32_t task_result_base_address = task_get_base_address<DeviceTaskResult>(thread_result_id, TASK_STATE_BUFFER_INDEX_RESULT);
    free_results &= free_results - 1;
    queue.occupied_results |= 1u << thread_result_id;
    device.ptrs.task_result_live[task_result_base_address] = 0;

    ////////////////////////////////////////////////////////////////////
    // Task Result
    ////////////////////////////////////////////////////////////////////

    const uint32_t index = path_id_get_pixel_index(task.path_id);

    DeviceTaskResult result;

    result.color = splat_color(0.0f);
    result.index = index;

    task_result_store(task_result_base_address, result);

    // We have written out a 0 result, we can now safely skip this ray if it is not valid.
    if (ray_is_valid == false)
      continue;

    const uint32_t thread_task_id = task_count++;

    ////////////////////////////////////////////////////////////////////
    // Task
    ////////////////////////////////////////////////////////////////////

    task.origin = camera_result.origin;
    task.ray    = camera_result.ray;

    const float ambient_ior = bsdf_refraction_index_ambient(task.origin, task.ray);

    const uint32_t task_base_address = task_get_base_address(thread_task_id, TASK_STATE_BUFFER_INDEX_PRESORT);

    task_store(task_base_address, task);

    ////////////////////////////////////////////////////////////////////
    // Task Trace Result
    ////////////////////////////////////////////////////////////////////

    // Trace result does not need to be initialized

    ////////////////////////////////////////////////////////////////////
    // Task Throughput
    ////////////////////////////////////////////////////////////////////

    DeviceTaskThroughput throughput;

    throughput.record        = record_pack(camera_result.weight);
    throughput.results_index = task_result_base_address;
    throughput.flags         = STATE_FLAG_DELTA_PATH | STATE_FLAG_CAMERA_DIRECTION
                               | ((device.settings.first_hit_split_count_minus_one != 0) ? STATE_FLAG_SPLIT_ALLOWED : 0u);

    task_throughput_store(task_base_address, throughput);

    ////////////////////////////////////////////////////////////////////
    // Task Medium Stack
    ////////////////////////////////////////////////////////////////////

    DeviceTaskMediumStack medium = {};

    medium_stack_ior_modify(medium, ambient_ior, true);

    if (device.fog.active) {
      medium_stack_volume_modify(medium, VOLUME_TYPE_FOG, true);
    }

    if (device.ocean.active) {
      const bool camera_is_underwater = ocean_is_underwater(task.origin);

      if (camera_is_underwater)
        medium_stack_volume_modify(medium, VOLUME_TYPE_OCEAN, true);
    }

    task_medium_store(task_base_address, medium);
  }

  if (queue.next_task == task_end)
    queue.next_task = UINT32_MAX;

  device.ptrs.trace_counts[THREAD_ID] = task_count;
  device.ptrs.task_queues[THREAD_ID]  = queue;
}

LUMINARY_KERNEL void tasks_create_error_threshold(const KernelArgsTasksCreateErrorThreshold args) {
  HANDLE_DEVICE_ABORT();

  DeviceTaskQueue queue = device.ptrs.task_queues[THREAD_ID];
  if (queue.next_task == UINT32_MAX || queue.pending_splits != 0)
    return;

  uint32_t task_count = device.ptrs.trace_counts[THREAD_ID];

  const uint32_t num_threads       = NUM_THREADS;
  const uint32_t capacity          = device.config.num_tasks_per_thread;
  const uint32_t tasks_per_tile    = capacity * num_threads;
  const uint32_t tasks_per_subtile = (tasks_per_tile + WARP_SIZE - 1) >> WARP_SIZE_LOG;
  const uint32_t amount            = args.total_tasks;
  const uint32_t task_end          = amount > THREAD_ID ? amount - THREAD_ID : 0;
  uint32_t free_results            = (UINT32_MAX >> (32 - capacity)) & ~queue.occupied_results;

  for (; queue.next_task < task_end && task_count < capacity && free_results != 0;
       queue.next_task += min(num_threads, task_end - queue.next_task)) {
    HANDLE_DEVICE_ABORT();

    const uint32_t task_id    = queue.next_task + THREAD_ID;
    const uint32_t subtile_id = task_id / tasks_per_subtile;

    const uint32_t block_search_start = (subtile_id > 0) ? device.ptrs.adaptive_sampling_subtile_block_index[subtile_id - 1] : 0;
    const uint32_t block_search_end   = min(device.ptrs.adaptive_sampling_subtile_block_index[subtile_id], args.slot_count - 1);

    uint32_t task_base_id;
    const uint32_t slot = adaptive_sampling_find_block(task_id, block_search_start, block_search_end, task_base_id);

    const uint32_t local_task_id   = task_id - task_base_id;
    const uint32_t global_block    = __ldg(device.ptrs.adaptive_sampling_slot_block_ids + slot);
    const uint32_t tasks_per_pixel = __ldg(device.ptrs.adaptive_sampling_chunk_block_sample_counts + slot);
    const uint32_t sample_offset   = __ldg(device.ptrs.adaptive_sampling_chunk_block_sample_offsets + slot);

    if (global_block == UINT32_MAX || tasks_per_pixel == 0)
      continue;

    const uint32_t local_pixel_id  = local_task_id / tasks_per_pixel;
    const uint32_t local_sample_id = local_task_id - local_pixel_id * tasks_per_pixel;

    const uint32_t local_x = local_pixel_id & ADAPTIVE_SAMPLING_BLOCK_SIZE_MASK;
    const uint32_t local_y = local_pixel_id >> ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG;

    const uint32_t block_y = global_block / args.block_grid_width;
    const uint32_t block_x = global_block - block_y * args.block_grid_width;

    const uint16_t x = (uint16_t) ((block_x << ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG) + local_x + device.settings.window_x);
    const uint16_t y = (uint16_t) ((block_y << ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG) + local_y + device.settings.window_y);

    if (x >= device.settings.width || y >= device.settings.height)
      continue;

    if (x < device.settings.window_x || x >= device.settings.window_x + device.settings.window_width)
      continue;

    if (y < device.settings.window_y || y >= device.settings.window_y + device.settings.window_height)
      continue;

    const uint32_t pixel_index = x + y * device.settings.width;
    const uint32_t sample_id   = sample_offset + local_sample_id;

    if (sample_id >= MAX_NUM_GLOBAL_SAMPLES)
      continue;

    DeviceTask task;
    task.path_id = path_id_get(x, y, sample_id);

    CameraSampleResult camera_result = camera_sample(task.path_id);

    const bool ray_is_valid = color_any(camera_result.weight);

    // Skip rays that haven't managed to leave the camera. During the first sample we need to write out a 0 result though.
    if (sample_id != 0 && ray_is_valid == false)
      continue;

    const uint32_t thread_result_id         = __ffs(free_results) - 1;
    const uint32_t task_result_base_address = task_get_base_address<DeviceTaskResult>(thread_result_id, TASK_STATE_BUFFER_INDEX_RESULT);
    free_results &= free_results - 1;
    queue.occupied_results |= 1u << thread_result_id;
    device.ptrs.task_result_live[task_result_base_address] = 0;

    DeviceTaskResult result;
    result.color = splat_color(0.0f);
    result.index = pixel_index;

    task_result_store(task_result_base_address, result);

    if (ray_is_valid == false)
      continue;

    const uint32_t thread_task_id = task_count++;

    task.origin = camera_result.origin;
    task.ray    = camera_result.ray;

    const float ambient_ior = bsdf_refraction_index_ambient(task.origin, task.ray);

    const uint32_t task_base_address = task_get_base_address(thread_task_id, TASK_STATE_BUFFER_INDEX_PRESORT);

    task_store(task_base_address, task);

    DeviceTaskThroughput throughput;
    throughput.record        = record_pack(camera_result.weight);
    throughput.results_index = task_result_base_address;
    throughput.flags         = STATE_FLAG_DELTA_PATH | STATE_FLAG_CAMERA_DIRECTION
                               | ((device.settings.first_hit_split_count_minus_one != 0) ? STATE_FLAG_SPLIT_ALLOWED : 0u);

    task_throughput_store(task_base_address, throughput);

    DeviceTaskMediumStack medium = {};
    medium_stack_ior_modify(medium, ambient_ior, true);

    if (device.fog.active) {
      medium_stack_volume_modify(medium, VOLUME_TYPE_FOG, true);
    }

    if (device.ocean.active) {
      const bool camera_is_underwater = ocean_is_underwater(task.origin);

      if (camera_is_underwater)
        medium_stack_volume_modify(medium, VOLUME_TYPE_OCEAN, true);
    }

    task_medium_store(task_base_address, medium);
  }

  if (queue.next_task == task_end)
    queue.next_task = UINT32_MAX;

  device.ptrs.trace_counts[THREAD_ID] = task_count;
  device.ptrs.task_queues[THREAD_ID]  = queue;
}

LUMINARY_KERNEL void sky_process_inscattering_events() {
  HANDLE_DEVICE_ABORT();

  const int task_count = device.ptrs.trace_counts[THREAD_ID];

  LUMINARY_ASSUME(task_count <= MAXIMUM_TASKS_PER_THREAD);

  for (int i = 0; i < task_count; i++) {
    HANDLE_DEVICE_ABORT();

    const uint32_t task_base_address = task_get_base_address(i, TASK_STATE_BUFFER_INDEX_PRESORT);
    DeviceTask task                  = task_load(task_base_address);
    DeviceTaskTrace trace            = task_trace_load(task_base_address);

    if (trace.handle.instance_id == HIT_TYPE_SKY || trace.handle.instance_id == HIT_TYPE_INVALID)
      continue;

    const vec3 sky_origin          = world_to_sky_transform(task.origin);
    const float inscattering_limit = world_to_sky_scale(trace.depth);

    DeviceTaskThroughput throughput = task_throughput_load(task_base_address);

    RGBF record = record_unpack(throughput.record);

    const RGBF inscattering = sky_trace_inscattering(sky_origin, task.ray, inscattering_limit, record, task.path_id);

    write_beauty_buffer(inscattering, throughput.results_index);

    throughput.record = record_pack(record);

    task_throughput_store(task_base_address, throughput);
  }
}

LUMINARY_KERNEL void tasks_sort() {
  HANDLE_DEVICE_ABORT();

  const uint32_t capacity      = device.config.num_tasks_per_thread;
  const uint32_t presort_count = __ldcs(device.ptrs.trace_counts + THREAD_ID);
  const bool has_split_tasks   = (device.ptrs.split_tasks != 0);
  uint32_t pending_splits      = has_split_tasks ? device.ptrs.task_queues[THREAD_ID].pending_splits : 0u;

  uint32_t original_thread_task_counts[SHADING_TASK_INDEX_TOTAL];

  for (uint32_t task_index = 0; task_index < SHADING_TASK_INDEX_TOTAL; task_index++) {
    original_thread_task_counts[task_index] = __ldcs(device.ptrs.task_counts + TASK_ADDRESS_OFFSET_IMPL(task_index));
  }

  // Count split branches that will be expanded directly into POSTSORT (skipping PRESORT completely).
  if (has_split_tasks && pending_splits != 0u && presort_count < capacity) {
    uint32_t count_budget = capacity - presort_count;
    for (uint32_t remaining = pending_splits; remaining != 0u && count_budget > 0u; remaining &= remaining - 1u) {
      const uint32_t result_slot    = __ffs(remaining) - 1u;
      const uint32_t result_index   = task_get_base_address<DeviceTaskResult>(result_slot, TASK_STATE_BUFFER_INDEX_RESULT);
      const uint32_t split_progress = device.ptrs.split_progress[result_index];
      const uint32_t split_base     = task_get_base_address<DeviceTaskState>(result_slot, TASK_STATE_BUFFER_INDEX_PRESORT);
      const uint32_t instance_id    = task_split_instance_id_load(split_base);
      const ShadingTaskIndex type   = shading_task_index_from_instance_id(instance_id);
      const uint32_t split_count    = split_progress >> PATH_ID_SPLIT_BITS;
      const uint32_t next_split_id  = split_progress & PATH_ID_SPLIT_MASK;
      const uint32_t branch_count   = min(count_budget, split_count - next_split_id);

      original_thread_task_counts[type] += branch_count;
      count_budget -= branch_count;
    }
  }

  uint32_t warp_counts[SHADING_TASK_INDEX_TOTAL];

  for (uint32_t task_index = 0; task_index < SHADING_TASK_INDEX_TOTAL; task_index++) {
    warp_counts[task_index] = warp_reduce_sum(original_thread_task_counts[task_index]);
  }

  uint32_t warp_offsets[SHADING_TASK_INDEX_TOTAL];

  for (uint32_t task_index = 0; task_index < SHADING_TASK_INDEX_TOTAL; task_index++) {
    warp_offsets[task_index] = (task_index > 0) ? (warp_offsets[task_index - 1] + warp_counts[task_index - 1]) : 0;
  }

  const uint32_t thread_id_in_warp = THREAD_ID & WARP_SIZE_MASK;
  if (thread_id_in_warp == 0) {
    const uint32_t warp_task_count = warp_offsets[SHADING_TASK_INDEX_TOTAL - 1] + warp_counts[SHADING_TASK_INDEX_TOTAL - 1];
    if (warp_task_count > 0)
      atomicAdd(device.ptrs.resident_task_count, warp_task_count);
  }
  uint32_t thread_shift = WARP_SIZE - 1 - thread_id_in_warp;

  uint32_t read_thread_counts[SHADING_TASK_INDEX_TOTAL];

  for (uint32_t task_index = 0; task_index < SHADING_TASK_INDEX_TOTAL; task_index++) {
    read_thread_counts[task_index]                                = (warp_counts[task_index] + thread_shift) >> WARP_SIZE_LOG;
    device.ptrs.task_counts[TASK_ADDRESS_OFFSET_IMPL(task_index)] = read_thread_counts[task_index];

    thread_shift = (thread_shift + (warp_counts[task_index] & WARP_SIZE_MASK)) & WARP_SIZE_MASK;
  }

  uint32_t read_thread_offsets[SHADING_TASK_INDEX_TOTAL];

  for (uint32_t task_index = 0; task_index < SHADING_TASK_INDEX_TOTAL; task_index++) {
    read_thread_offsets[task_index] = (task_index > 0) ? (read_thread_offsets[task_index - 1] + read_thread_counts[task_index - 1]) : 0;
    device.ptrs.task_offsets[TASK_ADDRESS_OFFSET_IMPL(task_index)] = read_thread_offsets[task_index];
  }

  const uint32_t max_warp_task_count = warp_reduce_max(presort_count);

  LUMINARY_ASSUME(max_warp_task_count <= MAXIMUM_TASKS_PER_THREAD);

  for (uint32_t task_id = 0; task_id < max_warp_task_count; task_id++) {
    HANDLE_DEVICE_ABORT();

    // Due to __ballot_sync, all threads must always keep participating; actual load/stores are predicated off.
    const bool thread_predicate = task_id < presort_count;

    DeviceTaskState state;
    ShadingTaskIndex index = SHADING_TASK_INDEX_INVALID;

    if (thread_predicate) {
      const uint32_t src_task_base_address = task_get_base_address(task_id, TASK_STATE_BUFFER_INDEX_PRESORT);

      state = task_state_load(src_task_base_address);
      index = shading_task_index_from_instance_id(state.trace_result.handle.instance_id);
      task_result_set_live(state.throughput.results_index, 0);
    }

    uint32_t dst_task_base_address;

#pragma unroll
    for (uint32_t task_index = 0; task_index < SHADING_TASK_INDEX_TOTAL; task_index++) {
      const uint32_t ballot     = __ballot_sync(0xFFFFFFFF, (index == (ShadingTaskIndex) task_index));
      const uint32_t type_count = __popc(ballot);

      if (index == (ShadingTaskIndex) task_index) {
        const uint32_t rank       = __popc(ballot & ((1u << thread_id_in_warp) - 1));
        const uint32_t dst_offset = warp_offsets[task_index] + rank;

        dst_task_base_address = task_arbitrary_warp_address(dst_offset, TASK_STATE_BUFFER_INDEX_POSTSORT);
      }

      warp_offsets[task_index] += type_count;
    }

    if (index != SHADING_TASK_INDEX_INVALID)
      task_state_store(dst_task_base_address, state);
  }

  // Directly expand pending splits from warp-striped split_tasks into POSTSORT.
  uint32_t split_replay_mask              = 0u;
  const bool thread_has_expandable_splits = has_split_tasks && pending_splits != 0u && presort_count < capacity;
  if (__any_sync(0xFFFFFFFF, thread_has_expandable_splits)) {
    uint32_t pending_remaining    = pending_splits;
    uint32_t emit_budget          = capacity - presort_count;
    uint32_t current_branch_left  = 0u;
    uint32_t current_next_split   = 0u;
    ShadingTaskIndex current_type = SHADING_TASK_INDEX_INVALID;
    DeviceTaskState current_state;

    while (true) {
      HANDLE_DEVICE_ABORT();

      if (current_branch_left == 0u && pending_remaining != 0u && emit_budget > 0u) {
        const uint32_t result_slot = __ffs(pending_remaining) - 1u;
        pending_remaining &= pending_remaining - 1u;

        const uint32_t result_index   = task_get_base_address<DeviceTaskResult>(result_slot, TASK_STATE_BUFFER_INDEX_RESULT);
        const uint32_t split_base     = task_get_base_address<DeviceTaskState>(result_slot, TASK_STATE_BUFFER_INDEX_PRESORT);
        const uint32_t split_progress = device.ptrs.split_progress[result_index];

        current_state               = task_split_state_load(split_base);
        current_type                = shading_task_index_from_instance_id(current_state.trace_result.handle.instance_id);
        const uint32_t split_count  = split_progress >> PATH_ID_SPLIT_BITS;
        current_next_split          = split_progress & PATH_ID_SPLIT_MASK;
        const uint32_t branch_count = min(emit_budget, split_count - current_next_split);
        const uint32_t branch_end   = current_next_split + branch_count;

        emit_budget -= branch_count;
        current_branch_left = branch_count;

        if (branch_end == split_count)
          pending_splits &= ~(1u << result_slot);
        else
          device.ptrs.split_progress[result_index] = (split_count << PATH_ID_SPLIT_BITS) | branch_end;
      }

      const bool active = current_branch_left > 0u;
      if (__any_sync(0xFFFFFFFF, active) == false)
        break;

      const ShadingTaskIndex index = active ? current_type : SHADING_TASK_INDEX_INVALID;
      uint32_t dst_task_base_address;

#pragma unroll
      for (uint32_t task_index = 0; task_index < SHADING_TASK_INDEX_TOTAL; task_index++) {
        const uint32_t ballot      = __ballot_sync(0xFFFFFFFF, (index == (ShadingTaskIndex) task_index));
        const uint32_t type_count  = __popc(ballot);
        const uint32_t range_start = warp_offsets[task_index];

        if (index == (ShadingTaskIndex) task_index) {
          const uint32_t rank       = __popc(ballot & ((1u << thread_id_in_warp) - 1));
          const uint32_t dst_offset = range_start + rank;

          dst_task_base_address = task_arbitrary_warp_address(dst_offset, TASK_STATE_BUFFER_INDEX_POSTSORT);
        }

        if (task_index <= SHADING_TASK_INDEX_OCEAN) {
          const uint32_t rel = (thread_id_in_warp - range_start) & WARP_SIZE_MASK;
          if (rel < type_count) {
            const uint32_t dst_slot = (range_start + rel) >> WARP_SIZE_LOG;
            split_replay_mask |= 1u << dst_slot;
          }
        }

        warp_offsets[task_index] = range_start + type_count;
      }

      if (active) {
        path_id_set_split_id(current_state.task.path_id, current_next_split);
        task_state_store(dst_task_base_address, current_state);
        current_next_split++;
        current_branch_left--;
      }
    }

    if (thread_has_expandable_splits)
      device.ptrs.task_queues[THREAD_ID].pending_splits = pending_splits;
  }

  device.ptrs.trace_counts[THREAD_ID] = 0;

  if (has_split_tasks)
    __stcs(device.ptrs.split_replay_masks + THREAD_ID, split_replay_mask);
}

LUMINARY_FUNCTION RGBF final_image_get_undersampling_sample(
  const uint16_t source_x, const uint16_t source_y, const uint32_t output_scale, const uint32_t undersampling_iteration) {
  const uint32_t offset_x = (undersampling_iteration & 0b01) ? 0 : output_scale >> 1;
  const uint32_t offset_y = (undersampling_iteration & 0b10) ? 0 : output_scale >> 1;

  const uint32_t pixel_x = min(source_x + offset_x, device.settings.width - 1);
  const uint32_t pixel_y = min(source_y + offset_y, device.settings.height - 1);

  const uint32_t index = pixel_x + pixel_y * device.settings.width;

  const float red   = __ldg(device.ptrs.frame_result[FRAME_CHANNEL_RED] + index);
  const float green = __ldg(device.ptrs.frame_result[FRAME_CHANNEL_GREEN] + index);
  const float blue  = __ldg(device.ptrs.frame_result[FRAME_CHANNEL_BLUE] + index);

  return get_color(red, green, blue);
}

LUMINARY_KERNEL void generate_final_image(const KernelArgsGenerateFinalImage args) {
  const uint32_t undersampling_stage = (args.undersampling & UNDERSAMPLING_STAGE_MASK) >> UNDERSAMPLING_STAGE_SHIFT;

  const uint32_t undersampling_output = max(undersampling_stage, device.settings.supersampling);
  const uint32_t undersampling_input  = undersampling_stage;

  const uint32_t output_scale = 1u << (undersampling_output - undersampling_input);

  const uint32_t output_width  = (device.settings.width + (1 << undersampling_output) - 1) >> undersampling_output;
  const uint32_t output_height = (device.settings.height + (1 << undersampling_output) - 1) >> undersampling_output;

  const uint32_t input_width  = (device.settings.width + (1 << undersampling_input) - 1) >> undersampling_input;
  const uint32_t input_height = (device.settings.height + (1 << undersampling_input) - 1) >> undersampling_input;

  const float aspect_ratio    = (device.camera.use_aspect_ratio_from_resolution) ? ((float) device.settings.width / device.settings.height)
                                                                                 : device.camera.sensor.aspect_ratio;
  const float sensor_height   = device.camera.sensor_diagonal_size / sqrtf(aspect_ratio * aspect_ratio + 1.0f);
  const float sensor_width    = aspect_ratio * sensor_height;
  const float pixel_width_mm  = sensor_width / input_width;
  const float pixel_height_mm = sensor_height / input_height;

  const uint32_t output_amount = output_width * output_height;

  for (uint32_t output_pixel = THREAD_ID; output_pixel < output_amount; output_pixel += blockDim.x * gridDim.x) {
    const uint16_t y = (uint16_t) (output_pixel / output_width);
    const uint16_t x = (uint16_t) (output_pixel - y * output_width);

    RGBF color = get_color(0.0f, 0.0f, 0.0f);

    const uint16_t source_x = x * output_scale;
    const uint16_t source_y = y * output_scale;

    for (uint32_t yi = 0; yi < output_scale; yi++) {
      for (uint32_t xi = 0; xi < output_scale; xi++) {
        const uint32_t pixel_x = min(source_x + xi, input_width - 1);
        const uint32_t pixel_y = min(source_y + yi, input_height - 1);

        const uint32_t index = pixel_x + pixel_y * input_width;

        const float red   = __ldg(device.ptrs.frame_result[FRAME_CHANNEL_RED] + index);
        const float green = __ldg(device.ptrs.frame_result[FRAME_CHANNEL_GREEN] + index);
        const float blue  = __ldg(device.ptrs.frame_result[FRAME_CHANNEL_BLUE] + index);

        const float film_x_mm = (0.5f - ((float) pixel_x + 0.5f) / input_width) * sensor_width;
        const float film_y_mm = (((float) pixel_y + 0.5f) / input_height - 0.5f) * sensor_height;

        RGBF pixel = get_color(red, green, blue);
        pixel      = tonemap_apply(pixel, film_x_mm, film_y_mm, pixel_width_mm, pixel_height_mm, args.tonemap_params);

        color = add_color(color, pixel);
      }
    }

    color = scale_color(color, 1.0f / (output_scale * output_scale));

    const uint32_t dst_index = x + y * output_width;

    __stcs(device.ptrs.frame_output[FRAME_CHANNEL_RED] + dst_index, color.r);
    __stcs(device.ptrs.frame_output[FRAME_CHANNEL_GREEN] + dst_index, color.g);
    __stcs(device.ptrs.frame_output[FRAME_CHANNEL_BLUE] + dst_index, color.b);
  }
}

LUMINARY_KERNEL void convert_RGBF_to_ARGB8(const KernelArgsConvertRGBFToARGB8 args) {
  uint32_t id = THREAD_ID;

  const uint32_t amount = args.width * args.height;
  const float scale_x   = (args.width > 1) ? 1.0f / (args.width - 1) : 1.0f;
  const float scale_y   = (args.height > 1) ? 1.0f / (args.height - 1) : 1.0f;

  const uint32_t undersampling_stage = (args.undersampling & UNDERSAMPLING_STAGE_MASK) >> UNDERSAMPLING_STAGE_SHIFT;

  const uint32_t undersampling_output = max(undersampling_stage, device.settings.supersampling);

  const uint32_t dst_width  = device.settings.width >> device.settings.supersampling;
  const uint32_t dst_height = device.settings.height >> device.settings.supersampling;

  const uint32_t undersampling_mem = undersampling_output - device.settings.supersampling;
  const uint32_t source_scale      = 1u << undersampling_mem;
  const uint32_t src_width         = (dst_width + source_scale - 1) / source_scale;
  const uint32_t src_height        = (dst_height + source_scale - 1) / source_scale;
  const bool scaled_output         = (args.width != dst_width) || (args.height != dst_height);

  while (id < amount) {
    const uint32_t y = id / args.width;
    const uint32_t x = id - y * args.width;

    if (device.settings.use_error_threshold != 0 && undersampling_stage == 0) {
      const uint32_t internal_x =
        scaled_output ? min((x * device.settings.width) / args.width, device.settings.width - 1) : (x << device.settings.supersampling);
      const uint32_t internal_y =
        scaled_output ? min((y * device.settings.height) / args.height, device.settings.height - 1) : (y << device.settings.supersampling);
      if (
        (internal_x - device.settings.window_x) < device.settings.window_width
        && (internal_y - device.settings.window_y) < device.settings.window_height) {
        const uint32_t block_id  = adaptive_sampling_get_block_index(internal_x, internal_y);
        const uint32_t raw_count = __ldg(device.ptrs.adaptive_sampling_block_sample_counts + block_id);
        if ((raw_count & ADAPTIVE_SAMPLING_BLOCK_CONVERGED_BIT) == 0) {
          const uint8_t color_slot = __ldg(device.ptrs.adaptive_sampling_block_device_ids + block_id);
          ARGB8 converted_pixel;
          if (color_slot != ADAPTIVE_SAMPLING_BLOCK_DEVICE_INVALID) {
            converted_pixel = adaptive_sampling_get_device_color(color_slot);
          }
          else {
            converted_pixel.a = 0xFF;
            converted_pixel.r = 0x00;
            converted_pixel.g = 0x00;
            converted_pixel.b = 0x00;
          }
          args.dst[x + y * args.width] = converted_pixel;
          id += blockDim.x * gridDim.x;
          continue;
        }
      }
    }

    if (device.settings.use_error_threshold != 0 && undersampling_stage == 0) {
      const uint32_t internal_x =
        scaled_output ? min((x * device.settings.width) / args.width, device.settings.width - 1) : (x << device.settings.supersampling);
      const uint32_t internal_y =
        scaled_output ? min((y * device.settings.height) / args.height, device.settings.height - 1) : (y << device.settings.supersampling);
      if (
        (internal_x - device.settings.window_x) < device.settings.window_width
        && (internal_y - device.settings.window_y) < device.settings.window_height) {
        const uint32_t block_id  = adaptive_sampling_get_block_index(internal_x, internal_y);
        const uint32_t raw_count = __ldg(device.ptrs.adaptive_sampling_block_sample_counts + block_id);
        if ((raw_count & ADAPTIVE_SAMPLING_BLOCK_CONVERGED_BIT) == 0) {
          const uint8_t color_slot = __ldg(device.ptrs.adaptive_sampling_block_device_ids + block_id);
          ARGB8 converted_pixel;
          if (color_slot != ADAPTIVE_SAMPLING_BLOCK_DEVICE_INVALID) {
            converted_pixel = adaptive_sampling_get_device_color(color_slot);
          }
          else {
            converted_pixel.a = 0xFF;
            converted_pixel.r = 0x00;
            converted_pixel.g = 0x00;
            converted_pixel.b = 0x00;
          }
          args.dst[x + y * args.width] = converted_pixel;
          id += blockDim.x * gridDim.x;
          continue;
        }
      }
    }

    RGBF pixel;
    if (scaled_output) {
      const float sx = x * scale_x;
      const float sy = y * scale_y;

      const float red   = post_sample_buffer_clamp(device.ptrs.frame_output[FRAME_CHANNEL_RED], sx, sy, src_width, src_height);
      const float green = post_sample_buffer_clamp(device.ptrs.frame_output[FRAME_CHANNEL_GREEN], sx, sy, src_width, src_height);
      const float blue  = post_sample_buffer_clamp(device.ptrs.frame_output[FRAME_CHANNEL_BLUE], sx, sy, src_width, src_height);

      pixel = get_color(red, green, blue);
    }
    else {
      const uint32_t src_x = min(x >> undersampling_mem, src_width - 1);
      const uint32_t src_y = min(y >> undersampling_mem, src_height - 1);

      const uint32_t src_index = src_x + src_y * src_width;

      const float red   = __ldg(device.ptrs.frame_output[FRAME_CHANNEL_RED] + src_index);
      const float green = __ldg(device.ptrs.frame_output[FRAME_CHANNEL_GREEN] + src_index);
      const float blue  = __ldg(device.ptrs.frame_output[FRAME_CHANNEL_BLUE] + src_index);

      pixel = get_color(red, green, blue);
    }

    const float dither = (device.camera.dithering) ? random_dither_mask(x, y) : 0.5f;

    pixel = color_linear_to_sRGB(pixel);

    pixel.r = fmaxf(0.0f, fminf(255.9999f, dither + 255.0f * pixel.r));
    pixel.g = fmaxf(0.0f, fminf(255.9999f, dither + 255.0f * pixel.g));
    pixel.b = fmaxf(0.0f, fminf(255.9999f, dither + 255.0f * pixel.b));

    ARGB8 converted_pixel;
    converted_pixel.a = 0xFF;
    converted_pixel.r = (uint8_t) pixel.r;
    converted_pixel.g = (uint8_t) pixel.g;
    converted_pixel.b = (uint8_t) pixel.b;

    args.dst[x + y * args.width] = converted_pixel;

    id += blockDim.x * gridDim.x;
  }
}

LUMINARY_KERNEL void convert_texture_RGBF_to_ARGB8(const KernelArgsConvertTextureRGBFToARGB8 args) {
  uint32_t id = THREAD_ID;

  const uint32_t amount = args.dst_width * args.dst_height;

  while (id < amount) {
    const uint32_t dst_y = id / args.dst_width;
    const uint32_t dst_x = id - dst_y * args.dst_width;

    const uint32_t x_begin = (uint32_t) (((uint64_t) dst_x * args.src_width) / args.dst_width);
    const uint32_t y_begin = (uint32_t) (((uint64_t) dst_y * args.src_height) / args.dst_height);
    const uint32_t x_end   = max(x_begin + 1u, (uint32_t) (((uint64_t) (dst_x + 1u) * args.src_width) / args.dst_width));
    const uint32_t y_end   = max(y_begin + 1u, (uint32_t) (((uint64_t) (dst_y + 1u) * args.src_height) / args.dst_height));

    const uint32_t stride_x = max(1u, (x_end - x_begin) / 4u);
    const uint32_t stride_y = max(1u, (y_end - y_begin) / 4u);

    RGBF sum         = splat_color(0.0f);
    uint32_t samples = 0;

    for (uint32_t sy = y_begin; sy < y_end && sy < args.src_height; sy += stride_y) {
      for (uint32_t sx = x_begin; sx < x_end && sx < args.src_width; sx += stride_x) {
        const uint32_t src_pixel_id = sx + sy * args.src_width;

        if (src_pixel_id < args.completed_pixels) {
          const float4 raw = __ldg(args.src + sx + sy * args.src_ld);

          RGBF linear = get_color(fmaxf(raw.x, 0.0f), fmaxf(raw.y, 0.0f), fmaxf(raw.z, 0.0f));

          linear = tonemap_agx(linear);

          const RGBF srgb = color_linear_to_sRGB(linear);
          sum             = add_color(sum, srgb);
        }

        samples++;
      }
    }

    const float inv_samples = (samples > 0) ? (1.0f / (float) samples) : 0.0f;

    ARGB8 converted_pixel;
    converted_pixel.a = 0xFF;
    converted_pixel.r = (uint8_t) fmaxf(0.0f, fminf(255.0f, sum.r * inv_samples * 255.0f + 0.5f));
    converted_pixel.g = (uint8_t) fmaxf(0.0f, fminf(255.0f, sum.g * inv_samples * 255.0f + 0.5f));
    converted_pixel.b = (uint8_t) fmaxf(0.0f, fminf(255.0f, sum.b * inv_samples * 255.0f + 0.5f));

    args.dst[id] = converted_pixel;

    id += blockDim.x * gridDim.x;
  }
}

LUMINARY_KERNEL void buffer_add(const KernelArgsBufferAdd args) {
  static_assert(MAX_THREADS_PER_BLOCK == 128, "This assumes this threads per blocks value.");
  uint32_t offset = THREAD_ID * 4;

  if (offset >= args.num_elements)
    return;

  if (offset + 4 > args.num_elements) {
    for (; offset < args.num_elements; offset++) {
      const float src_data = __ldcs(args.src + offset);
      float dst_data       = __ldcs(args.dst + offset);

      dst_data += src_data;

      __stwt(args.dst + offset, dst_data);
    }

    return;
  }

  const float4 src_data = __ldcs((float4*) (args.src + offset));
  float4 dst_data       = __ldcs((float4*) (args.dst + offset));

  dst_data.x += src_data.x;
  dst_data.y += src_data.y;
  dst_data.z += src_data.z;
  dst_data.w += src_data.w;

  __stwt((float4*) (args.dst + offset), dst_data);
}

LUMINARY_KERNEL void buffer_merge_error_threshold(const KernelArgsBufferMergeErrorThreshold args) {
  static_assert(MAX_THREADS_PER_BLOCK == 128, "This assumes this threads per blocks value.");
  uint32_t local_idx = THREAD_ID * 4;
  if (local_idx >= args.num_elements)
    return;

  const uint32_t pixel_idx = args.element_offset + local_idx;
  const uint32_t y         = pixel_idx / device.settings.width;
  const uint32_t x         = pixel_idx - y * device.settings.width;
  const uint32_t rel_y     = y - device.settings.window_y;
  const uint32_t rel_x     = x - device.settings.window_x;

  // Fast path: 4 consecutive pixels aligned inside a single 4x4 block and fully inside the render window.
  if (
    local_idx + 4 <= args.num_elements && rel_y < device.settings.window_height && (rel_x + 3) < device.settings.window_width
    && (rel_x & ADAPTIVE_SAMPLING_BLOCK_SIZE_MASK) == 0 && x + 3 < device.settings.width) {
    const uint32_t block_id =
      (rel_x >> ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG) + (rel_y >> ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG) * args.block_grid_width;

    if ((__ldg(args.src_block_sample_counts + block_id) & ADAPTIVE_SAMPLING_BLOCK_CONVERGED_BIT) != 0) {
      const float4 src_data = __ldcs((const float4*) (args.src + local_idx));
      __stwt((float4*) (args.dst + local_idx), src_data);
    }

    return;
  }

  const uint32_t end_idx = min(local_idx + 4, args.num_elements);
  for (; local_idx < end_idx; local_idx++) {
    const uint32_t p_idx = args.element_offset + local_idx;
    const uint32_t py    = p_idx / device.settings.width;
    const uint32_t px    = p_idx - py * device.settings.width;
    const uint32_t p_rx  = px - device.settings.window_x;
    const uint32_t p_ry  = py - device.settings.window_y;
    if (p_rx >= device.settings.window_width || p_ry >= device.settings.window_height)
      continue;

    const uint32_t block_id =
      (p_rx >> ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG) + (p_ry >> ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG) * args.block_grid_width;

    if ((__ldg(args.src_block_sample_counts + block_id) & ADAPTIVE_SAMPLING_BLOCK_CONVERGED_BIT) != 0) {
      __stwt(args.dst + local_idx, __ldcs(args.src + local_idx));
    }
  }
}

LUMINARY_KERNEL void buffer_merge_error_threshold_counts(const KernelArgsBufferMergeErrorThresholdCounts args) {
  const uint32_t block_id = THREAD_ID;
  if (block_id >= args.num_blocks)
    return;

  const uint32_t src_count = __ldcs(args.src + block_id);
  if ((src_count & ADAPTIVE_SAMPLING_BLOCK_CONVERGED_BIT) != 0) {
    __stwt(args.dst + block_id, src_count);
  }
}

#endif /* CU_KERNELS_H */
