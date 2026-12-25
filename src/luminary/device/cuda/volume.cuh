#ifndef CU_VOLUME_H
#define CU_VOLUME_H

#include "math.cuh"
#include "ocean_utils.cuh"
#include "particle_utils.cuh"
#include "russian_roulette.cuh"
#include "sky_integration.cuh"
#include "utils.cuh"
#include "volume_utils.cuh"

//
// This implements a volume renderer. These volumes are homogenous and bound by a disk-box (A horizontal disk with a width in the vertical
// axis). Closed form tracking is used to solve any light interaction with such a volume. While this implementation is mostly generic, some
// details are handled simply with the constraint that Luminary only has two types of volumes, fog and ocean water. Fog does not use
// absorption and only has scalar scattering values while ocean scattering and absorption is performed using three color channels.
//

////////////////////////////////////////////////////////////////////
// Literature
////////////////////////////////////////////////////////////////////

// [FonWKH17]
// J. Fong, M. Wrenninge, C. Kulla, R. Habel, "Production Volume Rendering", SIGGRAPH 2017 Course, 2017
// https://graphics.pixar.com/library/ProductionVolumeRendering/

////////////////////////////////////////////////////////////////////
// Kernel
////////////////////////////////////////////////////////////////////

LUMINARY_KERNEL void volume_process_inscattering() {
  HANDLE_DEVICE_ABORT();

  const uint32_t task_count = device.ptrs.trace_counts[THREAD_ID];

  LUMINARY_ASSUME(task_count <= MAXIMUM_TASKS_PER_THREAD);

  for (uint32_t i = 0; i < task_count; i++) {
    HANDLE_DEVICE_ABORT();

    const uint32_t task_base_address   = task_get_base_address(i, TASK_STATE_BUFFER_INDEX_PRESORT);
    const DeviceTask task              = task_load(task_base_address);
    const DeviceTaskMediumStack medium = task_medium_load(task_base_address);

    const VolumeType volume_type = VolumeType(medium_stack_volume_peek(medium, false));

    if (volume_type == VOLUME_TYPE_NONE)
      continue;

    const VolumeDescriptor volume = volume_get_descriptor_preset(volume_type);

    const DeviceTaskTrace trace = task_trace_load(task_base_address);

    MaterialContextVolume ctx = volume_get_context(task, task_flags_load(task_base_address), volume, trace.depth);

    if (ctx.volume_type == VOLUME_TYPE_NONE)
      continue;

    ////////////////////////////////////////////////////////////////////
    // Direct Lighting Geometry
    ////////////////////////////////////////////////////////////////////

    const uint32_t task_direct_lighting_base_address =
      task_get_base_address<DeviceTaskDirectLight>(i, TASK_STATE_BUFFER_INDEX_DIRECT_LIGHT);

    if (direct_lighting_bridges_is_allowed(ctx)) {
      const DeviceTaskDirectLightBridges direct_light_bridges_task = direct_lighting_bridges_create_task(ctx, task.path_id);

      task_direct_light_bridges_store(task_direct_lighting_base_address, direct_light_bridges_task);
    }

    ////////////////////////////////////////////////////////////////////
    // Initial vertex sampling for Sun
    ////////////////////////////////////////////////////////////////////

    volume_sample_sky_dl_initial_vertex_dist(ctx, task.path_id);

    ////////////////////////////////////////////////////////////////////
    // Direct Lighting Sun
    ////////////////////////////////////////////////////////////////////

    if (direct_lighting_sun_is_allowed(ctx)) {
      const DeviceTaskDirectLightSun direct_light_sun_task = direct_lighting_sun_create_task(ctx, medium, task.path_id);

      task_direct_light_sun_store(task_direct_lighting_base_address, direct_light_sun_task);
    }
  }
}

LUMINARY_KERNEL void volume_process_events() {
  HANDLE_DEVICE_ABORT();

  if (THREAD_ID == 0) {
    device.ptrs.resident_task_count[0] = 0u;
    device.ptrs.resident_task_count[1] = 0u;
    device.ptrs.resident_task_count[2] = 0u;
  }

  const int task_count = device.ptrs.trace_counts[THREAD_ID];

  LUMINARY_ASSUME(task_count <= MAXIMUM_TASKS_PER_THREAD);

  uint16_t geometry_task_count = 0;
  uint16_t ocean_task_count    = 0;
  uint16_t volume_task_count   = 0;
  uint16_t particle_task_count = 0;
  uint16_t sky_task_count      = 0;

  for (int i = 0; i < task_count; i++) {
    HANDLE_DEVICE_ABORT();

    const uint32_t task_base_address      = task_get_base_address(i, TASK_STATE_BUFFER_INDEX_PRESORT);
    DeviceTask task                       = task_load(task_base_address);
    const DeviceTaskTrace trace           = task_trace_load(task_base_address);
    const DeviceTaskThroughput throughput = task_throughput_load(task_base_address);
    const DeviceTaskMediumStack medium    = task_medium_load(task_base_address);
    const uint32_t index                  = path_id_get_pixel_index(task.path_id);

    TriangleHandle handle = trace.handle;
    float depth           = trace.depth;

    RGBF record = record_unpack(throughput.record);

    VolumeDescriptor volume;
    volume.type = VolumeType(medium_stack_volume_peek(medium, false));

    if (volume.type != VOLUME_TYPE_NONE) {
      volume          = volume_get_descriptor_preset(volume.type);
      VolumePath path = volume_compute_path(volume, task.origin, task.ray, depth, true);

      const TaskFlags flags = throughput.flags;

      const bool skip_sky_escape = (handle.instance_id == HIT_TYPE_SKY) && (volume.type == VOLUME_TYPE_FOG)
                                   && (device.sky.mode != LUMINARY_SKY_MODE_DEFAULT) && ((flags & STATE_FLAG_VOLUME_SCATTERED) != 0);
      if (skip_sky_escape) {
        handle.instance_id = HIT_TYPE_INVALID;
      }
      bool sky_fast_path = true;
      sky_fast_path &= handle.instance_id == HIT_TYPE_SKY;
      sky_fast_path &= device.sky.mode != LUMINARY_SKY_MODE_DEFAULT;

      if (sky_fast_path) {
        RGBF sky_color = sky_color_no_compute(task.origin, task.ray, flags);
        sky_color      = mul_color(sky_color, record);
        sky_color      = mul_color(sky_color, volume_integrate_transmittance_precomputed(volume, path.length));

        write_beauty_buffer(sky_color, throughput.results_index);

        handle.instance_id = HIT_TYPE_INVALID;
      }

      float volume_intersection_probability = 1.0f;

      // Geometry hits can cause bright highlights that are still visible through thick dense volume,
      // we bound the intersection probability to bound the variance in this case while avoiding
      // wasting half of all camera rays on occluded geometry in optically thick fog.
      if (((flags & STATE_FLAG_DELTA_PATH) != 0) && (handle.instance_id != HIT_TYPE_PARTICLE)) {
        const float miss_prob           = volume_sample_intersection_miss_probability(volume, path.length);
        volume_intersection_probability = clampf(1.0f - miss_prob, 0.5f, 0.9f);
      }

      // Turn off multiscattering for ocean volume
      if (volume.type == VOLUME_TYPE_OCEAN && device.ocean.multiscattering == false && (flags & STATE_FLAG_DELTA_PATH) == 0) {
        volume_intersection_probability = 0.0f;
      }

      const float2 randoms = random_2D(RANDOM_TARGET_VOLUME_INTERSECTION, task.path_id);

      bool sampled_volume_intersection = false;

      float pdf = 1.0f;
      if (randoms.y < volume_intersection_probability) {
        const float volume_dist = volume_sample_intersection(volume, path.start, path.length, randoms.x);

        if (volume_dist < depth) {
          const float sample_pdf = volume_sample_intersection_pdf(volume, path.start, volume_dist);

          depth              = volume_dist;
          handle.instance_id = VOLUME_ID_TO_HIT_ID(volume.type);
          handle.tri_id      = 0;

          record = mul_color(record, volume.scattering);

          pdf *= volume_intersection_probability;
          pdf *= sample_pdf;

          sampled_volume_intersection = true;

          path.length = depth - path.start;
        }
      }

      if (sampled_volume_intersection == false && sky_fast_path == false) {
        const float miss_probability = volume_sample_intersection_miss_probability(volume, path.length);

        pdf *= (1.0f - volume_intersection_probability) + volume_intersection_probability * miss_probability;
      }

      record = mul_color(record, volume_integrate_transmittance_precomputed(volume, path.length));
      record = (pdf > 0.0f) ? scale_color(record, 1.0f / pdf) : splat_color(0.0f);

      task_trace_handle_store(task_base_address, handle);
      task_trace_depth_store(task_base_address, depth);
      task_throughput_record_store(task_base_address, record_pack(record));
    }

    ////////////////////////////////////////////////////////////////////
    // Increment counts
    ////////////////////////////////////////////////////////////////////

    if (handle.instance_id == HIT_TYPE_SKY) {
      sky_task_count++;
    }
    else if (handle.instance_id == HIT_TYPE_OCEAN) {
      ocean_task_count++;
    }
    else if (VOLUME_HIT_ID_CHECK(handle.instance_id)) {
      volume_task_count++;
    }
    else if (handle.instance_id == HIT_TYPE_PARTICLE) {
      particle_task_count++;
    }
    else if (handle.instance_id <= HIT_TYPE_TRIANGLE_ID_LIMIT) {
      geometry_task_count++;
    }
  }

  device.ptrs.task_counts[TASK_ADDRESS_OFFSET_GEOMETRY] = geometry_task_count;
  device.ptrs.task_counts[TASK_ADDRESS_OFFSET_OCEAN]    = ocean_task_count;
  device.ptrs.task_counts[TASK_ADDRESS_OFFSET_VOLUME]   = volume_task_count;
  device.ptrs.task_counts[TASK_ADDRESS_OFFSET_PARTICLE] = particle_task_count;
  device.ptrs.task_counts[TASK_ADDRESS_OFFSET_SKY]      = sky_task_count;
}

LUMINARY_KERNEL void volume_process_tasks() {
  HANDLE_DEVICE_ABORT();

  const int task_count  = device.ptrs.task_counts[TASK_ADDRESS_OFFSET_VOLUME];
  const int task_offset = device.ptrs.task_offsets[TASK_ADDRESS_OFFSET_VOLUME];
  int trace_count       = device.ptrs.trace_counts[THREAD_ID];

  LUMINARY_ASSUME(task_count <= MAXIMUM_TASKS_PER_THREAD);

  for (int i = 0; i < task_count; i++) {
    HANDLE_DEVICE_ABORT();

    const uint32_t task_base_address   = task_get_base_address(task_offset + i, TASK_STATE_BUFFER_INDEX_POSTSORT);
    DeviceTask task                    = task_load(task_base_address);
    const DeviceTaskTrace trace        = task_trace_load(task_base_address);
    DeviceTaskThroughput throughput    = task_throughput_load(task_base_address);
    const TaskFlags flags              = throughput.flags;
    const DeviceTaskMediumStack medium = task_medium_load(task_base_address);

    if (path_id_get_depth(task.path_id) >= device.state.max_depth)
      continue;

    const bool split_allowed = device.settings.first_hit_split_count_minus_one != 0 && (flags & STATE_FLAG_SPLIT_ALLOWED) != 0;
    if (split_allowed && path_id_get_split_id(task.path_id) == 0) {
      task_split_enqueue(task, trace, throughput, medium, device.settings.first_hit_split_count_minus_one + 1);
    }

    task.origin = add_vector(task.origin, scale_vector(task.ray, trace.depth));

    const VolumeType volume_type  = (VolumeType) medium_stack_volume_peek(medium, false);
    const VolumeDescriptor volume = volume_get_descriptor_preset(volume_type);

    MaterialContextVolume ctx = volume_get_context(task, flags, volume, 0.0f);

    const BSDFSampleInfo<MATERIAL_VOLUME> bounce_info = bsdf_sample<MaterialContextVolume::RANDOM_GI>(ctx, task.path_id);
    const vec3 bounce_dir                             = bounce_info.ray;

    uint32_t new_state = flags;

    new_state &= ~STATE_FLAG_DELTA_PATH;
    new_state &= ~STATE_FLAG_CAMERA_DIRECTION;
    new_state &= ~STATE_FLAG_SPLIT_ALLOWED;

    new_state |= STATE_FLAG_VOLUME_SCATTERED;

    RGBF bounce_record = record_unpack(throughput.record);
    if (russian_roulette_apply(task.path_id, flags, bounce_record) == false)
      continue;

    const float bounce_scale = path_id_get_bounce_scale(flags);
    if (bounce_scale < 1.0f)
      bounce_record = scale_color(bounce_record, bounce_scale);

    const uint32_t dst_task_base_address = task_get_base_address(trace_count++, TASK_STATE_BUFFER_INDEX_PRESORT);

    DeviceTask bounce_task;
    bounce_task.origin  = ctx.position;
    bounce_task.ray     = bounce_dir;
    bounce_task.path_id = task.path_id;
    path_id_increment_depth(bounce_task.path_id);

    task_store(dst_task_base_address, bounce_task);
    DeviceTaskThroughput bounce_throughput = throughput;
    bounce_throughput.flags                = new_state;
    bounce_throughput.record               = record_pack(bounce_record);
    task_throughput_store(dst_task_base_address, bounce_throughput);
    task_medium_store(dst_task_base_address, medium);
    task_result_set_live(throughput.results_index, 1);
  }

  device.ptrs.trace_counts[THREAD_ID] = trace_count;
}

#endif /* CU_VOLUME_H */
