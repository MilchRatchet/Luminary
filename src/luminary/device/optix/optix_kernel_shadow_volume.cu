// OptiX translation unit setup
#define OPTIX_KERNEL
//

#include "bsdf.cuh"
#include "direct_lighting.cuh"
#include "geometry_utils.cuh"
#include "math.cuh"
#include "medium_stack.cuh"
#include "memory.cuh"
#include "utils.cuh"

extern "C" __global__ void __raygen__optix() {
  HANDLE_DEVICE_ABORT();

  const uint32_t task_count = device.ptrs.trace_counts[THREAD_ID];
  const uint32_t task_id    = TASK_ID;

  if (task_id >= task_count)
    return;

  const uint32_t task_base_address   = task_get_base_address(task_id, TASK_STATE_BUFFER_INDEX_PRESORT);
  DeviceTask task                    = task_load(task_base_address);
  const uint32_t flags               = task_flags_load(task_base_address);
  DeviceTaskTrace trace              = task_trace_load(task_base_address);
  const DeviceTaskMediumStack medium = task_medium_load(task_base_address);

  // The trace handle contains the actual handle of the ray's end point but the direct lighting functions assume that it is
  // the handle of the starting point so we must invalidate it.
  trace.handle = TRIANGLE_HANDLE_INVALID;

  const VolumeType volume_type = (VolumeType) medium_stack_volume_peek(medium, false);

  if (volume_type == VOLUME_TYPE_NONE)
    return;

  const VolumeDescriptor volume = volume_get_descriptor_preset(volume_type);

  MaterialContextVolume ctx = volume_get_context(task, flags, volume, trace.depth);

  if (ctx.volume_type == VOLUME_TYPE_NONE)
    return;

  const uint32_t direct_light_task_base_address =
    task_get_base_address<DeviceTaskDirectLight>(task_id, TASK_STATE_BUFFER_INDEX_DIRECT_LIGHT);

  RGBF accumulated_light = splat_color(0.0f);

  ////////////////////////////////////////////////////////////////////
  // Shadow Geometry
  ////////////////////////////////////////////////////////////////////

  {
    const DeviceTaskDirectLightBridges direct_light_task = task_direct_light_bridges_load(direct_light_task_base_address);

    const bool is_allowed          = direct_lighting_bridges_is_allowed(ctx);
    const RGBF direct_light_result = direct_lighting_bridges_evaluate_task(ctx, direct_light_task, task.path_id, is_allowed);

    accumulated_light = add_color(accumulated_light, direct_light_result);
  }

  ////////////////////////////////////////////////////////////////////
  // Initial vertex sampling for Sun
  ////////////////////////////////////////////////////////////////////

  RGBF initial_vertex_weight;
  volume_sample_sky_dl_initial_vertex(ctx, task.path_id, initial_vertex_weight);

  task.origin = ctx.position;

  ////////////////////////////////////////////////////////////////////
  // Shadow Sun
  ////////////////////////////////////////////////////////////////////

  {
    const DeviceTaskDirectLightSun direct_light_task = task_direct_light_sun_load(direct_light_task_base_address);

    const bool is_allowed          = direct_lighting_sun_is_allowed(ctx);
    const RGBF direct_light_result = direct_lighting_sun_evaluate_task(task, flags, trace, medium, direct_light_task, is_allowed);

    accumulated_light = add_color(accumulated_light, mul_color(direct_light_result, initial_vertex_weight));
  }

  ////////////////////////////////////////////////////////////////////
  // Sky-Ambient NEE
  ////////////////////////////////////////////////////////////////////

  if (ctx.volume_type == VOLUME_TYPE_FOG && device.sky.mode != LUMINARY_SKY_MODE_DEFAULT && color_any(initial_vertex_weight)) {
    constexpr float INV_TWO_PI   = 1.0f / (2.0f * PI);
    constexpr float HEM_PROB     = 0.5f;
    const float r_choice         = random_1D(RANDOM_TARGET_VOLUME_SKY_NEE_CHOICE, task.path_id);
    const float2 r_dir           = random_2D(RANDOM_TARGET_VOLUME_SKY_NEE_DIR, task.path_id);
    const JendersieEonParams eon = jendersie_eon_phase_parameters(device.fog.droplet_diameter);

    vec3 dir_sky;
    if (r_choice < HEM_PROB) {
      const float cos_theta = r_dir.x;
      const float sin_theta = sqrtf(fmaxf(0.0f, 1.0f - cos_theta * cos_theta));
      const float phi       = 2.0f * PI * r_dir.y;
      float sin_phi, cos_phi;
      sincosf(phi, &sin_phi, &cos_phi);
      dir_sky = get_vector(sin_theta * cos_phi, cos_theta, sin_theta * sin_phi);
    }
    else {
      const float r_phase = (r_choice - HEM_PROB) * (1.0f / (1.0f - HEM_PROB));
      dir_sky             = jendersie_eon_phase_sample(neg_vector(ctx.V), device.fog.droplet_diameter, r_dir, r_phase);
    }

    const float phase_eval = jendersie_eon_phase_function(-dot_product(ctx.V, dir_sky), eon);
    const float hem_pdf    = (dir_sky.y >= 0.0f) ? INV_TWO_PI : 0.0f;
    const float mix_pdf    = HEM_PROB * hem_pdf + (1.0f - HEM_PROB) * phase_eval;

    if (mix_pdf > 0.0f) {
      ShadowTraceTask sky_task;
      sky_task.trace_status = OPTIX_TRACE_STATUS_EXECUTE;
      sky_task.origin       = task.origin;
      sky_task.ray          = dir_sky;
      sky_task.limit        = FLT_MAX;
      sky_task.target_light = TRIANGLE_HANDLE_INVALID;

      const RGBF sky_vis   = shadow_evaluate_sun(sky_task);
      const RGBF sky_color = sky_color_no_compute(task.origin, dir_sky, flags & ~STATE_FLAG_CAMERA_DIRECTION);

      const VolumePath sky_path = volume_compute_path(ctx.descriptor, task.origin, dir_sky, FLT_MAX);
      const RGBF sky_trans =
        (sky_path.start >= 0.0f) ? volume_integrate_transmittance_precomputed(ctx.descriptor, sky_path.length) : splat_color(1.0f);

      const RGBF contrib = scale_color(mul_color(sky_color, mul_color(sky_trans, sky_vis)), phase_eval / mix_pdf);
      accumulated_light  = add_color(accumulated_light, mul_color(initial_vertex_weight, contrib));
    }
  }

  ////////////////////////////////////////////////////////////////////
  // Store Result
  ////////////////////////////////////////////////////////////////////

  if (color_any(accumulated_light) == false)
    return;

  const DeviceTaskThroughput throughput = task_throughput_load(task_base_address);

  accumulated_light = mul_color(accumulated_light, record_unpack(throughput.record));

  write_beauty_buffer(accumulated_light, throughput.results_index);
}
