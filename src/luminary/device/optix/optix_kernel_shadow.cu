// OptiX translation unit setup
#define OPTIX_KERNEL
//

#include "bsdf.cuh"
#include "direct_lighting.cuh"
#include "geometry_utils.cuh"
#include "math.cuh"
#include "memory.cuh"
#include "utils.cuh"

static_assert(
  SHADING_TASK_INDEX_PARTICLE == SHADING_TASK_INDEX_GEOMETRY + 1, "This assumes that particle tasks come directly after geometry tasks.");

////////////////////////////////////////////////////////////////////
// Helpers
////////////////////////////////////////////////////////////////////

LUMINARY_FUNCTION void shadow_write_contribution(const uint32_t task_base_address, const RGBF contribution) {
  if (color_any(contribution) == false)
    return;

  const DeviceTaskThroughput throughput = task_throughput_load(task_base_address);

  write_beauty_buffer(mul_color(contribution, record_unpack(throughput.record)), throughput.results_index);
}

LUMINARY_FUNCTION vec3
  shadow_compute_trace_origin(const DeviceTask& task, const DeviceTaskTrace& trace, const vec3 ray, const bool requires_ray_offset) {
  const vec3 hit_origin = add_vector(task.origin, scale_vector(task.ray, trace.depth));
  return requires_ray_offset ? apply_safe_offset(hit_origin, trace.face_normal, ray) : hit_origin;
}

LUMINARY_FUNCTION ShadowTraceTask shadow_make_abort_task(const float limit) {
  ShadowTraceTask shadow_task;
  shadow_task.trace_status = OPTIX_TRACE_STATUS_ABORT;
  shadow_task.origin       = get_vector(0.0f, 0.0f, 0.0f);
  shadow_task.ray          = get_vector(0.0f, 0.0f, 1.0f);
  shadow_task.limit        = limit;
  shadow_task.target_light = TRIANGLE_HANDLE_INVALID;
  return shadow_task;
}

////////////////////////////////////////////////////////////////////
// Shadow Geometry
////////////////////////////////////////////////////////////////////

LUMINARY_FUNCTION ShadowTraceTask
  shadow_prepare_geometry_task(const uint32_t task_base_address, const uint32_t direct_light_task_base_address) {
  ShadowTraceTask shadow_task = shadow_make_abort_task(0.0f);

  const uint32_t flags        = task_flags_load(task_base_address);
  const DeviceTaskTrace trace = task_trace_load(task_base_address);

  if (direct_lighting_geometry_is_allowed(flags, trace) == false)
    return shadow_task;

  const DeviceTaskDirectLightGeo direct_light_task = task_direct_light_geo_load(direct_light_task_base_address);

  if (direct_light_task.light_id == LIGHT_ID_INVALID)
    return shadow_task;

  const DeviceTask task          = task_load(task_base_address);
  const bool requires_ray_offset = task_requires_ray_offset(trace.handle.instance_id);

  shadow_task.trace_status = OPTIX_TRACE_STATUS_EXECUTE;
  shadow_task.origin       = shadow_compute_trace_origin(task, trace, direct_light_task.ray, requires_ray_offset);
  shadow_task.ray          = direct_light_task.ray;
  shadow_task.limit        = direct_light_task.dist;
  shadow_task.target_light = device.ptrs.light_tree_tri_handle_map[direct_light_task.light_id];

  return shadow_task;
}

LUMINARY_FUNCTION void shadow_evaluate_geometry_task(const uint32_t task_base_address, const uint32_t direct_light_task_base_address) {
  const ShadowTraceTask shadow_task = shadow_prepare_geometry_task(task_base_address, direct_light_task_base_address);
  const RGBF visibility             = shadow_evaluate(shadow_task);

  if (color_any(visibility) == false)
    return;

  const DeviceTaskDirectLightGeo direct_light_task = task_direct_light_geo_load(direct_light_task_base_address);
  shadow_write_contribution(task_base_address, mul_color(direct_light_task.light_color, visibility));
}

////////////////////////////////////////////////////////////////////
// Shadow BSDF
////////////////////////////////////////////////////////////////////

LUMINARY_FUNCTION void shadow_trace_bsdf_light(
  const uint32_t task_base_address, const uint32_t direct_light_task_base_address, uint32_t& light_id, uint32_t& num_hit_lights) {
  OptixKernelFunctionLightBSDFTracePayload payload;
  payload.random            = 0.0f;
  payload.num_hit_lights    = 0;
  payload.selected_light_id = LIGHT_ID_INVALID;

  OptixTraceStatus trace_status = OPTIX_TRACE_STATUS_ABORT;
  vec3 trace_origin             = get_vector(0.0f, 0.0f, 0.0f);
  vec3 trace_ray                = get_vector(0.0f, 0.0f, 1.0f);

  {
    const uint32_t flags        = task_flags_load(task_base_address);
    const DeviceTaskTrace trace = task_trace_load(task_base_address);

    if (direct_lighting_bsdf_is_allowed(flags, trace)) {
      const DeviceTaskDirectLightBSDF direct_light_task = task_direct_light_bsdf_load(direct_light_task_base_address);

      if (direct_light_task.sampling_probability != 0.0f) {
        const DeviceTask task          = task_load(task_base_address);
        const bool requires_ray_offset = task_requires_ray_offset(trace.handle.instance_id);

        trace_status   = OPTIX_TRACE_STATUS_EXECUTE;
        trace_origin   = shadow_compute_trace_origin(task, trace, direct_light_task.ray, requires_ray_offset);
        trace_ray      = direct_light_task.ray;
        payload.random = random_1D(RANDOM_TARGET_LIGHT_BSDF_TRACE, task.path_id);
      }
    }
  }

  optixKernelFunctionLightBSDFTrace(
    device.optix_bvh_light, trace_origin, trace_ray, 0.0f, FLT_MAX, 0.0f, OptixVisibilityMask(0xFFFF), OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
    trace_status, payload);

  light_id       = payload.selected_light_id;
  num_hit_lights = payload.num_hit_lights;
}

LUMINARY_FUNCTION ShadowTraceTask shadow_prepare_bsdf_shadow_task(
  const uint32_t task_base_address, const uint32_t direct_light_task_base_address, const uint32_t light_id, const uint32_t num_hit_lights,
  RGBF& light_color, float& dist) {
  ShadowTraceTask shadow_task = shadow_make_abort_task(FLT_MAX);
  light_color                 = splat_color(0.0f);
  dist                        = FLT_MAX;

  if (light_id == LIGHT_ID_INVALID)
    return shadow_task;

  const DeviceTask task                             = task_load(task_base_address);
  const DeviceTaskTrace trace                       = task_trace_load(task_base_address);
  const DeviceTaskDirectLightBSDF direct_light_task = task_direct_light_bsdf_load(direct_light_task_base_address);
  const bool requires_ray_offset                    = task_requires_ray_offset(trace.handle.instance_id);
  const vec3 trace_origin                           = shadow_compute_trace_origin(task, trace, direct_light_task.ray, requires_ray_offset);

  DeviceTransform trans;
  const TriangleHandle light_handle = light_tree_get_light(light_id, trans);

  uint3 light_uv_packed;
  TriangleLight triangle_light = light_triangle_sample_init(light_handle, trans, light_uv_packed);

  if (light_triangle_sample_finalize_dist_and_uvs(triangle_light, light_uv_packed, trace_origin, direct_light_task.ray, dist) == false)
    return shadow_task;

  light_color = light_get_color(triangle_light, direct_light_task.ray);

  const float mis_weight = mis_compute_weight_gi(
    trace_origin, triangle_light, light_color, dist, direct_light_task.sampling_probability, direct_light_task.light_tree_root_sum);

  light_color = scale_color(light_color, mis_weight * num_hit_lights * device.settings.geometry_emission_scale);
  light_color = mul_color(light_color, direct_light_task.weight);

  shadow_task.trace_status = OPTIX_TRACE_STATUS_EXECUTE;
  shadow_task.origin       = trace_origin;
  shadow_task.ray          = direct_light_task.ray;
  shadow_task.limit        = dist;
  shadow_task.target_light = light_handle;

  return shadow_task;
}

LUMINARY_FUNCTION void shadow_evaluate_bsdf_task(const uint32_t task_base_address, const uint32_t direct_light_task_base_address) {
  uint32_t light_id;
  uint32_t num_hit_lights;
  shadow_trace_bsdf_light(task_base_address, direct_light_task_base_address, light_id, num_hit_lights);

  RGBF light_color;
  float dist;
  const ShadowTraceTask shadow_task =
    shadow_prepare_bsdf_shadow_task(task_base_address, direct_light_task_base_address, light_id, num_hit_lights, light_color, dist);

  const RGBF visibility = shadow_evaluate(shadow_task);

  if (color_any(visibility) == false)
    return;

  light_color = mul_color(light_color, visibility);

  if (color_any(light_color) == false)
    return;

  const DeviceTask task                             = task_load(task_base_address);
  const DeviceTaskTrace trace                       = task_trace_load(task_base_address);
  const DeviceTaskMediumStack medium                = task_medium_load(task_base_address);
  const DeviceTaskDirectLightBSDF direct_light_task = task_direct_light_bsdf_load(direct_light_task_base_address);
  const vec3 hit_origin                             = add_vector(task.origin, scale_vector(task.ray, trace.depth));
  const uint16_t volume_id                          = medium_stack_volume_peek(medium, false);

  light_color = mul_color(light_color, volume_integrate_transmittance((VolumeType) volume_id, hit_origin, direct_light_task.ray, dist));

  shadow_write_contribution(task_base_address, light_color);
}

////////////////////////////////////////////////////////////////////
// Shadow Sun
////////////////////////////////////////////////////////////////////

LUMINARY_FUNCTION ShadowTraceTask shadow_prepare_sun_task(const uint32_t task_base_address, const uint32_t direct_light_task_base_address) {
  ShadowTraceTask shadow_task = shadow_make_abort_task(FLT_MAX);

  const DeviceTask task       = task_load(task_base_address);
  const DeviceTaskTrace trace = task_trace_load(task_base_address);

  if (direct_lighting_sun_is_allowed(task, trace) == false)
    return shadow_task;

  const DeviceTaskDirectLightSun direct_light_task = task_direct_light_sun_load(direct_light_task_base_address);
  const bool sample_is_valid                       = (direct_light_task.light_color.x != 0 || direct_light_task.light_color.y != 0);

  if (sample_is_valid == false)
    return shadow_task;

  const DeviceTaskMediumStack medium = task_medium_load(task_base_address);
  const vec3 ray                     = ray_unpack(direct_light_task.ray);
  const vec3 hit_origin              = add_vector(task.origin, scale_vector(task.ray, trace.depth));

  float limit                 = FLT_MAX;
  const uint16_t volume_id    = medium_stack_volume_peek(medium, false);
  const bool is_caustics_path = volume_id == VOLUME_TYPE_OCEAN && trace.handle.instance_id != HIT_TYPE_OCEAN;

  if (is_caustics_path && ray.y > 0.0f) {
    const float dist = (device.ocean.height - hit_origin.y) / ray.y;
    limit            = (dist > 0.0f) ? dist : FLT_MAX;
  }

  const bool requires_ray_offset = task_requires_ray_offset(trace.handle.instance_id);

  shadow_task.trace_status = OPTIX_TRACE_STATUS_EXECUTE;
  shadow_task.origin       = requires_ray_offset ? apply_safe_offset(hit_origin, trace.face_normal, ray) : hit_origin;
  shadow_task.ray          = ray;
  shadow_task.limit        = limit;

  return shadow_task;
}

LUMINARY_FUNCTION void shadow_prepare_sun_caustics_task(
  const uint32_t task_base_address, const uint32_t direct_light_task_base_address, const RGBF visibility, ShadowTraceTask& shadow_task,
  RGBF& light_color) {
  if (color_any(visibility) == false) {
    shadow_task.trace_status = OPTIX_TRACE_STATUS_OPTIONAL_UNUSED;
    light_color              = splat_color(0.0f);
    return;
  }

  const DeviceTaskDirectLightSun direct_light_task = task_direct_light_sun_load(direct_light_task_base_address);
  light_color                                      = mul_color(record_unpack(direct_light_task.light_color), visibility);

  const DeviceTask task              = task_load(task_base_address);
  const DeviceTaskTrace trace        = task_trace_load(task_base_address);
  const DeviceTaskMediumStack medium = task_medium_load(task_base_address);
  const uint16_t volume_id           = medium_stack_volume_peek(medium, false);
  const bool is_caustics_path        = volume_id == VOLUME_TYPE_OCEAN && trace.handle.instance_id != HIT_TYPE_OCEAN;

  if ((is_caustics_path && shadow_task.limit != FLT_MAX) == false) {
    shadow_task.trace_status = OPTIX_TRACE_STATUS_OPTIONAL_UNUSED;
    return;
  }

  const uint32_t flags  = task_flags_load(task_base_address);
  const vec3 ray        = ray_unpack(direct_light_task.ray);
  const vec3 hit_origin = add_vector(task.origin, scale_vector(task.ray, trace.depth));
  const vec3 ocean_pos  = add_vector(hit_origin, scale_vector(ray, shadow_task.limit));

  const bool fast_path = caustics_is_fast_path(flags);

  const vec3 ocean_normal = fast_path ? get_vector(0.0f, -1.0f, 0.0f) : neg_vector(ocean_get_normal(ocean_pos));
  const vec3 ocean_V      = neg_vector(ray);

  bool total_reflection;
  const vec3 refraction = refract_vector(ocean_V, ocean_normal, device.ocean.refractive_index, total_reflection);

  const float fresnel = ocean_reflection_coefficient(ocean_normal, ray, refraction, device.ocean.refractive_index);
  light_color         = scale_color(light_color, 1.0f - fresnel);

  shadow_task.trace_status = total_reflection ? OPTIX_TRACE_STATUS_ABORT : OPTIX_TRACE_STATUS_EXECUTE;
  shadow_task.origin       = ocean_pos;
  shadow_task.ray          = refraction;
  shadow_task.limit        = FLT_MAX;
  shadow_task.target_light = TRIANGLE_HANDLE_INVALID;
}

LUMINARY_FUNCTION void shadow_evaluate_sun_task(const uint32_t task_base_address, const uint32_t direct_light_task_base_address) {
  ShadowTraceTask shadow_task = shadow_prepare_sun_task(task_base_address, direct_light_task_base_address);
  const RGBF visibility       = shadow_evaluate_sun(shadow_task);

  RGBF light_color;
  shadow_prepare_sun_caustics_task(task_base_address, direct_light_task_base_address, visibility, shadow_task, light_color);

  light_color = mul_color(light_color, shadow_evaluate_sun(shadow_task));

  shadow_write_contribution(task_base_address, light_color);
}

////////////////////////////////////////////////////////////////////
// Entry Point
////////////////////////////////////////////////////////////////////

extern "C" __global__ void __raygen__optix() {
  HANDLE_DEVICE_ABORT();

  const uint32_t task_count  = device.ptrs.task_counts[TASK_ADDRESS_OFFSET_GEOMETRY] + device.ptrs.task_counts[TASK_ADDRESS_OFFSET_PARTICLE]
                               + device.ptrs.task_counts[TASK_ADDRESS_OFFSET_OCEAN];
  const uint32_t task_offset = device.ptrs.task_offsets[TASK_ADDRESS_OFFSET_GEOMETRY];
  const uint32_t task_id     = TASK_ID;

  if (task_id >= task_count)
    return;

  const uint32_t task_base_address = task_get_base_address(task_offset + task_id, TASK_STATE_BUFFER_INDEX_POSTSORT);
  const uint32_t direct_light_task_base_address =
    task_get_base_address<DeviceTaskDirectLight>(task_offset + task_id, TASK_STATE_BUFFER_INDEX_DIRECT_LIGHT);

  if (device.ptrs.split_replay_masks != 0) {
    const uint32_t split_replay_mask = __ldg(device.ptrs.split_replay_masks + THREAD_ID);
    if ((split_replay_mask & (1u << task_id)) != 0)
      return;
  }

  shadow_evaluate_geometry_task(task_base_address, direct_light_task_base_address);
  shadow_evaluate_bsdf_task(task_base_address, direct_light_task_base_address);
  shadow_evaluate_sun_task(task_base_address, direct_light_task_base_address);
}
