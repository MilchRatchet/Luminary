// OptiX translation unit setup
#define OPTIX_KERNEL
//

#include "math.cuh"
#include "memory.cuh"
#include "ocean_utils.cuh"
#include "optix_include.cuh"
#include "particle_utils.cuh"
#include "utils.cuh"

// Kernels must be named __[SEMANTIC]__..., for example, __raygen__...
// This can be found under function name prefix in the programming guide

////////////////////////////////////////////////////////////////////
// GBufferMetaData
////////////////////////////////////////////////////////////////////

LUMINARY_FUNCTION void optix_write_out_gbuffer_meta(const uint32_t task_base_address) {
  if (device.state.undersampling == 0)
    return;

  const DeviceTask task = task_load(task_base_address);
  if (path_id_get_depth(task.path_id) != 0)
    return;

  const uint32_t shift = device.settings.supersampling + 1;
  const uint32_t mask  = (1 << shift) - 1;

  const ushort2 pixel = path_id_get_pixel(task.path_id);

  if ((pixel.x & mask) || (pixel.y & mask))
    return;

  const uint16_t x  = pixel.x >> shift;
  const uint16_t y  = pixel.y >> shift;
  const uint32_t ld = device.settings.width >> shift;

  uint4* const dst = (uint4*) device.ptrs.gbuffer_meta + x + y * ld;

  if ((device.state.undersampling & UNDERSAMPLING_FIRST_SAMPLE_MASK) == 0) {
    const uint32_t existing_instance_id = __ldcg(&dst->x);
    if (existing_instance_id <= HIT_TYPE_TRIANGLE_ID_LIMIT)
      return;
  }

  const float depth           = task_trace_depth_load(task_base_address);
  const TriangleHandle handle = task_trace_handle_load(task_base_address);

  uint16_t material_id = MATERIAL_ID_INVALID;
  uint32_t instance_id = HIT_TYPE_INVALID;

  if (handle.instance_id <= HIT_TYPE_TRIANGLE_ID_LIMIT) {
    const uint32_t mesh_id = mesh_id_load(handle.instance_id);

    uint16_t triangle_flags;
    material_id = material_id_and_flags_load(mesh_id, handle.tri_id, triangle_flags);
    instance_id = handle.instance_id;
  }

  vec3 rel_hit_pos = get_vector(0.0f, 0.0f, 0.0f);
  if (depth >= 0.0f && depth < FLT_MAX) {
    rel_hit_pos = scale_vector(task.ray, depth);
  }

  GBufferMetaData meta_data;

  meta_data.depth              = depth;
  meta_data.instance_id        = instance_id;
  meta_data.material_id        = material_id;
  meta_data.rel_hit_x_bfloat16 = bfloat_pack(rel_hit_pos.x);
  meta_data.rel_hit_y_bfloat16 = bfloat_pack(rel_hit_pos.y);
  meta_data.rel_hit_z_bfloat16 = bfloat_pack(rel_hit_pos.z);

  uint4 data;
  data.x = meta_data.instance_id;
  data.y = __float_as_uint(meta_data.depth);
  data.z = (((uint32_t) meta_data.rel_hit_y_bfloat16) << 16) | (meta_data.rel_hit_x_bfloat16);
  data.w = (((uint32_t) meta_data.material_id) << 16) | (meta_data.rel_hit_z_bfloat16);

  __stwt(dst, data);
}

////////////////////////////////////////////////////////////////////
// Raytracing passes
////////////////////////////////////////////////////////////////////

LUMINARY_FUNCTION void optix_raytrace_geometry(const uint32_t task_base_address) {
  const DeviceTask task = task_load(task_base_address);

  OptixKernelFunctionGeometryTracePayload payload;
  payload.depth = FLT_MAX;

  optixKernelFunctionGeometryTrace(
    device.optix_bvh, task.origin, task.ray, 0.0f, FLT_MAX, 0.0f, OptixVisibilityMask(0xFFFF), OPTIX_RAY_FLAG_NONE,
    OPTIX_TRACE_STATUS_EXECUTE, payload);

  // Not hitting anything is always a sky hit, so force that here.
  const TriangleHandle handle = (payload.depth != FLT_MAX) ? payload.handle : triangle_handle_get(HIT_TYPE_SKY, 0);

  task_trace_handle_store(task_base_address, handle);
  task_trace_depth_store(task_base_address, payload.depth);
}

LUMINARY_FUNCTION void optix_raytrace_particles(const uint32_t task_base_address) {
  const DeviceTask task = task_load(task_base_address);
  const float max_depth = task_trace_depth_load(task_base_address);

  OptixTraceStatus trace_status = OPTIX_TRACE_STATUS_EXECUTE;

  if (device.particles.active == false)
    trace_status = OPTIX_TRACE_STATUS_ABORT;

  if (trace_status == OPTIX_TRACE_STATUS_EXECUTE && path_id_get_depth(task.path_id) > 0) {
    TaskFlags flags = task_flags_load(task_base_address);

    // Particles can not be hit by non delta path due to their negligible contribution
    if ((flags & STATE_FLAG_DELTA_PATH) == 0)
      trace_status = OPTIX_TRACE_STATUS_ABORT;
  }

  const vec3 scaled_ray = scale_vector(task.ray, device.particles.inv_tile_size);
  vec3 pos              = particle_world_to_tile(task.origin, task.path_id);

  // Map our current point into the particle tiling coordinate system
  pos.x = pos.x - floorf(pos.x);
  pos.y = pos.y - floorf(pos.y);
  pos.z = pos.z - floorf(pos.z);

  OptixKernelFunctionParticleTracePayload payload;
  payload.depth       = FLT_MAX;
  payload.instance_id = HIT_TYPE_REJECT;

  optixKernelFunctionParticleTrace(
    device.optix_bvh_particles, pos, scaled_ray, 0.0f, max_depth, 0.0f, OptixVisibilityMask(0xFFFF), OPTIX_RAY_FLAG_DISABLE_ANYHIT,
    trace_status, payload);

  if (payload.instance_id == HIT_TYPE_REJECT)
    return;

  const TriangleHandle handle = triangle_handle_get(HIT_TYPE_PARTICLE, payload.instance_id);

  task_trace_handle_store(task_base_address, handle);
  task_trace_depth_store(task_base_address, payload.depth);
}

LUMINARY_FUNCTION void optix_raytrace_ocean(const uint32_t task_base_address) {
  if (device.ocean.active == false)
    return;

  const DeviceTask task   = task_load(task_base_address);
  const float ocean_depth = ocean_intersection_distance(task.origin, task.ray);

  if (ocean_depth >= task_trace_depth_load(task_base_address))
    return;

  const TriangleHandle handle = triangle_handle_get(HIT_TYPE_OCEAN, 0);

  task_trace_handle_store(task_base_address, handle);
  task_trace_depth_store(task_base_address, ocean_depth);
}

extern "C" __global__ void __raygen__optix() {
  HANDLE_DEVICE_ABORT();

  const uint16_t trace_task_count = device.ptrs.trace_counts[THREAD_ID];
  const uint16_t task_id          = TASK_ID;

  if (task_id >= trace_task_count)
    return;

  const uint32_t task_base_address = task_get_base_address(task_id, TASK_STATE_BUFFER_INDEX_PRESORT);

  optix_raytrace_geometry(task_base_address);
  optix_raytrace_particles(task_base_address);
  optix_raytrace_ocean(task_base_address);
  optix_write_out_gbuffer_meta(task_base_address);
}
