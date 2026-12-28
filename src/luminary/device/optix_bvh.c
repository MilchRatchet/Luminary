#include "optix_bvh.h"

#include <optix.h>
#include <optix_stubs.h>
#include <stdio.h>
#include <stdlib.h>

#include "ceb.h"
#include "device.h"
#include "device_memory.h"
#include "device_mesh_instance_manager.h"
#include "host_math.h"
#include "internal_error.h"
#include "utils.h"

static LuminaryResult _optix_bvh_compute_transform(Quaternion rotation, vec3 scale, vec3 offset, float transformation[12]) {
  // Quantize and dequantize identically to device_struct_instance_transform_convert + quaternion16_apply
  // so OptiX BVH geometry matches device-side shading positions without self-intersection artifacts.
  const float qx = (float) ((uint16_t) (((1.0f - rotation.x) * 0x7FFF) + 0.5f)) * (1.0f / 0x7FFF) - 1.0f;
  const float qy = (float) ((uint16_t) (((1.0f - rotation.y) * 0x7FFF) + 0.5f)) * (1.0f / 0x7FFF) - 1.0f;
  const float qz = (float) ((uint16_t) (((1.0f - rotation.z) * 0x7FFF) + 0.5f)) * (1.0f / 0x7FFF) - 1.0f;
  const float qw = (float) ((uint16_t) (((1.0f + rotation.w) * 0x7FFF) + 0.5f)) * (1.0f / 0x7FFF) - 1.0f;

  const float x2 = qx * qx;
  const float y2 = qy * qy;
  const float z2 = qz * qz;
  const float w2 = qw * qw;
  const float xy = qx * qy;
  const float xz = qx * qz;
  const float xw = qx * qw;
  const float yz = qy * qz;
  const float yw = qy * qw;
  const float zw = qz * qw;

  transformation[0]  = scale.x * (w2 + x2 - y2 - z2);
  transformation[1]  = scale.y * (2.0f * (xy - zw));
  transformation[2]  = scale.z * (2.0f * (xz + yw));
  transformation[3]  = offset.x;
  transformation[4]  = scale.x * (2.0f * (xy + zw));
  transformation[5]  = scale.y * (w2 - x2 + y2 - z2);
  transformation[6]  = scale.z * (2.0f * (yz - xw));
  transformation[7]  = offset.y;
  transformation[8]  = scale.x * (2.0f * (xz - yw));
  transformation[9]  = scale.y * (2.0f * (yz + xw));
  transformation[10] = scale.z * (w2 - x2 - y2 + z2);
  transformation[11] = offset.z;

  return LUMINARY_SUCCESS;
}

static LuminaryResult _optix_bvh_get_optix_instance(
  const Device* device, const MeshInstance* instance, uint32_t instance_id, const ARRAY DeviceMesh** meshes,
  OptixInstance* optix_instance) {
  __CHECK_NULL_ARGUMENT(device);
  __CHECK_NULL_ARGUMENT(instance);
  __CHECK_NULL_ARGUMENT(meshes);
  __CHECK_NULL_ARGUMENT(optix_instance);

  memset(optix_instance, 0, sizeof(OptixInstance));

  optix_instance->instanceId        = instance_id;
  optix_instance->sbtOffset         = 0;
  optix_instance->visibilityMask    = (instance->active) ? ((1u << (device->optix_properties.num_bits_instance_visibility_mask)) - 1) : 0;
  optix_instance->flags             = OPTIX_INSTANCE_FLAG_DISABLE_TRIANGLE_FACE_CULLING;
  optix_instance->traversableHandle = meshes[instance->mesh_id]->bvh->traversable;

  const Quaternion rotation = rotation_euler_angles_to_quaternion(instance->rotation);

  __FAILURE_HANDLE(_optix_bvh_compute_transform(rotation, instance->scale, instance->translation, optix_instance->transform));

  return LUMINARY_SUCCESS;
}

LuminaryResult optix_bvh_instance_cache_create(OptixBVHInstanceCache** cache) {
  __CHECK_NULL_ARGUMENT(cache);

  __FAILURE_HANDLE(host_malloc(cache, sizeof(OptixBVHInstanceCache)));
  memset(*cache, 0, sizeof(OptixBVHInstanceCache));

  __FAILURE_HANDLE(array_create(&(*cache)->scene_instances, sizeof(MeshInstance), 16));

  __FAILURE_HANDLE(device_malloc(&(*cache)->instances, 16 * sizeof(OptixInstance)));

  (*cache)->num_instances           = 0;
  (*cache)->num_instances_allocated = 16;

  return LUMINARY_SUCCESS;
}

LuminaryResult optix_bvh_instance_cache_update(
  OptixBVHInstanceCache* cache, Device* device, const ARRAY MeshInstanceProcessedUpdate* instance_updates,
  const ARRAY DeviceMesh** meshes) {
  __CHECK_NULL_ARGUMENT(cache);
  __CHECK_NULL_ARGUMENT(device);
  __CHECK_NULL_ARGUMENT(instance_updates);
  __CHECK_NULL_ARGUMENT(meshes);

  uint32_t num_updates;
  __FAILURE_HANDLE(array_get_num_elements(instance_updates, &num_updates));

  uint32_t current_scene_instances;
  __FAILURE_HANDLE(array_get_num_elements(cache->scene_instances, &current_scene_instances));

  uint32_t num_scene_instances = current_scene_instances;
  for (uint32_t update_id = 0; update_id < num_updates; update_id++) {
    const MeshInstanceProcessedUpdate* update = instance_updates + update_id;

    if (update->instance_id == 0xFFFFFFFF) {
      __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Mesh instance ID exceeds the supported range.");
    }

    num_scene_instances = max(num_scene_instances, update->instance_id + 1);
  }

  if (num_scene_instances > current_scene_instances) {
    __FAILURE_HANDLE(array_set_num_elements(&cache->scene_instances, num_scene_instances));
  }

  for (uint32_t update_id = 0; update_id < num_updates; update_id++) {
    const MeshInstanceProcessedUpdate* update   = instance_updates + update_id;
    cache->scene_instances[update->instance_id] = update->instance;
  }

  uint32_t num_meshes;
  __FAILURE_HANDLE(array_get_num_elements(meshes, &num_meshes));

  uint32_t num_active_instances = 0;
  for (uint32_t instance_id = 0; instance_id < num_scene_instances; instance_id++) {
    const MeshInstance* instance = cache->scene_instances + instance_id;

    if (instance->active == false)
      continue;

    __DEBUG_ASSERT(instance->mesh_id < num_meshes);
    __DEBUG_ASSERT(meshes[instance->mesh_id] != (DeviceMesh*) 0);
    __DEBUG_ASSERT(meshes[instance->mesh_id]->bvh != (OptixBVH*) 0);

    num_active_instances++;
  }

  if (num_active_instances > cache->num_instances_allocated) {
    cache->num_instances_allocated = num_active_instances * 2;

    DEVICE OptixInstance* new_instances;
    __FAILURE_HANDLE(device_malloc(&new_instances, sizeof(OptixInstance) * cache->num_instances_allocated));

    if (cache->num_instances > 0) {
      OptixInstance* direct_access_buffer;
      __FAILURE_HANDLE(device_staging_manager_register_direct_access(
        device->staging_manager, new_instances, 0, sizeof(OptixInstance) * cache->num_instances, (void**) &direct_access_buffer));

      __FAILURE_HANDLE(
        device_download(direct_access_buffer, cache->instances, 0, sizeof(OptixInstance) * cache->num_instances, device->stream_main));
    }

    __FAILURE_HANDLE(device_free(&cache->instances));

    cache->instances = new_instances;
  }

  if (num_active_instances > 0) {
    const uint32_t max_instances_per_upload = (uint32_t) ((1ull << 30) / sizeof(OptixInstance));
    uint32_t packed_instance_id             = 0;
    uint32_t scene_instance_id              = 0;

    while (packed_instance_id < num_active_instances) {
      const uint32_t upload_instance_count = min(max_instances_per_upload, num_active_instances - packed_instance_id);

      OptixInstance* direct_access_buffer;
      __FAILURE_HANDLE(device_staging_manager_register_direct_access(
        device->staging_manager, cache->instances, sizeof(OptixInstance) * packed_instance_id,
        sizeof(OptixInstance) * upload_instance_count, (void**) &direct_access_buffer));

      uint32_t uploaded_instance_count = 0;
      while (uploaded_instance_count < upload_instance_count) {
        const uint32_t upload_id     = scene_instance_id++;
        const MeshInstance* instance = cache->scene_instances + upload_id;

        if (instance->active == false)
          continue;

        __FAILURE_HANDLE(
          _optix_bvh_get_optix_instance(device, instance, upload_id, meshes, direct_access_buffer + uploaded_instance_count));

        uploaded_instance_count++;
      }

      packed_instance_id += upload_instance_count;
    }
  }

  cache->num_instances = num_active_instances;

  return LUMINARY_SUCCESS;
}

LuminaryResult optix_bvh_instance_cache_destroy(OptixBVHInstanceCache** cache) {
  __CHECK_NULL_ARGUMENT(cache);
  __CHECK_NULL_ARGUMENT(*cache);

  __FAILURE_HANDLE(array_destroy(&(*cache)->scene_instances));
  __FAILURE_HANDLE(device_free(&(*cache)->instances));

  __FAILURE_HANDLE(host_free(cache));

  return LUMINARY_SUCCESS;
}

LuminaryResult optix_bvh_create(OptixBVH** bvh) {
  __CHECK_NULL_ARGUMENT(bvh);

  __FAILURE_HANDLE(host_malloc(bvh, sizeof(OptixBVH)));
  memset(*bvh, 0, sizeof(OptixBVH));

  (*bvh)->allocated_mask = false;

  (*bvh)->fast_trace = false;

  return LUMINARY_SUCCESS;
}

static LuminaryResult _optix_bvh_free(OptixBVH* bvh) {
  __CHECK_NULL_ARGUMENT(bvh);

  if (bvh->allocated_mask) {
    __FAILURE_HANDLE(device_free(&bvh->bvh_data));
    bvh->allocated_mask = false;
  }

  bvh->traversable = 0;
  bvh->fast_trace  = false;

  return LUMINARY_SUCCESS;
}

LuminaryResult optix_bvh_gas_build(OptixBVH* bvh, Device* device, const DeviceMesh* mesh) {
  __CHECK_NULL_ARGUMENT(bvh);
  __CHECK_NULL_ARGUMENT(device);
  __CHECK_NULL_ARGUMENT(mesh);

  __FAILURE_HANDLE(_optix_bvh_free(bvh));

  ////////////////////////////////////////////////////////////////////
  // Setting up build input
  ////////////////////////////////////////////////////////////////////

  OptixAccelBuildOptions build_options;
  memset(&build_options, 0, sizeof(OptixAccelBuildOptions));
  build_options.operation             = OPTIX_BUILD_OPERATION_BUILD;
  build_options.motionOptions.flags   = OPTIX_MOTION_FLAG_NONE;
  build_options.motionOptions.numKeys = 1;
  build_options.buildFlags            = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;

  OptixBuildInput build_input;
  memset(&build_input, 0, sizeof(OptixBuildInput));
  build_input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;

  CUdeviceptr vertex_buffer_ptr = DEVICE_CUPTR(mesh->vertices);

  build_input.triangleArray.vertexFormat        = OPTIX_VERTEX_FORMAT_FLOAT3;
  build_input.triangleArray.vertexStrideInBytes = 16;
  build_input.triangleArray.numVertices         = mesh->triangle_count * 3;
  build_input.triangleArray.vertexBuffers       = &vertex_buffer_ptr;

  build_input.triangleArray.indexFormat        = OPTIX_INDICES_FORMAT_NONE;
  build_input.triangleArray.indexStrideInBytes = 0;
  build_input.triangleArray.numIndexTriplets   = 0;
  build_input.triangleArray.indexBuffer        = (CUdeviceptr) 0;

  unsigned int inputFlags = 0;
  inputFlags |= OPTIX_GEOMETRY_FLAG_DISABLE_TRIANGLE_FACE_CULLING;
  inputFlags |= OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;

  build_input.triangleArray.flags         = &inputFlags;
  build_input.triangleArray.numSbtRecords = 1;

  // OMMs is only available on GPUs with RT cores
  if (device->optix_properties.rtcore_version > 0 && mesh->omm)
    build_input.triangleArray.opacityMicromap = mesh->omm->optix_build_input;

  ////////////////////////////////////////////////////////////////////
  // Building BVH
  ////////////////////////////////////////////////////////////////////

  OptixAccelBufferSizes buffer_sizes;
  OPTIX_FAILURE_HANDLE(optixAccelComputeMemoryUsage(device->optix_ctx, &build_options, &build_input, 1, &buffer_sizes));

  DEVICE void* temp_buffer;
  __FAILURE_HANDLE(device_malloc(&temp_buffer, buffer_sizes.tempSizeInBytes));

  DEVICE void* output_buffer;
  __FAILURE_HANDLE(device_malloc(&output_buffer, buffer_sizes.outputSizeInBytes));

  OptixTraversableHandle traversable;

  DEVICE size_t* accel_emit_buffer;
  __FAILURE_HANDLE(device_malloc(&accel_emit_buffer, sizeof(size_t)));

  OptixAccelEmitDesc accel_emit;
  memset(&accel_emit, 0, sizeof(OptixAccelEmitDesc));

  accel_emit.result = DEVICE_CUPTR(accel_emit_buffer);
  accel_emit.type   = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;

  OPTIX_FAILURE_HANDLE(optixAccelBuild(
    device->optix_ctx, device->stream_main, &build_options, &build_input, 1, DEVICE_CUPTR(temp_buffer), buffer_sizes.tempSizeInBytes,
    DEVICE_CUPTR(output_buffer), buffer_sizes.outputSizeInBytes, &traversable, &accel_emit, 1));

  size_t compact_size;
  __FAILURE_HANDLE(device_download(&compact_size, accel_emit_buffer, 0, sizeof(size_t), device->stream_main));

  CUDA_FAILURE_HANDLE(cuStreamSynchronize(device->stream_main));

  __FAILURE_HANDLE(device_free(&accel_emit_buffer));
  __FAILURE_HANDLE(device_free(&temp_buffer));

  if (compact_size < buffer_sizes.outputSizeInBytes) {
    log_message("OptiX BVH is being compacted from size %zu to size %zu", buffer_sizes.outputSizeInBytes, compact_size);
    DEVICE void* output_buffer_compact;
    __FAILURE_HANDLE(device_malloc(&output_buffer_compact, compact_size));

    OPTIX_FAILURE_HANDLE(optixAccelCompact(
      device->optix_ctx, device->stream_main, traversable, DEVICE_CUPTR(output_buffer_compact), compact_size, &traversable));

    __FAILURE_HANDLE(device_free(&output_buffer));

    output_buffer                  = output_buffer_compact;
    buffer_sizes.outputSizeInBytes = compact_size;
  }

  bvh->bvh_data       = output_buffer;
  bvh->traversable    = traversable;
  bvh->allocated_mask = true;
  bvh->fast_trace     = (build_options.buildFlags & OPTIX_BUILD_FLAG_PREFER_FAST_TRACE);

  return LUMINARY_SUCCESS;
}

LuminaryResult optix_bvh_ias_build(OptixBVH* bvh, Device* device, const OptixBVHInstanceCache* cache) {
  __CHECK_NULL_ARGUMENT(bvh);
  __CHECK_NULL_ARGUMENT(device);
  __FAILURE_HANDLE(_optix_bvh_free(bvh));
  __FAILURE_HANDLE(device_staging_manager_execute(device->staging_manager));

  if (cache->num_instances == 0)
    return LUMINARY_SUCCESS;

  ////////////////////////////////////////////////////////////////////
  // Setting up build input
  ////////////////////////////////////////////////////////////////////

  OptixAccelBuildOptions build_options;
  memset(&build_options, 0, sizeof(OptixAccelBuildOptions));
  build_options.operation             = OPTIX_BUILD_OPERATION_BUILD;
  build_options.motionOptions.flags   = OPTIX_MOTION_FLAG_NONE;
  build_options.motionOptions.numKeys = 1;
  build_options.buildFlags            = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;

  OptixBuildInput build_input;
  memset(&build_input, 0, sizeof(OptixBuildInput));
  build_input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;

  build_input.instanceArray.instances      = DEVICE_CUPTR(cache->instances);
  build_input.instanceArray.instanceStride = sizeof(OptixInstance);
  build_input.instanceArray.numInstances   = cache->num_instances;

  ////////////////////////////////////////////////////////////////////
  // Building BVH
  ////////////////////////////////////////////////////////////////////

  OptixAccelBufferSizes buffer_sizes;

  OPTIX_FAILURE_HANDLE(optixAccelComputeMemoryUsage(device->optix_ctx, &build_options, &build_input, 1, &buffer_sizes));

  DEVICE void* temp_buffer;
  __FAILURE_HANDLE(device_malloc(&temp_buffer, buffer_sizes.tempSizeInBytes));

  DEVICE void* output_buffer;
  __FAILURE_HANDLE(device_malloc(&output_buffer, buffer_sizes.outputSizeInBytes));

  OptixTraversableHandle traversable;

  DEVICE size_t* accel_emit_buffer;
  __FAILURE_HANDLE(device_malloc(&accel_emit_buffer, sizeof(size_t)));

  OptixAccelEmitDesc accel_emit;
  memset(&accel_emit, 0, sizeof(OptixAccelEmitDesc));

  accel_emit.result = DEVICE_CUPTR(accel_emit_buffer);
  accel_emit.type   = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;

  OPTIX_FAILURE_HANDLE(optixAccelBuild(
    device->optix_ctx, device->stream_main, &build_options, &build_input, 1, DEVICE_CUPTR(temp_buffer), buffer_sizes.tempSizeInBytes,
    DEVICE_CUPTR(output_buffer), buffer_sizes.outputSizeInBytes, &traversable, &accel_emit, 1));

  size_t compact_size;
  __FAILURE_HANDLE(device_download(&compact_size, accel_emit_buffer, 0, sizeof(size_t), device->stream_main));

  CUDA_FAILURE_HANDLE(cuStreamSynchronize(device->stream_main));

  __FAILURE_HANDLE(device_free(&accel_emit_buffer));
  __FAILURE_HANDLE(device_free(&temp_buffer));

  if (compact_size < buffer_sizes.outputSizeInBytes) {
    log_message("OptiX BVH is being compacted from size %zu to size %zu", buffer_sizes.outputSizeInBytes, compact_size);
    DEVICE void* output_buffer_compact;
    __FAILURE_HANDLE(device_malloc(&output_buffer_compact, compact_size));

    OPTIX_FAILURE_HANDLE(optixAccelCompact(
      device->optix_ctx, device->stream_main, traversable, DEVICE_CUPTR(output_buffer_compact), compact_size, &traversable));

    __FAILURE_HANDLE(device_free(&output_buffer));

    output_buffer                  = output_buffer_compact;
    buffer_sizes.outputSizeInBytes = compact_size;
  }

  ////////////////////////////////////////////////////////////////////
  // Finalize
  ////////////////////////////////////////////////////////////////////

  bvh->bvh_data       = output_buffer;
  bvh->traversable    = traversable;
  bvh->allocated_mask = true;
  bvh->fast_trace     = (build_options.buildFlags & OPTIX_BUILD_FLAG_PREFER_FAST_TRACE);

  return LUMINARY_SUCCESS;
}

LuminaryResult optix_bvh_light_build(OptixBVH* bvh, Device* device, const DeviceLightTree* tree) {
  __CHECK_NULL_ARGUMENT(bvh);
  __CHECK_NULL_ARGUMENT(device);
  __CHECK_NULL_ARGUMENT(tree);

  __FAILURE_HANDLE(_optix_bvh_free(bvh));

  ////////////////////////////////////////////////////////////////////
  // Setting up build input
  ////////////////////////////////////////////////////////////////////

  OptixAccelBuildOptions build_options;
  memset(&build_options, 0, sizeof(OptixAccelBuildOptions));
  build_options.operation             = OPTIX_BUILD_OPERATION_BUILD;
  build_options.motionOptions.flags   = OPTIX_MOTION_FLAG_NONE;
  build_options.motionOptions.numKeys = 1;
  build_options.buildFlags            = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;

  OptixBuildInput build_input;
  memset(&build_input, 0, sizeof(OptixBuildInput));
  build_input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;

  const uint32_t vertex_count = 3 * tree->allocated_light_count;

  CUdeviceptr device_vertex_buffer_ptr = DEVICE_CUPTR(tree->bvh_vertex_buffer);

  build_input.triangleArray.vertexFormat        = OPTIX_VERTEX_FORMAT_FLOAT3;
  build_input.triangleArray.vertexStrideInBytes = 16;
  build_input.triangleArray.numVertices         = vertex_count;
  build_input.triangleArray.vertexBuffers       = (vertex_count > 0) ? &device_vertex_buffer_ptr : (CUdeviceptr*) 0;

  build_input.triangleArray.indexFormat        = OPTIX_INDICES_FORMAT_NONE;
  build_input.triangleArray.indexStrideInBytes = 0;
  build_input.triangleArray.numIndexTriplets   = 0;
  build_input.triangleArray.indexBuffer        = (CUdeviceptr) 0;

  unsigned int inputFlags = 0;
  inputFlags |= OPTIX_GEOMETRY_FLAG_DISABLE_TRIANGLE_FACE_CULLING;

  build_input.triangleArray.flags         = &inputFlags;
  build_input.triangleArray.numSbtRecords = 1;

  ////////////////////////////////////////////////////////////////////
  // Building BVH
  ////////////////////////////////////////////////////////////////////

  OptixAccelBufferSizes buffer_sizes;
  OPTIX_FAILURE_HANDLE(optixAccelComputeMemoryUsage(device->optix_ctx, &build_options, &build_input, 1, &buffer_sizes));

  DEVICE void* temp_buffer;
  __FAILURE_HANDLE(device_malloc(&temp_buffer, buffer_sizes.tempSizeInBytes));

  DEVICE void* output_buffer;
  __FAILURE_HANDLE(device_malloc(&output_buffer, buffer_sizes.outputSizeInBytes));

  OptixTraversableHandle traversable;

  DEVICE size_t* accel_emit_buffer;
  __FAILURE_HANDLE(device_malloc(&accel_emit_buffer, sizeof(size_t)));

  OptixAccelEmitDesc accel_emit;
  memset(&accel_emit, 0, sizeof(OptixAccelEmitDesc));

  accel_emit.result = DEVICE_CUPTR(accel_emit_buffer);
  accel_emit.type   = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;

  OPTIX_FAILURE_HANDLE(optixAccelBuild(
    device->optix_ctx, device->stream_main, &build_options, &build_input, 1, DEVICE_CUPTR(temp_buffer), buffer_sizes.tempSizeInBytes,
    DEVICE_CUPTR(output_buffer), buffer_sizes.outputSizeInBytes, &traversable, &accel_emit, 1));

  size_t compact_size;
  __FAILURE_HANDLE(device_download(&compact_size, accel_emit_buffer, 0, sizeof(size_t), device->stream_main));

  CUDA_FAILURE_HANDLE(cuStreamSynchronize(device->stream_main));

  __FAILURE_HANDLE(device_free(&accel_emit_buffer));
  __FAILURE_HANDLE(device_free(&temp_buffer));

  if (compact_size < buffer_sizes.outputSizeInBytes) {
    log_message("OptiX BVH is being compacted from size %zu to size %zu", buffer_sizes.outputSizeInBytes, compact_size);
    DEVICE void* output_buffer_compact;
    __FAILURE_HANDLE(device_malloc(&output_buffer_compact, compact_size));

    OPTIX_FAILURE_HANDLE(optixAccelCompact(
      device->optix_ctx, device->stream_main, traversable, DEVICE_CUPTR(output_buffer_compact), compact_size, &traversable));

    __FAILURE_HANDLE(device_free(&output_buffer));

    output_buffer                  = output_buffer_compact;
    buffer_sizes.outputSizeInBytes = compact_size;
  }

  bvh->bvh_data       = output_buffer;
  bvh->traversable    = traversable;
  bvh->allocated_mask = true;
  bvh->fast_trace     = (build_options.buildFlags & OPTIX_BUILD_FLAG_PREFER_FAST_TRACE);

  return LUMINARY_SUCCESS;
}

LuminaryResult optix_bvh_particles_gas_build(OptixBVH* bvh, Device* device, const DeviceParticlesHandle* particles_handle) {
  __CHECK_NULL_ARGUMENT(bvh);
  __CHECK_NULL_ARGUMENT(device);
  __CHECK_NULL_ARGUMENT(particles_handle);

  __FAILURE_HANDLE(_optix_bvh_free(bvh));

  ////////////////////////////////////////////////////////////////////
  // Setting up build input
  ////////////////////////////////////////////////////////////////////

  OptixAccelBuildOptions build_options;
  memset(&build_options, 0, sizeof(OptixAccelBuildOptions));
  build_options.operation             = OPTIX_BUILD_OPERATION_BUILD;
  build_options.motionOptions.flags   = OPTIX_MOTION_FLAG_NONE;
  build_options.motionOptions.numKeys = 1;
  build_options.buildFlags            = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;

  OptixBuildInput build_input;
  memset(&build_input, 0, sizeof(OptixBuildInput));
  build_input.type = OPTIX_BUILD_INPUT_TYPE_SPHERES;

  const uint32_t vertex_count = particles_handle->allocated_count * PARTICLES_SUPER_TILE_COUNT;

  CUdeviceptr device_vertex_buffer_ptr = DEVICE_CUPTR(particles_handle->vertex_buffer);
  CUdeviceptr device_radius_buffer_ptr = (vertex_count > 0) ? (device_vertex_buffer_ptr + 3 * sizeof(float)) : (CUdeviceptr) 0;

  build_input.sphereArray.vertexBuffers       = (vertex_count > 0) ? &device_vertex_buffer_ptr : (CUdeviceptr*) 0;
  build_input.sphereArray.vertexStrideInBytes = sizeof(float) * 4;
  build_input.sphereArray.numVertices         = vertex_count;
  build_input.sphereArray.radiusBuffers       = (vertex_count > 0) ? &device_radius_buffer_ptr : (CUdeviceptr*) 0;
  build_input.sphereArray.radiusStrideInBytes = sizeof(float) * 4;
  build_input.sphereArray.singleRadius        = 0;

  unsigned int inputFlags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;

  build_input.sphereArray.flags         = &inputFlags;
  build_input.sphereArray.numSbtRecords = 1;

  ////////////////////////////////////////////////////////////////////
  // Building BVH
  ////////////////////////////////////////////////////////////////////

  OptixAccelBufferSizes buffer_sizes;
  OPTIX_FAILURE_HANDLE(optixAccelComputeMemoryUsage(device->optix_ctx, &build_options, &build_input, 1, &buffer_sizes));

  DEVICE void* temp_buffer;
  __FAILURE_HANDLE(device_malloc(&temp_buffer, buffer_sizes.tempSizeInBytes));

  DEVICE void* output_buffer;
  __FAILURE_HANDLE(device_malloc(&output_buffer, buffer_sizes.outputSizeInBytes));

  OptixTraversableHandle traversable;

  DEVICE size_t* accel_emit_buffer;
  __FAILURE_HANDLE(device_malloc(&accel_emit_buffer, sizeof(size_t)));

  OptixAccelEmitDesc accel_emit;
  memset(&accel_emit, 0, sizeof(OptixAccelEmitDesc));

  accel_emit.result = DEVICE_CUPTR(accel_emit_buffer);
  accel_emit.type   = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;

  OPTIX_FAILURE_HANDLE(optixAccelBuild(
    device->optix_ctx, device->stream_main, &build_options, &build_input, 1, DEVICE_CUPTR(temp_buffer), buffer_sizes.tempSizeInBytes,
    DEVICE_CUPTR(output_buffer), buffer_sizes.outputSizeInBytes, &traversable, &accel_emit, 1));

  size_t compact_size;
  __FAILURE_HANDLE(device_download(&compact_size, accel_emit_buffer, 0, sizeof(size_t), device->stream_main));

  CUDA_FAILURE_HANDLE(cuStreamSynchronize(device->stream_main));

  __FAILURE_HANDLE(device_free(&accel_emit_buffer));
  __FAILURE_HANDLE(device_free(&temp_buffer));

  if (compact_size < buffer_sizes.outputSizeInBytes) {
    log_message("OptiX BVH is being compacted from size %zu to size %zu", buffer_sizes.outputSizeInBytes, compact_size);
    DEVICE void* output_buffer_compact;
    __FAILURE_HANDLE(device_malloc(&output_buffer_compact, compact_size));

    OPTIX_FAILURE_HANDLE(optixAccelCompact(
      device->optix_ctx, device->stream_main, traversable, DEVICE_CUPTR(output_buffer_compact), compact_size, &traversable));

    __FAILURE_HANDLE(device_free(&output_buffer));

    output_buffer                  = output_buffer_compact;
    buffer_sizes.outputSizeInBytes = compact_size;
  }

  bvh->bvh_data       = output_buffer;
  bvh->traversable    = traversable;
  bvh->allocated_mask = true;
  bvh->fast_trace     = (build_options.buildFlags & OPTIX_BUILD_FLAG_PREFER_FAST_TRACE);

  return LUMINARY_SUCCESS;
}

LuminaryResult optix_bvh_particles_ias_build(OptixBVH* bvh, Device* device, const DeviceParticlesHandle* particles_handle) {
  __CHECK_NULL_ARGUMENT(bvh);
  __CHECK_NULL_ARGUMENT(device);
  __CHECK_NULL_ARGUMENT(particles_handle);

  __FAILURE_HANDLE(_optix_bvh_free(bvh));

  ////////////////////////////////////////////////////////////////////
  // Setting up build input
  ////////////////////////////////////////////////////////////////////

  OptixAccelBuildOptions build_options;
  memset(&build_options, 0, sizeof(OptixAccelBuildOptions));
  build_options.operation             = OPTIX_BUILD_OPERATION_BUILD;
  build_options.motionOptions.flags   = OPTIX_MOTION_FLAG_NONE;
  build_options.motionOptions.numKeys = 1;
  build_options.buildFlags            = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;

  __FAILURE_HANDLE(device_staging_manager_execute(device->staging_manager));

  OptixBuildInput build_input;
  memset(&build_input, 0, sizeof(OptixBuildInput));
  build_input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;

  build_input.instanceArray.instances      = DEVICE_CUPTR(particles_handle->optix_instances);
  build_input.instanceArray.instanceStride = sizeof(OptixInstance);
  build_input.instanceArray.numInstances   = particles_handle->num_instances;

  ////////////////////////////////////////////////////////////////////
  // Building BVH
  ////////////////////////////////////////////////////////////////////

  OptixAccelBufferSizes buffer_sizes;

  OPTIX_FAILURE_HANDLE(optixAccelComputeMemoryUsage(device->optix_ctx, &build_options, &build_input, 1, &buffer_sizes));

  DEVICE void* temp_buffer;
  __FAILURE_HANDLE(device_malloc(&temp_buffer, buffer_sizes.tempSizeInBytes));

  DEVICE void* output_buffer;
  __FAILURE_HANDLE(device_malloc(&output_buffer, buffer_sizes.outputSizeInBytes));

  OptixTraversableHandle traversable;

  DEVICE size_t* accel_emit_buffer;
  __FAILURE_HANDLE(device_malloc(&accel_emit_buffer, sizeof(size_t)));

  OptixAccelEmitDesc accel_emit;
  memset(&accel_emit, 0, sizeof(OptixAccelEmitDesc));

  accel_emit.result = DEVICE_CUPTR(accel_emit_buffer);
  accel_emit.type   = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;

  OPTIX_FAILURE_HANDLE(optixAccelBuild(
    device->optix_ctx, device->stream_main, &build_options, &build_input, 1, DEVICE_CUPTR(temp_buffer), buffer_sizes.tempSizeInBytes,
    DEVICE_CUPTR(output_buffer), buffer_sizes.outputSizeInBytes, &traversable, &accel_emit, 1));

  size_t compact_size;
  __FAILURE_HANDLE(device_download(&compact_size, accel_emit_buffer, 0, sizeof(size_t), device->stream_main));

  CUDA_FAILURE_HANDLE(cuStreamSynchronize(device->stream_main));

  __FAILURE_HANDLE(device_free(&accel_emit_buffer));
  __FAILURE_HANDLE(device_free(&temp_buffer));

  if (compact_size < buffer_sizes.outputSizeInBytes) {
    log_message("OptiX BVH is being compacted from size %zu to size %zu", buffer_sizes.outputSizeInBytes, compact_size);
    DEVICE void* output_buffer_compact;
    __FAILURE_HANDLE(device_malloc(&output_buffer_compact, compact_size));

    OPTIX_FAILURE_HANDLE(optixAccelCompact(
      device->optix_ctx, device->stream_main, traversable, DEVICE_CUPTR(output_buffer_compact), compact_size, &traversable));

    __FAILURE_HANDLE(device_free(&output_buffer));

    output_buffer                  = output_buffer_compact;
    buffer_sizes.outputSizeInBytes = compact_size;
  }

  ////////////////////////////////////////////////////////////////////
  // Finalize
  ////////////////////////////////////////////////////////////////////

  bvh->bvh_data       = output_buffer;
  bvh->traversable    = traversable;
  bvh->allocated_mask = true;
  bvh->fast_trace     = (build_options.buildFlags & OPTIX_BUILD_FLAG_PREFER_FAST_TRACE);

  return LUMINARY_SUCCESS;
}

LuminaryResult optix_bvh_destroy(OptixBVH** bvh) {
  __CHECK_NULL_ARGUMENT(bvh);
  __CHECK_NULL_ARGUMENT(*bvh);

  __FAILURE_HANDLE(_optix_bvh_free(*bvh));

  __FAILURE_HANDLE(host_free(bvh));

  return LUMINARY_SUCCESS;
}
