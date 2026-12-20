#ifndef LUMINARY_DEVICE_UTILS_H
#define LUMINARY_DEVICE_UTILS_H

#include "device_structs.h"
#include "utils.h"

#define LUMINARY_MAX_NUM_DEVICES 4
#define MAX_THREADS_PER_BLOCK 128

#define WARP_SIZE_LOG 5
#define WARP_SIZE (1 << WARP_SIZE_LOG)
#define WARP_SIZE_MASK (WARP_SIZE - 1)

// #define OPTIX_VALIDATION
#define NO_LUMINARY_BVH

/*
 * Annotation to signal that this pointer is a device allocation. Dereferencing this pointer on the host is undefined behaviour.
 */
#define DEVICE

/*
 * Annotation to signal that this function may only be called from within a valid device context.
 */
#define DEVICE_CTX_FUNC

#define RECOMMENDED_TASKS_PER_THREAD 16
#define MINIMUM_TASKS_PER_THREAD (RECOMMENDED_TASKS_PER_THREAD >> 1)
#define MAXIMUM_TASKS_PER_THREAD (RECOMMENDED_TASKS_PER_THREAD << 1)

// If this is changed, the warp-based filter in adaptive_sampling_compute_stage_sample_counts must be adapted.
#define ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG 2
#define ADAPTIVE_SAMPLING_BLOCK_SIZE_MASK ((1u << ADAPTIVE_SAMPLING_BLOCK_SIZE_LOG) - 1)
#define ADAPTIVE_SAMPLING_STAGE_INVALID 0xFF
#define ADAPTIVE_SAMPLING_MAX_SAMPLING_RATE 256
#define ADAPTIVE_SAMPLING_ERROR_THRESHOLD_MAX_PASS_SAMPLES 65536u
#define ADAPTIVE_SAMPLING_BLOCK_CONVERGED_BIT 0x80000000u
#define ADAPTIVE_SAMPLING_BLOCK_SAMPLE_COUNT_MASK 0x7FFFFFFFu
#define ADAPTIVE_SAMPLING_BLOCK_DEVICE_INVALID 0xFFu

#define PATH_ID_SENSOR_BITS 16
#define PATH_ID_SAMPLE_BITS 20
#define PATH_ID_DEPTH_BITS 6
#define PATH_ID_SPLIT_BITS 6
#define PATH_ID_SENSOR_MASK ((1u << PATH_ID_SENSOR_BITS) - 1u)
#define PATH_ID_SAMPLE_MASK ((1u << PATH_ID_SAMPLE_BITS) - 1u)
#define PATH_ID_DEPTH_MASK ((1u << PATH_ID_DEPTH_BITS) - 1u)
#define PATH_ID_SPLIT_MASK ((1u << PATH_ID_SPLIT_BITS) - 1u)
#define MAX_NUM_GLOBAL_SAMPLES (1u << PATH_ID_SAMPLE_BITS)
#define MAX_DEPTH PATH_ID_DEPTH_MASK

#define STARS_GRID_LD 64
#define BSDF_LUT_SIZE 32

#define LIGHT_TREE_LIGHT_ID_NULL (0xFFFFFFFF)
#define LIGHT_TREE_ROOT_MAX_CHILD_COUNT 128
#define LIGHT_TREE_MAX_CHILDREN_PER_SECTION 8
#define LIGHT_TREE_ROOT_MAX_NUM_SECTIONS (LIGHT_TREE_ROOT_MAX_CHILD_COUNT / LIGHT_TREE_MAX_CHILDREN_PER_SECTION)
#define LIGHT_TREE_CHILDREN_PER_NODE 8
#define LIGHT_TREE_NODE_SECTION_REL_SIZE (sizeof(DeviceLightTreeRootSection) / sizeof(DeviceLightTreeRootHeader))
#define LIGHT_GEO_MAX_SAMPLES 8
#define LIGHT_GEO_MAX_BRIDGE_LENGTH 16
#define LIGHT_SUN_CAUSTICS_MAX_SAMPLES 128
#define LIGHT_NUM_MICROTRIANGLES 64

static_assert(
  LIGHT_TREE_ROOT_MAX_CHILD_COUNT % LIGHT_TREE_MAX_CHILDREN_PER_SECTION == 0,
  "Light tree root node max children must be a multiple of max children per root section.");

#define CAMERA_COMMON_SCALE (0.001f)
#define CAMERA_COMMON_INV_SCALE (1.0f / CAMERA_COMMON_SCALE)

#define OMM_REFINEMENT_NEEDED_FLAG (0x80)

#define UNDERSAMPLING_FIRST_SAMPLE_MASK 0x80
#define UNDERSAMPLING_STAGE_MASK 0x7C
#define UNDERSAMPLING_STAGE_SHIFT 2
#define UNDERSAMPLING_ITERATION_MASK 0x03

#define RESULTS_INDEX_INVALID (0xFFFFFFFF)

#define SPECTRAL_MIN_WAVELENGTH 360
#define SPECTRAL_MAX_WAVELENGTH 830

#define TEXTURE_OBJECT_INVALID (0xFFFFFFFFFFFFFFFFull)

#ifdef __cplusplus
#define LUM_RESTRICT __restrict__
#else
#define LUM_RESTRICT restrict
#endif

////////////////////////////////////////////////////////////////////
// Failure handles
////////////////////////////////////////////////////////////////////

#ifndef __cplusplus
#define CUDA_STALL_VALIDATION
#endif /* __cplusplus */

#ifdef CUDA_STALL_VALIDATION

#include "internal_walltime.h"

#define CUDA_FAILURE_HANDLE(command)                                                                                               \
  {                                                                                                                                \
    uint64_t __cuda_start;                                                                                                         \
    _thread_status_get_timestamp(&__cuda_start);                                                                                   \
    const CUresult __cuda_err = (command);                                                                                         \
    const double __macro_time = _thread_status_get_elapsed_time(__cuda_start);                                                     \
    if (__macro_time > 0.01) {                                                                                                     \
      warn_message("CUDA API call (%s) stalled for %fs", #command, __macro_time);                                                  \
    }                                                                                                                              \
    if (__cuda_err != CUDA_SUCCESS) {                                                                                              \
      const char* __error_name   = (const char*) 0;                                                                                \
      const char* __error_string = (const char*) 0;                                                                                \
      cuGetErrorName(__cuda_err, &__error_name);                                                                                   \
      cuGetErrorString(__cuda_err, &__error_string);                                                                               \
      __RETURN_ERROR(LUMINARY_ERROR_CUDA, "CUDA returned error \"%s\" (%s) in call (%s)", __error_name, __error_string, #command); \
    }                                                                                                                              \
  }
#else /* CUDA_STALL_VALIDATION */
#define CUDA_FAILURE_HANDLE(command)                                                                                               \
  {                                                                                                                                \
    const CUresult __cuda_err = (command);                                                                                         \
    if (__cuda_err != CUDA_SUCCESS) {                                                                                              \
      const char* __error_name   = (const char*) 0;                                                                                \
      const char* __error_string = (const char*) 0;                                                                                \
      cuGetErrorName(__cuda_err, &__error_name);                                                                                   \
      cuGetErrorString(__cuda_err, &__error_string);                                                                               \
      __RETURN_ERROR(LUMINARY_ERROR_CUDA, "CUDA returned error \"%s\" (%s) in call (%s)", __error_name, __error_string, #command); \
    }                                                                                                                              \
  }
#endif /* !CUDA_STALL_VALIDATION */

#define OPTIX_FAILURE_HANDLE(command)                                                                                                 \
  {                                                                                                                                   \
    const OptixResult __optix_err = (command);                                                                                        \
    if (__optix_err != OPTIX_SUCCESS) {                                                                                               \
      __RETURN_ERROR(                                                                                                                 \
        LUMINARY_ERROR_OPTIX, "Optix returned error \"%s\"(%d) in call (%s)", optixGetErrorName(__optix_err), __optix_err, #command); \
    }                                                                                                                                 \
  }

#define OPTIX_FAILURE_HANDLE_LOG(__macro_command, __macro_log, __macro_log_size)                                                       \
  {                                                                                                                                    \
    const size_t __macro_actual_log_size = __macro_log_size;                                                                           \
                                                                                                                                       \
    const OptixResult __macro_optix_err = (__macro_command);                                                                           \
                                                                                                                                       \
    if (__macro_optix_err != OPTIX_SUCCESS) {                                                                                          \
      error_message("Optix returned message: %s", __macro_log);                                                                        \
      __RETURN_ERROR(                                                                                                                  \
        LUMINARY_ERROR_OPTIX, "Optix returned error \"%s\"(%d) in call (%s)", optixGetErrorName(__macro_optix_err), __macro_optix_err, \
        #__macro_command);                                                                                                             \
    }                                                                                                                                  \
    else {                                                                                                                             \
      log_message("Optix returned message: %s", __macro_log);                                                                          \
    }                                                                                                                                  \
    memset(__macro_log, 0, __macro_actual_log_size);                                                                                   \
    __macro_log_size = __macro_actual_log_size;                                                                                        \
  }

////////////////////////////////////////////////////////////////////
// CUDA data types
////////////////////////////////////////////////////////////////////

// CUDA already defines these. We can query that by checking for C++.
#ifndef __cplusplus
struct ushort2 {
  uint16_t x;
  uint16_t y;
} typedef ushort2;

struct ushort3 {
  uint16_t x;
  uint16_t y;
  uint16_t z;
} typedef ushort3;

struct uint2 {
  uint32_t x;
  uint32_t y;
} typedef uint2;

struct float4 {
  float x;
  float y;
  float z;
  float w;
} typedef float4;
#endif /* __cplusplus */

////////////////////////////////////////////////////////////////////
// Misc data types
////////////////////////////////////////////////////////////////////

struct UnalignedUint2 {
  uint32_t x;
  uint32_t y;
} typedef UnalignedUint2;

typedef uint16_t BFloat16;
typedef uint16_t UnsignedBFloat16;
typedef UnalignedUint2 PackedRecord;
typedef UnalignedUint2 PackedRayDirection;
typedef UnalignedUint2 PackedPosition;
typedef uint32_t PackedNormal;
typedef uint32_t PackedUV;
typedef UnalignedUint2 PathID;
typedef uint32_t TaskFlags;

#define PACKED_RECORD_BLACK (PackedRecord{0, 0})

struct Mat3x3 {
  float f11;
  float f12;
  float f13;
  float f21;
  float f22;
  float f23;
  float f31;
  float f32;
  float f33;
} typedef Mat3x3;

struct Mat3x4 {
  float f11;
  float f12;
  float f13;
  float f14;
  float f21;
  float f22;
  float f23;
  float f24;
  float f31;
  float f32;
  float f33;
  float f34;
} typedef Mat3x4;

struct TriangleHandle {
  uint32_t instance_id;
  uint32_t tri_id;
} typedef TriangleHandle;

struct VolumeDescriptor {
  VolumeType type;
  RGBF absorption;
  RGBF scattering;
  RGBF log_scattering;
  float max_absorption;
  float max_scattering;
  float dist;
  float max_height;
  float min_height;
} typedef VolumeDescriptor;

enum MaterialFlag {
  MATERIAL_FLAG_BASE_SUBSTRATE_OPAQUE      = 0,
  MATERIAL_FLAG_BASE_SUBSTRATE_TRANSLUCENT = 1,
  MATERIAL_FLAG_BASE_SUBSTRATE_MASK        = 1,
  MATERIAL_FLAG_REFRACTION_IS_INSIDE       = 0b10,
  MATERIAL_FLAG_METALLIC                   = 0b100,
  MATERIAL_FLAG_COLORED_TRANSPARENCY       = 0b1000
} typedef MaterialFlag;

#define MATERIAL_IS_SUBSTRATE_OPAQUE(__internal_macro_flags) \
  (((__internal_macro_flags) & MATERIAL_FLAG_BASE_SUBSTRATE_MASK) == MATERIAL_FLAG_BASE_SUBSTRATE_OPAQUE)
#define MATERIAL_IS_SUBSTRATE_TRANSLUCENT(__internal_macro_flags) \
  (((__internal_macro_flags) & MATERIAL_FLAG_BASE_SUBSTRATE_MASK) == MATERIAL_FLAG_BASE_SUBSTRATE_TRANSLUCENT)

struct GBufferMetaData {
  uint32_t instance_id;
  float depth;
  uint16_t rel_hit_x_bfloat16;
  uint16_t rel_hit_y_bfloat16;
  uint16_t rel_hit_z_bfloat16;
  uint16_t material_id;
} typedef GBufferMetaData;
LUM_STATIC_SIZE_ASSERT(GBufferMetaData, 0x10);

typedef uint8_t DeviceExecutionFlags;

enum DeviceExecutionFlag { DEVICE_EXECUTION_FLAG_INTERACTIVE = 1 << 0 } typedef DeviceExecutionFlag;

enum DeviceTriangleTextureFlag { DEVICE_TRIANGLE_TEXTURE_FLAG_NON_OPAQUE = 1 << 0 } typedef DeviceTriangleTextureFlag;

////////////////////////////////////////////////////////////////////
// Light Importance Sampling Structs
////////////////////////////////////////////////////////////////////

struct DeviceLightTreeNode {
  uint16_t x;
  uint16_t y;
  uint16_t z;
  uint16_t padding;
  int8_t exp_x;
  int8_t exp_y;
  int8_t exp_z;
  int8_t exp_std_dev;
  uint8_t num_lights;
  uint8_t padding1;
  uint16_t padding2;
  uint32_t child_ptr;
  uint32_t light_ptr;
  uint8_t rel_mean_x[LIGHT_TREE_CHILDREN_PER_NODE];
  uint8_t rel_mean_y[LIGHT_TREE_CHILDREN_PER_NODE];
  uint8_t rel_mean_z[LIGHT_TREE_CHILDREN_PER_NODE];
  uint8_t rel_std_dev[LIGHT_TREE_CHILDREN_PER_NODE];
  uint8_t rel_power[LIGHT_TREE_CHILDREN_PER_NODE];
} typedef DeviceLightTreeNode;
LUM_STATIC_SIZE_ASSERT(DeviceLightTreeNode, 0x40);

struct DeviceLightTreeRootHeader {
  uint16_t x;
  uint16_t y;
  uint16_t z;
  uint16_t num_root_lights;
  uint16_t power_normalization;
  uint16_t num_sections;
  int8_t exp_x;
  int8_t exp_y;
  int8_t exp_z;
  int8_t exp_std_dev;
} typedef DeviceLightTreeRootHeader;
LUM_STATIC_SIZE_ASSERT(DeviceLightTreeRootHeader, 0x10);

struct DeviceLightTreeRootChildData {
  uint16_t rel_mean_x;
  uint16_t rel_mean_y;
  uint16_t rel_mean_z;
  uint16_t rel_std_dev;
} typedef DeviceLightTreeRootChildData;
LUM_STATIC_SIZE_ASSERT(DeviceLightTreeRootChildData, 0x08);

struct DeviceLightTreeRootSection {
  DeviceLightTreeRootChildData children[LIGHT_TREE_MAX_CHILDREN_PER_SECTION];
  uint16_t rel_power[LIGHT_TREE_MAX_CHILDREN_PER_SECTION];
} typedef DeviceLightTreeRootSection;
LUM_STATIC_SIZE_ASSERT(DeviceLightTreeRootSection, 0x50);

#define MAX_NUM_INDIRECT_BUCKETS 3

#define ADAPTIVE_SAMPLER_NUM_STAGES (sizeof(uint32_t) / sizeof(uint8_t))

struct DeviceSampleAllocation {
  uint32_t stage_sample_offsets[ADAPTIVE_SAMPLER_NUM_STAGES + 1];
  uint32_t upper_bound_tasks_per_sample;
  uint8_t stage_id;
  uint8_t num_samples;
} typedef DeviceSampleAllocation;

////////////////////////////////////////////////////////////////////
// Task State
////////////////////////////////////////////////////////////////////

enum TaskStateBufferIndex {
  TASK_STATE_BUFFER_INDEX_PRESORT,
  TASK_STATE_BUFFER_INDEX_POSTSORT,

  TASK_STATE_BUFFER_INDEX_COUNT,

  TASK_STATE_BUFFER_INDEX_DIRECT_LIGHT = TASK_STATE_BUFFER_INDEX_PRESORT,

  TASK_STATE_BUFFER_INDEX_DIRECT_LIGHT_COUNT,

  TASK_STATE_BUFFER_INDEX_RESULT = TASK_STATE_BUFFER_INDEX_PRESORT,

  TASK_STATE_BUFFER_INDEX_RESULT_COUNT
} typedef TaskStateBufferIndex;

struct DeviceTask {
  PathID path_id;
  vec3 origin;
  vec3 ray;
} typedef DeviceTask;
LUM_STATIC_SIZE_ASSERT(DeviceTask, 0x20);

struct DeviceTaskTrace {
  TriangleHandle handle;
  float depth;
  PackedNormal face_normal;  // Used only for surface DL
} typedef DeviceTaskTrace;
LUM_STATIC_SIZE_ASSERT(DeviceTaskTrace, 0x10);

struct DeviceTaskThroughput {
  PackedRecord record;
  uint32_t results_index;
  TaskFlags flags;
} typedef DeviceTaskThroughput;
LUM_STATIC_SIZE_ASSERT(DeviceTaskThroughput, 0x10);

struct DeviceTaskMediumStack {
  uint32_t ior;
  uint32_t volume_id_01;
  uint32_t volume_id_23;
  uint8_t padding[4];
} typedef DeviceTaskMediumStack;
LUM_STATIC_SIZE_ASSERT(DeviceTaskMediumStack, 0x10);

struct DeviceTaskState {
  DeviceTask task;
  DeviceTaskTrace trace_result;
  DeviceTaskThroughput throughput;
  DeviceTaskMediumStack medium;
} typedef DeviceTaskState;
LUM_STATIC_SIZE_ASSERT(DeviceTaskState, 0x50);

struct DeviceTaskResult {
  RGBF color;
  uint32_t index;
} typedef DeviceTaskResult;
LUM_STATIC_SIZE_ASSERT(DeviceTaskResult, 0x10);

struct DeviceTaskQueue {
  uint32_t next_task;
  uint32_t occupied_results;
  uint32_t pending_splits;
} typedef DeviceTaskQueue;
static_assert(MAXIMUM_TASKS_PER_THREAD <= 32, "The task queue needs one result bit per task slot.");

////////////////////////////////////////////////////////////////////
// Task Direct Lighting
////////////////////////////////////////////////////////////////////

struct DeviceTaskDirectLightGeo {
  uint32_t light_id;
  RGBF light_color;
  vec3 ray;
  float dist;
} typedef DeviceTaskDirectLightGeo;
LUM_STATIC_SIZE_ASSERT(DeviceTaskDirectLightGeo, 0x20);

struct DeviceTaskDirectLightSun {
  PackedRecord light_color;
  PackedRayDirection ray;
} typedef DeviceTaskDirectLightSun;
LUM_STATIC_SIZE_ASSERT(DeviceTaskDirectLightSun, 0x10);

struct DeviceTaskDirectLightBSDF {
  RGBF weight;
  vec3 ray;
  float light_tree_root_sum;
  float sampling_probability;
} typedef DeviceTaskDirectLightBSDF;
LUM_STATIC_SIZE_ASSERT(DeviceTaskDirectLightBSDF, 0x20);

struct DeviceTaskDirectLightBridges {
  uint32_t light_id;
  RGBF light_color;
  uint32_t seed;
  Quaternion16 rotation;
  float scale;
} typedef DeviceTaskDirectLightBridges;
LUM_STATIC_SIZE_ASSERT(DeviceTaskDirectLightBridges, 0x20);

struct DeviceTaskDirectLight {
  union {
    // Geometry, Particle
    struct {
      DeviceTaskDirectLightGeo geo;
      DeviceTaskDirectLightBSDF bsdf;
    };
    // Volume
    struct {
      DeviceTaskDirectLightBridges bridges;
    };
  };
  DeviceTaskDirectLightSun sun;
} typedef DeviceTaskDirectLight;
LUM_STATIC_SIZE_ASSERT(DeviceTaskDirectLight, 0x50);

////////////////////////////////////////////////////////////////////
// Globals
////////////////////////////////////////////////////////////////////

enum FrameChannel {
  FRAME_CHANNEL_RED,
  FRAME_CHANNEL_GREEN,
  FRAME_CHANNEL_BLUE,

  FRAME_CHANNEL_COUNT
} typedef FrameChannel;

struct DevicePointers {
  // DeviceWorkBuffers
  DeviceTaskState* LUM_RESTRICT task_states;
  DeviceTaskState* LUM_RESTRICT split_tasks;
  uint32_t* LUM_RESTRICT split_progress;
  DeviceTaskDirectLight* LUM_RESTRICT task_direct_light;
  DeviceTaskResult* LUM_RESTRICT task_results;
  DeviceTaskQueue* LUM_RESTRICT task_queues;
  uint32_t* LUM_RESTRICT task_result_live;
  uint32_t* LUM_RESTRICT task_work_pending;
  uint32_t* LUM_RESTRICT resident_task_count;
  uint16_t* LUM_RESTRICT trace_counts;
  uint16_t* LUM_RESTRICT task_counts;
  uint16_t* LUM_RESTRICT task_offsets;
  float* LUM_RESTRICT frame_first_moment[FRAME_CHANNEL_COUNT];
  float* LUM_RESTRICT frame_second_moment_luminance;
  float* LUM_RESTRICT frame_result[FRAME_CHANNEL_COUNT];
  float* LUM_RESTRICT frame_output[FRAME_CHANNEL_COUNT];
  GBufferMetaData* LUM_RESTRICT gbuffer_meta;
  // DeviceAdaptiveSampler
  uint32_t* LUM_RESTRICT stage_sample_counts;
  uint32_t* LUM_RESTRICT adaptive_sampling_block_task_offsets;
  uint32_t* LUM_RESTRICT adaptive_sampling_subtile_block_index;
  uint32_t* LUM_RESTRICT adaptive_sampling_block_sample_counts;
  uint8_t* LUM_RESTRICT adaptive_sampling_block_device_ids;
  uint32_t* LUM_RESTRICT adaptive_sampling_slot_block_ids;
  uint32_t* LUM_RESTRICT adaptive_sampling_chunk_block_sample_counts;
  uint32_t* LUM_RESTRICT adaptive_sampling_chunk_block_sample_offsets;
  // DeviceTextureManager
  const DeviceTextureObject* LUM_RESTRICT textures;
  // DeviceMaterialManager
  const DeviceMaterialCompressed* LUM_RESTRICT materials;
  // DeviceMeshInstanceManager
  const DeviceTriangleVertex** LUM_RESTRICT vertices;
  const DeviceTriangleTexture** LUM_RESTRICT texture_triangles;
  const DeviceTransform* LUM_RESTRICT instance_transforms;
  const uint32_t* LUM_RESTRICT instance_mesh_ids;
  // DeviceLightTree
  const DeviceLightTreeRootHeader* LUM_RESTRICT light_tree_root;
  const DeviceLightTreeNode* LUM_RESTRICT light_tree_nodes;
  const TriangleHandle* LUM_RESTRICT light_tree_tri_handle_map;
  // DeviceParticlesHandle
  const float4* LUM_RESTRICT particle_spheres;
  // DeviceSkyStars
  const Star* LUM_RESTRICT stars;
  const uint32_t* LUM_RESTRICT stars_offsets;
  // DevicePhysicalCamera
  const DeviceCameraInterface* LUM_RESTRICT camera_interfaces;
  const DeviceCameraMedium* LUM_RESTRICT camera_media;
  // DeviceEmbeddedData
  const uint16_t* LUM_RESTRICT bluenoise_1D;
  const uint32_t* LUM_RESTRICT bluenoise_2D;
  const float* LUM_RESTRICT bridge_lut;
  // DeviceAbort
  uint32_t* LUM_RESTRICT abort_flag;  // Could be used for general execution flags in the future
} typedef DevicePointers;

struct DeviceExecutionState {
  uint8_t undersampling;
  uint8_t max_depth;
  DeviceSampleAllocation sample_allocation;
  uint32_t adaptive_sampling_accumulated_stages[ADAPTIVE_SAMPLER_NUM_STAGES + 1];
  DeviceExecutionFlags flags;
} typedef DeviceExecutionState;

struct DeviceExecutionConfiguration {
  uint32_t num_blocks;
  uint32_t num_tasks_per_thread;
} typedef DeviceExecutionConfiguration;

enum DeviceConstantMemoryMember {
  DEVICE_CONSTANT_MEMORY_MEMBER_PTRS,
  DEVICE_CONSTANT_MEMORY_MEMBER_SETTINGS,
  DEVICE_CONSTANT_MEMORY_MEMBER_CAMERA,
  DEVICE_CONSTANT_MEMORY_MEMBER_OCEAN,
  DEVICE_CONSTANT_MEMORY_MEMBER_SKY,
  DEVICE_CONSTANT_MEMORY_MEMBER_CLOUD,
  DEVICE_CONSTANT_MEMORY_MEMBER_FOG,
  DEVICE_CONSTANT_MEMORY_MEMBER_PARTICLES,
  DEVICE_CONSTANT_MEMORY_MEMBER_CAMERA_AUX,
  DEVICE_CONSTANT_MEMORY_MEMBER_OPTIX_BVH,
  DEVICE_CONSTANT_MEMORY_MEMBER_MOON_TEX,
  DEVICE_CONSTANT_MEMORY_MEMBER_SKY_LUT_TEX,
  DEVICE_CONSTANT_MEMORY_MEMBER_SKY_HDRI_TEX,
  DEVICE_CONSTANT_MEMORY_MEMBER_BSDF_LUT_TEX,
  DEVICE_CONSTANT_MEMORY_MEMBER_CLOUD_NOISE_TEX,
  DEVICE_CONSTANT_MEMORY_MEMBER_CLOUD_SHADOW_TEX,
  DEVICE_CONSTANT_MEMORY_MEMBER_SPECTRAL_LUT_TEX,
  DEVICE_CONSTANT_MEMORY_MEMBER_CONFIG,
  DEVICE_CONSTANT_MEMORY_MEMBER_STATE,

  DEVICE_CONSTANT_MEMORY_MEMBER_COUNT
} typedef DeviceConstantMemoryMember;

struct DeviceConstantMemory {
  // DEVICE_CONSTANT_MEMORY_MEMBER_PTRS
  DevicePointers ptrs;
  // DEVICE_CONSTANT_MEMORY_MEMBER_SETTINGS
  DeviceRendererSettings settings;
  // DEVICE_CONSTANT_MEMORY_MEMBER_CAMERA
  DeviceCamera camera;
  // DEVICE_CONSTANT_MEMORY_MEMBER_OCEAN
  DeviceOcean ocean;
  // DEVICE_CONSTANT_MEMORY_MEMBER_SKY
  DeviceSky sky;
  // DEVICE_CONSTANT_MEMORY_MEMBER_CLOUD
  DeviceCloud cloud;
  // DEVICE_CONSTANT_MEMORY_MEMBER_FOG
  DeviceFog fog;
  // DEVICE_CONSTANT_MEMORY_MEMBER_PARTICLES
  DeviceParticles particles;
  // DEVICE_CONSTANT_MEMORY_MEMBER_CAMERA_AUX
  DeviceCameraAux camera_aux;
  // DEVICE_CONSTANT_MEMORY_MEMBER_OPTIX_BVH
  OptixTraversableHandle optix_bvh;
  OptixTraversableHandle optix_bvh_particles;
  OptixTraversableHandle optix_bvh_light;
  // DEVICE_CONSTANT_MEMORY_MEMBER_MOON_TEX
  DeviceTextureObject moon_albedo_tex;
  DeviceTextureObject moon_normal_tex;
  // DEVICE_CONSTANT_MEMORY_MEMBER_SKY_LUT_TEX
  DeviceTextureObject sky_lut_transmission_high_tex;
  DeviceTextureObject sky_lut_transmission_low_tex;
  DeviceTextureObject sky_lut_multiscattering_high_tex;
  DeviceTextureObject sky_lut_multiscattering_low_tex;
  // DEVICE_CONSTANT_MEMORY_MEMBER_SKY_HDRI_TEX
  DeviceTextureObject sky_hdri_color_tex;
  DeviceTextureObject sky_hdri_shadow_tex;
  // DEVICE_CONSTANT_MEMORY_MEMBER_BSDF_LUT_TEX
  DeviceTextureObject bsdf_lut_conductor;
  DeviceTextureObject bsdf_lut_glossy;
  DeviceTextureObject bsdf_lut_dielectric;
  DeviceTextureObject bsdf_lut_dielectric_inv;
  // DEVICE_CONSTANT_MEMORY_MEMBER_CLOUD_NOISE_TEX
  DeviceTextureObject cloud_noise_shape_tex;
  DeviceTextureObject cloud_noise_detail_tex;
  DeviceTextureObject cloud_noise_weather_tex;
  // DEVICE_CONSTANT_MEMORY_MEMBER_CLOUD_SHADOW_TEX
  DeviceTextureObject cloud_shadow_tex;
  // DEVICE_CONSTANT_MEMORY_MEMBER_SPECTRAL_LUT_TEX
  DeviceTextureObject spectral_xy_lut_tex;
  DeviceTextureObject spectral_z_lut_tex;
  // DEVICE_CONSTANT_MEMORY_MEMBER_CONFIG
  DeviceExecutionConfiguration config;
  // DEVICE_CONSTANT_MEMORY_MEMBER_STATE
  DeviceExecutionState state;
} typedef DeviceConstantMemory;

#endif /* LUMINARY_DEVICE_UTILS_H */
