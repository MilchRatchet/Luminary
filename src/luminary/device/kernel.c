#include "kernel.h"

#include "device.h"
#include "internal_error.h"
#include "kernel_args.h"

struct CUDAKernelConfig {
  const char* name;
  size_t param_size;
} typedef CUDAKernelConfig;

static const CUDAKernelConfig cuda_kernel_configs[CUDA_KERNEL_TYPE_COUNT] = {
  [CUDA_KERNEL_TYPE_TASKS_CREATE]                   = {.name = "tasks_create", .param_size = 0},
  [CUDA_KERNEL_TYPE_TASKS_CREATE_ADAPTIVE_SAMPLING] = {.name = "tasks_create_adaptive_sampling", .param_size = 0},
  [CUDA_KERNEL_TYPE_TASKS_CREATE_ERROR_THRESHOLD] =
    {.name = "tasks_create_error_threshold", .param_size = sizeof(KernelArgsTasksCreateErrorThreshold)},
  [CUDA_KERNEL_TYPE_TASKS_SORT]                   = {.name = "tasks_sort", .param_size = 0},
  [CUDA_KERNEL_TYPE_GEOMETRY_PROCESS_TASKS]       = {.name = "geometry_process_tasks", .param_size = 0},
  [CUDA_KERNEL_TYPE_GEOMETRY_PROCESS_TASKS_DEBUG] = {.name = "geometry_process_tasks_debug", .param_size = 0},
  [CUDA_KERNEL_TYPE_BSDF_GENERATE_SS_LUT]         = {.name = "bsdf_generate_ss_lut", .param_size = sizeof(KernelArgsBSDFGenerateSSLUT)},
  [CUDA_KERNEL_TYPE_BSDF_GENERATE_GLOSSY_LUT] = {.name = "bsdf_generate_glossy_lut", .param_size = sizeof(KernelArgsBSDFGenerateGlossyLUT)},
  [CUDA_KERNEL_TYPE_BSDF_GENERATE_DIELECTRIC_LUT] =
    {.name = "bsdf_generate_dielectric_lut", .param_size = sizeof(KernelArgsBSDFGenerateDielectricLUT)},
  [CUDA_KERNEL_TYPE_OCEAN_PROCESS_TASKS]             = {.name = "ocean_process_tasks", .param_size = 0},
  [CUDA_KERNEL_TYPE_OCEAN_PROCESS_TASKS_DEBUG]       = {.name = "ocean_process_tasks_debug", .param_size = 0},
  [CUDA_KERNEL_TYPE_SKY_PROCESS_TASKS]               = {.name = "sky_process_tasks", .param_size = 0},
  [CUDA_KERNEL_TYPE_SKY_PROCESS_TASKS_DEBUG]         = {.name = "sky_process_tasks_debug", .param_size = 0},
  [CUDA_KERNEL_TYPE_SKY_PROCESS_INSCATTERING_EVENTS] = {.name = "sky_process_inscattering_events", .param_size = 0},
  [CUDA_KERNEL_TYPE_SKY_COMPUTE_HDRI]                = {.name = "sky_compute_hdri", .param_size = sizeof(KernelArgsSkyComputeHDRI)},
  [CUDA_KERNEL_TYPE_SKY_COMPUTE_TRANSMITTANCE_LUT] =
    {.name = "sky_compute_transmittance_lut", .param_size = sizeof(KernelArgsSkyComputeTransmittanceLUT)},
  [CUDA_KERNEL_TYPE_SKY_COMPUTE_MULTISCATTERING_LUT] =
    {.name = "sky_compute_multiscattering_lut", .param_size = sizeof(KernelArgsSkyComputeMultiscatteringLUT)},
  [CUDA_KERNEL_TYPE_CLOUD_COMPUTE_SHAPE_NOISE] =
    {.name = "cloud_compute_shape_noise", .param_size = sizeof(KernelArgsCloudComputeShapeNoise)},
  [CUDA_KERNEL_TYPE_CLOUD_COMPUTE_DETAIL_NOISE] =
    {.name = "cloud_compute_detail_noise", .param_size = sizeof(KernelArgsCloudComputeDetailNoise)},
  [CUDA_KERNEL_TYPE_CLOUD_COMPUTE_WEATHER_NOISE] =
    {.name = "cloud_compute_weather_noise", .param_size = sizeof(KernelArgsCloudComputeWeatherNoise)},
  [CUDA_KERNEL_TYPE_CLOUD_COMPUTE_SHADOW_MAP] = {.name = "cloud_compute_shadow_map", .param_size = sizeof(KernelArgsCloudComputeShadowMap)},
  [CUDA_KERNEL_TYPE_CLOUD_PROCESS_TASKS]      = {.name = "cloud_process_tasks", .param_size = 0},
  [CUDA_KERNEL_TYPE_VOLUME_PROCESS_INSCATTERING]  = {.name = "volume_process_inscattering", .param_size = 0},
  [CUDA_KERNEL_TYPE_VOLUME_PROCESS_EVENTS]        = {.name = "volume_process_events", .param_size = 0},
  [CUDA_KERNEL_TYPE_VOLUME_PROCESS_TASKS]         = {.name = "volume_process_tasks", .param_size = 0},
  [CUDA_KERNEL_TYPE_PARTICLE_PROCESS_TASKS]       = {.name = "particle_process_tasks", .param_size = 0},
  [CUDA_KERNEL_TYPE_PARTICLE_PROCESS_TASKS_DEBUG] = {.name = "particle_process_tasks_debug", .param_size = 0},
  [CUDA_KERNEL_TYPE_PARTICLE_GENERATE]            = {.name = "particle_generate", .param_size = sizeof(KernelArgsParticleGenerate)},
  [CUDA_KERNEL_TYPE_LIGHT_COMPUTE_INTENSITY] = {.name = "light_compute_intensity", .param_size = sizeof(KernelArgsLightComputeIntensity)},
  [CUDA_KERNEL_TYPE_ACCUMULATION_COLLECT_RESULTS]              = {.name = "accumulation_collect_results", .param_size = 0},
  [CUDA_KERNEL_TYPE_ACCUMULATION_COLLECT_RESULTS_FIRST_SAMPLE] = {.name = "accumulation_collect_results_first_sample", .param_size = 0},
  [CUDA_KERNEL_TYPE_ACCUMULATION_GENERATE_RESULT] =
    {.name = "accumulation_generate_result", .param_size = sizeof(KernelArgsAccumulationGenerateResult)},
  [CUDA_KERNEL_TYPE_ACCUMULATION_GENERATE_RESULT_UNDERSAMPLING] =
    {.name = "accumulation_generate_result_undersampling", .param_size = sizeof(KernelArgsAccumulationGenerateResult)},
  [CUDA_KERNEL_TYPE_GENERATE_FINAL_IMAGE]  = {.name = "generate_final_image", .param_size = sizeof(KernelArgsGenerateFinalImage)},
  [CUDA_KERNEL_TYPE_CONVERT_RGBF_TO_ARGB8] = {.name = "convert_RGBF_to_ARGB8", .param_size = sizeof(KernelArgsConvertRGBFToARGB8)},
  [CUDA_KERNEL_TYPE_CONVERT_TEXTURE_RGBF_TO_ARGB8] =
    {.name = "convert_texture_RGBF_to_ARGB8", .param_size = sizeof(KernelArgsConvertTextureRGBFToARGB8)},
  [CUDA_KERNEL_TYPE_POST_IMAGE_DOWNSAMPLE] = {.name = "post_image_downsample", .param_size = sizeof(KernelArgsPostImageDownsample)},
  [CUDA_KERNEL_TYPE_POST_IMAGE_UPSAMPLE]   = {.name = "post_image_upsample", .param_size = sizeof(KernelArgsPostImageUpsample)},
  [CUDA_KERNEL_TYPE_OMM_LEVEL_0_FORMAT_4]  = {.name = "omm_level_0_format_4", .param_size = sizeof(KernelArgsOMMLevel0Format4)},
  [CUDA_KERNEL_TYPE_OMM_REFINE_FORMAT_4]   = {.name = "omm_refine_format_4", .param_size = sizeof(KernelArgsOMMRefineFormat4)},
  [CUDA_KERNEL_TYPE_OMM_GATHER_ARRAY_FORMAT_4] =
    {.name = "omm_gather_array_format_4", .param_size = sizeof(KernelArgsOMMGatherArrayFormat4)},
  [CUDA_KERNEL_TYPE_BUFFER_ADD] = {.name = "buffer_add", .param_size = sizeof(KernelArgsBufferAdd)},
  [CUDA_KERNEL_TYPE_BUFFER_MERGE_ERROR_THRESHOLD] =
    {.name = "buffer_merge_error_threshold", .param_size = sizeof(KernelArgsBufferMergeErrorThreshold)},
  [CUDA_KERNEL_TYPE_BUFFER_MERGE_ERROR_THRESHOLD_COUNTS] =
    {.name = "buffer_merge_error_threshold_counts", .param_size = sizeof(KernelArgsBufferMergeErrorThresholdCounts)},
  [CUDA_KERNEL_TYPE_MIPMAP_GENERATE_LEVEL_3D_RGBA8] =
    {.name = "mipmap_generate_level_3D_RGBA8", .param_size = sizeof(KernelArgsMipmapGenerateLevel3DRGBA8)},
  [CUDA_KERNEL_TYPE_MIPMAP_GENERATE_LEVEL_2D_RGBA8] =
    {.name = "mipmap_generate_level_2D_RGBA8", .param_size = sizeof(KernelArgsMipmapGenerateLevel2DRGBA8)},
  [CUDA_KERNEL_TYPE_MIPMAP_GENERATE_LEVEL_3D_RGBA16] =
    {.name = "mipmap_generate_level_3D_RGBA16", .param_size = sizeof(KernelArgsMipmapGenerateLevel3DRGBA16)},
  [CUDA_KERNEL_TYPE_MIPMAP_GENERATE_LEVEL_2D_RGBA16] =
    {.name = "mipmap_generate_level_2D_RGBA16", .param_size = sizeof(KernelArgsMipmapGenerateLevel2DRGBA16)},
  [CUDA_KERNEL_TYPE_MIPMAP_GENERATE_LEVEL_3D_RGBAF] =
    {.name = "mipmap_generate_level_3D_RGBAF", .param_size = sizeof(KernelArgsMipmapGenerateLevel3DRGBAF)},
  [CUDA_KERNEL_TYPE_MIPMAP_GENERATE_LEVEL_2D_RGBAF] =
    {.name = "mipmap_generate_level_2D_RGBAF", .param_size = sizeof(KernelArgsMipmapGenerateLevel2DRGBAF)},
  [CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_BLOCK_REDUCE_VARIANCE] =
    {.name = "adaptive_sampling_block_reduce_variance", .param_size = sizeof(KernelArgsAdaptiveSamplingBlockReduceVariance)},
  [CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_INFLATE_VARIANCE] =
    {.name = "adaptive_sampling_inflate_variance", .param_size = sizeof(KernelArgsAdaptiveSamplingInflateVariance)},
  [CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_DEFLATE_AND_SUM_VARIANCE] =
    {.name = "adaptive_sampling_deflate_and_sum_variance", .param_size = sizeof(KernelArgsAdaptiveSamplingDeflateAndSumVariance)},
  [CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_COMPUTE_STAGE_SAMPLE_COUNTS] =
    {.name = "adaptive_sampling_compute_stage_sample_counts", .param_size = sizeof(KernelArgsAdaptiveSamplingComputeStageSampleCounts)},
  [CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_COMPUTE_STAGE_TOTAL_TASK_COUNTS] =
    {.name       = "adaptive_sampling_compute_stage_total_task_counts",
     .param_size = sizeof(KernelArgsAdaptiveSamplingComputeStageTotalTaskCounts)},
  [CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_COMPUTE_TASKS_PER_BLOCK] =
    {.name = "adaptive_sampling_compute_tasks_per_block", .param_size = sizeof(KernelArgsAdaptiveSamplingComputeTasksPerBlock)},
  [CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_COMPUTE_BLOCK_SUM] =
    {.name = "adaptive_sampling_compute_block_sum", .param_size = sizeof(KernelArgsAdaptiveSamplingComputeBlockSum)},
  [CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_COMPUTE_PREFIX_SUM] =
    {.name = "adaptive_sampling_compute_prefix_sum", .param_size = sizeof(KernelArgsAdaptiveSamplingComputePrefixSum)},
  [CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_COMPUTE_TILE_BLOCK_RANGES] =
    {.name = "adaptive_sampling_compute_tile_block_ranges", .param_size = sizeof(KernelArgsAdaptiveSamplingComputeTileBlockRanges)},
  [CUDA_KERNEL_TYPE_ADAPTIVE_SAMPLING_COMPUTE_ERROR_THRESHOLD_CHUNK] =
    {.name = "adaptive_sampling_compute_error_threshold_chunk", .param_size = sizeof(KernelArgsAdaptiveSamplingComputeErrorThresholdChunk)},
};
LUM_STATIC_SIZE_ASSERT(cuda_kernel_configs, sizeof(CUDAKernelConfig) * CUDA_KERNEL_TYPE_COUNT);

LuminaryResult kernel_create(CUDAKernel** kernel, Device* device, CUlibrary library, CUDAKernelType type) {
  __CHECK_NULL_ARGUMENT(kernel);
  __CHECK_NULL_ARGUMENT(device);
  __CHECK_NULL_ARGUMENT(library);

  __FAILURE_HANDLE(host_malloc(kernel, sizeof(CUDAKernel)));
  memset(*kernel, 0, sizeof(CUDAKernel));

  (*kernel)->type = type;

  const CUDAKernelConfig* config = cuda_kernel_configs + type;

  CUresult result = cuLibraryGetKernel(&(*kernel)->cuda_kernel, library, config->name);

  if (result != CUDA_SUCCESS) {
    __RETURN_ERROR(LUMINARY_ERROR_CUDA, "Kernel %s failed to load.", config->name);
  }

  (*kernel)->param_size = config->param_size;

  uint32_t shared_memory_size;
  CUDA_FAILURE_HANDLE(
    cuKernelGetAttribute((int*) &shared_memory_size, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, (*kernel)->cuda_kernel, device->cuda_device));

  (*kernel)->shared_memory_size = shared_memory_size;

  uint32_t optimal_block_size = MAX_THREADS_PER_BLOCK;

  // We can only optimize the block size if we don't do inter-warp operations.
  if (shared_memory_size == 0) {
    uint32_t optimal_resident_threads = 0;

    // cuOccupancyMaxPotentialBlockSize always just returns 128 even when it is possible to use smaller blocks.
    for (uint32_t block_size = WARP_SIZE; block_size <= MAX_THREADS_PER_BLOCK; block_size *= 2) {
      uint32_t num_blocks;
      CUDA_FAILURE_HANDLE(
        cuOccupancyMaxActiveBlocksPerMultiprocessor((int*) &num_blocks, (CUfunction) (*kernel)->cuda_kernel, block_size, 0));

      const uint32_t num_threads = block_size * num_blocks;

      if (num_threads <= optimal_resident_threads)
        break;

      optimal_block_size       = block_size;
      optimal_resident_threads = num_threads;
    }
  }

  (*kernel)->optimal_block_size  = optimal_block_size;
  (*kernel)->default_block_count = device->properties.optimal_block_count * (MAX_THREADS_PER_BLOCK / (*kernel)->optimal_block_size);

  return LUMINARY_SUCCESS;
}

LuminaryResult kernel_execute(CUDAKernel* kernel, CUstream stream) {
  __CHECK_NULL_ARGUMENT(kernel);

  CUlaunchConfig launch_config;

  launch_config.blockDimX      = kernel->optimal_block_size;
  launch_config.blockDimY      = 1;
  launch_config.blockDimZ      = 1;
  launch_config.gridDimX       = kernel->default_block_count;
  launch_config.gridDimY       = 1;
  launch_config.gridDimZ       = 1;
  launch_config.sharedMemBytes = 0;
  launch_config.hStream        = stream;
  launch_config.attrs          = (CUlaunchAttribute*) 0;
  launch_config.numAttrs       = 0;

  CUDA_FAILURE_HANDLE(cuLaunchKernelEx(&launch_config, (CUfunction) kernel->cuda_kernel, (void**) 0, (void**) 0));

  return LUMINARY_SUCCESS;
}

LuminaryResult kernel_execute_with_args(CUDAKernel* kernel, void* arg_struct, CUstream stream) {
  __CHECK_NULL_ARGUMENT(kernel);

  CUlaunchConfig launch_config;

  launch_config.blockDimX      = kernel->optimal_block_size;
  launch_config.blockDimY      = 1;
  launch_config.blockDimZ      = 1;
  launch_config.gridDimX       = kernel->default_block_count;
  launch_config.gridDimY       = 1;
  launch_config.gridDimZ       = 1;
  launch_config.sharedMemBytes = 0;
  launch_config.hStream        = stream;
  launch_config.attrs          = (CUlaunchAttribute*) 0;
  launch_config.numAttrs       = 0;

  CUDA_FAILURE_HANDLE(cuLaunchKernelEx(&launch_config, (CUfunction) kernel->cuda_kernel, &arg_struct, (void**) 0));

  return LUMINARY_SUCCESS;
}

LuminaryResult kernel_execute_custom(
  CUDAKernel* kernel, uint32_t block_dim_x, uint32_t block_dim_y, uint32_t block_dim_z, uint32_t grid_dim_x, uint32_t grid_dim_y,
  uint32_t grid_dim_z, void* arg_struct, CUstream stream) {
  __CHECK_NULL_ARGUMENT(kernel);

  CUlaunchConfig launch_config;

  launch_config.blockDimX      = block_dim_x;
  launch_config.blockDimY      = block_dim_y;
  launch_config.blockDimZ      = block_dim_z;
  launch_config.gridDimX       = grid_dim_x;
  launch_config.gridDimY       = grid_dim_y;
  launch_config.gridDimZ       = grid_dim_z;
  launch_config.sharedMemBytes = 0;
  launch_config.hStream        = stream;
  launch_config.attrs          = (CUlaunchAttribute*) 0;
  launch_config.numAttrs       = 0;

  CUDA_FAILURE_HANDLE(cuLaunchKernelEx(&launch_config, (CUfunction) kernel->cuda_kernel, &arg_struct, (void**) 0));

  return LUMINARY_SUCCESS;
}

LuminaryResult kernel_get_name(CUDAKernel* kernel, const char** name) {
  __CHECK_NULL_ARGUMENT(kernel);
  __CHECK_NULL_ARGUMENT(name);

  const CUDAKernelConfig* config = cuda_kernel_configs + kernel->type;

  *name = config->name;

  return LUMINARY_SUCCESS;
}

LuminaryResult kernel_destroy(CUDAKernel** kernel) {
  __CHECK_NULL_ARGUMENT(kernel);
  __CHECK_NULL_ARGUMENT(*kernel);

  __FAILURE_HANDLE(host_free(kernel));

  return LUMINARY_SUCCESS;
}
