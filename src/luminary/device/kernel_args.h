#ifndef LUMINARY_KERNEL_ARGS_H
#define LUMINARY_KERNEL_ARGS_H

#include "device_utils.h"

struct KernelArgsBufferAdd {
  float* dst;
  const float* src;
  uint32_t num_elements;
} typedef KernelArgsBufferAdd;

struct KernelArgsBufferMergeErrorThreshold {
  float* dst;
  const float* src;
  const uint32_t* src_block_sample_counts;
  uint32_t element_offset;
  uint32_t num_elements;
  uint32_t block_grid_width;
} typedef KernelArgsBufferMergeErrorThreshold;

struct KernelArgsBufferMergeErrorThresholdCounts {
  uint32_t* dst;
  const uint32_t* src;
  uint32_t num_blocks;
} typedef KernelArgsBufferMergeErrorThresholdCounts;

struct KernelArgsBSDFGenerateSSLUT {
  uint16_t* dst;
} typedef KernelArgsBSDFGenerateSSLUT;

struct KernelArgsBSDFGenerateGlossyLUT {
  uint16_t* dst;
  const uint16_t* src_energy_ss;
} typedef KernelArgsBSDFGenerateGlossyLUT;

struct KernelArgsBSDFGenerateDielectricLUT {
  uint16_t* dst;
  uint16_t* dst_inv;
} typedef KernelArgsBSDFGenerateDielectricLUT;

struct KernelArgsCloudComputeShapeNoise {
  uint32_t dim;
  uint8_t* tex;
} typedef KernelArgsCloudComputeShapeNoise;

struct KernelArgsCloudComputeDetailNoise {
  uint32_t dim;
  uint8_t* tex;
} typedef KernelArgsCloudComputeDetailNoise;

struct KernelArgsCloudComputeWeatherNoise {
  uint32_t dim;
  float seed;
  uint8_t* tex;
  uint32_t ld;
} typedef KernelArgsCloudComputeWeatherNoise;

struct KernelArgsCloudComputeShadowMap {
  uint32_t dim;
  uint32_t ld;
  float4* tex;
} typedef KernelArgsCloudComputeShadowMap;

struct KernelArgsSkyComputeHDRI {
  float4* dst_color;
  float* dst_shadow;
  uint32_t dim;
  uint32_t ld_color;
  uint32_t ld_shadow;
  vec3 origin;
  uint32_t sample_count;
  uint32_t pixel_offset;
} typedef KernelArgsSkyComputeHDRI;

struct KernelArgsSkyComputeTransmittanceLUT {
  float4* dst_low;
  float4* dst_high;
} typedef KernelArgsSkyComputeTransmittanceLUT;

struct KernelArgsSkyComputeMultiscatteringLUT {
  DeviceTextureObject transmission_low_tex;
  DeviceTextureObject transmission_high_tex;
  float4* dst_low;
  float4* dst_high;
} typedef KernelArgsSkyComputeMultiscatteringLUT;

struct KernelArgsParticleGenerate {
  uint32_t count;
  uint32_t seed;
  float radius;
  float radius_variation;
  float4* vertex_buffer;
} typedef KernelArgsParticleGenerate;

struct KernelArgsLightComputeIntensity {
  const uint32_t* mesh_ids;
  const uint32_t* triangle_ids;
  uint32_t lights_count;
  float* dst_intensities;
} typedef KernelArgsLightComputeIntensity;

struct DeviceOutputPixel {
  RGBF color;
  float variance;
  uint32_t sample_count : (PATH_ID_SAMPLE_BITS + 1);
  uint32_t tasks_per_pixel : (31 - PATH_ID_SAMPLE_BITS);
} typedef DeviceOutputPixel;

struct KernelArgsAccumulationGenerateResult {
  DeviceOutputPixel* snapshot;
  uint32_t undersampling;
  bool replay;
} typedef KernelArgsAccumulationGenerateResult;

struct KernelArgsGenerateFinalImage {
  LuminaryTonemapParams tonemap_params;
  uint8_t undersampling;
} typedef KernelArgsGenerateFinalImage;

struct KernelArgsConvertRGBFToARGB8 {
  ARGB8* dst;
  uint32_t width;
  uint32_t height;
  uint8_t undersampling;
} typedef KernelArgsConvertRGBFToARGB8;

struct KernelArgsConvertTextureRGBFToARGB8 {
  float4* src;
  ARGB8* dst;
  uint32_t src_width;
  uint32_t src_height;
  uint32_t src_ld;
  uint32_t dst_width;
  uint32_t dst_height;
  uint32_t completed_pixels;
} typedef KernelArgsConvertTextureRGBFToARGB8;

struct KernelArgsPostImageDownsample {
  const float* src;
  uint32_t sw;
  uint32_t sh;
  float* dst;
  uint32_t tw;
  uint32_t th;
  float threshold;
} typedef KernelArgsPostImageDownsample;

struct KernelArgsPostImageUpsample {
  const float* src;
  uint32_t sw;
  uint32_t sh;
  float* dst;
  const float* base;
  uint32_t tw;
  uint32_t th;
  float sa;
  float sb;
} typedef KernelArgsPostImageUpsample;

struct KernelArgsOMMLevel0Format4 {
  uint32_t mesh_id;
  uint32_t triangle_count;
  uint8_t max_num_levels;
  uint8_t* dst;
  uint8_t* level_record;
  uint32_t* offset_record;
  uint32_t* dst_tri_work;
  uint32_t* work_counter;
} typedef KernelArgsOMMLevel0Format4;

struct KernelArgsOMMRefineFormat4 {
  uint32_t mesh_id;
  uint32_t triangle_count;
  uint8_t max_num_levels;
  uint8_t* dst;
  const uint8_t* src;
  uint8_t* level_record;
  uint32_t* offset_record;
  const uint32_t dst_level;
  const uint32_t* src_tri_work;
  uint32_t* dst_tri_work;
  uint32_t* work_counter;
} typedef KernelArgsOMMRefineFormat4;

struct KernelArgsOMMGatherArrayFormat4 {
  uint32_t triangle_count;
  uint8_t* dst;
  const uint8_t* src[OPTIX_OPACITY_MICROMAP_MAX_SUBDIVISION_LEVEL];
  const uint8_t* level_record;
  const uint32_t* offset_record;
  const OptixOpacityMicromapDesc* desc;
} typedef KernelArgsOMMGatherArrayFormat4;

struct KernelArgsMipmapGenerateLevel3DRGBA8 {
  CUtexObject src;
  CUsurfObject dst;
  uint16_t width;
  uint16_t height;
  uint16_t depth;
} typedef KernelArgsMipmapGenerateLevel3DRGBA8;

struct KernelArgsMipmapGenerateLevel2DRGBA8 {
  CUtexObject src;
  CUsurfObject dst;
  uint16_t width;
  uint16_t height;
} typedef KernelArgsMipmapGenerateLevel2DRGBA8;

struct KernelArgsMipmapGenerateLevel3DRGBA16 {
  CUtexObject src;
  CUsurfObject dst;
  uint16_t width;
  uint16_t height;
  uint16_t depth;
} typedef KernelArgsMipmapGenerateLevel3DRGBA16;

struct KernelArgsMipmapGenerateLevel2DRGBA16 {
  CUtexObject src;
  CUsurfObject dst;
  uint16_t width;
  uint16_t height;
} typedef KernelArgsMipmapGenerateLevel2DRGBA16;

struct KernelArgsMipmapGenerateLevel3DRGBAF {
  CUtexObject src;
  CUsurfObject dst;
  uint16_t width;
  uint16_t height;
  uint16_t depth;
} typedef KernelArgsMipmapGenerateLevel3DRGBAF;

struct KernelArgsMipmapGenerateLevel2DRGBAF {
  CUtexObject src;
  CUsurfObject dst;
  uint16_t width;
  uint16_t height;
} typedef KernelArgsMipmapGenerateLevel2DRGBAF;

struct KernelArgsAdaptiveSamplingBlockReduceVariance {
  uint32_t num_adaptive_sampling_blocks;
  float* dst_block_variance;
  uint32_t width;
  uint32_t current_stage_id;
} typedef KernelArgsAdaptiveSamplingBlockReduceVariance;

struct KernelArgsAdaptiveSamplingInflateVariance {
  float* src_block_variance;
  float4* dst_inflated_variance;
  uint32_t count;
} typedef KernelArgsAdaptiveSamplingInflateVariance;

struct KernelArgsAdaptiveSamplingDeflateAndSumVariance {
  float4* src_inflated_variance;
  float* dst_filtered_variance;
  float* dst_sum_variance;
  uint32_t count;
} typedef KernelArgsAdaptiveSamplingDeflateAndSumVariance;

struct KernelArgsAdaptiveSamplingComputeStageSampleCounts {
  float* src_block_variance;
  float* src_sum_variance;
  uint32_t num_adaptive_sampling_blocks;
  uint32_t current_stage_id;
  uint32_t max_sampling_rate;
  uint32_t avg_sampling_rate;
} typedef KernelArgsAdaptiveSamplingComputeStageSampleCounts;

struct KernelArgsAdaptiveSamplingComputeStageTotalTaskCounts {
  uint32_t num_adaptive_sampling_blocks;
  uint8_t stage_id;
  uint32_t* dst;
} typedef KernelArgsAdaptiveSamplingComputeStageTotalTaskCounts;

struct KernelArgsAdaptiveSamplingComputeTasksPerBlock {
  uint32_t num_adaptive_sampling_blocks;
  uint8_t stage_id;
  uint32_t* dst;
} typedef KernelArgsAdaptiveSamplingComputeTasksPerBlock;

struct KernelArgsAdaptiveSamplingComputeBlockSum {
  uint32_t* thread_prefix_sum;
  uint32_t* warp_prefix_sum;
  uint32_t thread_count;
  uint32_t warp_count;
} typedef KernelArgsAdaptiveSamplingComputeBlockSum;

struct KernelArgsAdaptiveSamplingComputePrefixSum {
  uint32_t* thread_prefix_sum;
  uint32_t* warp_prefix_sum;
  uint32_t thread_count;
  uint32_t warp_count;
} typedef KernelArgsAdaptiveSamplingComputePrefixSum;

struct KernelArgsAdaptiveSamplingComputeTileBlockRanges {
  uint32_t* block_prefix_sum;
  uint32_t* dst;
  uint32_t block_count;
  uint32_t tasks_per_tile;
  uint32_t tile_count;
} typedef KernelArgsAdaptiveSamplingComputeTileBlockRanges;

struct KernelArgsAdaptiveSamplingComputeErrorThresholdChunk {
  uint32_t slot_count;
  uint32_t block_grid_width;
  uint32_t block_grid_height;
  uint32_t initial_samples;
  uint32_t init_only;
  float error_threshold;
  uint32_t* dst_block_task_counts;
  uint32_t* dst_total_tasks;
  uint32_t* dst_converged_pixels;
} typedef KernelArgsAdaptiveSamplingComputeErrorThresholdChunk;

struct KernelArgsTasksCreateErrorThreshold {
  uint32_t slot_count;
  uint32_t block_grid_width;
  uint32_t total_tasks;
} typedef KernelArgsTasksCreateErrorThreshold;

#endif /* LUMINARY_KERNEL_ARGS_H */
