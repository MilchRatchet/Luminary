/*
  Copyright (C) 2021-2025 Max Jenke

  This program is free software: you can redistribute it and/or modify
  it under the terms of the GNU Affero General Public License as published
  by the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  This program is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU Affero General Public License for more details.

  You should have received a copy of the GNU Affero General Public License
  along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

#ifndef LUMINARY_API_STRUCTS_H
#define LUMINARY_API_STRUCTS_H

#include <luminary/api_utils.h>

////////////////////////////////////////////////////////////////////
// Host
////////////////////////////////////////////////////////////////////

#define LUMINARY_HOST_CREATE_INFO_DEVICE_MASK_ALL_DEVICES (0xFFFFFFFF)

struct LuminaryHostCreateInfo {
  /// A bitmask to define which device should be enabled. Any bits
  /// above the number of available devices are ignored.
  uint32_t device_mask;
} typedef LuminaryHostCreateInfo;

////////////////////////////////////////////////////////////////////
// General
////////////////////////////////////////////////////////////////////

// 3 bits reserved
LUMINARY_API enum LuminaryShadingMode {
  LUMINARY_SHADING_MODE_DEFAULT,
  LUMINARY_SHADING_MODE_ALBEDO,
  LUMINARY_SHADING_MODE_DEPTH,
  LUMINARY_SHADING_MODE_NORMAL,
  LUMINARY_SHADING_MODE_IDENTIFICATION,
  LUMINARY_SHADING_MODE_LIGHTS,
  LUMINARY_SHADING_MODE_COUNT
} typedef LuminaryShadingMode;

LUMINARY_API enum LuminaryAdaptiveSamplingOutputMode {
  LUMINARY_ADAPTIVE_SAMPLING_OUTPUT_MODE_BEAUTY,
  LUMINARY_ADAPTIVE_SAMPLING_OUTPUT_MODE_ERROR,
  LUMINARY_ADAPTIVE_SAMPLING_OUTPUT_MODE_SAMPLE_DISTRIBUTION,
  LUMINARY_ADAPTIVE_SAMPLING_OUTPUT_MODE_COUNT
} typedef LuminaryAdaptiveSamplingOutputMode;

struct LuminaryAdaptiveSamplingSettings {
  bool enable;
  uint32_t update_interval;
  LuminaryAdaptiveSamplingOutputMode output_mode;
  float error_threshold;
} typedef LuminaryAdaptiveSamplingSettings;

LUMINARY_API struct LuminaryRendererSettings {
  uint32_t width;
  uint32_t height;
  uint32_t max_ray_depth;
  uint32_t bridge_max_num_vertices;
  uint32_t undersampling;
  uint32_t supersampling;
  LuminaryAdaptiveSamplingSettings adaptive_sampling_settings;
  LuminaryShadingMode shading_mode;
  float region_x;
  float region_y;
  float region_width;
  float region_height;
  float russian_roulette_threshold;
  float geometry_emission_scale;
  uint32_t first_hit_split_count;
} typedef LuminaryRendererSettings;

LUMINARY_API struct LuminaryDeviceInfo {
  bool is_main_device;
  bool is_unavailable;
  bool is_enabled;
  char name[256];
  size_t memory_size;
  size_t allocated_memory_size;
} typedef LuminaryDeviceInfo;

LUMINARY_API struct LuminaryOutputProperties {
  bool enabled;
  uint32_t width;
  uint32_t height;
} typedef LuminaryOutputProperties;

LUMINARY_API enum LuminaryAuxiliaryOutputType {
  LUMINARY_AUXILIARY_OUTPUT_SKY_HDRI,
  LUMINARY_AUXILIARY_OUTPUT_COUNT
} typedef LuminaryAuxiliaryOutputType;

LUMINARY_API struct LuminaryAuxiliaryOutputProperties {
  bool enabled;
  uint32_t width;
  uint32_t height;
} typedef LuminaryAuxiliaryOutputProperties;

#define LUMINARY_OUTPUT_HANDLE_INVALID 0xFFFFFFFF
LUMINARY_API typedef uint32_t LuminaryOutputHandle;
LUMINARY_API typedef uint32_t LuminaryOutputRequestHandle;

LUMINARY_API struct LuminaryOutputRequestProperties {
  uint32_t sample_count;
  uint32_t width;
  uint32_t height;
} typedef LuminaryOutputRequestProperties;

LUMINARY_API struct LuminaryPixelQueryResult {
  bool pixel_query_is_valid;
  uint32_t instance_id;
  uint16_t material_id;
  float depth;
  LuminaryVec3 rel_hit_pos;
} typedef LuminaryPixelQueryResult;

LUMINARY_API struct LuminaryFinalFrameStats {
  bool active;
  uint64_t converged_pixels;
  uint64_t total_pixels;
  float progress;
  double elapsed_time;
  double estimated_total_time;
} typedef LuminaryFinalFrameStats;

LUMINARY_API struct LuminaryRenderStats {
  double current_sample_time;
  LuminaryFinalFrameStats final_frame;
} typedef LuminaryRenderStats;

LUMINARY_API struct LuminaryImage {
  uint8_t* buffer;
  uint32_t width;
  uint32_t height;
  size_t ld;
  struct {
    float time;
    uint32_t sample_count;
    float progress;
  } meta_data;
} typedef LuminaryImage;

////////////////////////////////////////////////////////////////////
// Camera
////////////////////////////////////////////////////////////////////

// 3 bits reserved
LUMINARY_API enum LuminaryToneMap {
  LUMINARY_TONEMAP_NONE,
  LUMINARY_TONEMAP_ACES,
  LUMINARY_TONEMAP_REINHARD,
  LUMINARY_TONEMAP_UNCHARTED2,
  LUMINARY_TONEMAP_AGX,
  LUMINARY_TONEMAP_AGX_PUNCHY,
  LUMINARY_TONEMAP_COUNT
} typedef LuminaryToneMap;

LUMINARY_API enum LuminaryGlowMode {
  LUMINARY_GLOW_MODE_NONE,
  LUMINARY_GLOW_MODE_MONOCHROMATIC,
  LUMINARY_GLOW_MODE_TRICHROMATIC,
  LUMINARY_GLOW_MODE_COUNT
} typedef LuminaryGlowMode;

LUMINARY_API enum LuminaryLensTemplate {
  LUMINARY_LENS_TEMPLATE_THIN_LENS,
  LUMINARY_LENS_TEMPLATE_PHYSICAL_A,  // Canon 50mm f/1.2
  LUMINARY_LENS_TEMPLATE_PHYSICAL_B,  // Zeiss Tessar 50mm f/2.8
  LUMINARY_LENS_TEMPLATE_PHYSICAL_C,  // Nikon 20mm f/8
  LUMINARY_LENS_TEMPLATE_PHYSICAL_D,  // Nikon 120mm f/4.59
  LUMINARY_LENS_TEMPLATE_PHYSICAL_E,  // Kapella 100mm f/1.0
  LUMINARY_LENS_TEMPLATE_PHYSICAL_F,  // Leica 800mm f/5.9
  LUMINARY_LENS_TEMPLATE_PHYSICAL_G,  // Zeiss Biotar 50mm f/1.4
  LUMINARY_LENS_TEMPLATE_PHYSICAL_H,  // Zeiss Sonnar 50mm f/1.5
  LUMINARY_LENS_TEMPLATE_PHYSICAL_I,  // Zeiss Planar 50mm f/1.4
  LUMINARY_LENS_TEMPLATE_PHYSICAL_J,  // Zeiss Pancolar 50mm f/2.0
  LUMINARY_LENS_TEMPLATE_PHYSICAL_K,  // Zeiss Biogon 35mm f/2.8
  LUMINARY_LENS_TEMPLATE_COUNT
} typedef LuminaryLensTemplate;

LUMINARY_API enum LuminaryApertureShape {
  LUMINARY_APERTURE_ROUND  = 0,
  LUMINARY_APERTURE_BLADED = 1,
  LUMINARY_APERTURE_COUNT
} typedef LuminaryApertureShape;

LUMINARY_API struct LuminaryCameraThinLens {
  float aperture_size;    // [mm]
  float object_distance;  // [m]
  float fov;
} typedef LuminaryCameraThinLens;

LUMINARY_API struct LuminaryCameraLens {
  float f_stop;           // [f/*]
  float sensor_distance;  // [mm]
  float object_distance;  // [m]
  float scale;
  bool use_auto_focus;
  bool allow_reflections;
  bool use_spectral_rendering;
  bool enable_diffraction;
} typedef LuminaryCameraLens;

LUMINARY_API enum LuminarySensorResponseModel {
  LUMINARY_SENSOR_RESPONSE_IDEAL,
  LUMINARY_SENSOR_RESPONSE_FILM,
  LUMINARY_SENSOR_RESPONSE_DIGITAL,
  LUMINARY_SENSOR_RESPONSE_COUNT
} typedef LuminarySensorResponseModel;

LUMINARY_API struct LuminaryCameraSensor {
  float diagonal_size;  // [mm]
  float aspect_ratio;
  bool use_aspect_ratio_from_resolution;
  float iso;
  float film_grain_strength;
  float film_grain_size;  // [um]
  float film_grain_amplitude;
  LuminarySensorResponseModel response_model;
  float film_thickness;
  float microlens_acceptance_angle;  // [radians]
} typedef LuminaryCameraSensor;

LUMINARY_API struct LuminaryTonemapParams {
  float highlights;
  float shadows;
  float saturation;
  float dynamic_range;
  float white_balance_red_cyan;
  float white_balance_blue_yellow;
} typedef LuminaryTonemapParams;

LUMINARY_API struct LuminaryCamera {
  LuminaryVec3 pos;
  LuminaryVec3 rotation;
  LuminaryApertureShape aperture_shape;
  uint32_t aperture_blade_count;
  float exposure;
  float shutter_speed;  // [s/*]
  LuminaryToneMap tonemap;
  bool use_local_error_minimization;
  LuminaryGlowMode glow_mode;
  float glow_strength;
  LuminaryRGBF glow_color;
  bool dithering;
  bool purkinje;
  float purkinje_rod_lm_coupling;
  float purkinje_rod_s_coupling;
  float purkinje_strength;
  float purkinje_range_stops;
  LuminaryTonemapParams tonemap_params;
  LuminaryLensTemplate lens_template;
  LuminaryCameraThinLens thin_lens;
  LuminaryCameraLens lens;
  LuminaryCameraSensor sensor;
} typedef LuminaryCamera;

////////////////////////////////////////////////////////////////////
// Ocean
////////////////////////////////////////////////////////////////////

// 4 bits reserved
LUMINARY_API enum LuminaryJerlovWaterType {
  LUMINARY_JERLOV_WATER_TYPE_I   = 0,
  LUMINARY_JERLOV_WATER_TYPE_IA  = 1,
  LUMINARY_JERLOV_WATER_TYPE_IB  = 2,
  LUMINARY_JERLOV_WATER_TYPE_II  = 3,
  LUMINARY_JERLOV_WATER_TYPE_III = 4,
  LUMINARY_JERLOV_WATER_TYPE_1C  = 5,
  LUMINARY_JERLOV_WATER_TYPE_3C  = 6,
  LUMINARY_JERLOV_WATER_TYPE_5C  = 7,
  LUMINARY_JERLOV_WATER_TYPE_7C  = 8,
  LUMINARY_JERLOV_WATER_TYPE_9C  = 9,
  LUMINARY_JERLOV_WATER_TYPE_COUNT
} typedef LuminaryJerlovWaterType;

LUMINARY_API struct LuminaryOcean {
  bool active;
  float height;
  float amplitude;
  float frequency;
  float refractive_index;
  LuminaryJerlovWaterType water_type;
  bool caustics_active;
  uint32_t caustics_ris_sample_count;
  float caustics_domain_scale;
  bool multiscattering;
  bool triangle_light_contribution;
} typedef LuminaryOcean;

////////////////////////////////////////////////////////////////////
// Sky
////////////////////////////////////////////////////////////////////

// 2 bits reserved
enum LuminarySkyMode {
  LUMINARY_SKY_MODE_DEFAULT        = 0,
  LUMINARY_SKY_MODE_HDRI           = 1,
  LUMINARY_SKY_MODE_CONSTANT_COLOR = 2,
  LUMINARY_SKY_MODE_COUNT
} typedef LuminarySkyMode;

struct LuminarySky {
  LuminaryVec3 geometry_offset;
  float azimuth;
  float altitude;
  float moon_azimuth;
  float moon_altitude;
  float moon_tex_offset;
  float sun_strength;
  float base_density;
  bool ozone_absorption;
  uint32_t steps;
  uint32_t stars_count;
  uint32_t stars_seed;
  float stars_intensity;
  float rayleigh_density;
  float mie_density;
  float ozone_density;
  float rayleigh_falloff;
  float mie_falloff;
  float mie_diameter;
  float ground_visibility;
  float ozone_layer_thickness;
  float multiscattering_factor;
  uint32_t hdri_dim;
  uint32_t hdri_samples;
  bool aerial_perspective;
  LuminaryRGBF constant_color;
  LuminarySkyMode mode;
} typedef LuminarySky;

////////////////////////////////////////////////////////////////////
// Clouds
////////////////////////////////////////////////////////////////////

LUMINARY_API struct LuminaryCloudLayer {
  bool active;
  float height_max;
  float height_min;
  float coverage;
  float coverage_min;
  float type;
  float type_min;
  float wind_speed;
  float wind_angle;
} typedef LuminaryCloudLayer;

LUMINARY_API struct LuminaryCloud {
  bool active;
  LuminaryCloudLayer low;
  LuminaryCloudLayer mid;
  LuminaryCloudLayer top;
  float offset_x;
  float offset_z;
  float density;
  uint32_t seed;
  float droplet_diameter;
  uint32_t steps;
  uint32_t shadow_steps;
  float noise_shape_scale;
  float noise_detail_scale;
  float noise_weather_scale;
  float mipmap_bias;
  uint32_t octaves;
} typedef LuminaryCloud;

////////////////////////////////////////////////////////////////////
// Fog
////////////////////////////////////////////////////////////////////

LUMINARY_API struct LuminaryFog {
  bool active;
  float density;
  float droplet_diameter;
  float height;
  float dist;
} typedef LuminaryFog;

////////////////////////////////////////////////////////////////////
// Particles
////////////////////////////////////////////////////////////////////

enum LuminaryParticleType {
  LUMINARY_PARTICLE_TYPE_RAIN,
  LUMINARY_PARTICLE_TYPE_SNOW,
  LUMINARY_PARTICLE_TYPE_COUNT
} typedef LuminaryParticleType;

LUMINARY_API struct LuminaryParticles {
  bool active;
  uint32_t seed;
  uint32_t count;
  LuminaryParticleType type;
  float fall_speed;          // [m/s], positive downward
  float wind_speed;          // [m/s], horizontal
  float wind_direction;      // [radians], from +X toward +Z
  float phase_diameter;      // [um]
  float tile_size;           // [m], side length of the repeated particle tile
  float diameter;            // [mm]
  float diameter_variation;  // [mm], maximum deviation from diameter
} typedef LuminaryParticles;

////////////////////////////////////////////////////////////////////
// Material
////////////////////////////////////////////////////////////////////

enum LuminaryMaterialBaseSubstrate {
  LUMINARY_MATERIAL_BASE_SUBSTRATE_OPAQUE,
  LUMINARY_MATERIAL_BASE_SUBSTRATE_TRANSLUCENT,
  LUMINARY_MATERIAL_BASE_SUBSTRATE_COUNT
} typedef LuminaryMaterialBaseSubstrate;

LUMINARY_API struct LuminaryMaterial {
  LuminaryMaterialBaseSubstrate base_substrate;
  LuminaryRGBF albedo;
  LuminaryRGBF reflection_color;
  float opacity;
  LuminaryRGBF emission;
  float emission_scale;
  float roughness;
  float roughness_clamp;
  float refraction_index;
  bool emission_active;
  bool thin_walled;
  bool metallic;
  bool colored_transparency;
  bool roughness_as_smoothness;
  bool normal_map_is_compressed;
  bool bidirectional_emission;
  uint16_t albedo_tex;
  uint16_t luminance_tex;
  uint16_t roughness_tex;
  uint16_t metallic_tex;
  uint16_t normal_tex;
} typedef LuminaryMaterial;

////////////////////////////////////////////////////////////////////
// Mesh
////////////////////////////////////////////////////////////////////

LUMINARY_API struct LuminaryMeshProperties {
  LuminaryVec3 bounds_min;
  LuminaryVec3 bounds_max;
  LuminaryVec3 center;
} typedef LuminaryMeshProperties;

////////////////////////////////////////////////////////////////////
// LuminaryInstance
////////////////////////////////////////////////////////////////////

LUMINARY_API struct LuminaryInstance {
  uint32_t mesh_id;
  LuminaryVec3 position;
  LuminaryVec3 rotation;
  LuminaryVec3 scale;
} typedef LuminaryInstance;

#endif /* LUMINARY_STRUCTS_H */
