#ifndef LUMINARY_LUM_BUILTINS_H
#define LUMINARY_LUM_BUILTINS_H

#include "utils.h"

#define LUM_VERSION_CURRENT (1)

#define LUM_BUILTIN_STRING_INVALID_ADDRESS (0xFFFFFFFF)

////////////////////////////////////////////////////////////////////
// LumBuiltin Type Meta Data
////////////////////////////////////////////////////////////////////

enum LumBuiltinType {
  // Version 1
  LUM_BUILTIN_TYPE_VOID,
  LUM_BUILTIN_TYPE_RGBF,
  LUM_BUILTIN_TYPE_VEC3,
  LUM_BUILTIN_TYPE_UINT,
  LUM_BUILTIN_TYPE_BOOL,
  LUM_BUILTIN_TYPE_FLOAT,
  LUM_BUILTIN_TYPE_ENUM,
  LUM_BUILTIN_TYPE_SETTINGS,
  LUM_BUILTIN_TYPE_CAMERA,
  LUM_BUILTIN_TYPE_OCEAN,
  LUM_BUILTIN_TYPE_SKY,
  LUM_BUILTIN_TYPE_CLOUD,
  LUM_BUILTIN_TYPE_FOG,
  LUM_BUILTIN_TYPE_PARTICLES,
  LUM_BUILTIN_TYPE_MESH,
  LUM_BUILTIN_TYPE_TEXTURE,
  LUM_BUILTIN_TYPE_MATERIAL,
  LUM_BUILTIN_TYPE_INSTANCE,
  LUM_BUILTIN_TYPE_STRING,
  LUM_BUILTIN_TYPE_WAVEFRONTOBJFILE,
  LUM_BUILTIN_TYPE_ADAPTIVESAMPLING,
  LUM_BUILTIN_TYPE_CLOUDLAYER,
  LUM_BUILTIN_TYPE_CAMERATHINLENS,
  LUM_BUILTIN_TYPE_CAMERALENS,
  LUM_BUILTIN_TYPE_CAMERASENSOR,
  LUM_BUILTIN_TYPE_TONEMAPPARAMS,
  LUM_BUILTIN_TYPE_COUNT_VERSION_1,

  LUM_BUILTIN_TYPE_COUNT = LUM_BUILTIN_TYPE_COUNT_VERSION_1
} typedef LumBuiltinType;

extern const char* lum_builtin_types_strings[LUM_BUILTIN_TYPE_COUNT];
extern const size_t lum_builtin_types_sizes[LUM_BUILTIN_TYPE_COUNT];
extern const char* lum_builtin_types_mnemonic[LUM_BUILTIN_TYPE_COUNT];
extern const bool lum_builtin_types_addressable[LUM_BUILTIN_TYPE_COUNT];
extern const bool lum_builtin_types_accessible[LUM_BUILTIN_TYPE_COUNT];

////////////////////////////////////////////////////////////////////
// LumBuiltin Enums
////////////////////////////////////////////////////////////////////

#define LUM_BUILTIN_ENUM_COUNT                                                                                                          \
  (LUMINARY_SHADING_MODE_COUNT + LUMINARY_TONEMAP_COUNT + LUMINARY_GLOW_MODE_COUNT + LUMINARY_APERTURE_COUNT                            \
   + LUMINARY_JERLOV_WATER_TYPE_COUNT + LUMINARY_SKY_MODE_COUNT + LUMINARY_PARTICLE_TYPE_COUNT + LUMINARY_MATERIAL_BASE_SUBSTRATE_COUNT \
   + LUMINARY_LENS_TEMPLATE_COUNT + LUMINARY_SENSOR_RESPONSE_COUNT + LUMINARY_ADAPTIVE_SAMPLING_OUTPUT_MODE_COUNT)

struct LumBuiltinEnumValuePair {
  const char* string;
  uint32_t value;
  uint32_t min_version;
  uint32_t max_version;
} typedef LumBuiltinEnumValuePair;

extern const LumBuiltinEnumValuePair lum_builtin_enums[LUM_BUILTIN_ENUM_COUNT];

enum LumBuiltinEnum {
  // LuminaryShadingMode
  LUM_BUILTIN_ENUM_SHADING_MODE_DEFAULT                              = LUMINARY_SHADING_MODE_DEFAULT,
  LUM_BUILTIN_ENUM_SHADING_MODE_ALBEDO                               = LUMINARY_SHADING_MODE_ALBEDO,
  LUM_BUILTIN_ENUM_SHADING_MODE_DEPTH                                = LUMINARY_SHADING_MODE_DEPTH,
  LUM_BUILTIN_ENUM_SHADING_MODE_NORMAL                               = LUMINARY_SHADING_MODE_NORMAL,
  LUM_BUILTIN_ENUM_SHADING_MODE_IDENTIFICATION                       = LUMINARY_SHADING_MODE_IDENTIFICATION,
  LUM_BUILTIN_ENUM_SHADING_MODE_LIGHTS                               = LUMINARY_SHADING_MODE_LIGHTS,
  LUM_BUILTIN_ENUM_ADAPTIVE_SAMPLING_OUTPUT_MODE_BEAUTY              = LUMINARY_ADAPTIVE_SAMPLING_OUTPUT_MODE_BEAUTY,
  LUM_BUILTIN_ENUM_ADAPTIVE_SAMPLING_OUTPUT_MODE_ERROR               = LUMINARY_ADAPTIVE_SAMPLING_OUTPUT_MODE_ERROR,
  LUM_BUILTIN_ENUM_ADAPTIVE_SAMPLING_OUTPUT_MODE_SAMPLE_DISTRIBUTION = LUMINARY_ADAPTIVE_SAMPLING_OUTPUT_MODE_SAMPLE_DISTRIBUTION,
  // LuminaryTonemap
  LUM_BUILTIN_ENUM_TONEMAP_NONE       = LUMINARY_TONEMAP_NONE,
  LUM_BUILTIN_ENUM_TONEMAP_ACES       = LUMINARY_TONEMAP_ACES,
  LUM_BUILTIN_ENUM_TONEMAP_REINHARD   = LUMINARY_TONEMAP_REINHARD,
  LUM_BUILTIN_ENUM_TONEMAP_UNCHARTED2 = LUMINARY_TONEMAP_UNCHARTED2,
  LUM_BUILTIN_ENUM_TONEMAP_AGX        = LUMINARY_TONEMAP_AGX,
  LUM_BUILTIN_ENUM_TONEMAP_AGX_PUNCHY = LUMINARY_TONEMAP_AGX_PUNCHY,
  // LuminaryGlowMode
  LUM_BUILTIN_ENUM_GLOW_MODE_NONE          = LUMINARY_GLOW_MODE_NONE,
  LUM_BUILTIN_ENUM_GLOW_MODE_MONOCHROMATIC = LUMINARY_GLOW_MODE_MONOCHROMATIC,
  LUM_BUILTIN_ENUM_GLOW_MODE_TRICHROMATIC  = LUMINARY_GLOW_MODE_TRICHROMATIC,
  // LuminaryAperture
  LUM_BUILTIN_ENUM_APERTURE_ROUND  = LUMINARY_APERTURE_ROUND,
  LUM_BUILTIN_ENUM_APERTURE_BLADED = LUMINARY_APERTURE_BLADED,
  // LuminaryJerlovWaterType
  LUM_BUILTIN_ENUM_JERLOV_WATER_TYPE_I   = LUMINARY_JERLOV_WATER_TYPE_I,
  LUM_BUILTIN_ENUM_JERLOV_WATER_TYPE_IA  = LUMINARY_JERLOV_WATER_TYPE_IA,
  LUM_BUILTIN_ENUM_JERLOV_WATER_TYPE_IB  = LUMINARY_JERLOV_WATER_TYPE_IB,
  LUM_BUILTIN_ENUM_JERLOV_WATER_TYPE_II  = LUMINARY_JERLOV_WATER_TYPE_II,
  LUM_BUILTIN_ENUM_JERLOV_WATER_TYPE_III = LUMINARY_JERLOV_WATER_TYPE_III,
  LUM_BUILTIN_ENUM_JERLOV_WATER_TYPE_1C  = LUMINARY_JERLOV_WATER_TYPE_1C,
  LUM_BUILTIN_ENUM_JERLOV_WATER_TYPE_3C  = LUMINARY_JERLOV_WATER_TYPE_3C,
  LUM_BUILTIN_ENUM_JERLOV_WATER_TYPE_5C  = LUMINARY_JERLOV_WATER_TYPE_5C,
  LUM_BUILTIN_ENUM_JERLOV_WATER_TYPE_7C  = LUMINARY_JERLOV_WATER_TYPE_7C,
  LUM_BUILTIN_ENUM_JERLOV_WATER_TYPE_9C  = LUMINARY_JERLOV_WATER_TYPE_9C,
  // LuminarySkyMode
  LUM_BUILTIN_ENUM_SKY_MODE_DEFAULT        = LUMINARY_SKY_MODE_DEFAULT,
  LUM_BUILTIN_ENUM_SKY_MODE_HDRI           = LUMINARY_SKY_MODE_HDRI,
  LUM_BUILTIN_ENUM_SKY_MODE_CONSTANT_COLOR = LUMINARY_SKY_MODE_CONSTANT_COLOR,
  // LuminaryParticleType
  LUM_BUILTIN_ENUM_PARTICLE_TYPE_RAIN = LUMINARY_PARTICLE_TYPE_RAIN,
  LUM_BUILTIN_ENUM_PARTICLE_TYPE_SNOW = LUMINARY_PARTICLE_TYPE_SNOW,
  // LuminaryMaterialBaseSubstrate
  LUM_BUILTIN_ENUM_MATERIAL_BASE_SUBSTRATE_OPAQUE      = LUMINARY_MATERIAL_BASE_SUBSTRATE_OPAQUE,
  LUM_BUILTIN_ENUM_MATERIAL_BASE_SUBSTRATE_TRANSLUCENT = LUMINARY_MATERIAL_BASE_SUBSTRATE_TRANSLUCENT,
  // LuminaryLensTemplate
  LUM_BUILTIN_ENUM_LENS_TEMPLATE_THIN_LENS  = LUMINARY_LENS_TEMPLATE_THIN_LENS,
  LUM_BUILTIN_ENUM_LENS_TEMPLATE_PHYSICAL_A = LUMINARY_LENS_TEMPLATE_PHYSICAL_A,
  LUM_BUILTIN_ENUM_LENS_TEMPLATE_PHYSICAL_B = LUMINARY_LENS_TEMPLATE_PHYSICAL_B,
  LUM_BUILTIN_ENUM_LENS_TEMPLATE_PHYSICAL_C = LUMINARY_LENS_TEMPLATE_PHYSICAL_C,
  LUM_BUILTIN_ENUM_LENS_TEMPLATE_PHYSICAL_D = LUMINARY_LENS_TEMPLATE_PHYSICAL_D,
  LUM_BUILTIN_ENUM_LENS_TEMPLATE_PHYSICAL_E = LUMINARY_LENS_TEMPLATE_PHYSICAL_E,
  LUM_BUILTIN_ENUM_LENS_TEMPLATE_PHYSICAL_F = LUMINARY_LENS_TEMPLATE_PHYSICAL_F,
  LUM_BUILTIN_ENUM_LENS_TEMPLATE_PHYSICAL_G = LUMINARY_LENS_TEMPLATE_PHYSICAL_G,
  LUM_BUILTIN_ENUM_LENS_TEMPLATE_PHYSICAL_H = LUMINARY_LENS_TEMPLATE_PHYSICAL_H,
  LUM_BUILTIN_ENUM_LENS_TEMPLATE_PHYSICAL_I = LUMINARY_LENS_TEMPLATE_PHYSICAL_I,
  LUM_BUILTIN_ENUM_LENS_TEMPLATE_PHYSICAL_J = LUMINARY_LENS_TEMPLATE_PHYSICAL_J,
  LUM_BUILTIN_ENUM_LENS_TEMPLATE_PHYSICAL_K = LUMINARY_LENS_TEMPLATE_PHYSICAL_K,
  LUM_BUILTIN_ENUM_SENSOR_RESPONSE_IDEAL    = LUMINARY_SENSOR_RESPONSE_IDEAL,
  LUM_BUILTIN_ENUM_SENSOR_RESPONSE_FILM     = LUMINARY_SENSOR_RESPONSE_FILM,
  LUM_BUILTIN_ENUM_SENSOR_RESPONSE_DIGITAL  = LUMINARY_SENSOR_RESPONSE_DIGITAL,
} typedef LumBuiltinEnum;

////////////////////////////////////////////////////////////////////
// LumBuiltin Members
////////////////////////////////////////////////////////////////////

struct LumBuiltinTypeMember {
  LumBuiltinType type;
  size_t offset;
  const char* name;
  uint32_t min_version;
  uint32_t max_version;
  bool parse_only;
} typedef LumBuiltinTypeMember;

extern const uint32_t lum_builtin_types_member_counts[LUM_BUILTIN_TYPE_COUNT];
extern const LumBuiltinTypeMember* lum_builtin_types_member[LUM_BUILTIN_TYPE_COUNT];

////////////////////////////////////////////////////////////////////
// LumBuiltin Struct Definitions
////////////////////////////////////////////////////////////////////

struct LumBuiltinString {
  union {
    // Virtual Machine Representation
    struct {
      uint32_t const_mem_address;
      uint32_t const_mem_size;
    };
    // Serializer Representation
    const char* string_ptr;
  };
} typedef LumBuiltinString;

struct LumBuiltinAdaptiveSampling {
  bool enable;
  uint32_t max_sampling_rate;
  uint32_t avg_sampling_rate;
  uint32_t update_interval;
  LuminaryAdaptiveSamplingOutputMode output_mode;
  bool use_error_threshold;
  float error_threshold;
} typedef LumBuiltinAdaptiveSampling;

struct LumBuiltinSettings {
  uint32_t width;
  uint32_t height;
  uint32_t max_ray_depth;
  uint32_t bridge_max_num_vertices;
  uint32_t undersampling;
  uint32_t supersampling;
  LumBuiltinAdaptiveSampling adaptive_sampling_settings;
  LuminaryShadingMode shading_mode;
  float region_x;
  float region_y;
  float region_width;
  float region_height;
  float russian_roulette_threshold;
  float geometry_emission_scale;
  uint32_t first_hit_split_count;
} typedef LumBuiltinSettings;

struct LumBuiltinCameraThinLens {
  float fov;
  float aperture_size;
  float object_distance;
} typedef LumBuiltinCameraThinLens;

struct LumBuiltinCameraLens {
  float f_stop;
  float sensor_distance;
  float object_distance;
  float scale;
  bool use_auto_focus;
  bool allow_reflections;
  bool use_spectral_rendering;
  bool enable_diffraction;
} typedef LumBuiltinCameraLens;

struct LumBuiltinCameraSensor {
  float diagonal_size;
  float aspect_ratio;
  bool use_aspect_ratio_from_resolution;
  float iso;
  float film_grain_strength;
  float film_grain_size;
  float film_grain_amplitude;
  LuminarySensorResponseModel response_model;
  float film_thickness;
  float microlens_acceptance_angle;
} typedef LumBuiltinCameraSensor;

struct LumBuiltinCamera {
  LuminaryVec3 pos;
  LuminaryVec3 rotation;
  LuminaryApertureShape aperture_shape;
  uint32_t aperture_blade_count;
  float exposure;
  float shutter_speed;
  LuminaryToneMap tonemap;
  float agx_custom_slope;
  float agx_custom_power;
  float agx_custom_saturation;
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
  bool use_color_correction;
  LuminaryRGBF color_correction;
  float white_balance_red_cyan;
  float white_balance_blue_yellow;
  float highlights;
  float shadows;
  float saturation;
  float dynamic_range;
  LuminaryTonemapParams tonemap_params;
  LuminaryLensTemplate lens_template;
  LumBuiltinCameraThinLens thin_lens;
  LumBuiltinCameraLens lens;
  LumBuiltinCameraSensor sensor;
} typedef LumBuiltinCamera;

struct LumBuiltinOcean {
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
} typedef LumBuiltinOcean;

struct LumBuiltinSky {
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
} typedef LumBuiltinSky;

struct LumBuiltinCloudLayer {
  bool active;
  float height_max;
  float height_min;
  float coverage;
  float coverage_min;
  float type;
  float type_min;
  float wind_speed;
  float wind_angle;
} typedef LumBuiltinCloudLayer;

struct LumBuiltinCloud {
  bool active;
  LumBuiltinCloudLayer low;
  LumBuiltinCloudLayer mid;
  LumBuiltinCloudLayer top;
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
} typedef LumBuiltinCloud;

struct LumBuiltinFog {
  bool active;
  float density;
  float droplet_diameter;
  float height;
  float dist;
} typedef LumBuiltinFog;

struct LumBuiltinParticles {
  bool active;
  uint32_t seed;
  uint32_t count;
  LuminaryParticleType type;
  float fall_speed;
  float wind_speed;
  float wind_direction;
  float phase_diameter;
  float tile_size;
  float diameter;
  float diameter_variation;
} typedef LumBuiltinParticles;

struct LumBuiltinMesh {
  uint32_t id;
} typedef LumBuiltinMesh;

struct LumBuiltinTexture {
  uint16_t id;
} typedef LumBuiltinTexture;

struct LumBuiltinMaterial {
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
  LumBuiltinTexture albedo_tex;
  LumBuiltinTexture luminance_tex;
  LumBuiltinTexture roughness_tex;
  LumBuiltinTexture metallic_tex;
  LumBuiltinTexture normal_tex;
} typedef LumBuiltinMaterial;

struct LumBuiltinInstance {
  LumBuiltinMesh mesh;
  LuminaryVec3 position;
  LuminaryVec3 rotation;
  LuminaryVec3 scale;
} typedef LumBuiltinInstance;

struct LumBuiltinWavefrontObjFile {
  LumBuiltinString name_prefix;
} typedef LumBuiltinWavefrontObjFile;

////////////////////////////////////////////////////////////////////
// LumBuiltin Implicit Conversion Support
////////////////////////////////////////////////////////////////////
LuminaryResult lum_builtin_assignment_is_valid(LumBuiltinType dst_type, LumBuiltinType src_type, bool* is_assignable);

////////////////////////////////////////////////////////////////////
// LumBuiltin Default Initializers
////////////////////////////////////////////////////////////////////

LuminaryResult lum_builtin_settings_init(LumBuiltinSettings* settings, uint32_t version);
LuminaryResult lum_builtin_camera_init(LumBuiltinCamera* camera, uint32_t version);
LuminaryResult lum_builtin_ocean_init(LumBuiltinOcean* ocean, uint32_t version);
LuminaryResult lum_builtin_sky_init(LumBuiltinSky* sky, uint32_t version);
LuminaryResult lum_builtin_cloud_init(LumBuiltinCloud* cloud, uint32_t version);
LuminaryResult lum_builtin_fog_init(LumBuiltinFog* fog, uint32_t version);
LuminaryResult lum_builtin_particles_init(LumBuiltinParticles* particles, uint32_t version);
LuminaryResult lum_builtin_material_init(LumBuiltinMaterial* material, uint32_t version);
LuminaryResult lum_builtin_instance_init(LumBuiltinInstance* instance, uint32_t version);
LuminaryResult lum_builtin_wavefrontobjfile_init(LumBuiltinWavefrontObjFile* settings, uint32_t version);

////////////////////////////////////////////////////////////////////
// LumBuiltin Conversion
////////////////////////////////////////////////////////////////////

LuminaryResult lum_builtin_settings_convert(const LumBuiltinSettings* settings, LuminaryRendererSettings* dst_settings, uint32_t version);
LuminaryResult lum_builtin_camera_convert(const LumBuiltinCamera* camera, LuminaryCamera* dst_camera, uint32_t version);
LuminaryResult lum_builtin_ocean_convert(const LumBuiltinOcean* ocean, LuminaryOcean* dst_ocean, uint32_t version);
LuminaryResult lum_builtin_sky_convert(const LumBuiltinSky* sky, LuminarySky* dst_sky, uint32_t version);
LuminaryResult lum_builtin_cloud_convert(const LumBuiltinCloud* cloud, LuminaryCloud* dst_cloud, uint32_t version);
LuminaryResult lum_builtin_fog_convert(const LumBuiltinFog* fog, LuminaryFog* dst_fog, uint32_t version);
LuminaryResult lum_builtin_particles_convert(const LumBuiltinParticles* particles, LuminaryParticles* dst_particles, uint32_t version);
LuminaryResult lum_builtin_material_convert(const LumBuiltinMaterial* material, LuminaryMaterial* dst_material, uint32_t version);
LuminaryResult lum_builtin_instance_convert(const LumBuiltinInstance* instance, LuminaryInstance* dst_instance, uint32_t version);

LuminaryResult lum_builtin_settings_serialize(const LuminaryRendererSettings* settings, LumBuiltinSettings* dst_settings);
LuminaryResult lum_builtin_camera_serialize(const LuminaryCamera* camera, LumBuiltinCamera* dst_camera);
LuminaryResult lum_builtin_ocean_serialize(const LuminaryOcean* ocean, LumBuiltinOcean* dst_ocean);
LuminaryResult lum_builtin_sky_serialize(const LuminarySky* sky, LumBuiltinSky* dst_sky);
LuminaryResult lum_builtin_cloud_serialize(const LuminaryCloud* cloud, LumBuiltinCloud* dst_cloud);
LuminaryResult lum_builtin_fog_serialize(const LuminaryFog* fog, LumBuiltinFog* dst_fog);
LuminaryResult lum_builtin_particles_serialize(const LuminaryParticles* particles, LumBuiltinParticles* dst_particles);
LuminaryResult lum_builtin_material_serialize(const LuminaryMaterial* material, LumBuiltinMaterial* dst_material);
LuminaryResult lum_builtin_instance_serialize(const LuminaryInstance* instance, LumBuiltinInstance* dst_instance);

#endif /* LUMINARY_LUM_BUILTINS_H */
