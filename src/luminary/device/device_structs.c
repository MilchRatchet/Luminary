#include "device_structs.h"

#include <float.h>
#include <math.h>

#include "device_mesh.h"
#include "device_packing.h"
#include "device_physical_camera.h"
#include "device_texture.h"
#include "host_math.h"
#include "internal_error.h"

LuminaryResult device_struct_settings_convert(const RendererSettings* settings, DeviceRendererSettings* device_settings) {
  __CHECK_NULL_ARGUMENT(settings);
  __CHECK_NULL_ARGUMENT(device_settings);

  device_settings->max_ray_depth                 = min(settings->max_ray_depth, PATH_ID_DEPTH_MASK);
  device_settings->shading_mode                  = settings->shading_mode;
  device_settings->bridge_max_num_vertices       = settings->bridge_max_num_vertices;
  device_settings->supersampling                 = settings->supersampling;
  device_settings->adaptive_sampling_output_mode = settings->adaptive_sampling_settings.output_mode;
  device_settings->use_error_threshold           = settings->adaptive_sampling_settings.enable;
  device_settings->first_hit_split_count_minus_one =
    (settings->shading_mode == LUMINARY_SHADING_MODE_DEFAULT && device_settings->max_ray_depth > 0 && settings->first_hit_split_count > 1)
      ? min(settings->first_hit_split_count - 1, PATH_ID_SPLIT_MASK)
      : 0;

  device_settings->width  = settings->width << settings->supersampling;
  device_settings->height = settings->height << settings->supersampling;

  if (settings->region_width >= 1.0f && settings->region_height >= 1.0f) {
    device_settings->window_x      = 0;
    device_settings->window_y      = 0;
    device_settings->window_width  = device_settings->width;
    device_settings->window_height = device_settings->height;
  }
  else {
    device_settings->window_x      = settings->region_x * device_settings->width;
    device_settings->window_y      = settings->region_y * device_settings->height;
    device_settings->window_width  = settings->region_width * device_settings->width;
    device_settings->window_height = settings->region_height * device_settings->height;
  }

  device_settings->russian_roulette_threshold = settings->russian_roulette_threshold;
  device_settings->geometry_emission_scale    = settings->geometry_emission_scale;
  device_settings->error_threshold            = settings->adaptive_sampling_settings.error_threshold;

  return LUMINARY_SUCCESS;
}

LuminaryResult device_struct_camera_convert(const Camera* camera, DeviceCamera* device_camera) {
  __CHECK_NULL_ARGUMENT(camera);
  __CHECK_NULL_ARGUMENT(device_camera);

  device_camera->aperture_shape                   = camera->aperture_shape;
  device_camera->aperture_blade_count             = min(camera->aperture_blade_count, 15);
  device_camera->tonemap                          = camera->tonemap;
  device_camera->dithering                        = camera->dithering;
  device_camera->allow_reflections                = camera->lens.allow_reflections;
  device_camera->use_spectral_rendering           = camera->lens.use_spectral_rendering;
  device_camera->is_thin_lens_template            = camera->lens_template == LUMINARY_LENS_TEMPLATE_THIN_LENS;
  device_camera->use_local_error_minimization     = camera->use_local_error_minimization;
  device_camera->use_aspect_ratio_from_resolution = camera->sensor.use_aspect_ratio_from_resolution;
  device_camera->enable_diffraction               = camera->lens.enable_diffraction;

  device_camera->thin_lens_focal_length  = camera->thin_lens.object_distance * CAMERA_COMMON_INV_SCALE;
  device_camera->thin_lens_aperture_size = camera->thin_lens.aperture_size;
  device_camera->thin_lens_fov           = camera->thin_lens.fov;
  device_camera->sensor_diagonal_size    = camera->sensor.diagonal_size;
  device_camera->exposure_time           = 1.0f / camera->shutter_speed;

  device_camera->sensor.aspect_ratio               = camera->sensor.aspect_ratio;
  device_camera->sensor.iso                        = camera->sensor.iso;
  device_camera->sensor.film_grain_strength        = camera->sensor.film_grain_strength;
  device_camera->sensor.film_grain_size            = camera->sensor.film_grain_size * 0.001f;  // um -> mm
  device_camera->sensor.film_grain_amplitude       = camera->sensor.film_grain_amplitude;
  device_camera->sensor.response_model             = camera->sensor.response_model;
  device_camera->sensor.film_thickness             = camera->sensor.film_thickness;
  device_camera->sensor.microlens_acceptance_angle = camera->sensor.microlens_acceptance_angle;

  device_camera->pos      = camera->pos;
  device_camera->rotation = rotation_euler_angles_to_quaternion(camera->rotation);
  device_camera->exposure = expf(camera->exposure);
  device_camera->scale    = camera->lens.scale;

  device_camera->purkinje_rod_lm_coupling = camera->purkinje_rod_lm_coupling;
  device_camera->purkinje_rod_s_coupling  = camera->purkinje_rod_s_coupling;
  device_camera->purkinje_strength        = fminf(fmaxf(camera->purkinje_strength, 0.0f), 1.0f);
  device_camera->purkinje_luminance_scale = exp2f(-fminf(fmaxf(camera->purkinje_range_stops, -4.0f), 4.0f));
  device_camera->purkinje                 = camera->purkinje && device_camera->purkinje_strength > 0.0f;

  return LUMINARY_SUCCESS;
}

// Coefficients from Droske et al., Path Tracing in Production: The Path of Water, SIGGRAPH 2023 Courses.
struct OceanJerlovCoefficients {
  RGBF scattering;
  RGBF absorption;
  float molecular_weight;
} typedef OceanJerlovCoefficients;

static const OceanJerlovCoefficients ocean_jerlov_coefficients[] = {
  [LUMINARY_JERLOV_WATER_TYPE_I]   = {{0.001f, 0.002f, 0.004f}, {0.309f, 0.053f, 0.009f}, 0.93f},
  [LUMINARY_JERLOV_WATER_TYPE_IA]  = {{0.002f, 0.004f, 0.007f}, {0.309f, 0.054f, 0.014f}, 0.44f},
  [LUMINARY_JERLOV_WATER_TYPE_IB]  = {{0.045f, 0.054f, 0.07f}, {0.309f, 0.054f, 0.015f}, 0.06f},
  [LUMINARY_JERLOV_WATER_TYPE_II]  = {{0.27f, 0.365f, 0.516f}, {0.31f, 0.054f, 0.016f}, 0.007f},
  [LUMINARY_JERLOV_WATER_TYPE_III] = {{0.737f, 0.998f, 1.413f}, {0.31f, 0.056f, 0.031f}, 0.003f},
  [LUMINARY_JERLOV_WATER_TYPE_1C]  = {{0.274f, 0.372f, 0.526f}, {0.316f, 0.067f, 0.105f}, 0.005f},
  [LUMINARY_JERLOV_WATER_TYPE_3C]  = {{0.904f, 1.071f, 1.532f}, {0.508f, 0.052f, 0.161f}, 0.003f},
  [LUMINARY_JERLOV_WATER_TYPE_5C]  = {{3.589f, 1.382f, 1.857f}, {4.638f, 0.222f, 0.216f}, 0.001f},
  [LUMINARY_JERLOV_WATER_TYPE_7C]  = {{1.772f, 2.394f, 3.376f}, {0.351f, 0.188f, 0.574f}, 0.0f},
  [LUMINARY_JERLOV_WATER_TYPE_9C]  = {{2.347f, 3.18f, 4.496f}, {0.398f, 0.349f, 0.995f}, 0.0f},
};

LuminaryResult device_struct_ocean_convert(const Ocean* ocean, DeviceOcean* device_ocean) {
  __CHECK_NULL_ARGUMENT(ocean);
  __CHECK_NULL_ARGUMENT(device_ocean);

  if (ocean->caustics_ris_sample_count > 128)
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Ocean caustics RIS sample count exceeds the device limit of 128.");

  device_ocean->active                      = ocean->active;
  device_ocean->caustics_active             = ocean->caustics_active;
  device_ocean->caustics_ris_sample_count   = max(ocean->caustics_ris_sample_count, 1) - 1;
  device_ocean->multiscattering             = ocean->multiscattering;
  device_ocean->triangle_light_contribution = ocean->triangle_light_contribution;

  device_ocean->height                = ocean->height;
  device_ocean->amplitude             = ocean->amplitude;
  device_ocean->frequency             = ocean->frequency;
  device_ocean->refractive_index      = ocean->refractive_index;
  device_ocean->caustics_domain_scale = ocean->caustics_domain_scale;

  const uint32_t water_type                  = ocean->water_type;
  const OceanJerlovCoefficients coefficients = (water_type < sizeof(ocean_jerlov_coefficients) / sizeof(ocean_jerlov_coefficients[0]))
                                                 ? ocean_jerlov_coefficients[water_type]
                                                 : (OceanJerlovCoefficients) {0};
  const RGBF scattering                      = coefficients.scattering;

  device_ocean->absorption       = coefficients.absorption;
  device_ocean->molecular_weight = coefficients.molecular_weight;
  device_ocean->scattering       = scattering;
  device_ocean->log_scattering.r = logf(fmaxf(scattering.r, FLT_EPSILON));
  device_ocean->log_scattering.g = logf(fmaxf(scattering.g, FLT_EPSILON));
  device_ocean->log_scattering.b = logf(fmaxf(scattering.b, FLT_EPSILON));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_struct_sky_convert(const Sky* sky, DeviceSky* device_sky) {
  __CHECK_NULL_ARGUMENT(sky);
  __CHECK_NULL_ARGUMENT(device_sky);

  if (sky->steps == 0 || sky->steps > 1023)
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Sky step count must be between 1 and 1023.");

  device_sky->ozone_absorption   = sky->ozone_absorption;
  device_sky->steps              = sky->steps;
  device_sky->aerial_perspective = sky->aerial_perspective;
  device_sky->mode               = sky->mode;

  device_sky->geometry_offset        = sky->geometry_offset;
  device_sky->moon_tex_offset        = sky->moon_tex_offset;
  device_sky->sun_strength           = sky->sun_strength;
  device_sky->base_density           = sky->base_density;
  device_sky->stars_intensity        = sky->stars_intensity;
  device_sky->rayleigh_density       = sky->rayleigh_density;
  device_sky->mie_density            = sky->mie_density;
  device_sky->ozone_density          = sky->ozone_density;
  device_sky->rayleigh_falloff       = sky->rayleigh_falloff;
  device_sky->mie_falloff            = sky->mie_falloff;
  device_sky->mie_diameter           = sky->mie_diameter;
  device_sky->ground_visibility      = sky->ground_visibility;
  device_sky->ozone_layer_thickness  = sky->ozone_layer_thickness;
  device_sky->multiscattering_factor = sky->multiscattering_factor;
  device_sky->constant_color         = sky->constant_color;

  ////////////////////////////////////////////////////////////////////
  // Precompute sun and moon positions
  ////////////////////////////////////////////////////////////////////

  double sun_x = cos(sky->azimuth) * cos(sky->altitude);
  double sun_y = sin(sky->altitude);
  double sun_z = sin(sky->azimuth) * cos(sky->altitude);

  const double scale_sun = 1.0 / (sqrt(sun_x * sun_x + sun_y * sun_y + sun_z * sun_z));
  sun_x *= scale_sun * SKY_SUN_DISTANCE;
  sun_y *= scale_sun * SKY_SUN_DISTANCE;
  sun_z *= scale_sun * SKY_SUN_DISTANCE;
  sun_y -= SKY_EARTH_RADIUS;
  sun_x -= sky->geometry_offset.x;
  sun_y -= sky->geometry_offset.y;
  sun_z -= sky->geometry_offset.z;

  device_sky->sun_pos.x = sun_x;
  device_sky->sun_pos.y = sun_y;
  device_sky->sun_pos.z = sun_z;

  // Conservatively allow direct sun lighting whenever the sun disc could be above the horizon from up to 10 km elevation.
  const double earth_horizon_dip  = acos((double) SKY_EARTH_RADIUS / ((double) SKY_EARTH_RADIUS + 10.0));
  const double sun_angular_radius = asin((double) SKY_SUN_RADIUS / (double) SKY_SUN_DISTANCE);
  const bool sun_below_horizon    = (sky->altitude + sun_angular_radius) < -earth_horizon_dip;

  device_sky->sun_direct_lighting_enabled =
    (sky->mode != LUMINARY_SKY_MODE_CONSTANT_COLOR) && (sky->sun_strength > 0.0f) && (sun_below_horizon == false);

  double moon_x = cos(sky->moon_azimuth) * cos(sky->moon_altitude);
  double moon_y = sin(sky->moon_altitude);
  double moon_z = sin(sky->moon_azimuth) * cos(sky->moon_altitude);

  const double scale_moon = 1.0 / (sqrt(moon_x * moon_x + moon_y * moon_y + moon_z * moon_z));
  moon_x *= scale_moon * SKY_MOON_DISTANCE;
  moon_y *= scale_moon * SKY_MOON_DISTANCE;
  moon_z *= scale_moon * SKY_MOON_DISTANCE;
  moon_y -= SKY_EARTH_RADIUS;
  moon_x -= sky->geometry_offset.x;
  moon_y -= sky->geometry_offset.y;
  moon_z -= sky->geometry_offset.z;

  device_sky->moon_pos.x = moon_x;
  device_sky->moon_pos.y = moon_y;
  device_sky->moon_pos.z = moon_z;

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_struct_cloud_layer_convert(const CloudLayer* cloud_layer, DeviceCloudLayer* device_cloud_layer) {
  __CHECK_NULL_ARGUMENT(cloud_layer);
  __CHECK_NULL_ARGUMENT(device_cloud_layer);

  device_cloud_layer->height_max     = cloud_layer->height_max;
  device_cloud_layer->height_min     = cloud_layer->height_min;
  device_cloud_layer->coverage       = cloud_layer->coverage;
  device_cloud_layer->coverage_min   = cloud_layer->coverage_min;
  device_cloud_layer->type           = cloud_layer->type;
  device_cloud_layer->type_min       = cloud_layer->type_min;
  device_cloud_layer->wind_speed     = cloud_layer->wind_speed;
  device_cloud_layer->wind_angle_cos = cosf(cloud_layer->wind_angle);
  device_cloud_layer->wind_angle_sin = sinf(cloud_layer->wind_angle);

  return LUMINARY_SUCCESS;
}

LuminaryResult device_struct_cloud_convert(const Cloud* cloud, DeviceCloud* device_cloud) {
  __CHECK_NULL_ARGUMENT(cloud);
  __CHECK_NULL_ARGUMENT(device_cloud);

  if (cloud->steps == 0 || cloud->steps > 1023 || cloud->shadow_steps == 0 || cloud->shadow_steps > 1023)
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Cloud step counts must be between 1 and 1023.");

  device_cloud->active       = cloud->active;
  device_cloud->steps        = cloud->steps;
  device_cloud->shadow_steps = cloud->shadow_steps;
  device_cloud->octaves      = cloud->octaves;
  device_cloud->low_active   = cloud->low.active;
  device_cloud->mid_active   = cloud->mid.active;
  device_cloud->top_active   = cloud->top.active;

  device_cloud->offset_x            = cloud->offset_x;
  device_cloud->offset_z            = cloud->offset_z;
  device_cloud->density             = cloud->density;
  device_cloud->droplet_diameter    = cloud->droplet_diameter;
  device_cloud->noise_shape_scale   = cloud->noise_shape_scale;
  device_cloud->noise_detail_scale  = cloud->noise_detail_scale;
  device_cloud->noise_weather_scale = cloud->noise_weather_scale;
  device_cloud->mipmap_bias         = cloud->mipmap_bias;

  __FAILURE_HANDLE(_device_struct_cloud_layer_convert(&cloud->low, &device_cloud->low));
  __FAILURE_HANDLE(_device_struct_cloud_layer_convert(&cloud->mid, &device_cloud->mid));
  __FAILURE_HANDLE(_device_struct_cloud_layer_convert(&cloud->top, &device_cloud->top));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_struct_fog_convert(const Fog* fog, DeviceFog* device_fog) {
  __CHECK_NULL_ARGUMENT(fog);
  __CHECK_NULL_ARGUMENT(device_fog);

  device_fog->active = fog->active;

  device_fog->scattering       = 0.001f * fog->density;
  device_fog->log_scattering   = logf(fmaxf(device_fog->scattering, FLT_EPSILON));
  device_fog->droplet_diameter = fog->droplet_diameter;
  device_fog->height           = fog->height;
  device_fog->dist             = fog->dist;

  return LUMINARY_SUCCESS;
}

LuminaryResult device_struct_particles_convert(const Particles* particles, DeviceParticles* device_particles) {
  __CHECK_NULL_ARGUMENT(particles);
  __CHECK_NULL_ARGUMENT(device_particles);

  device_particles->active = particles->active && (particles->count > 0);
  device_particles->type   = particles->type;
  device_particles->count  = particles->count;

  device_particles->velocity.x     = particles->wind_speed * cosf(particles->wind_direction);
  device_particles->velocity.y     = -particles->fall_speed;
  device_particles->velocity.z     = particles->wind_speed * sinf(particles->wind_direction);
  device_particles->phase_diameter = particles->phase_diameter;
  device_particles->inv_tile_size  = 1.0f / fmaxf(particles->tile_size, FLT_EPSILON);

  return LUMINARY_SUCCESS;
}

static uint16_t _device_struct_convert_float01_to_uint16(const float f) {
  return (uint16_t) (f * 0xFFFFu + 0.5f);
}

static uint32_t _device_struct_convert_float01_to_uint10(const float f) {
  return (uint32_t) (fminf(fmaxf(f, 0.0f), 1.0f) * 0x3FF + 0.5f);
}

static uint16_t _device_struct_convert_float_to_uint16(const float f) {
  const uint32_t data = *(uint32_t*) &f;

  // 8 Exponent bits and 8 Mantissa bits
  return (uint16_t) ((data >> 15) & 0xFFFF);
}

LuminaryResult device_struct_material_convert(const Material* material, DeviceMaterialCompressed* device_material) {
  __CHECK_NULL_ARGUMENT(material);
  __CHECK_NULL_ARGUMENT(device_material);

  device_material->flags = 0;
  device_material->flags |= material->emission_active ? DEVICE_MATERIAL_FLAG_EMISSION : 0;
  device_material->flags |= material->thin_walled ? DEVICE_MATERIAL_FLAG_THIN_WALLED : 0;
  device_material->flags |= material->metallic ? DEVICE_MATERIAL_FLAG_METALLIC : 0;
  device_material->flags |= material->colored_transparency ? DEVICE_MATERIAL_FLAG_COLORED_TRANSPARENCY : 0;
  device_material->flags |= material->roughness_as_smoothness ? DEVICE_MATERIAL_FLAG_ROUGHNESS_AS_SMOOTHNESS : 0;
  device_material->flags |= material->normal_map_is_compressed ? DEVICE_MATERIAL_FLAG_NORMAL_MAP_COMPRESSED : 0;
  device_material->flags |= material->bidirectional_emission ? DEVICE_MATERIAL_FLAG_BIDIRECTIONAL_EMISSION : 0;

  switch (material->base_substrate) {
    case LUMINARY_MATERIAL_BASE_SUBSTRATE_OPAQUE:
      device_material->flags |= DEVICE_MATERIAL_BASE_SUBSTRATE_OPAQUE;
      break;
    case LUMINARY_MATERIAL_BASE_SUBSTRATE_TRANSLUCENT:
      device_material->flags |= DEVICE_MATERIAL_BASE_SUBSTRATE_TRANSLUCENT;
      break;
    default:
      __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Invalid base substrate.");
  }

  device_material->roughness_clamp = _device_struct_convert_float01_to_uint16(material->roughness_clamp) >> 8;

  const uint32_t roughness_q             = _device_struct_convert_float01_to_uint10(material->roughness);
  const uint32_t ior_q                   = _device_struct_convert_float01_to_uint10(0.5f * (material->refraction_index - 1.0f));
  const uint32_t opacity_q               = _device_struct_convert_float01_to_uint10(material->opacity);
  device_material->roughness_ior_opacity = roughness_q | (ior_q << 10) | (opacity_q << 20);

  const uint32_t albedo_r_q   = _device_struct_convert_float01_to_uint10(material->albedo.r);
  const uint32_t albedo_g_q   = _device_struct_convert_float01_to_uint10(material->albedo.g);
  const uint32_t albedo_b_q   = _device_struct_convert_float01_to_uint10(material->albedo.b);
  device_material->albedo_rgb = albedo_r_q | (albedo_g_q << 10) | (albedo_b_q << 20);

  const uint32_t refl_r_q         = _device_struct_convert_float01_to_uint10(material->reflection_color.r);
  const uint32_t refl_g_q         = _device_struct_convert_float01_to_uint10(material->reflection_color.g);
  const uint32_t refl_b_q         = _device_struct_convert_float01_to_uint10(material->reflection_color.b);
  device_material->reflection_rgb = refl_r_q | (refl_g_q << 10) | (refl_b_q << 20);

  RGBF emission                      = material->emission;
  const float emission_normalization = 1.0f / fminf(fmaxf(fmaxf(emission.r, emission.g), emission.b) + 1.0f, (float) 0xFFFFu);
  emission.r *= emission_normalization;
  emission.g *= emission_normalization;
  emission.b *= emission_normalization;

  device_material->emission_r     = _device_struct_convert_float01_to_uint16(emission.r);
  device_material->emission_g     = _device_struct_convert_float01_to_uint16(emission.g);
  device_material->emission_b     = _device_struct_convert_float01_to_uint16(emission.b);
  device_material->emission_scale = _device_struct_convert_float_to_uint16(material->emission_scale / emission_normalization);
  device_material->albedo_tex     = material->albedo_tex;
  device_material->luminance_tex  = material->luminance_tex;
  device_material->roughness_tex  = material->roughness_tex;
  device_material->metallic_tex   = material->metallic_tex;
  device_material->normal_tex     = material->normal_tex;

  return LUMINARY_SUCCESS;
}

LuminaryResult device_struct_scene_entity_convert(const void* restrict source, void* restrict dst, SceneEntity entity) {
  __CHECK_NULL_ARGUMENT(source);
  __CHECK_NULL_ARGUMENT(dst);

  switch (entity) {
    case SCENE_ENTITY_SETTINGS:
      __FAILURE_HANDLE(device_struct_settings_convert(source, dst));
      break;
    case SCENE_ENTITY_CAMERA:
      __FAILURE_HANDLE(device_struct_camera_convert(source, dst));
      break;
    case SCENE_ENTITY_OCEAN:
      __FAILURE_HANDLE(device_struct_ocean_convert(source, dst));
      break;
    case SCENE_ENTITY_SKY:
      __FAILURE_HANDLE(device_struct_sky_convert(source, dst));
      break;
    case SCENE_ENTITY_CLOUD:
      __FAILURE_HANDLE(device_struct_cloud_convert(source, dst));
      break;
    case SCENE_ENTITY_FOG:
      __FAILURE_HANDLE(device_struct_fog_convert(source, dst));
      break;
    case SCENE_ENTITY_PARTICLES:
      __FAILURE_HANDLE(device_struct_particles_convert(source, dst));
      break;
    case SCENE_ENTITY_MATERIALS:
      __FAILURE_HANDLE(device_struct_material_convert(source, dst));
      break;
    default:
      __RETURN_ERROR(LUMINARY_ERROR_NOT_IMPLEMENTED, "Scene entity does not support conversion to device format yet.");
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult device_struct_vertex_convert(const TriangleGeomData* data, uint32_t vertex_id, DeviceTriangleVertex* device_vertex) {
  __CHECK_NULL_ARGUMENT(data);
  __CHECK_NULL_ARGUMENT(device_vertex);

  device_vertex->pos.x  = data->vertex_buffer[vertex_id * 3 + 0];
  device_vertex->pos.y  = data->vertex_buffer[vertex_id * 3 + 1];
  device_vertex->pos.z  = data->vertex_buffer[vertex_id * 3 + 2];
  device_vertex->normal = device_pack_normal(*((vec3*) &data->normal_buffer[vertex_id * 3]));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_struct_triangle_texture_convert(
  const TriangleGeomData* data, uint32_t tri_id, DeviceTriangleTexture* device_triangle) {
  __CHECK_NULL_ARGUMENT(data);
  __CHECK_NULL_ARGUMENT(device_triangle);

  device_triangle->vertex_texture  = device_pack_uv(*((UV*) &data->uv_buffer[tri_id * 6 + 0]));
  device_triangle->vertex1_texture = device_pack_uv(*((UV*) &data->uv_buffer[tri_id * 6 + 2]));
  device_triangle->vertex2_texture = device_pack_uv(*((UV*) &data->uv_buffer[tri_id * 6 + 4]));
  device_triangle->material_id     = data->material_id_buffer[tri_id];
  device_triangle->flags           = DEVICE_TRIANGLE_TEXTURE_FLAG_NON_OPAQUE;

  return LUMINARY_SUCCESS;
}

LuminaryResult device_struct_texture_object_convert(const struct DeviceTexture* texture, DeviceTextureObject* texture_object) {
  __CHECK_NULL_ARGUMENT(texture);
  __CHECK_NULL_ARGUMENT(texture_object);

  texture_object->handle = texture->tex;
  texture_object->gamma  = texture->gamma;
  texture_object->width  = texture->width;
  texture_object->height = texture->height;

  return LUMINARY_SUCCESS;
}

LuminaryResult _device_struct_quaternion_to_quaternion16(Quaternion16* dst, const Quaternion* src) {
  __CHECK_NULL_ARGUMENT(dst);
  __CHECK_NULL_ARGUMENT(src);

  // We use the inverse of the quaternion so that it matches with our Quaternion to Matrix conversion for the OptiX BVH.
  dst->x = (uint16_t) (((1.0f - src->x) * 0x7FFF) + 0.5f);
  dst->y = (uint16_t) (((1.0f - src->y) * 0x7FFF) + 0.5f);
  dst->z = (uint16_t) (((1.0f - src->z) * 0x7FFF) + 0.5f);
  dst->w = (uint16_t) (((1.0f + src->w) * 0x7FFF) + 0.5f);

  return LUMINARY_SUCCESS;
}

LuminaryResult device_struct_instance_transform_convert(const MeshInstance* instance, DeviceTransform* device_transform) {
  __CHECK_NULL_ARGUMENT(instance);
  __CHECK_NULL_ARGUMENT(device_transform);

  const Quaternion rotation = rotation_euler_angles_to_quaternion(instance->rotation);

  device_transform->translation = instance->translation;
  device_transform->scale       = instance->scale;
  __FAILURE_HANDLE(_device_struct_quaternion_to_quaternion16(&device_transform->rotation, &rotation));

  return LUMINARY_SUCCESS;
}
