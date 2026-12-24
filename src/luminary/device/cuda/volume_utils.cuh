#ifndef CU_VOLUME_UTILS_H
#define CU_VOLUME_UTILS_H

#include "material.cuh"
#include "ocean_utils.cuh"
#include "utils.cuh"

LUMINARY_FUNCTION RGBF volume_get_transmittance(const VolumeDescriptor volume) {
  return add_color(volume.absorption, volume.scattering);
}

LUMINARY_FUNCTION float volume_get_extinction_scalar(const VolumeDescriptor volume) {
  return color_importance(volume_get_transmittance(volume));
}

LUMINARY_FUNCTION VolumeDescriptor volume_get_descriptor_preset_fog() {
  VolumeDescriptor volume;

  volume.type           = VOLUME_TYPE_FOG;
  volume.absorption     = splat_color(0.0f);
  volume.scattering     = splat_color(device.fog.scattering);
  volume.log_scattering = splat_color(device.fog.log_scattering);
  volume.dist           = device.fog.dist;
  volume.max_height     = device.fog.height;
  volume.min_height     = (device.ocean.active) ? device.ocean.height : -65535.0f;

  volume.max_absorption = 0.0f;
  volume.max_scattering = device.fog.scattering;

  return volume;
}

LUMINARY_FUNCTION VolumeDescriptor volume_get_descriptor_preset_ocean() {
  VolumeDescriptor volume;

  volume.type           = VOLUME_TYPE_OCEAN;
  volume.absorption     = device.ocean.absorption;
  volume.scattering     = device.ocean.scattering;
  volume.log_scattering = device.ocean.log_scattering;
  volume.dist           = 10000.0f;
  volume.max_height     = 65535.0f;
  volume.min_height     = -65535.0f;

  volume.max_absorption = color_importance(volume.absorption);
  volume.max_scattering = color_importance(volume.scattering);

  return volume;
}

LUMINARY_FUNCTION VolumeDescriptor volume_get_descriptor_preset(const VolumeType type) {
  switch (type) {
    case VOLUME_TYPE_FOG:
      return volume_get_descriptor_preset_fog();
    case VOLUME_TYPE_OCEAN:
      return volume_get_descriptor_preset_ocean();
    default:
      return {};
  }
}

LUMINARY_FUNCTION VolumePath make_volume_path(const float start, const float length) {
  VolumePath path;

  path.start  = start;
  path.length = length;

  return path;
}

/*
 * Computes the start and length of a ray path through a volume.
 * The output path is only valid if the start is non-negative.
 *
 * @param origin Start point of ray in world space.
 * @param ray Direction of ray.
 * @param limit Maximum distance a ray may travel in world space.
 * @result Two floats:
 *                  - [x] = Start in world space.
 *                  - [y] = Distance through fog in world space.
 */
LUMINARY_FUNCTION VolumePath volume_compute_path(
  const VolumeDescriptor volume, const vec3 origin, const vec3 ray, const float limit, const bool ocean_fast_path = false) {
  if (limit <= 0.0f)
    return make_volume_path(-FLT_MAX, 0.0f);

  if (volume.max_height <= volume.min_height)
    return make_volume_path(-FLT_MAX, 0.0f);

  if (volume.type == VOLUME_TYPE_NONE)
    return make_volume_path(-FLT_MAX, 0.0f);

  // Vertical intersection
  float start_y;
  float end_y;
  if (volume.type == VOLUME_TYPE_OCEAN) {
    start_y = 0.0f;
    end_y   = (ocean_fast_path == false) ? fminf(ocean_intersection_distance(origin, ray), limit) : limit;
  }
  else {
    if (fabsf(ray.y) < 2.0f * eps) {
      if (origin.y >= volume.min_height && origin.y <= volume.max_height) {
        start_y = 0.0f;
        end_y   = 2.0f * volume.dist;
      }
      else {
        return make_volume_path(-FLT_MAX, 0.0f);
      }
    }
    else {
      const float dy1 = volume.min_height - origin.y;
      const float dy2 = volume.max_height - origin.y;

      const float sy1 = dy1 / ray.y;
      const float sy2 = dy2 / ray.y;

      start_y = fmaxf(fminf(sy1, sy2), 0.0f);
      end_y   = fmaxf(sy1, sy2);
    }
  }

  // Horizontal intersection
  const float hdot = ray.x * ray.x + ray.z * ray.z;

  float start_xz = 0.0f;
  float end_xz   = 0.0f;

  const float dx = origin.x - device.camera.pos.x;
  const float dz = origin.z - device.camera.pos.z;

  if (hdot < 2.0f * eps) {
    const float dot = sqrtf(dx * dx + dz * dz);

    if (dot < volume.dist) {
      start_xz = 0.0f;
      end_xz   = 2.0f * volume.dist;
    }
    else {
      return make_volume_path(-FLT_MAX, 0.0f);
    }
  }
  else {
    const float rn = rsqrtf(ray.x * ray.x + ray.z * ray.z);
    const float rx = ray.x * rn;
    const float rz = ray.z * rn;

    const float dot = dx * rx + dz * rz;
    const float r2  = volume.dist * volume.dist;
    const float c   = (dx * dx + dz * dz) - r2;

    const float kx = dx - rx * dot;
    const float kz = dz - rz * dot;

    const float d = r2 - (kx * kx + kz * kz);

    if (d < 0.0f)
      return make_volume_path(-FLT_MAX, 0.0f);

    const float sd = sqrtf(d);
    const float q  = -dot - copysignf(sd, dot);

    const float t0 = rn * fmaxf(0.0f, c / q);
    const float t1 = rn * fmaxf(0.0f, q);

    start_xz = fminf(t0, t1);
    end_xz   = fmaxf(t0, t1);
  }

  if (end_xz < start_xz || limit < start_xz)
    return make_volume_path(-FLT_MAX, 0.0f);

  const float start = fmaxf(start_xz, start_y);
  const float dist  = fminf(fminf(end_xz, end_y) - start, limit - start);

  if (dist < 0.0f)
    return make_volume_path(-FLT_MAX, 0.0f);

  return make_volume_path(start, dist);
}

/*
 * Computes a random volume intersection point by perfectly importance sampling the transmittance
 * based pdf.
 *
 * @param volume VolumeDescriptor of the corresponding volume.
 * @param start Start offset of ray.
 * @param max_length Maximum distance ray may travel after start.
 * @result Distance of intersection point and origin in world space.
 */
LUMINARY_FUNCTION float volume_sample_intersection(
  const VolumeDescriptor volume, const float start, const float max_length, const float random) {
  const float extinction = volume_get_extinction_scalar(volume);
  if (volume.max_scattering <= 0.0f || extinction <= 0.0f || random == 0.0f)
    return FLT_MAX;

  // [FonWKH17] Equation 15
  const float t = (-logf(random)) / extinction;

  if (t > max_length)
    return FLT_MAX;

  return start + t;
}

LUMINARY_FUNCTION float volume_sample_intersection_pdf(const VolumeDescriptor volume, const float start, const float t) {
  const float extinction = volume_get_extinction_scalar(volume);
  return extinction * expf(-extinction * (t - start));
}

LUMINARY_FUNCTION float volume_sample_intersection_miss_probability(const VolumeDescriptor volume, const float depth) {
  const float extinction = volume_get_extinction_scalar(volume);
  return expf(-extinction * depth);
}

LUMINARY_FUNCTION float volume_sample_intersection_bounded(const VolumeDescriptor volume, const VolumePath path, const float random) {
  const float extinction = volume_get_extinction_scalar(volume);
  if (volume.max_scattering <= 0.0f || extinction <= 0.0f || path.length <= 0.0f)
    return path.start;

  const float prob_hit_at_max = 1.0f - expf(-extinction * path.length);

  if (prob_hit_at_max <= 0.0f)
    return path.start + random * path.length;

  // [FonWKH17] Equation 15
  const float t = -logf(1.0f - random * prob_hit_at_max) / extinction;

  return path.start + fminf(t, path.length);
}

LUMINARY_FUNCTION float volume_sample_intersection_bounded_pdf(const VolumeDescriptor volume, const VolumePath path, const float t) {
  const float extinction      = volume_get_extinction_scalar(volume);
  const float prob_hit_at_max = 1.0f - expf(-extinction * path.length);

  if (prob_hit_at_max <= 0.0f)
    return (path.length > 0.0f) ? (1.0f / path.length) : 0.0f;

  return extinction * expf(-extinction * (t - path.start)) / prob_hit_at_max;
}

template <MaterialType TYPE>
LUMINARY_FUNCTION float volume_phase_evaluate(const MaterialContext<TYPE> ctx, const vec3 ray);

template <>
LUMINARY_FUNCTION float volume_phase_evaluate<MATERIAL_VOLUME>(const MaterialContextVolume ctx, const vec3 ray) {
  const float cos_angle = -dot_product(ctx.V, ray);

  float phase;
  if (ctx.descriptor.type == VOLUME_TYPE_OCEAN) {
    phase = ocean_phase(cos_angle);
  }
  else {
    const float diameter            = device.fog.droplet_diameter;
    const JendersieEonParams params = jendersie_eon_phase_parameters(diameter);
    phase                           = jendersie_eon_phase_function(cos_angle, params);
  }

  return phase;
}

template <>
LUMINARY_FUNCTION float volume_phase_evaluate<MATERIAL_PARTICLE>(const MaterialContextParticle ctx, const vec3 ray) {
  const float cos_angle = -dot_product(ctx.V, ray);

  const float diameter            = device.particles.phase_diameter;
  const JendersieEonParams params = jendersie_eon_phase_parameters(diameter);
  return jendersie_eon_phase_function(cos_angle, params);
}

LUMINARY_FUNCTION RGBF volume_integrate_transmittance_precomputed(const VolumeDescriptor volume, const float length) {
  const RGBF volume_transmittance = volume_get_transmittance(volume);

  RGBF result;
  result.r = expf(-length * volume_transmittance.r);
  result.g = expf(-length * volume_transmittance.g);
  result.b = expf(-length * volume_transmittance.b);

  return result;
}

LUMINARY_FUNCTION RGBF
  volume_integrate_transmittance_ocean(const vec3 origin, const vec3 ray, const float depth, const bool force_path = false) {
  RGBF ocean_transmittance = get_color(1.0f, 1.0f, 1.0f);

  if (device.ocean.active) {
    const VolumeDescriptor volume = volume_get_descriptor_preset_ocean();
    const VolumePath path         = (force_path) ? make_volume_path(0.0f, depth) : volume_compute_path(volume, origin, ray, depth);

    if (path.start >= 0.0f) {
      RGBF volume_transmittance = volume_get_transmittance(volume);

      ocean_transmittance.r = expf(-path.length * volume_transmittance.r);
      ocean_transmittance.g = expf(-path.length * volume_transmittance.g);
      ocean_transmittance.b = expf(-path.length * volume_transmittance.b);
    }
  }

  return ocean_transmittance;
}

LUMINARY_FUNCTION float volume_integrate_transmittance_fog(const vec3 origin, const vec3 ray, const float depth) {
  float fog_transmittance = 1.0f;

  if (device.fog.active) {
    const VolumeDescriptor volume = volume_get_descriptor_preset_fog();
    const VolumePath path         = volume_compute_path(volume, origin, ray, depth);

    if (path.start >= 0.0f) {
      fog_transmittance = expf(-path.length * volume.max_scattering);
    }
  }

  return fog_transmittance;
}

LUMINARY_FUNCTION RGBF volume_integrate_transmittance(const VolumeType volume_type, const vec3 origin, const vec3 ray, const float depth) {
  if (volume_type == VOLUME_TYPE_NONE)
    return splat_color(1.0f);

  const VolumeDescriptor volume = volume_get_descriptor_preset(volume_type);

  const VolumePath path = volume_compute_path(volume, origin, ray, depth);

  RGBF transmittance = splat_color(1.0f);

  if (path.start >= 0.0f) {
    RGBF volume_transmittance = volume_get_transmittance(volume);

    transmittance.r = expf(-path.length * volume_transmittance.r);
    transmittance.g = expf(-path.length * volume_transmittance.g);
    transmittance.b = expf(-path.length * volume_transmittance.b);
  }

  return transmittance;
}

LUMINARY_FUNCTION MaterialContextVolume
  volume_get_context(const DeviceTask task, const uint32_t flags, const VolumeDescriptor volume, const float max_dist) {
  MaterialContextVolume ctx;
  ctx.descriptor  = volume;
  ctx.position    = task.origin;
  ctx.V           = neg_vector(task.ray);
  ctx.state       = flags;
  ctx.volume_type = volume.type;
  ctx.path        = volume_compute_path(volume, task.origin, task.ray, max_dist);
  ctx.path_end    = ctx.path.start + ctx.path.length;

  if (ctx.path.length == 0.0f || ctx.path.start < 0.0f)
    ctx.volume_type = VOLUME_TYPE_NONE;

  return ctx;
}

LUMINARY_FUNCTION float volume_sample_sky_dl_initial_vertex_dist(MaterialContextVolume& ctx, const PathID& path_id) {
  if (ctx.volume_type == VOLUME_TYPE_NONE)
    return 0.0f;

  const float random = random_1D(RANDOM_TARGET_LIGHT_SUN_INITIAL_VERTEX, path_id);

  const float dist = volume_sample_intersection_bounded(ctx.descriptor, ctx.path, random);

  ctx.position = add_vector(ctx.position, scale_vector(ctx.V, -dist));

  return dist;
}

LUMINARY_FUNCTION RGBF volume_sample_sky_dl_initial_vertex_weight(MaterialContextVolume& ctx, const float dist) {
  if (ctx.volume_type == VOLUME_TYPE_NONE)
    return splat_color(0.0f);

  const RGBF volume_transmittance = volume_get_transmittance(ctx.descriptor);

  const float weight_dist = dist - ctx.path.start;

  RGBF weight;
  weight.r = expf(-weight_dist * volume_transmittance.r) * ctx.descriptor.scattering.r;
  weight.g = expf(-weight_dist * volume_transmittance.g) * ctx.descriptor.scattering.g;
  weight.b = expf(-weight_dist * volume_transmittance.b) * ctx.descriptor.scattering.b;

  const float pdf = volume_sample_intersection_bounded_pdf(ctx.descriptor, ctx.path, dist);
  weight          = (pdf > 0.0f) ? scale_color(weight, 1.0f / pdf) : splat_color(0.0f);

  return weight;
}

LUMINARY_FUNCTION void volume_sample_sky_dl_initial_vertex(MaterialContextVolume& ctx, const PathID& path_id, RGBF& weight) {
  const float dist = volume_sample_sky_dl_initial_vertex_dist(ctx, path_id);
  weight           = volume_sample_sky_dl_initial_vertex_weight(ctx, dist);
}

#endif /* CU_VOLUME_UTILS_H */
