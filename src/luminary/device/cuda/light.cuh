#ifndef CU_LIGHT_H
#define CU_LIGHT_H

#include "bsdf.cuh"
#include "hashmap.cuh"
#include "intrinsics.cuh"
#include "light_bridges.cuh"
#include "light_bsdf.cuh"
#include "light_common.cuh"
#include "light_microtriangle.cuh"
#include "light_tree.cuh"
#include "light_triangle.cuh"
#include "material.cuh"
#include "memory.cuh"
#include "mis.cuh"
#include "optix_common.cuh"
#include "ris.cuh"
#include "sky_utils.cuh"
#include "texture_utils.cuh"
#include "utils.cuh"
#include "volume_utils.cuh"

////////////////////////////////////////////////////////////////////
// Literature
////////////////////////////////////////////////////////////////////

// [Est24]
// A. C. Estevez and P. Lecocq and C. Hellmuth, "A Resampled Tree for Many Lights Rendering",
// ACM SIGGRAPH 2024 Talks, 2024

// [Tok24]
// Y. Tokuyoshi and S. Ikeda and P. Kulkarni and T. Harada, "Hierarchical Light Sampling with Accurate Spherical Gaussian Lighting",
// SIGGRAPH Asia 2024 Conference Papers, 2024

////////////////////////////////////////////////////////////////////
// Light Sampling
////////////////////////////////////////////////////////////////////

template <MaterialType TYPE>
LUMINARY_FUNCTION TriangleHandle light_get_blocked_handle(const MaterialContext<TYPE> ctx) {
  return triangle_handle_get(INSTANCE_ID_INVALID, 0);
}

template <>
LUMINARY_FUNCTION TriangleHandle light_get_blocked_handle<MATERIAL_GEOMETRY>(const MaterialContextGeometry ctx) {
  return triangle_handle_get(ctx.instance_id, ctx.tri_id);
}

template <MaterialType TYPE>
LUMINARY_FUNCTION void light_evaluate_candidate(
  const MaterialContext<TYPE> ctx, const PathID& path_id, TriangleLight& light, const uint32_t light_id, const uint3 light_uv_packed,
  const float tree_sampling_weight, const uint32_t output_id, const float tree_root_sum, RISReservoir& reservoir,
  LightSampleResult<TYPE>& result) {
  const vec3 d0 = sub_vector(light.vertex, ctx.position);
  if (light.bidirectional == false && dot_product(cross_product(light.edge1, light.edge2), d0) >= 0.0f)
    return;

  if constexpr (TYPE == MATERIAL_GEOMETRY) {
    if (MATERIAL_IS_SUBSTRATE_TRANSLUCENT(ctx.params.flags) == false) {
      const vec3 face_normal = normal_unpack(ctx.face_normal);
      const float fn0        = dot_product(face_normal, d0);
      const float fn1        = fn0 + dot_product(face_normal, light.edge1);
      const float fn2        = fn0 + dot_product(face_normal, light.edge2);
      if (fmaxf(fn0, fmaxf(fn1, fn2)) <= 0.0f)
        return;

      const float sn0 = dot_product(ctx.normal, d0);
      const float sn1 = sn0 + dot_product(ctx.normal, light.edge1);
      const float sn2 = sn0 + dot_product(ctx.normal, light.edge2);
      if (fmaxf(sn0, fmaxf(sn1, sn2)) <= 0.0f)
        return;
    }
  }

  const float2 ray_random = random_2D(MaterialContext<TYPE>::RANDOM_DL_GEO::RAY + output_id, path_id);

  vec3 ray;
  float dist;
  float solid_angle;
  if (light_triangle_sample_finalize(light, light_uv_packed, ctx.position, ray_random, ray, dist, solid_angle) == false)
    return;

  if constexpr (TYPE == MATERIAL_GEOMETRY) {
    if (MATERIAL_IS_SUBSTRATE_TRANSLUCENT(ctx.params.flags) == false) {
      const vec3 face_normal = normal_unpack(ctx.face_normal);
      if (dot_product(face_normal, ray) < eps || dot_product(ctx.normal, ray) <= 0.0f)
        return;
    }
  }

  RGBF light_color = light_get_color(light, ray);

  // TODO: When I improve the BSDF, I need to make sure that I handle correctly refraction BSDF sampled directions, they could be
  // incorrectly flagged as a reflection here or vice versa.
  bool is_refraction;
  const RGBF bsdf_weight = bsdf_evaluate(ctx, ray, BSDF_SAMPLING_GENERAL, is_refraction, 1.0f);

  if (color_any(bsdf_weight) == false || color_any(light_color) == false)
    return;

  const RGBF combined_color   = mul_color(light_color, bsdf_weight);
  const float target          = color_importance(combined_color);
  const float sampling_weight = tree_sampling_weight * solid_angle;

  if (ris_reservoir_add_sample(reservoir, target, sampling_weight)) {
    const float mis_weight = mis_compute_weight_dl(ctx, ray, light, light_color, dist, solid_angle, tree_root_sum);
    result.light_id        = light_id;
    result.ray             = ray;
    result.light_color     = scale_color(combined_color, mis_weight);
    result.dist            = dist;
  }
}

template <>
LUMINARY_FUNCTION void light_evaluate_candidate<MATERIAL_VOLUME>(
  const MaterialContextVolume ctx, const PathID& path_id, TriangleLight& light, const uint32_t light_id, const uint3 light_uv_packed,
  const float tree_sampling_weight, const uint32_t output_id, const float tree_root_sum, RISReservoir& reservoir,
  LightSampleResult<MATERIAL_VOLUME>& result) {
  float2 target_and_weight;
  LightSampleResult<MATERIAL_VOLUME> sample = bridges_sample(ctx, light, light_id, light_uv_packed, path_id, output_id, target_and_weight);

  const float target          = target_and_weight.x;
  const float sampling_weight = target_and_weight.y * tree_sampling_weight;

  if (ris_reservoir_add_sample(reservoir, target, sampling_weight)) {
    result = sample;
  }
}

template <MaterialType TYPE>
LUMINARY_FUNCTION LightSampleResult<TYPE> light_list_resample(
  const MaterialContext<TYPE> ctx, const LightTreeContext<TYPE> tree_ctx, const LightTreeWork& light_tree_work, const PathID& path_id,
  const TriangleHandle blocked_handle) {
  LightSampleResult<TYPE> result = {};
  result.light_id                = LIGHT_ID_INVALID;
  result.light_color             = splat_color(0.0f);

  RISReservoir reservoir = ris_reservoir_init(random_1D(MaterialContext<TYPE>::RANDOM_DL_GEO::RESAMPLING, path_id));

#pragma nounroll
  for (uint32_t output_id = 0; output_id < LIGHT_TREE_NUM_OUTPUTS; output_id++) {
    const LightTreeResult output = light_tree_traverse_postpass<TYPE>(tree_ctx, path_id, output_id, light_tree_work);

    const uint32_t light_id = output.light_id;

    if (light_id == LIGHT_ID_INVALID)
      continue;

    DeviceTransform trans;
    const TriangleHandle light_handle = light_tree_get_light(light_id, trans);

    if (triangle_handle_equal(light_handle, blocked_handle))
      continue;

    uint3 light_uv_packed;
    TriangleLight triangle_light = light_triangle_sample_init(light_handle, trans, light_uv_packed);

    light_evaluate_candidate(
      ctx, path_id, triangle_light, light_id, light_uv_packed, output.weight, output_id, light_tree_work.root_sum, reservoir, result);
  }

  const float sampling_weight = ris_reservoir_get_sampling_weight(reservoir);

  if (result.light_id != LIGHT_ID_INVALID)
    result.light_color = scale_color(result.light_color, sampling_weight * device.settings.geometry_emission_scale);

  if constexpr (TYPE == MATERIAL_GEOMETRY)
    result.light_tree_root_sum = light_tree_work.root_sum;

  return result;
}

template <MaterialType TYPE>
LUMINARY_FUNCTION LightSampleResult<TYPE> light_sample(const MaterialContext<TYPE> ctx, const PathID& path_id) {
  ////////////////////////////////////////////////////////////////////
  // Sample light tree
  ////////////////////////////////////////////////////////////////////

  const LightTreeContext<TYPE> tree_ctx = light_tree_context_init<TYPE>(ctx);
  const LightTreeWork light_tree_work   = light_tree_traverse_prepass<TYPE>(tree_ctx, path_id);

  ////////////////////////////////////////////////////////////////////
  // Sample from set of list of candidates
  ////////////////////////////////////////////////////////////////////

  // Don't allow triangles to sample themselves.
  const TriangleHandle blocked_handle = light_get_blocked_handle(ctx);

  LightSampleResult<TYPE> result = light_list_resample<TYPE>(ctx, tree_ctx, light_tree_work, path_id, blocked_handle);

  UTILS_CHECK_NANS(path_id, result.light_color);

  return result;
}

////////////////////////////////////////////////////////////////////
// BSDF sampling
////////////////////////////////////////////////////////////////////

template <MaterialType TYPE>
LUMINARY_FUNCTION LightBSDFSampleResult light_bsdf_sample(const MaterialContext<TYPE> ctx, const PathID& path_id) {
  LightBSDFSampleResult result;
  result.weight               = splat_color(0.0f);
  result.ray                  = get_vector(0.0f, 0.0f, 1.0f);
  result.sampling_probability = 0.0f;
  result.is_refraction        = false;

  return result;
}

template <>
LUMINARY_FUNCTION LightBSDFSampleResult light_bsdf_sample<MATERIAL_GEOMETRY>(const MaterialContextGeometry ctx, const PathID& path_id) {
  return light_bsdf_get_sample(ctx, path_id);
}

#ifndef OPTIX_KERNEL

#include "light_microtriangle.cuh"
#include "math.cuh"
#include "memory.cuh"
#include "utils.cuh"

////////////////////////////////////////////////////////////////////
// Light Processing
////////////////////////////////////////////////////////////////////

LUMINARY_FUNCTION float lights_get_max_emission(
  const DeviceMaterial material, const UV vertex, const UV edge1, const UV edge2, const uint32_t microtriangle_id) {
  const DeviceTextureObject tex = load_texture_object(material.luminance_tex);

  if (texture_is_valid(tex) == false)
    return 0.0f;

  float2 bary0, bary1, bary2;
  light_microtriangle_id_to_bary(microtriangle_id, bary0, bary1, bary2);

  const UV microUV0 = get_uv(vertex.u + bary0.x * edge1.u + bary0.y * edge2.u, vertex.v + bary0.x * edge1.v + bary0.y * edge2.v);
  const UV microUV1 = get_uv(vertex.u + bary1.x * edge1.u + bary1.y * edge2.u, vertex.v + bary1.x * edge1.v + bary1.y * edge2.v);
  const UV microUV2 = get_uv(vertex.u + bary2.x * edge1.u + bary2.y * edge2.u, vertex.v + bary2.x * edge1.v + bary2.y * edge2.v);

  const UV microedge1 = uv_sub(microUV1, microUV0);
  const UV microedge2 = uv_sub(microUV2, microUV0);

  // Super crude way of determining the number of texel fetches I will need. If performance of this becomes an issue
  // then I will have to rethink this here.
  const float texel_steps_u = fmaxf(fabsf(microedge1.u), fabsf(microedge2.u)) * tex.width;
  const float texel_steps_v = fmaxf(fabsf(microedge1.v), fabsf(microedge2.v)) * tex.height;

  const float steps = ceilf(fmaxf(texel_steps_u, texel_steps_v));

  const float step_size = 1.0f / steps;

  RGBF max_emission = get_color(0.0f, 0.0f, 0.0f);

  for (float a = 0.0f; a < 1.0f; a += step_size) {
    for (float b = 0.0f; a + b < 1.0f; b += step_size) {
      const float u = microUV0.u + a * microedge1.u + b * microedge2.u;
      const float v = microUV0.v + a * microedge1.v + b * microedge2.v;

      const float4 texel = texture_load(tex, get_uv(u, v));

      const RGBF color = get_color(texel.x, texel.y, texel.z);

      max_emission = max_color(max_emission, color);
    }
  }

  return color_importance(max_emission);
}

LUMINARY_KERNEL void light_compute_intensity(const KernelArgsLightComputeIntensity args) {
  const uint32_t light_id = THREAD_ID >> 5;

  if (light_id >= args.lights_count)
    return;

  const uint32_t microtriangle_id = (THREAD_ID & ((1 << 5) - 1)) << 1;

  const uint32_t mesh_id     = args.mesh_ids[light_id];
  const uint32_t triangle_id = args.triangle_ids[light_id];

  const DeviceTriangleTexture* tri_ptr = triangle_texture_ptr_load(mesh_id);

  const float4 tri = __ldg((float4*) (tri_ptr + triangle_id));

  const UV vertex_texture  = uv_unpack(__float_as_uint(tri.x));
  const UV vertex1_texture = uv_unpack(__float_as_uint(tri.y));
  const UV vertex2_texture = uv_unpack(__float_as_uint(tri.z));

  const UV edge1_texture = uv_sub(vertex1_texture, vertex_texture);
  const UV edge2_texture = uv_sub(vertex2_texture, vertex_texture);

  const uint16_t material_id    = __float_as_uint(tri.w) & 0xFFFF;
  const DeviceMaterial material = load_material(device.ptrs.materials, material_id);

  if (material.luminance_tex == TEXTURE_NONE) {
    if (microtriangle_id == 0) {
      args.dst_intensities[light_id] = 1.0f;
    }

    return;
  }

  const float microtriangle_max1 = lights_get_max_emission(material, vertex_texture, edge1_texture, edge2_texture, microtriangle_id + 0);
  const float microtriangle_max2 = lights_get_max_emission(material, vertex_texture, edge1_texture, edge2_texture, microtriangle_id + 1);

  const float microtriangle_max = fmaxf(microtriangle_max1, microtriangle_max2);

  const float max_intensity = warp_reduce_max(microtriangle_max) * material.emission_scale;

  if (microtriangle_id == 0) {
    args.dst_intensities[light_id] = max_intensity;
  }
}

#endif /* !OPTIX_KERNEL */

#endif /* CU_LIGHT_H */
