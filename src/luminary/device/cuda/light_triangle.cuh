#ifndef CU_LUMINARY_LIGHT_TRIANGLE_H
#define CU_LUMINARY_LIGHT_TRIANGLE_H

#include "light_common.cuh"
#include "math.cuh"
#include "memory.cuh"
#include "texture_utils.cuh"
#include "utils.cuh"

LUMINARY_FUNCTION float light_triangle_intersection_uv_generic(
  const vec3 vertex, const vec3 edge1, const vec3 edge2, const vec3 origin, const vec3 ray, float2& coords) {
  const vec3 h  = cross_product(ray, edge2);
  const float a = dot_product(edge1, h);

  const float f = 1.0f / a;
  const vec3 s  = sub_vector(origin, vertex);
  const float u = f * dot_product(s, h);

  const vec3 q  = cross_product(s, edge1);
  const float v = f * dot_product(ray, q);

  coords = make_float2(u, v);

  //  The third check is inverted to catch NaNs since NaNs always return false, the not will turn it into a true
  if (v < 0.0f || u < 0.0f || !(u + v <= 1.0f))
    return FLT_MAX;

  const float t = f * dot_product(edge2, q);

  return __fslctf(t, FLT_MAX, t);
}

LUMINARY_FUNCTION float light_triangle_intersection_uv(const TriangleLight triangle, const vec3 origin, const vec3 ray, float2& coords) {
  return light_triangle_intersection_uv_generic(triangle.vertex, triangle.edge1, triangle.edge2, origin, ray, coords);
}

LUMINARY_FUNCTION TriangleLight
  light_triangle_sample_init(const TriangleHandle handle, const DeviceTransform trans, uint3& packed_light_data) {
  const uint32_t mesh_id = mesh_id_load(handle.instance_id);

  const DeviceTriangleVertex* vertex_ptr = triangle_vertex_ptr_load(mesh_id);
  const DeviceTriangleTexture* tri_ptr   = triangle_texture_ptr_load(mesh_id);

  const DeviceTriangleVertex v0 = triangle_vertex_load(vertex_ptr, handle.tri_id * 3 + 0);
  const DeviceTriangleVertex v1 = triangle_vertex_load(vertex_ptr, handle.tri_id * 3 + 1);
  const DeviceTriangleVertex v2 = triangle_vertex_load(vertex_ptr, handle.tri_id * 3 + 2);

  const float4 tri = __ldg((float4*) (tri_ptr + handle.tri_id));

  const vec3 vertex  = v0.pos;
  const vec3 vertex1 = v1.pos;
  const vec3 vertex2 = v2.pos;

  const vec3 edge1 = sub_vector(vertex1, vertex);
  const vec3 edge2 = sub_vector(vertex2, vertex);

  TriangleLight triangle;
  triangle.vertex = transform_apply(trans, vertex);
  triangle.edge1  = transform_apply_relative(trans, edge1);
  triangle.edge2  = transform_apply_relative(trans, edge2);

  packed_light_data.x = __float_as_uint(tri.x);
  packed_light_data.y = __float_as_uint(tri.y);
  packed_light_data.z = __float_as_uint(tri.z);

  triangle.material_id = __float_as_uint(tri.w) & 0xFFFF;

  const uint8_t material_flags = __ldg(&device.ptrs.materials[triangle.material_id].flags);
  triangle.bidirectional       = material_flags & DEVICE_MATERIAL_FLAG_BIDIRECTIONAL_EMISSION;

  return triangle;
}

LUMINARY_FUNCTION bool light_triangle_sample_finalize_dist_and_uvs(
  TriangleLight& triangle, const uint3 packed_light_data, const vec3 origin, const vec3 ray, float& dist) {
  float2 coords;
  dist = light_triangle_intersection_uv(triangle, origin, ray, coords);

  // Our ray does not actually hit the light, abort.
  if (dist == FLT_MAX) {
    return false;
  }

  const UV vertex_texture  = uv_unpack(packed_light_data.x);
  const UV vertex1_texture = uv_unpack(packed_light_data.y);
  const UV vertex2_texture = uv_unpack(packed_light_data.z);
  triangle.tex_coords      = lerp_uv(vertex_texture, vertex1_texture, vertex2_texture, coords);

  return true;
}

LUMINARY_FUNCTION float light_triangle_get_solid_angle_generic(const vec3 vertex, const vec3 edge1, const vec3 edge2, const vec3 origin) {
  const vec3 v0 = normalize_vector(sub_vector(vertex, origin));
  const vec3 v1 = normalize_vector(sub_vector(add_vector(vertex, edge1), origin));
  const vec3 v2 = normalize_vector(sub_vector(add_vector(vertex, edge2), origin));

  const float G0 = fabsf(dot_product(cross_product(v0, v1), v2));
  const float G1 = dot_product(v0, v2) + dot_product(v1, v2);
  const float G2 = 1.0f + dot_product(v0, v1);

  return 2.0f * atan2f(G0, G1 + G2);
}

LUMINARY_FUNCTION float light_triangle_get_solid_angle(const TriangleLight triangle, const vec3 origin) {
  return light_triangle_get_solid_angle_generic(triangle.vertex, triangle.edge1, triangle.edge2, origin);
}

LUMINARY_FUNCTION float light_triangle_get_area(const TriangleLight triangle) {
  return get_length(cross_product(triangle.edge1, triangle.edge2)) * 0.5f;
}

LUMINARY_FUNCTION bool light_triangle_sample_solid_angle(
  const vec3 origin, const vec3 vertex, const vec3 edge1, const vec3 edge2, const float2 random, const bool bidirectional, vec3& ray,
  float& solid_angle) {
  const vec3 v0 = normalize_vector(sub_vector(vertex, origin));
  const vec3 v1 = normalize_vector(sub_vector(add_vector(vertex, edge1), origin));
  const vec3 v2 = normalize_vector(sub_vector(add_vector(vertex, edge2), origin));

  const float G0_signed = dot_product(cross_product(v0, v1), v2);

  if ((bidirectional == false) && (G0_signed >= 0.0f))
    return false;

  const float G0 = fabsf(G0_signed);
  const float G1 = dot_product(v0, v2) + dot_product(v1, v2);
  const float G2 = 1.0f + dot_product(v0, v1);

  solid_angle = 2.0f * atan2f(G0, G1 + G2);

  if (is_non_finite(solid_angle) || solid_angle < 1e-7f) {
    return false;
  }

  const float sampled_solid_angle = random.x * solid_angle;

  const vec3 r = add_vector(
    scale_vector(v0, G0 * cosf(0.5f * sampled_solid_angle) - G1 * sinf(0.5f * sampled_solid_angle)),
    scale_vector(v2, G2 * sinf(0.5f * sampled_solid_angle)));

  const float r_len_sq = dot_product(r, r);
  if (r_len_sq <= 0.0f)
    return false;

  const vec3 v2_t = sub_vector(scale_vector(r, 2.0f * dot_product(v0, r) / r_len_sq), v0);

  const float s2    = dot_product(v1, v2_t);
  const float s     = (1.0f - random.y) + random.y * s2;
  const float denom = 1.0f - s2 * s2;
  const float t     = (denom > eps) ? sqrtf(fmaxf((1.0f - s * s) / denom, 0.0f)) : 0.0f;

  ray = normalize_vector(add_vector(scale_vector(v1, s - t * s2), scale_vector(v2_t, t)));

  if (is_non_finite(ray.x) || is_non_finite(ray.y) || is_non_finite(ray.z)) {
    return false;
  }

  return true;
}

/*
 * Robust solid angle sampling method from
 * C. Peters, "BRDF Importance Sampling for Linear Lights", Computer Graphics Forum (Proc. HPG) 40, 8, 2021.
 */
LUMINARY_FUNCTION bool light_triangle_sample_finalize(
  TriangleLight& triangle, const uint3 packed_light_data, const vec3 origin, const float2 random, vec3& ray, float& dist,
  float& solid_angle) {
  bool success = true;

  success &= light_triangle_sample_solid_angle(
    origin, triangle.vertex, triangle.edge1, triangle.edge2, random, triangle.bidirectional, ray, solid_angle);

  if (success)
    success &= light_triangle_sample_finalize_dist_and_uvs(triangle, packed_light_data, origin, ray, dist);

  return success;
}

LUMINARY_FUNCTION bool light_triangle_sample_microtriangle_finalize(
  TriangleLight& triangle, const float2 bary0, const float2 bary1, const float2 bary2, const uint3 packed_light_data, const vec3 origin,
  const float2 random, vec3& ray, float& dist, float& solid_angle, float2& coords) {
  const vec3 v0 = add_vector(triangle.vertex, add_vector(scale_vector(triangle.edge1, bary0.x), scale_vector(triangle.edge2, bary0.y)));
  const vec3 v1 = add_vector(triangle.vertex, add_vector(scale_vector(triangle.edge1, bary1.x), scale_vector(triangle.edge2, bary1.y)));
  const vec3 v2 = add_vector(triangle.vertex, add_vector(scale_vector(triangle.edge1, bary2.x), scale_vector(triangle.edge2, bary2.y)));

  const vec3 edge1 = sub_vector(v1, v0);
  const vec3 edge2 = sub_vector(v2, v0);

  bool success = true;

  success &= light_triangle_sample_solid_angle(origin, v0, edge1, edge2, random, triangle.bidirectional, ray, solid_angle);

  if (success) {
    dist = light_triangle_intersection_uv_generic(v0, edge1, edge2, origin, ray, coords);

    if (dist == FLT_MAX) {
      return false;
    }

    const UV vertex_texture  = uv_unpack(packed_light_data.x);
    const UV vertex1_texture = uv_unpack(packed_light_data.y);
    const UV vertex2_texture = uv_unpack(packed_light_data.z);

    const UV edge1_texture = uv_sub(vertex1_texture, vertex_texture);
    const UV edge2_texture = uv_sub(vertex2_texture, vertex_texture);

    const UV v0_texture = add_uv(vertex_texture, add_uv(uv_scale(edge1_texture, bary0.x), uv_scale(edge2_texture, bary0.y)));
    const UV v1_texture = add_uv(vertex_texture, add_uv(uv_scale(edge1_texture, bary1.x), uv_scale(edge2_texture, bary1.y)));
    const UV v2_texture = add_uv(vertex_texture, add_uv(uv_scale(edge1_texture, bary2.x), uv_scale(edge2_texture, bary2.y)));

    triangle.tex_coords = lerp_uv(v0_texture, v1_texture, v2_texture, coords);
  }

  return success;
}

LUMINARY_FUNCTION vec3 light_triangle_sample_bridges(TriangleLight& triangle, const float2 random) {
  const float r1 = sqrtf(random.x);
  const float r2 = random.y;

  float2 uv;
  uv.x = 1.0f - r1;
  uv.y = r1 * r2;

  const vec3 point_on_light =
    add_vector(triangle.vertex, add_vector(scale_vector(triangle.edge1, uv.x), scale_vector(triangle.edge2, uv.y)));

  return point_on_light;
}

LUMINARY_FUNCTION bool light_triangle_sample_finalize_bridges(
  TriangleLight& triangle, const uint3 packed_light_data, const vec3 origin, const vec3 point_on_light, vec3& ray, float& dist,
  float& area) {
  const vec3 cross = cross_product(triangle.edge1, triangle.edge2);

  area = get_length(cross) * 0.5f;
  ray  = sub_vector(point_on_light, origin);

  if ((triangle.bidirectional == false) && dot_product(ray, cross) >= 0.0f) {
    dist = FLT_MAX;
    return false;
  }

  ray = normalize_vector(ray);

  bool success = true;

  success &= light_triangle_sample_finalize_dist_and_uvs(triangle, packed_light_data, origin, ray, dist);

  return success;
}

LUMINARY_FUNCTION float light_fresnel_dielectric(const float NdotV, const float ior) {
  const float sin_t2 = ior * ior * (1.0f - NdotV * NdotV);
  if (sin_t2 >= 1.0f)
    return 1.0f;

  const float NdotT = sqrtf(1.0f - sin_t2);

  const float s_pol_term1 = ior * NdotV;
  const float s_pol_term2 = NdotT;

  const float p_pol_term1 = ior * NdotT;
  const float p_pol_term2 = NdotV;

  const float s_denom = s_pol_term1 + s_pol_term2;
  const float p_denom = p_pol_term1 + p_pol_term2;

  if (s_denom <= 0.0f || p_denom <= 0.0f)
    return 1.0f;

  float reflection_s_pol = (s_pol_term1 - s_pol_term2) / s_denom;
  float reflection_p_pol = (p_pol_term1 - p_pol_term2) / p_denom;

  reflection_s_pol *= reflection_s_pol;
  reflection_p_pol *= reflection_p_pol;

  return __saturatef(0.5f * (reflection_s_pol + reflection_p_pol));
}

LUMINARY_FUNCTION RGBF light_get_color(TriangleLight& triangle, const vec3 ray) {
  RGBF color = splat_color(0.0f);

  const DeviceMaterial mat = load_material(device.ptrs.materials, triangle.material_id);

  if (mat.luminance_tex != TEXTURE_NONE) {
    const DeviceTextureObject tex = load_texture_object(mat.luminance_tex);

    const float4 emission = texture_load(tex, triangle.tex_coords);

    color = get_color(emission.x, emission.y, emission.z);
  }
  else {
    color = mat.emission;
  }

  color = scale_color(color, mat.emission_scale);

  if (color_any(color)) {
    float alpha;
    if (mat.albedo_tex != TEXTURE_NONE) {
      const DeviceTextureObject tex = load_texture_object(mat.albedo_tex);

      TextureLoadArgs tex_load_args = texture_get_default_args();
      tex_load_args.default_result  = make_float4(0.0f, 0.0f, 0.0f, 1.0f);

      alpha = texture_load(tex, triangle.tex_coords, tex_load_args).w;
    }
    else {
      alpha = mat.albedo.a;
    }

    float scale = alpha;
    if ((mat.flags & DEVICE_MATERIAL_FLAG_METALLIC) == 0) {
      const vec3 normal   = normalize_vector(cross_product(triangle.edge1, triangle.edge2));
      const float NdotV   = fabsf(dot_product(normal, ray));
      const float ior     = 1.0f / mat.refraction_index;
      const float fresnel = light_fresnel_dielectric(NdotV, ior);
      scale *= (1.0f - fresnel);
    }

    color = scale_color(color, scale);
  }

  return color;
}

#endif /* CU_LUMINARY_LIGHT_TRIANGLE_H */
