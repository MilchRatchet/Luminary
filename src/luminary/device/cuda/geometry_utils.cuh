#ifndef CU_GEOMETRY_UTILS_H
#define CU_GEOMETRY_UTILS_H

#include "bsdf.cuh"
#include "light_triangle.cuh"
#include "material.cuh"
#include "math.cuh"
#include "medium_stack.cuh"
#include "memory.cuh"
#include "mis.cuh"
#include "texture_utils.cuh"
#include "utils.cuh"

LUMINARY_FUNCTION vec3 geometry_compute_normal(
  vec3 v_normal, vec3 e1_normal, vec3 e2_normal, vec3 ray, UV e1_tex, UV e2_tex, uint16_t normal_tex, float2 coords, UV tex_coords,
  bool normal_map_is_compressed, vec3& face_normal, bool& is_inside) {
  is_inside = dot_product(face_normal, ray) > 0.0f;

  // Convention is for the face normal to look towards the origin
  if (is_inside)
    face_normal = neg_vector(face_normal);

  vec3 normal = lerp_normals(v_normal, e1_normal, e2_normal, coords, face_normal);

  if (normal_tex != TEXTURE_NONE) {
    const DeviceTextureObject tex = load_texture_object(normal_tex);

    // TODO: Flip V based on a material flag that specifies if the texture is OpenGL or DirectX format.
    TextureLoadArgs tex_load_args = texture_get_default_args();
    tex_load_args.flip_v          = true;
    tex_load_args.apply_gamma     = false;
    tex_load_args.default_result  = make_float4(0.0f, 0.0f, 1.0f, 0.0f);

    const float4 normal_f = texture_load(tex, tex_coords, tex_load_args);

    vec3 map_normal = get_vector(normal_f.x, normal_f.y, normal_f.z);

    // Normal maps can be encoded in [-1,1]^3 or [0,1]^3.
    if (normal_map_is_compressed && texture_is_valid(tex)) {
      map_normal = scale_vector(map_normal, 2.0f);
      map_normal = sub_vector(map_normal, get_vector(1.0f, 1.0f, 1.0f));
    }

    const float map_normal_len_sq = dot_product(map_normal, map_normal);
    map_normal = (map_normal_len_sq >= eps) ? scale_vector(map_normal, rsqrtf(map_normal_len_sq)) : get_vector(0.0f, 0.0f, 1.0f);

    const Quaternion q = quaternion_rotation_to_z_canonical(normal);

    normal = quaternion_apply(quaternion_inverse(q), map_normal);
  }

  return normal_adaptation_apply(neg_vector(ray), normal, face_normal);
}

LUMINARY_FUNCTION MaterialContextGeometry geometry_get_context(
  const DeviceTask& task, const TaskFlags flags, const DeviceTaskTrace& trace, const DeviceTaskMediumStack& medium, RGBF& emission) {
  const uint32_t mesh_id      = mesh_id_load(trace.handle.instance_id);
  const DeviceTransform trans = load_transform(trace.handle.instance_id);

  const DeviceTriangleVertex* vertex_ptr = triangle_vertex_ptr_load(mesh_id);
  const DeviceTriangleTexture* tri_ptr   = triangle_texture_ptr_load(mesh_id);

  const DeviceTriangleVertex v0 = triangle_vertex_load(vertex_ptr, trace.handle.tri_id * 3 + 0);
  const DeviceTriangleVertex v1 = triangle_vertex_load(vertex_ptr, trace.handle.tri_id * 3 + 1);
  const DeviceTriangleVertex v2 = triangle_vertex_load(vertex_ptr, trace.handle.tri_id * 3 + 2);

  const float4 tri = __ldg((float4*) (tri_ptr + trace.handle.tri_id));

  vec3 position  = transform_apply_inv(trans, task.origin);
  const vec3 ray = normalize_vector(transform_apply_relative_inv(trans, task.ray));

  const vec3 vertex  = v0.pos;
  const vec3 vertex1 = v1.pos;
  const vec3 vertex2 = v2.pos;

  const vec3 edge1 = sub_vector(vertex1, vertex);
  const vec3 edge2 = sub_vector(vertex2, vertex);

  vec3 face_normal = normalize_vector(cross_product(edge1, edge2));

  const float2 coords = get_coordinates_in_triangle(vertex, edge1, edge2, position);

  position = add_vector(vertex, add_vector(scale_vector(edge1, coords.x), scale_vector(edge2, coords.y)));
  position = transform_apply(trans, position);

  const UV vertex_texture  = uv_unpack(__float_as_uint(tri.x));
  const UV vertex1_texture = uv_unpack(__float_as_uint(tri.y));
  const UV vertex2_texture = uv_unpack(__float_as_uint(tri.z));

  const UV tex_coords = lerp_uv(vertex_texture, vertex1_texture, vertex2_texture, coords);

  const uint16_t material_id = __float_as_uint(tri.w) & 0xFFFF;
  const DeviceMaterial mat   = load_material(device.ptrs.materials, material_id);

  const vec3 vertex_normal  = normal_unpack(v0.normal);
  const vec3 vertex1_normal = normal_unpack(v1.normal);
  const vec3 vertex2_normal = normal_unpack(v2.normal);

  const vec3 edge1_normal = sub_vector(vertex1_normal, vertex_normal);
  const vec3 edge2_normal = sub_vector(vertex2_normal, vertex_normal);

  const bool normal_map_is_compressed = (mat.flags & DEVICE_MATERIAL_FLAG_NORMAL_MAP_COMPRESSED) != 0;

  bool is_inside;
  const vec3 normal = geometry_compute_normal(
    vertex_normal, edge1_normal, edge2_normal, ray, uv_sub(vertex_texture, vertex1_texture), uv_sub(vertex_texture, vertex2_texture),
    mat.normal_tex, coords, tex_coords, normal_map_is_compressed, face_normal, is_inside);

  RGBAF albedo = mat.albedo;
  if (mat.albedo_tex != TEXTURE_NONE) {
    const DeviceTextureObject tex = load_texture_object(mat.albedo_tex);

    TextureLoadArgs tex_load_args = texture_get_default_args();
    tex_load_args.default_result  = make_float4(0.9f, 0.9f, 0.9f, 1.0f);

    const float4 albedo_f = texture_load(tex, tex_coords, tex_load_args);
    albedo.r              = albedo_f.x;
    albedo.g              = albedo_f.y;
    albedo.b              = albedo_f.z;
    albedo.a              = albedo_f.w;
  }

  const bool emissive_side    = (is_inside == false) || (mat.flags & DEVICE_MATERIAL_FLAG_BIDIRECTIONAL_EMISSION);
  const bool has_emission     = (mat.flags & DEVICE_MATERIAL_FLAG_EMISSION) && emissive_side;
  const bool include_emission = has_emission && ((flags & STATE_FLAG_CAMERA_DIRECTION) != 0);

  emission = get_color(0.0f, 0.0f, 0.0f);
  if (include_emission) {
    emission = mat.emission;

    if (include_emission && (mat.luminance_tex != TEXTURE_NONE)) {
      const DeviceTextureObject tex = load_texture_object(mat.luminance_tex);

      const float4 luminance_f = texture_load(tex, tex_coords);

      emission = get_color(luminance_f.x, luminance_f.y, luminance_f.z);
    }

    emission = scale_color(emission, albedo.a * mat.emission_scale * device.settings.geometry_emission_scale);
  }

  float roughness = mat.roughness;
  if (mat.roughness_tex != TEXTURE_NONE) {
    const DeviceTextureObject tex = load_texture_object(mat.roughness_tex);

    TextureLoadArgs tex_load_args = texture_get_default_args();
    tex_load_args.default_result  = make_float4(0.5f, 0.0f, 0.0f, 0.0f);

    const float4 material_f = texture_load(tex, tex_coords, tex_load_args);

    roughness = material_f.x;
  }

  if (mat.flags & DEVICE_MATERIAL_FLAG_ROUGHNESS_AS_SMOOTHNESS) {
    roughness = 1.0f - roughness;
  }

  // We have to clamp due to numerical precision issues in the microfacet models.
  roughness = fmaxf(roughness, BSDF_ROUGHNESS_CLAMP);

  // We clamp the roughness to avoid caustics which would never clean up.
  if ((flags & STATE_FLAG_DELTA_PATH) == 0) {
    roughness = fmaxf(roughness, mat.roughness_clamp);
  }

  MaterialFlags mat_flags = (mat.flags & DEVICE_MATERIAL_BASE_SUBSTRATE_MASK);

  if (mat.metallic_tex != TEXTURE_NONE) {
    // TODO: Stochastic filtering of metallic texture.
  }
  else if (mat.flags & DEVICE_MATERIAL_FLAG_METALLIC) {
    mat_flags |= MATERIAL_FLAG_METALLIC;
  }

  if (mat.flags & DEVICE_MATERIAL_FLAG_COLORED_TRANSPARENCY) {
    mat_flags |= MATERIAL_FLAG_COLORED_TRANSPARENCY;
  }

  if (is_inside) {
    mat_flags |= MATERIAL_FLAG_REFRACTION_IS_INSIDE;
  }

  const bool refraction_is_inside = (mat_flags & MATERIAL_FLAG_REFRACTION_IS_INSIDE) != 0;

  const float other_ior    = medium_stack_ior_peek(medium, refraction_is_inside);
  const uint16_t volume_id = medium_stack_volume_peek(medium, false);

  const bool flip_ior = refraction_is_inside && MATERIAL_IS_SUBSTRATE_TRANSLUCENT(mat_flags);

  const float ior_in  = flip_ior ? mat.refraction_index : other_ior;
  const float ior_out = flip_ior ? other_ior : mat.refraction_index;
  const float ior     = ior_in / ior_out;

  if (include_emission && color_any(emission) && ((mat_flags & MATERIAL_FLAG_METALLIC) == 0)) {
    bool total_reflection;
    const vec3 V_local           = neg_vector(ray);
    const vec3 refraction_vector = refract_vector(V_local, normal, ior, total_reflection);
    const float fresnel          = (total_reflection) ? 1.0f : bsdf_fresnel(normal, V_local, refraction_vector, ior);
    emission                     = scale_color(emission, 1.0f - fresnel);
  }

  // If we have a translucent substrate and the IOR change is within some small threshold, treat the material as fully transparent.
  if (MATERIAL_IS_SUBSTRATE_TRANSLUCENT(mat_flags) && (fabsf(1.0f - ior) < 1e-4f)) {
    // Fudge the albedo to be a blend between the transparent color and the refraction color.
    if ((mat_flags & MATERIAL_FLAG_COLORED_TRANSPARENCY) == 0) {
      albedo.r = lerp(1.0f, albedo.r, albedo.a);
      albedo.g = lerp(1.0f, albedo.g, albedo.a);
      albedo.b = lerp(1.0f, albedo.b, albedo.a);
    }

    albedo.a = 0.0f;
    mat_flags |= MATERIAL_FLAG_COLORED_TRANSPARENCY;
  }

  MaterialContextGeometry ctx;
  ctx.instance_id  = trace.handle.instance_id;
  ctx.tri_id       = trace.handle.tri_id;
  ctx.normal       = transform_apply_normal(trans, normal);
  ctx.face_normal  = normal_pack(transform_apply_normal(trans, face_normal));
  ctx.position     = position;
  ctx.V            = neg_vector(task.ray);
  ctx.state        = flags;
  ctx.volume_type  = VolumeType(volume_id);
  ctx.params.flags = mat_flags;

  material_set_color<MATERIAL_GEOMETRY_PARAM_ALBEDO>(ctx.params, opaque_color(albedo));
  material_set_color<MATERIAL_GEOMETRY_PARAM_REFLECTION_COLOR>(ctx.params, mat.reflection_color);
  material_set_float<MATERIAL_GEOMETRY_PARAM_OPACITY>(ctx.params, albedo.a);
  material_set_float<MATERIAL_GEOMETRY_PARAM_ROUGHNESS>(ctx.params, roughness);
  material_set_float<MATERIAL_GEOMETRY_PARAM_IOR>(ctx.params, ior_in / ior_out);

  return ctx;
}

struct GeometrySplitInfo {
  BSDFSamplingMode sampling_mode;
  float bounce_scale;
  bool did_split;
};

LUMINARY_FUNCTION GeometrySplitInfo geometry_prepare_split(
  const MaterialContextGeometry& ctx, float roughness, const DeviceTask& task, vec3 ray_origin, const DeviceTaskTrace& trace,
  const DeviceTaskThroughput& throughput, const DeviceTaskMediumStack& medium, bool split_allowed, bool split_replay) {
  GeometrySplitInfo split = {BSDFSamplingMode::RESAMPLE, 1.0f, false};

  if (split_allowed) {
    const float opacity       = material_get_float<MATERIAL_GEOMETRY_PARAM_OPACITY>(ctx.params);
    const bool is_smooth      = roughness <= BSDF_ROUGHNESS_CLAMP;
    const bool has_surface    = opacity > 0.0f;
    const bool is_translucent = MATERIAL_IS_SUBSTRATE_TRANSLUCENT(ctx.params.flags);
    const bool is_metallic    = (ctx.params.flags & MATERIAL_FLAG_METALLIC) != 0;
    const bool has_diffuse    = (is_translucent == false) && (is_metallic == false);

    const bool split_transparent       = opacity < 1.0f;
    const bool split_smooth_reflection = has_surface && is_smooth;
    const bool split_smooth_refraction = has_surface && is_smooth && is_translucent;
    const bool has_rest                = has_surface && ((is_smooth == false) || has_diffuse);

    const uint32_t fixed_count = (uint32_t) split_transparent + (uint32_t) split_smooth_reflection + (uint32_t) split_smooth_refraction;
    const uint32_t requested_splits = device.settings.first_hit_split_count_minus_one + 1u;
    const uint32_t rest_count       = has_rest ? ((requested_splits > fixed_count) ? (requested_splits - fixed_count) : 1u) : 0u;
    const uint32_t total_splits     = fixed_count + rest_count;

    split.did_split = total_splits > 1u;

    if (split_replay == false && split.did_split) {
      DeviceTask split_task = task;
      split_task.origin     = ray_origin;
      task_split_enqueue(split_task, trace, throughput, medium, total_splits);
    }

    const uint32_t split_id = path_id_get_split_id(task.path_id);
    uint32_t slot           = 0;

    if (split_transparent && split_id == slot++) {
      split.sampling_mode = BSDFSamplingMode::TRANSPARENT_ONLY;
    }
    else if (split_smooth_reflection && split_id == slot++) {
      split.sampling_mode = BSDFSamplingMode::REFLECTION_ONLY;
    }
    else if (split_smooth_refraction && split_id == slot++) {
      split.sampling_mode = BSDFSamplingMode::REFRACTION_ONLY;
    }
    else {
      if (is_smooth) {
        split.sampling_mode = BSDFSamplingMode::DIFFUSE_ONLY;
      }
      else if (is_metallic) {
        split.sampling_mode = BSDFSamplingMode::REFLECTION_ONLY;
      }
      else {
        split.sampling_mode = BSDFSamplingMode::RESAMPLE_SURFACE;
      }
      split.bounce_scale = 1.0f / (float) rest_count;
    }
  }

  return split;
}

#endif /* CU_GEOMETRY_UTILS_H */
