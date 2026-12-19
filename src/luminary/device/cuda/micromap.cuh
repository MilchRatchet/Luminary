#ifndef CU_LUMINARY_MICROMAP_H
#define CU_LUMINARY_MICROMAP_H

#include "math.cuh"
#include "memory.cuh"
#include "utils.cuh"

#define OMM_STATE_SIZE(__level__, __format__) \
  (((1u << (__level__ * 2u)) * ((__format__ == OPTIX_OPACITY_MICROMAP_FORMAT_2_STATE) ? 1u : 2u) + 7u) / 8u)

struct OMMTextureTriangle {
  UV vertex;
  UV vertex1;
  UV vertex2;
  DeviceTextureObject tex;
  uint16_t tex_id;
} typedef OMMTextureTriangle;

LUMINARY_FUNCTION OMMTextureTriangle micromap_get_ommtexturetriangle(const uint32_t mesh_id, const uint32_t tri_id) {
  const DeviceTriangleTexture* tri_ptr = triangle_texture_ptr_load(mesh_id);
  const DeviceTriangleTexture tri      = triangle_texture_load(tri_ptr, tri_id);

  OMMTextureTriangle omm_triangle;
  omm_triangle.vertex  = uv_unpack(tri.vertex_texture);
  omm_triangle.vertex1 = uv_unpack(tri.vertex1_texture);
  omm_triangle.vertex2 = uv_unpack(tri.vertex2_texture);

  omm_triangle.tex_id = __ldg(&device.ptrs.materials[tri.material_id].albedo_tex);

  if (omm_triangle.tex_id != TEXTURE_NONE) {
    omm_triangle.tex = device.ptrs.textures[omm_triangle.tex_id];
  }

  return omm_triangle;
}

LUMINARY_FUNCTION void micromap_set_triangle_opacity_flag(const uint32_t mesh_id, const uint32_t tri_id, const uint8_t opacity) {
  DeviceTriangleTexture* tri_ptr = (DeviceTriangleTexture*) triangle_texture_ptr_load(mesh_id);

  uint16_t flags = tri_ptr[tri_id].flags;

  flags &= ~DEVICE_TRIANGLE_TEXTURE_FLAG_NON_OPAQUE;

  flags |= (opacity != OPTIX_OPACITY_MICROMAP_STATE_OPAQUE) ? DEVICE_TRIANGLE_TEXTURE_FLAG_NON_OPAQUE : 0;

  tri_ptr[tri_id].flags = flags;
}

// Load triangle only once for the refinement steps
LUMINARY_FUNCTION uint8_t micromap_get_opacity(const OMMTextureTriangle tri, const uint32_t level, const uint32_t mt_id) {
  if (tri.tex_id == TEXTURE_NONE) {
    // Materials without an albedo texture can have their opacity changed, so we cannot use OMMs there.
    return OPTIX_OPACITY_MICROMAP_STATE_UNKNOWN_TRANSPARENT;
  }

  if (texture_is_valid(tri.tex) == false) {
    // Materials with an invalid texture are finicky, they rely on hardcoded behaviour, don't fast path such edge cases.
    return OPTIX_OPACITY_MICROMAP_STATE_UNKNOWN_TRANSPARENT;
  }

  const float max_mip_level = fmaxf(floorf(log2f(min(tri.tex.width, tri.tex.height)) - 1.0f), 0.0f);

  float2 bary0;
  float2 bary1;
  float2 bary2;
  optixMicromapIndexToBaseBarycentrics(mt_id, level, bary0, bary1, bary2);

  const UV uv0 = lerp_uv(tri.vertex, tri.vertex1, tri.vertex2, bary0);
  const UV uv1 = lerp_uv(tri.vertex, tri.vertex1, tri.vertex2, bary1);
  const UV uv2 = lerp_uv(tri.vertex, tri.vertex1, tri.vertex2, bary2);

  const float max_v = fmaxf(uv0.v, fmaxf(uv1.v, uv2.v));
  const float min_v = fminf(uv0.v, fminf(uv1.v, uv2.v));

  const float span_v   = max_v - min_v;
  const float texels_v = span_v * tri.tex.height;

  if (texels_v <= 0.0f)
    return OPTIX_OPACITY_MICROMAP_STATE_UNKNOWN_TRANSPARENT;

  const float mip_level_v = fmaxf(log2f(texels_v), 0.0f);

  float m0 = (uv0.u - uv1.u) / (uv0.v - uv1.v);
  float m1 = (uv1.u - uv2.u) / (uv1.v - uv2.v);
  float m2 = (uv2.u - uv0.u) / (uv2.v - uv0.v);

  if (is_non_finite(m0)) {
    m0 = 1.0f;
  }

  if (is_non_finite(m1)) {
    m1 = 1.0f;
  }

  if (is_non_finite(m2)) {
    m2 = 1.0f;
  }

  const float a0 = uv0.u - m0 * uv0.v;
  const float a1 = uv1.u - m1 * uv1.v;
  const float a2 = uv2.u - m2 * uv2.v;

  const float min_e_0 = a0 + fminf(uv0.v * m0, uv1.v * m0);
  const float max_e_0 = a0 + fmaxf(uv0.v * m0, uv1.v * m0);

  const float min_e_1 = a1 + fminf(uv1.v * m1, uv2.v * m1);
  const float max_e_1 = a1 + fmaxf(uv1.v * m1, uv2.v * m1);

  const float min_e_2 = a2 + fminf(uv2.v * m2, uv0.v * m2);
  const float max_e_2 = a2 + fmaxf(uv2.v * m2, uv0.v * m2);

  bool found_opaque      = false;
  bool found_transparent = false;

  const float inv_width  = 1.0f / tri.tex.width;
  const float inv_height = 1.0f / tri.tex.height;

  float step_v = fmaxf(0.5f * inv_height, 2.0f * eps);

  for (float v = min_v; v <= max_v;) {
    const float e0    = fmaxf(fminf(a0 + v * m0, max_e_0), min_e_0);
    const float e1    = fmaxf(fminf(a1 + v * m1, max_e_1), min_e_1);
    const float e2    = fmaxf(fminf(a2 + v * m2, max_e_2), min_e_2);
    const float min_u = fminf(e0, fminf(e1, e2));
    float max_u       = fmaxf(e0, fmaxf(e1, e2));

    // There is no reason to iterate over the whole texture more than once.
    if (max_u > min_u + 1.0f)
      max_u = min_u + 1.0f;

    const float span_u   = max_u - min_u;
    const float texels_u = span_u * tri.tex.width;

    if (texels_u <= 0.0f) {
      v += step_v;
      continue;
    }

    const float mip_level_u = fmaxf(log2f(texels_u), 0.0f);

    // Taking the minimum would be accurate but has issues with thin triangles using tiling and high resolution textures.
    // Using the max introduces some error but is robust in terms of generation time.
    const float mip_level = clampf(fmaxf(mip_level_u, mip_level_v) - 1.0f, 0.0f, max_mip_level);

    TextureLoadArgs tex_load_args = texture_get_default_args();
    tex_load_args.apply_gamma     = false;
    tex_load_args.mip_level       = mip_level;

    const float step_u = fmaxf(0.5f * exp2f(mip_level) * inv_width, 2.0f * eps);

    // Small tolerance avoids floating-point rounding or minimal bilinear bleed keeping regions unresolved.
    const float alpha_eps = 0.5f / 255.0f;

    for (float u = min_u; u <= max_u; u += step_u) {
      const float alpha = texture_load(tri.tex, get_uv(u, v), tex_load_args).w;

      if (alpha > alpha_eps)
        found_opaque = true;

      if (alpha < (1.0f - alpha_eps))
        found_transparent = true;
    }

    if (found_opaque && found_transparent)
      break;

    step_v = 0.5f * exp2f(mip_level) * inv_height;
    v += step_v;
  }

  if (found_transparent && (found_opaque == false))
    return OPTIX_OPACITY_MICROMAP_STATE_TRANSPARENT;

  if (found_opaque && (found_transparent == false))
    return OPTIX_OPACITY_MICROMAP_STATE_OPAQUE;

  // This is a case that should never happen
  if ((found_opaque == false) && (found_transparent == false))
    return OPTIX_OPACITY_MICROMAP_STATE_UNKNOWN_TRANSPARENT;

  return OPTIX_OPACITY_MICROMAP_STATE_UNKNOWN_OPAQUE;
}

//
// This kernel computes a level 0 format 4 base micromap array.
//
LUMINARY_KERNEL void omm_level_0_format_4(const KernelArgsOMMLevel0Format4 args) {
  uint32_t tri_id = THREAD_ID;

  while (tri_id < args.triangle_count) {
    const OMMTextureTriangle tri = micromap_get_ommtexturetriangle(args.mesh_id, tri_id);

    const uint8_t opacity = micromap_get_opacity(tri, 0, 0);

    const bool tri_requires_refinement = opacity == OPTIX_OPACITY_MICROMAP_STATE_UNKNOWN_OPAQUE && (args.max_num_levels > 1);

    uint8_t level = 0;
    if (tri_requires_refinement) {
      const uint32_t work_offset = atomicAdd((uint32_t*) args.work_counter, 1u);

      level |= OMM_REFINEMENT_NEEDED_FLAG;

      args.dst_tri_work[work_offset] = tri_id;
    }

    micromap_set_triangle_opacity_flag(args.mesh_id, tri_id, opacity);

    args.level_record[tri_id]  = level;
    args.offset_record[tri_id] = tri_id;
    args.dst[tri_id]           = opacity;

    tri_id += blockDim.x * gridDim.x;
  }
}

// Each warp collaboratively refines one triangle per iteration.
LUMINARY_KERNEL void omm_refine_format_4(const KernelArgsOMMRefineFormat4 args) {
  const uint32_t lane_id     = THREAD_ID & WARP_SIZE_MASK;
  uint32_t work_id           = THREAD_ID >> WARP_SIZE_LOG;
  const uint32_t total_warps = (blockDim.x * gridDim.x) >> WARP_SIZE_LOG;

  const uint32_t state_size    = OMM_STATE_SIZE(args.dst_level, OPTIX_OPACITY_MICROMAP_FORMAT_4_STATE);
  const uint32_t src_tri_count = 1u << (2u * (args.dst_level - 1));

  while (work_id < args.triangle_count) {
    const uint32_t tri_id = args.src_tri_work[work_id];

    const OMMTextureTriangle tri = micromap_get_ommtexturetriangle(args.mesh_id, tri_id);

    const uint32_t src_offset = args.offset_record[tri_id];
    const uint32_t dst_offset = work_id * state_size;

    const uint8_t* src_tri_ptr = args.src + src_offset;
    uint8_t* dst_tri_ptr       = args.dst + dst_offset;

    uint32_t lane_unknown_count = 0;

    for (uint32_t i = lane_id; i < src_tri_count; i += WARP_SIZE) {
      uint8_t src_v = src_tri_ptr[i / 4];
      src_v         = (src_v >> (2 * (i & 0b11))) & 0b11;

      uint8_t dst_v = 0;
      if (src_v == OPTIX_OPACITY_MICROMAP_STATE_UNKNOWN_OPAQUE) {
        for (uint32_t j = 0; j < 4; j++) {
          const uint8_t opacity = micromap_get_opacity(tri, args.dst_level, 4 * i + j);

          lane_unknown_count += (opacity == OPTIX_OPACITY_MICROMAP_STATE_UNKNOWN_OPAQUE) ? 1u : 0u;

          dst_v = dst_v | (opacity << (2 * j));
        }
      }
      else {
        dst_v = src_v | (src_v << 2) | (src_v << 4) | (src_v << 6);
      }

      dst_tri_ptr[i] = dst_v;
    }

    const uint32_t total_unknown = warp_reduce_sum(lane_unknown_count);

    if (lane_id == 0) {
      args.offset_record[tri_id] = dst_offset;

      const uint32_t total_microtris     = src_tri_count * 4u;
      const bool all_unknown             = (args.dst_level >= 2u) && (total_unknown == total_microtris);
      const bool tri_requires_refinement = (total_unknown > 0u) && (all_unknown == false) && (args.max_num_levels > (args.dst_level + 1u));

      uint8_t level = args.dst_level;
      if (tri_requires_refinement) {
        const uint32_t work_offset = atomicAdd((uint32_t*) args.work_counter, 1u);

        level |= OMM_REFINEMENT_NEEDED_FLAG;

        args.dst_tri_work[work_offset] = tri_id;
      }

      args.level_record[tri_id] = level;
    }

    work_id += total_warps;
  }
}

LUMINARY_KERNEL void omm_gather_array_format_4(const KernelArgsOMMGatherArrayFormat4 args) {
  uint32_t tri_id = THREAD_ID;

  while (tri_id < args.triangle_count) {
    const uint8_t level       = args.level_record[tri_id] & (~OMM_REFINEMENT_NEEDED_FLAG);
    const uint32_t src_offset = args.offset_record[tri_id];
    const uint32_t state_size = OMM_STATE_SIZE(level, OPTIX_OPACITY_MICROMAP_FORMAT_4_STATE);
    const uint32_t dst_offset = args.desc[tri_id].byteOffset;

    for (uint32_t j = 0; j < state_size; j++) {
      args.dst[dst_offset + j] = args.src[level][src_offset + j];
    }

    tri_id += blockDim.x * gridDim.x;
  }
}

#endif /* CU_LUMINARY_MICROMAP_H */
