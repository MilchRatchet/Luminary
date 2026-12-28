#include "host_material_preview.h"

#include <math.h>
#include <string.h>

#include "internal_error.h"
#include "material.h"
#include "promise.h"
#include "texture.h"

typedef struct HostMaterialPreviewArgs {
  uint16_t material_id;
  uint32_t width;
  uint32_t height;
  uint32_t* pixels;
  Promise* completion;
} HostMaterialPreviewArgs;

static inline float _preview_clampf(float x, float lo, float hi) {
  return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static inline float _preview_dot3(const float a[3], const float b[3]) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static inline void _preview_normalize3(float v[3]) {
  const float len_sq = _preview_dot3(v, v);
  if (len_sq > 1e-12f) {
    const float inv_len = 1.0f / sqrtf(len_sq);
    v[0] *= inv_len;
    v[1] *= inv_len;
    v[2] *= inv_len;
  }
}

static inline float _preview_linear_to_srgb(float x) {
  x = _preview_clampf(x, 0.0f, 1.0f);
  if (x <= 0.0031308f) {
    return x * 12.92f;
  }
  return 1.055f * powf(x, 1.0f / 2.4f) - 0.055f;
}

static inline float _preview_aces_tonemap(float x) {
  const float a = 2.51f;
  const float b = 0.03f;
  const float c = 2.43f;
  const float d = 0.59f;
  const float e = 0.14f;
  return _preview_clampf((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

static bool _preview_sample_texture(const Host* host, uint16_t tex_id, float u, float v, float out_rgba[4]) {
  if (tex_id == TEXTURE_NONE || host->textures == NULL) {
    return false;
  }

  uint32_t tex_count = 0;
  if (array_get_num_elements(host->textures, &tex_count) != LUMINARY_SUCCESS || tex_id >= tex_count) {
    return false;
  }

  const Texture* tex = host->textures[tex_id];
  if (tex == NULL || tex->status != TEXTURE_STATUS_NONE || tex->data == NULL || tex->width == 0 || tex->height == 0) {
    return false;
  }

  u = u - floorf(u);
  v = v - floorf(v);

  uint32_t px = (uint32_t) (u * (float) tex->width);
  uint32_t py = (uint32_t) (v * (float) tex->height);
  if (px >= tex->width) {
    px = tex->width - 1;
  }
  if (py >= tex->height) {
    py = tex->height - 1;
  }

  const uint32_t comps = (tex->num_components > 4) ? 4 : tex->num_components;
  if (comps == 0) {
    return false;
  }

  out_rgba[0] = 0.0f;
  out_rgba[1] = 0.0f;
  out_rgba[2] = 0.0f;
  out_rgba[3] = 1.0f;

  const size_t idx = ((size_t) py * tex->width + px) * tex->num_components;

  switch (tex->type) {
    case TEXTURE_DATA_TYPE_U8: {
      const uint8_t* data = (const uint8_t*) tex->data;
      for (uint32_t c = 0; c < comps; c++) {
        float val = (float) data[idx + c] * (1.0f / 255.0f);
        if (c < 3 && tex->gamma > 0.0f && tex->gamma != 1.0f) {
          val = powf(val, tex->gamma);
        }
        out_rgba[c] = val;
      }
      break;
    }
    case TEXTURE_DATA_TYPE_U16: {
      const uint16_t* data = (const uint16_t*) tex->data;
      for (uint32_t c = 0; c < comps; c++) {
        float val = (float) data[idx + c] * (1.0f / 65535.0f);
        if (c < 3 && tex->gamma > 0.0f && tex->gamma != 1.0f) {
          val = powf(val, tex->gamma);
        }
        out_rgba[c] = val;
      }
      break;
    }
    case TEXTURE_DATA_TYPE_FP32: {
      const float* data = (const float*) tex->data;
      for (uint32_t c = 0; c < comps; c++) {
        out_rgba[c] = data[idx + c];
      }
      break;
    }
    default:
      return false;
  }

  if (comps == 1) {
    out_rgba[1] = out_rgba[0];
    out_rgba[2] = out_rgba[0];
  }

  return true;
}

static void _preview_shade_environment(const float dir[3], float out_rgb[3]) {
  const float t = _preview_clampf(dir[1] * 0.5f + 0.5f, 0.0f, 1.0f);
  out_rgb[0]    = 0.08f + t * 0.42f;
  out_rgb[1]    = 0.09f + t * 0.48f;
  out_rgb[2]    = 0.12f + t * 0.58f;

  // Soft studio overhead highlight
  const float top_dir[3] = {0.35f, 0.85f, 0.39f};
  const float top_dot    = _preview_clampf(_preview_dot3(dir, top_dir), 0.0f, 1.0f);
  const float softbox    = powf(top_dot, 12.0f) * 2.2f;
  out_rgb[0] += softbox;
  out_rgb[1] += softbox * 0.98f;
  out_rgb[2] += softbox * 0.95f;
}

static void _preview_render_sphere(const Host* host, const Material* mat, uint32_t width, uint32_t height, uint32_t* pixels) {
  const float key_dir[3]  = {0.57735f, 0.65f, 0.494f};
  const float fill_dir[3] = {-0.7f, 0.25f, 0.669f};
  const float rim_dir[3]  = {-0.35f, 0.55f, -0.758f};
  const float view_dir[3] = {0.0f, 0.0f, 1.0f};
  const float radius      = 0.86f;

  float key_n[3]  = {key_dir[0], key_dir[1], key_dir[2]};
  float fill_n[3] = {fill_dir[0], fill_dir[1], fill_dir[2]};
  float rim_n[3]  = {rim_dir[0], rim_dir[1], rim_dir[2]};
  _preview_normalize3(key_n);
  _preview_normalize3(fill_n);
  _preview_normalize3(rim_n);

  const float ior     = _preview_clampf(mat->refraction_index, 1.0f, 3.0f);
  const float f0_die  = ((ior - 1.0f) / (ior + 1.0f)) * ((ior - 1.0f) / (ior + 1.0f));
  const bool is_glass = (mat->base_substrate == LUMINARY_MATERIAL_BASE_SUBSTRATE_TRANSLUCENT);

  for (uint32_t y = 0; y < height; y++) {
    for (uint32_t x = 0; x < width; x++) {
      float acc_r = 0.0f;
      float acc_g = 0.0f;
      float acc_b = 0.0f;
      float acc_a = 0.0f;

      // 2x2 supersampling for crisp edges
      for (uint32_t sy = 0; sy < 2; sy++) {
        for (uint32_t sx = 0; sx < 2; sx++) {
          const float px = (((float) x + ((float) sx + 0.5f) * 0.5f) / (float) width) * 2.0f - 1.0f;
          const float py = 1.0f - (((float) y + ((float) sy + 0.5f) * 0.5f) / (float) height) * 2.0f;

          const float r2 = px * px + py * py;
          if (r2 > radius * radius) {
            // Subtle dark translucent background outside the sphere
            acc_r += 0.05f;
            acc_g += 0.055f;
            acc_b += 0.065f;
            acc_a += 0.0f;
            continue;
          }

          const float nx = px / radius;
          const float ny = py / radius;
          const float nz = sqrtf(_preview_clampf(1.0f - nx * nx - ny * ny, 0.0f, 1.0f));

          float n[3] = {nx, ny, nz};
          _preview_normalize3(n);

          // Spherical UV coordinates
          const float u = 0.5f + atan2f(n[0], n[2]) * (0.5f / 3.14159265f);
          const float v = 0.5f - asinf(_preview_clampf(n[1], -1.0f, 1.0f)) * (1.0f / 3.14159265f);

          float tex_sample[4];
          float albedo[3] = {mat->albedo.r, mat->albedo.g, mat->albedo.b};
          float opacity   = mat->opacity;
          if (_preview_sample_texture(host, mat->albedo_tex, u, v, tex_sample)) {
            albedo[0] = tex_sample[0];
            albedo[1] = tex_sample[1];
            albedo[2] = tex_sample[2];
            opacity   = tex_sample[3];
          }

          float roughness = mat->roughness;
          if (_preview_sample_texture(host, mat->roughness_tex, u, v, tex_sample)) {
            roughness = tex_sample[0];
          }
          if (mat->roughness_as_smoothness) {
            roughness = 1.0f - roughness;
          }
          roughness = _preview_clampf(roughness, 0.04f, 1.0f);
          if (mat->roughness_clamp > 0.0f && roughness < mat->roughness_clamp) {
            roughness = mat->roughness_clamp;
          }

          float metallic = mat->metallic ? 1.0f : 0.0f;
          if (_preview_sample_texture(host, mat->metallic_tex, u, v, tex_sample)) {
            metallic = _preview_clampf(tex_sample[0], 0.0f, 1.0f);
          }

          const float ndv  = _preview_clampf(_preview_dot3(n, view_dir), 0.0f, 1.0f);
          const float f0_r = metallic * albedo[0] + (1.0f - metallic) * (f0_die * mat->reflection_color.r);
          const float f0_g = metallic * albedo[1] + (1.0f - metallic) * (f0_die * mat->reflection_color.g);
          const float f0_b = metallic * albedo[2] + (1.0f - metallic) * (f0_die * mat->reflection_color.b);

          const float schlick = powf(1.0f - ndv, 5.0f);
          const float fres_r  = f0_r + (1.0f - f0_r) * schlick;
          const float fres_g  = f0_g + (1.0f - f0_g) * schlick;
          const float fres_b  = f0_b + (1.0f - f0_b) * schlick;

          // Reflection vector
          const float refl_dir[3] = {2.0f * ndv * n[0] - view_dir[0], 2.0f * ndv * n[1] - view_dir[1], 2.0f * ndv * n[2] - view_dir[2]};
          float env_rgb[3];
          _preview_shade_environment(refl_dir, env_rgb);

          const float env_blur   = 1.0f - roughness * 0.65f;
          const float spec_env_r = env_rgb[0] * env_blur;
          const float spec_env_g = env_rgb[1] * env_blur;
          const float spec_env_b = env_rgb[2] * env_blur;

          // Direct key light GGX-like specular
          float h[3] = {key_n[0] + view_dir[0], key_n[1] + view_dir[1], key_n[2] + view_dir[2]};
          _preview_normalize3(h);
          const float ndl_key  = _preview_clampf(_preview_dot3(n, key_n), 0.0f, 1.0f);
          const float ndl_fill = _preview_clampf(_preview_dot3(n, fill_n), 0.0f, 1.0f);
          const float ndl_rim  = _preview_clampf(_preview_dot3(n, rim_n), 0.0f, 1.0f);
          const float ndh      = _preview_clampf(_preview_dot3(n, h), 0.0f, 1.0f);

          const float alpha    = roughness * roughness;
          const float alpha2   = alpha * alpha;
          const float denom    = ndh * ndh * (alpha2 - 1.0f) + 1.0f;
          const float ggx_d    = alpha2 / (3.14159265f * denom * denom + 1e-6f);
          const float spec_pow = ggx_d * ndl_key * 0.65f;

          float col_r = 0.0f;
          float col_g = 0.0f;
          float col_b = 0.0f;

          if (is_glass) {
            // Checkerboard backdrop for clear visibility of translucent/glass materials
            const float check_u = px * 4.0f + n[0] * (ior - 1.0f) * 1.4f;
            const float check_v = py * 4.0f + n[1] * (ior - 1.0f) * 1.4f;
            const int checker   = (((int) floorf(check_u) + (int) floorf(check_v)) & 1);
            const float bg_val  = checker ? 0.62f : 0.20f;
            const float tint_r  = mat->colored_transparency ? albedo[0] : 1.0f;
            const float tint_g  = mat->colored_transparency ? albedo[1] : 1.0f;
            const float tint_b  = mat->colored_transparency ? albedo[2] : 1.0f;

            col_r = bg_val * tint_r * (1.0f - fres_r) + (spec_env_r + spec_pow) * fres_r;
            col_g = bg_val * tint_g * (1.0f - fres_g) + (spec_env_g + spec_pow) * fres_g;
            col_b = bg_val * tint_b * (1.0f - fres_b) + (spec_env_b + spec_pow) * fres_b;
          }
          else {
            const float diff_factor = (1.0f - metallic) * (ndl_key * 1.15f + ndl_fill * 0.35f + ndl_rim * 0.25f + 0.12f);
            const float diff_r      = albedo[0] * diff_factor * (1.0f - fres_r);
            const float diff_g      = albedo[1] * diff_factor * (1.0f - fres_g);
            const float diff_b      = albedo[2] * diff_factor * (1.0f - fres_b);

            col_r = diff_r + (spec_env_r * 0.6f + spec_pow) * fres_r;
            col_g = diff_g + (spec_env_g * 0.6f + spec_pow) * fres_g;
            col_b = diff_b + (spec_env_b * 0.6f + spec_pow) * fres_b;

            if (opacity < 1.0f) {
              const float bg = (((int) floorf(px * 4.0f) + (int) floorf(py * 4.0f)) & 1) ? 0.45f : 0.18f;
              col_r          = col_r * opacity + bg * (1.0f - opacity);
              col_g          = col_g * opacity + bg * (1.0f - opacity);
              col_b          = col_b * opacity + bg * (1.0f - opacity);
            }
          }

          if (mat->emission_active) {
            float em_r = mat->emission.r;
            float em_g = mat->emission.g;
            float em_b = mat->emission.b;
            if (_preview_sample_texture(host, mat->luminance_tex, u, v, tex_sample)) {
              em_r = tex_sample[0] * mat->emission_scale;
              em_g = tex_sample[1] * mat->emission_scale;
              em_b = tex_sample[2] * mat->emission_scale;
            }
            col_r += em_r;
            col_g += em_g;
            col_b += em_b;
          }

          acc_r += col_r;
          acc_g += col_g;
          acc_b += col_b;
          acc_a += 1.0f;
        }
      }

      const float r = _preview_linear_to_srgb(_preview_aces_tonemap(acc_r * 0.25f));
      const float g = _preview_linear_to_srgb(_preview_aces_tonemap(acc_g * 0.25f));
      const float b = _preview_linear_to_srgb(_preview_aces_tonemap(acc_b * 0.25f));
      const float a = _preview_clampf(acc_a * 0.25f, 0.0f, 1.0f);

      const uint32_t pr = (uint32_t) (r * 255.0f + 0.5f);
      const uint32_t pg = (uint32_t) (g * 255.0f + 0.5f);
      const uint32_t pb = (uint32_t) (b * 255.0f + 0.5f);
      const uint32_t pa = (uint32_t) (a * 255.0f + 0.5f);

      pixels[(size_t) y * width + x] = (pa << 24) | (pr << 16) | (pg << 8) | pb;
    }
  }
}

static LuminaryResult _host_render_material_preview_queue_work(Host* host, HostMaterialPreviewArgs* args) {
  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(args);

  Material mat;
  __FAILURE_HANDLE(scene_lock(host->scene_caller, SCENE_ENTITY_TYPE_LIST));
  LuminaryResult result = scene_get_entry(host->scene_caller, &mat, SCENE_ENTITY_MATERIALS, args->material_id);
  __FAILURE_HANDLE(scene_unlock(host->scene_caller, SCENE_ENTITY_TYPE_LIST));

  if (result == LUMINARY_SUCCESS) {
    _preview_render_sphere(host, &mat, args->width, args->height, args->pixels);
  }

  if (args->completion) {
    __FAILURE_HANDLE(promise_resolve(args->completion, result));
    __FAILURE_HANDLE(luminary_promise_release(&args->completion));
  }

  __FAILURE_HANDLE(host_free(&args));

  return LUMINARY_SUCCESS;
}

LuminaryResult host_material_preview_request(
  Host* host, uint16_t material_id, uint32_t width, uint32_t height, uint32_t* pixels, LuminaryPromise** promise) {
  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(pixels);
  __CHECK_NULL_ARGUMENT(promise);

  if (width == 0 || height == 0) {
    __RETURN_ERROR(LUMINARY_ERROR_INVALID_API_ARGUMENT, "Material preview dimensions must be non-zero.");
  }

  HostMaterialPreviewArgs* args;
  __FAILURE_HANDLE(host_malloc(&args, sizeof(HostMaterialPreviewArgs)));

  Promise* completion;
  __FAILURE_HANDLE(promise_create(&completion));
  __FAILURE_HANDLE(promise_retain(completion));

  args->material_id = material_id;
  args->width       = width;
  args->height      = height;
  args->pixels      = pixels;
  args->completion  = completion;

  QueueEntry entry;
  memset(&entry, 0, sizeof(QueueEntry));
  entry.name     = "Render Material Preview";
  entry.function = (QueueEntryFunction) _host_render_material_preview_queue_work;
  entry.args     = (void*) args;

  __FAILURE_HANDLE(queue_push(host->work_queue, &entry));

  *promise = completion;

  return LUMINARY_SUCCESS;
}
