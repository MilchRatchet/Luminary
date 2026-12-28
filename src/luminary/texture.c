#include "texture.h"

#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#include "host/png.h"
#include "image.h"
#include "internal_error.h"
#include "queue_worker.h"
#include "spinlock.h"
#include "utils.h"

////////////////////////////////////////////////////////////////////
// Async loading
////////////////////////////////////////////////////////////////////

struct TextureAsyncLoadingWork {
  Texture* texture;
  bool success;
  char* path;
  SpinLockObject lock;  // Locked during loading, used for other threads to wait on the
} typedef TextureAsyncLoadingWork;

static LuminaryResult _texture_load_async_queue_work(void* context, TextureAsyncLoadingWork* work) {
  __CHECK_NULL_ARGUMENT(work);

  // Context-less
  (void) context;

  LuminaryResult result = image_load(work->texture, work->path);

  if (result == LUMINARY_SUCCESS) {
    LuminaryResult preview_result = texture_generate_preview(work->texture);
    (void) preview_result;
  }

  work->success = result == LUMINARY_SUCCESS;

  return LUMINARY_SUCCESS;
}

static LuminaryResult _texture_load_async_clear_work(void* context, TextureAsyncLoadingWork* work) {
  __CHECK_NULL_ARGUMENT(work);

  // Context-less
  (void) context;

  Texture* texture = work->texture;

  texture->status = (work->success) ? TEXTURE_STATUS_NONE : TEXTURE_STATUS_INVALID;

  atomic_thread_fence(memory_order_release);

  __FAILURE_HANDLE(host_free(&work->path));

  spinlock_unlock(&work->lock);

  return LUMINARY_SUCCESS;
}

////////////////////////////////////////////////////////////////////
// API
////////////////////////////////////////////////////////////////////

static uint32_t _texture_compute_pitch(const uint32_t width, TextureDataType type, uint32_t num_components) {
  switch (type) {
    case TEXTURE_DATA_TYPE_FP32:
      return 4 * num_components * width;
    case TEXTURE_DATA_TYPE_U8:
      return 1 * num_components * width;
    case TEXTURE_DATA_TYPE_U16:
      return 2 * num_components * width;
    default:
      return 0;
  }
}

LuminaryResult texture_create(Texture** texture) {
  __CHECK_NULL_ARGUMENT(texture);

  __FAILURE_HANDLE(host_malloc(texture, sizeof(Texture)));
  memset(*texture, 0, sizeof(Texture));

  (*texture)->wrap_mode_U = TEXTURE_WRAPPING_MODE_WRAP;
  (*texture)->wrap_mode_V = TEXTURE_WRAPPING_MODE_WRAP;
  (*texture)->wrap_mode_W = TEXTURE_WRAPPING_MODE_WRAP;
  (*texture)->filter      = TEXTURE_FILTER_MODE_LINEAR;
  (*texture)->read_mode   = TEXTURE_READ_MODE_NORMALIZED;
  (*texture)->mipmap      = TEXTURE_MIPMAP_MODE_NONE;
  (*texture)->gamma       = 1.0f;

  return LUMINARY_SUCCESS;
}

LuminaryResult texture_fill(
  Texture* tex, uint32_t width, uint32_t height, uint32_t depth, void* data, TextureDataType type, uint32_t num_components) {
  __CHECK_NULL_ARGUMENT(tex);

  tex->status          = TEXTURE_STATUS_NONE;
  tex->width           = width;
  tex->height          = height;
  tex->depth           = depth;
  tex->pitch           = _texture_compute_pitch(width, type, num_components);
  tex->data            = data;
  tex->dim             = (depth > 1) ? TEXTURE_DIMENSION_TYPE_3D : TEXTURE_DIMENSION_TYPE_2D;
  tex->type            = type;
  tex->is_memory_owner = true;

  tex->num_components = num_components;

  return LUMINARY_SUCCESS;
}

LuminaryResult texture_set_memory_owner(Texture* tex, bool is_memory_owner) {
  __CHECK_NULL_ARGUMENT(tex);

  tex->is_memory_owner = is_memory_owner;

  return LUMINARY_SUCCESS;
}

LuminaryResult texture_invalidate(Texture* texture) {
  __CHECK_NULL_ARGUMENT(texture);

  // Save the work buffer so we can reinstate it after clearing the texture
  TextureAsyncLoadingWork* work = texture->async_work_data;

  if (texture->preview_pixels != NULL) {
    __FAILURE_HANDLE(host_free(&texture->preview_pixels));
  }

  memset(texture, 0, sizeof(Texture));

  texture->status          = TEXTURE_STATUS_INVALID;
  texture->async_work_data = work;

  return LUMINARY_SUCCESS;
}

LuminaryResult texture_is_valid(const Texture* texture, bool* is_valid) {
  __CHECK_NULL_ARGUMENT(texture);

  *is_valid = texture->status != TEXTURE_STATUS_INVALID;
  *is_valid &= texture->width > 0;
  *is_valid &= texture->height > 0;

  return LUMINARY_SUCCESS;
}

static inline float _texture_preview_clampf(float x, float lo, float hi) {
  return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static inline float _texture_preview_to_srgb(float x) {
  x = _texture_preview_clampf(x, 0.0f, 1.0f);
  if (x <= 0.0031308f) {
    return x * 12.92f;
  }
  return 1.055f * powf(x, 1.0f / 2.4f) - 0.055f;
}

LuminaryResult texture_generate_preview(Texture* texture) {
  __CHECK_NULL_ARGUMENT(texture);

  if (texture->preview_pixels != NULL) {
    __FAILURE_HANDLE(host_free(&texture->preview_pixels));
    texture->preview_width  = 0;
    texture->preview_height = 0;
  }

  if (texture->data == NULL || texture->width == 0 || texture->height == 0 || texture->num_components == 0) {
    return LUMINARY_SUCCESS;
  }

  if (texture->dim != TEXTURE_DIMENSION_TYPE_2D) {
    return LUMINARY_SUCCESS;
  }

  uint32_t preview_w = texture->width;
  uint32_t preview_h = texture->height;

  if (preview_w > TEXTURE_PREVIEW_MAX_SIZE || preview_h > TEXTURE_PREVIEW_MAX_SIZE) {
    if (preview_w >= preview_h) {
      preview_h = (uint32_t) ((float) preview_h * (float) TEXTURE_PREVIEW_MAX_SIZE / (float) preview_w);
      preview_w = TEXTURE_PREVIEW_MAX_SIZE;
    }
    else {
      preview_w = (uint32_t) ((float) preview_w * (float) TEXTURE_PREVIEW_MAX_SIZE / (float) preview_h);
      preview_h = TEXTURE_PREVIEW_MAX_SIZE;
    }
  }

  if (preview_w == 0) {
    preview_w = 1;
  }
  if (preview_h == 0) {
    preview_h = 1;
  }

  uint32_t* pixels = NULL;
  __FAILURE_HANDLE(host_malloc(&pixels, (size_t) preview_w * (size_t) preview_h * sizeof(uint32_t)));

  const uint32_t comps   = (texture->num_components > 4) ? 4 : texture->num_components;
  const float scale_x    = (float) texture->width / (float) preview_w;
  const float scale_y    = (float) texture->height / (float) preview_h;
  const bool is_hdr_fp32 = (texture->type == TEXTURE_DATA_TYPE_FP32);

  for (uint32_t py = 0; py < preview_h; py++) {
    uint32_t sy0 = (uint32_t) ((float) py * scale_y);
    uint32_t sy1 = (uint32_t) ((float) (py + 1) * scale_y);
    if (sy1 <= sy0) {
      sy1 = sy0 + 1;
    }
    if (sy1 > texture->height) {
      sy1 = texture->height;
    }

    for (uint32_t px = 0; px < preview_w; px++) {
      uint32_t sx0 = (uint32_t) ((float) px * scale_x);
      uint32_t sx1 = (uint32_t) ((float) (px + 1) * scale_x);
      if (sx1 <= sx0) {
        sx1 = sx0 + 1;
      }
      if (sx1 > texture->width) {
        sx1 = texture->width;
      }

      // Sample up to 4x4 grid per output cell to keep generation fast on very large (4K/8K) textures
      const uint32_t step_x = (sx1 - sx0 > 4) ? ((sx1 - sx0) / 4) : 1;
      const uint32_t step_y = (sy1 - sy0 > 4) ? ((sy1 - sy0) / 4) : 1;

      float acc[4]     = {0.0f, 0.0f, 0.0f, 0.0f};
      uint32_t samples = 0;

      for (uint32_t sy = sy0; sy < sy1; sy += step_y) {
        for (uint32_t sx = sx0; sx < sx1; sx += step_x) {
          const size_t idx = ((size_t) sy * texture->width + sx) * texture->num_components;
          float rgba[4]    = {0.0f, 0.0f, 0.0f, 1.0f};

          switch (texture->type) {
            case TEXTURE_DATA_TYPE_U8: {
              const uint8_t* data = (const uint8_t*) texture->data;
              for (uint32_t c = 0; c < comps; c++) {
                rgba[c] = (float) data[idx + c] * (1.0f / 255.0f);
              }
              break;
            }
            case TEXTURE_DATA_TYPE_U16: {
              const uint16_t* data = (const uint16_t*) texture->data;
              for (uint32_t c = 0; c < comps; c++) {
                rgba[c] = (float) data[idx + c] * (1.0f / 65535.0f);
              }
              break;
            }
            case TEXTURE_DATA_TYPE_FP32: {
              const float* data = (const float*) texture->data;
              for (uint32_t c = 0; c < comps; c++) {
                rgba[c] = data[idx + c];
              }
              break;
            }
            default:
              break;
          }

          if (comps == 1) {
            rgba[1] = rgba[0];
            rgba[2] = rgba[0];
          }
          else if (comps == 2) {
            rgba[2] = 0.0f;
          }

          for (uint32_t c = 0; c < 4; c++) {
            acc[c] += rgba[c];
          }
          samples++;
        }
      }

      if (samples > 0) {
        const float inv = 1.0f / (float) samples;
        for (uint32_t c = 0; c < 4; c++) {
          acc[c] *= inv;
        }
      }

      float r = acc[0];
      float g = acc[1];
      float b = acc[2];
      float a = _texture_preview_clampf(acc[3], 0.0f, 1.0f);

      if (is_hdr_fp32) {
        r = _texture_preview_to_srgb(r / (1.0f + fmaxf(r, 0.0f)));
        g = _texture_preview_to_srgb(g / (1.0f + fmaxf(g, 0.0f)));
        b = _texture_preview_to_srgb(b / (1.0f + fmaxf(b, 0.0f)));
      }
      else {
        r = _texture_preview_clampf(r, 0.0f, 1.0f);
        g = _texture_preview_clampf(g, 0.0f, 1.0f);
        b = _texture_preview_clampf(b, 0.0f, 1.0f);
      }

      const uint32_t pr = (uint32_t) (r * 255.0f + 0.5f);
      const uint32_t pg = (uint32_t) (g * 255.0f + 0.5f);
      const uint32_t pb = (uint32_t) (b * 255.0f + 0.5f);
      const uint32_t pa = (uint32_t) (a * 255.0f + 0.5f);

      pixels[(size_t) py * preview_w + px] = (pa << 24) | (pr << 16) | (pg << 8) | pb;
    }
  }

  texture->preview_pixels = pixels;
  texture->preview_width  = preview_w;
  texture->preview_height = preview_h;

  return LUMINARY_SUCCESS;
}

LuminaryResult texture_load_async(Texture* texture, Queue* queue, const char* path) {
  __CHECK_NULL_ARGUMENT(texture);
  __CHECK_NULL_ARGUMENT(queue);
  __CHECK_NULL_ARGUMENT(path);

  TextureAsyncLoadingWork* work = texture->async_work_data;

  if (work == (TextureAsyncLoadingWork*) 0) {
    __FAILURE_HANDLE(host_malloc(&work, sizeof(TextureAsyncLoadingWork)));
    memset(work, 0, sizeof(TextureAsyncLoadingWork));

    work->texture = texture;
    work->lock    = false;

    texture->async_work_data = work;
  }

  spinlock_lock(&work->lock);

  const size_t path_len = strlen(path);
  __FAILURE_HANDLE(host_malloc(&work->path, path_len + 1));
  memcpy(work->path, path, path_len);
  work->path[path_len] = '\0';

  texture->status = TEXTURE_STATUS_ASYNC_LOADING;

  QueueEntry entry;
  memset(&entry, 0, sizeof(QueueEntry));

  entry.name       = "Load Texture";
  entry.function   = (QueueEntryFunction) _texture_load_async_queue_work;
  entry.clear_func = (QueueEntryFunction) _texture_load_async_clear_work;
  entry.args       = (void*) work;

  __FAILURE_HANDLE(queue_push(queue, &entry));

  return LUMINARY_SUCCESS;
}

LuminaryResult texture_await(const Texture* texture) {
  __CHECK_NULL_ARGUMENT(texture);

  atomic_thread_fence(memory_order_acquire);

  if (texture->status != TEXTURE_STATUS_ASYNC_LOADING)
    return LUMINARY_SUCCESS;

  if (texture->async_work_data == (TextureAsyncLoadingWork*) 0) {
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Texture is async loading but there is no async work data.");
  }

  TextureAsyncLoadingWork* work = texture->async_work_data;

  spinlock_lock(&work->lock);

  if (texture->status == TEXTURE_STATUS_ASYNC_LOADING) {
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Texture is marked as async loading but loading thread has release the mutex.");
  }

  spinlock_unlock(&work->lock);

  return LUMINARY_SUCCESS;
}

LuminaryResult texture_destroy(Texture** tex) {
  __CHECK_NULL_ARGUMENT(tex);
  __CHECK_NULL_ARGUMENT(*tex);

  __FAILURE_HANDLE(texture_await(*tex));

  if ((*tex)->async_work_data != (TextureAsyncLoadingWork*) 0) {
    __FAILURE_HANDLE(host_free(&(*tex)->async_work_data));
  }

  if ((*tex)->data && (*tex)->is_memory_owner) {
    __FAILURE_HANDLE(host_free(&(*tex)->data));
  }

  if ((*tex)->preview_pixels != NULL) {
    __FAILURE_HANDLE(host_free(&(*tex)->preview_pixels));
  }

  __FAILURE_HANDLE(host_free(tex));

  return LUMINARY_SUCCESS;
}
