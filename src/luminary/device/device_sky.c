#include "device_sky.h"

#include "device.h"
#include "device_texture.h"
#include "host_local_memory.h"
#include "internal_error.h"
#include "kernel_args.h"
#include "sky.h"
#include "sky_defines.h"

LuminaryResult sky_lut_create(SkyLUT** lut) {
  __CHECK_NULL_ARGUMENT(lut);

  __FAILURE_HANDLE(host_malloc(lut, sizeof(SkyLUT)));

  (*lut)->sky_is_dirty = true;
  (*lut)->id           = 0;

  __FAILURE_HANDLE(sky_get_default(&(*lut)->sky));

  void* transmittance_low_data;
  __FAILURE_HANDLE(host_malloc(&transmittance_low_data, SKY_TM_TEX_WIDTH * SKY_TM_TEX_HEIGHT * sizeof(RGBAF)));

  void* transmittance_high_data;
  __FAILURE_HANDLE(host_malloc(&transmittance_high_data, SKY_TM_TEX_WIDTH * SKY_TM_TEX_HEIGHT * sizeof(RGBAF)));

  void* multiscattering_low_data;
  __FAILURE_HANDLE(host_malloc(&multiscattering_low_data, SKY_MS_TEX_SIZE * SKY_MS_TEX_SIZE * sizeof(RGBAF)));

  void* multiscattering_high_data;
  __FAILURE_HANDLE(host_malloc(&multiscattering_high_data, SKY_MS_TEX_SIZE * SKY_MS_TEX_SIZE * sizeof(RGBAF)));

  __FAILURE_HANDLE(texture_create(&(*lut)->transmittance_low));
  __FAILURE_HANDLE(texture_create(&(*lut)->transmittance_high));
  __FAILURE_HANDLE(texture_create(&(*lut)->multiscattering_low));
  __FAILURE_HANDLE(texture_create(&(*lut)->multiscattering_high));

  __FAILURE_HANDLE(
    texture_fill((*lut)->transmittance_low, SKY_TM_TEX_WIDTH, SKY_TM_TEX_HEIGHT, 1, transmittance_low_data, TEXTURE_DATA_TYPE_FP32, 4));
  __FAILURE_HANDLE(
    texture_fill((*lut)->transmittance_high, SKY_TM_TEX_WIDTH, SKY_TM_TEX_HEIGHT, 1, transmittance_high_data, TEXTURE_DATA_TYPE_FP32, 4));
  __FAILURE_HANDLE(
    texture_fill((*lut)->multiscattering_low, SKY_MS_TEX_SIZE, SKY_MS_TEX_SIZE, 1, multiscattering_low_data, TEXTURE_DATA_TYPE_FP32, 4));
  __FAILURE_HANDLE(
    texture_fill((*lut)->multiscattering_high, SKY_MS_TEX_SIZE, SKY_MS_TEX_SIZE, 1, multiscattering_high_data, TEXTURE_DATA_TYPE_FP32, 4));

  (*lut)->transmittance_low->wrap_mode_U = TEXTURE_WRAPPING_MODE_CLAMP;
  (*lut)->transmittance_low->wrap_mode_V = TEXTURE_WRAPPING_MODE_CLAMP;
  (*lut)->transmittance_low->wrap_mode_W = TEXTURE_WRAPPING_MODE_CLAMP;

  (*lut)->transmittance_high->wrap_mode_U = TEXTURE_WRAPPING_MODE_CLAMP;
  (*lut)->transmittance_high->wrap_mode_V = TEXTURE_WRAPPING_MODE_CLAMP;
  (*lut)->transmittance_high->wrap_mode_W = TEXTURE_WRAPPING_MODE_CLAMP;

  (*lut)->multiscattering_low->wrap_mode_U = TEXTURE_WRAPPING_MODE_CLAMP;
  (*lut)->multiscattering_low->wrap_mode_V = TEXTURE_WRAPPING_MODE_CLAMP;
  (*lut)->multiscattering_low->wrap_mode_W = TEXTURE_WRAPPING_MODE_CLAMP;

  (*lut)->multiscattering_high->wrap_mode_U = TEXTURE_WRAPPING_MODE_CLAMP;
  (*lut)->multiscattering_high->wrap_mode_V = TEXTURE_WRAPPING_MODE_CLAMP;
  (*lut)->multiscattering_high->wrap_mode_W = TEXTURE_WRAPPING_MODE_CLAMP;

  return LUMINARY_SUCCESS;
}

LuminaryResult sky_lut_update(SkyLUT* lut, const Sky* sky) {
  __CHECK_NULL_ARGUMENT(lut);
  __CHECK_NULL_ARGUMENT(sky);

  uint32_t dirty_flags;
  __FAILURE_HANDLE(sky_check_for_dirty(sky, &lut->sky, &dirty_flags));

  if ((dirty_flags & SCENE_DIRTY_FLAG_INTEGRATION) != 0) {
    memcpy(&lut->sky, sky, sizeof(Sky));
    lut->sky_is_dirty = true;
  }

  return LUMINARY_SUCCESS;
}

static LuminaryResult _sky_lut_generate_lut(SkyLUT* lut, DeviceSkyLUT* device_lut, Device* device) {
  __CHECK_NULL_ARGUMENT(lut);
  __CHECK_NULL_ARGUMENT(device_lut);
  __CHECK_NULL_ARGUMENT(device);

  KernelArgsSkyComputeTransmittanceLUT transmission_lut_args;
  transmission_lut_args.dst_low  = DEVICE_PTR(device_lut->transmittance_low->cuda_memory);
  transmission_lut_args.dst_high = DEVICE_PTR(device_lut->transmittance_high->cuda_memory);

  KernelArgsSkyComputeMultiscatteringLUT multiscattering_lut_args;
  multiscattering_lut_args.dst_low  = DEVICE_PTR(device_lut->multiscattering_low->cuda_memory);
  multiscattering_lut_args.dst_high = DEVICE_PTR(device_lut->multiscattering_high->cuda_memory);

  __FAILURE_HANDLE(device_struct_texture_object_convert(device_lut->transmittance_low, &multiscattering_lut_args.transmission_low_tex));
  __FAILURE_HANDLE(device_struct_texture_object_convert(device_lut->transmittance_high, &multiscattering_lut_args.transmission_high_tex));

  __FAILURE_HANDLE(device_constant_memory_manager_ensure_synced(device->constant_memory, device, device->stream_main));

  __FAILURE_HANDLE(kernel_execute_with_args(
    device->cuda_kernels[CUDA_KERNEL_TYPE_SKY_COMPUTE_TRANSMITTANCE_LUT], &transmission_lut_args, device->stream_main));
  __FAILURE_HANDLE(kernel_execute_custom(
    device->cuda_kernels[CUDA_KERNEL_TYPE_SKY_COMPUTE_MULTISCATTERING_LUT], SKY_MS_ITER, 1, 1, SKY_MS_TEX_SIZE, SKY_MS_TEX_SIZE, 1,
    &multiscattering_lut_args, device->stream_main));

  __FAILURE_HANDLE(device_download2D(
    lut->transmittance_low->data, device_lut->transmittance_low->cuda_memory, device_lut->transmittance_low->pitch,
    SKY_TM_TEX_WIDTH * sizeof(RGBAF), SKY_TM_TEX_HEIGHT, device->stream_main));
  __FAILURE_HANDLE(device_download2D(
    lut->transmittance_high->data, device_lut->transmittance_high->cuda_memory, device_lut->transmittance_high->pitch,
    SKY_TM_TEX_WIDTH * sizeof(RGBAF), SKY_TM_TEX_HEIGHT, device->stream_main));
  __FAILURE_HANDLE(device_download2D(
    lut->multiscattering_low->data, device_lut->multiscattering_low->cuda_memory, device_lut->multiscattering_low->pitch,
    SKY_MS_TEX_SIZE * sizeof(RGBAF), SKY_MS_TEX_SIZE, device->stream_main));
  __FAILURE_HANDLE(device_download2D(
    lut->multiscattering_high->data, device_lut->multiscattering_high->cuda_memory, device_lut->multiscattering_high->pitch,
    SKY_MS_TEX_SIZE * sizeof(RGBAF), SKY_MS_TEX_SIZE, device->stream_main));

  return LUMINARY_SUCCESS;
}

DEVICE_CTX_FUNC LuminaryResult sky_lut_generate(SkyLUT* lut, Device* device) {
  __CHECK_NULL_ARGUMENT(lut);
  __CHECK_NULL_ARGUMENT(device);

  if (lut->sky_is_dirty) {
    DeviceSkyLUT* device_lut = device->sky_lut;

    lut->sky_is_dirty = false;
    lut->id++;

    bool has_changed;
    __FAILURE_HANDLE(device_sky_lut_update(device_lut, device, lut, &has_changed));

    __FAILURE_HANDLE(_sky_lut_generate_lut(lut, device_lut, device));

    // The update function will think that the LUT is not dirty on this device but the texture objects have never been uploaded,
    // so we set this flag to override this
    device_lut->force_device_update = true;
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult sky_lut_destroy(SkyLUT** lut) {
  __CHECK_NULL_ARGUMENT(lut);
  __CHECK_NULL_ARGUMENT(*lut);

  __FAILURE_HANDLE(texture_destroy(&(*lut)->transmittance_low));
  __FAILURE_HANDLE(texture_destroy(&(*lut)->transmittance_high));
  __FAILURE_HANDLE(texture_destroy(&(*lut)->multiscattering_low));
  __FAILURE_HANDLE(texture_destroy(&(*lut)->multiscattering_high));

  __FAILURE_HANDLE(host_free(lut));

  return LUMINARY_SUCCESS;
}

DEVICE_CTX_FUNC LuminaryResult device_sky_lut_create(DeviceSkyLUT** lut) {
  __CHECK_NULL_ARGUMENT(lut);

  __FAILURE_HANDLE(host_malloc(lut, sizeof(DeviceSkyLUT)));

  (*lut)->reference_id        = 0;
  (*lut)->force_device_update = false;

  (*lut)->transmittance_low    = (DeviceTexture*) 0;
  (*lut)->transmittance_high   = (DeviceTexture*) 0;
  (*lut)->multiscattering_low  = (DeviceTexture*) 0;
  (*lut)->multiscattering_high = (DeviceTexture*) 0;

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_sky_lut_free(DeviceSkyLUT* lut) {
  __CHECK_NULL_ARGUMENT(lut);

  if (lut->transmittance_low) {
    __FAILURE_HANDLE(device_texture_destroy(&lut->transmittance_low));
  }

  if (lut->transmittance_high) {
    __FAILURE_HANDLE(device_texture_destroy(&lut->transmittance_high));
  }

  if (lut->multiscattering_low) {
    __FAILURE_HANDLE(device_texture_destroy(&lut->multiscattering_low));
  }

  if (lut->multiscattering_high) {
    __FAILURE_HANDLE(device_texture_destroy(&lut->multiscattering_high));
  }

  return LUMINARY_SUCCESS;
}

DEVICE_CTX_FUNC LuminaryResult device_sky_lut_update(DeviceSkyLUT* lut, Device* device, const SkyLUT* source_lut, bool* has_changed) {
  __CHECK_NULL_ARGUMENT(lut);
  __CHECK_NULL_ARGUMENT(device);
  __CHECK_NULL_ARGUMENT(source_lut);

  *has_changed = false;

  if (source_lut->id != lut->reference_id) {
    __FAILURE_HANDLE(_device_sky_lut_free(lut));

    __FAILURE_HANDLE(device_texture_create(&lut->transmittance_low, source_lut->transmittance_low, device, device->stream_main));
    __FAILURE_HANDLE(device_texture_create(&lut->transmittance_high, source_lut->transmittance_high, device, device->stream_main));
    __FAILURE_HANDLE(device_texture_create(&lut->multiscattering_low, source_lut->multiscattering_low, device, device->stream_main));
    __FAILURE_HANDLE(device_texture_create(&lut->multiscattering_high, source_lut->multiscattering_high, device, device->stream_main));

    lut->reference_id = source_lut->id;

    *has_changed = true;
  }

  if (lut->force_device_update) {
    *has_changed             = true;
    lut->force_device_update = false;
  }

  return LUMINARY_SUCCESS;
}

DEVICE_CTX_FUNC LuminaryResult device_sky_lut_destroy(DeviceSkyLUT** lut) {
  __CHECK_NULL_ARGUMENT(lut);
  __CHECK_NULL_ARGUMENT(*lut);

  __FAILURE_HANDLE(_device_sky_lut_free(*lut));

  __FAILURE_HANDLE(host_free(lut));

  return LUMINARY_SUCCESS;
}

LuminaryResult sky_hdri_create(SkyHDRI** hdri) {
  __CHECK_NULL_ARGUMENT(hdri);

  __FAILURE_HANDLE(host_malloc(hdri, sizeof(SkyHDRI)));
  memset(*hdri, 0, sizeof(SkyHDRI));

  (*hdri)->sky_is_dirty    = true;
  (*hdri)->output_is_dirty = true;
  (*hdri)->id              = 0;
  (*hdri)->sample_count    = 32;

  __FAILURE_HANDLE(sky_get_default(&(*hdri)->sky));

  return LUMINARY_SUCCESS;
}

LuminaryResult sky_hdri_update(SkyHDRI* hdri, const Sky* sky, const Camera* camera) {
  __CHECK_NULL_ARGUMENT(hdri);
  __CHECK_NULL_ARGUMENT(sky);

  uint32_t dirty_flags;
  __FAILURE_HANDLE(sky_check_for_dirty(sky, &hdri->sky, &dirty_flags));

  // Check if the camera moved
  dirty_flags |= (camera->pos.x != hdri->origin.x) ? SCENE_DIRTY_FLAG_PASSIVE : 0;
  dirty_flags |= (camera->pos.y != hdri->origin.y) ? SCENE_DIRTY_FLAG_PASSIVE : 0;
  dirty_flags |= (camera->pos.z != hdri->origin.z) ? SCENE_DIRTY_FLAG_PASSIVE : 0;

  if (hdri->sky_is_dirty || (dirty_flags & (SCENE_DIRTY_FLAG_INTEGRATION | SCENE_DIRTY_FLAG_PASSIVE)) != 0) {
    memcpy(&hdri->sky, sky, sizeof(Sky));
    hdri->sky_is_dirty = true;

    hdri->origin = camera->pos;

    // A dimension of 0 or 1 can cause issues, so we don't allow it (and why would we)
    const uint32_t width  = max(sky->hdri_dim, 2);
    const uint32_t height = max(sky->hdri_dim, 2);

    if (hdri->color_tex == ((Texture*) 0) || hdri->width != width || hdri->height != height) {
      hdri->output_is_dirty = true;
      hdri->width           = width;
      hdri->height          = height;
    }

    hdri->sample_count = max(sky->hdri_samples, 32);
    hdri->sample_count = ((hdri->sample_count + 31) / 32) * 32;  // Round up to next multiple of 32.
  }

  return LUMINARY_SUCCESS;
}

static LuminaryResult _sky_hdri_compute(
  SkyHDRI* hdri, Device* device, LuminaryAuxiliaryOutputProperties preview_properties, SkyHDRIProgressCallback progress_callback,
  void* user_data) {
  __CHECK_NULL_ARGUMENT(hdri);
  __CHECK_NULL_ARGUMENT(device);

  __FAILURE_HANDLE(device_constant_memory_manager_ensure_synced(device->constant_memory, device, device->stream_main));

  DeviceSkyHDRI* device_hdri = device->sky_hdri;

  bool has_changed;
  __FAILURE_HANDLE(device_sky_hdri_update(device_hdri, device, hdri, &has_changed));

  KernelArgsSkyComputeHDRI args;

  args.dst_color    = DEVICE_PTR(device_hdri->color_tex->cuda_memory);
  args.dst_shadow   = DEVICE_PTR(device_hdri->shadow_tex->cuda_memory);
  args.dim          = hdri->width;
  args.ld_color     = device_hdri->color_tex->pitch / device_hdri->color_tex->pixel_size;
  args.ld_shadow    = device_hdri->shadow_tex->pitch / device_hdri->shadow_tex->pixel_size;
  args.origin       = hdri->origin;
  args.sample_count = hdri->sample_count;
  args.pixel_offset = 0;

  const uint32_t num_pixels      = hdri->width * hdri->height;
  const uint32_t warps_per_block = MAX_THREADS_PER_BLOCK / WARP_SIZE;
  const uint32_t num_blocks      = (num_pixels + warps_per_block - 1) / warps_per_block;

  const uint32_t target_chunks = 32;
  const uint32_t min_blocks    = max(device->properties.sm_count, 1u);
  const uint32_t chunk_blocks  = max((num_blocks + target_chunks - 1) / target_chunks, min_blocks);

  const bool emit_preview = (progress_callback != (SkyHDRIProgressCallback) 0) && preview_properties.enabled && preview_properties.width > 0
                            && preview_properties.height > 0;

  DEVICE ARGB8* device_preview_buffer = (DEVICE ARGB8*) 0;
  ARGB8* host_preview_buffer          = (ARGB8*) 0;
  size_t preview_buffer_size          = 0;

  if (emit_preview) {
    preview_buffer_size = (size_t) preview_properties.width * preview_properties.height * sizeof(ARGB8);
    __FAILURE_HANDLE(device_malloc(&device_preview_buffer, preview_buffer_size));
    __FAILURE_HANDLE(host_malloc(&host_preview_buffer, preview_buffer_size));
  }

  for (uint32_t block_offset = 0; block_offset < num_blocks; block_offset += chunk_blocks) {
    const uint32_t current_blocks = min(chunk_blocks, num_blocks - block_offset);
    args.pixel_offset             = block_offset * warps_per_block;

    __FAILURE_HANDLE(kernel_execute_custom(
      device->cuda_kernels[CUDA_KERNEL_TYPE_SKY_COMPUTE_HDRI], MAX_THREADS_PER_BLOCK, 1, 1, current_blocks, 1, 1, &args,
      device->stream_main));

    if (emit_preview) {
      const uint32_t completed_pixels = min((block_offset + current_blocks) * warps_per_block, num_pixels);
      const float progress            = (float) completed_pixels / (float) num_pixels;

      KernelArgsConvertTextureRGBFToARGB8 convert_args;
      convert_args.src              = DEVICE_PTR(device_hdri->color_tex->cuda_memory);
      convert_args.dst              = DEVICE_PTR(device_preview_buffer);
      convert_args.src_width        = hdri->width;
      convert_args.src_height       = hdri->height;
      convert_args.src_ld           = args.ld_color;
      convert_args.dst_width        = preview_properties.width;
      convert_args.dst_height       = preview_properties.height;
      convert_args.completed_pixels = completed_pixels;

      const uint32_t preview_pixels = preview_properties.width * preview_properties.height;
      const uint32_t preview_blocks = (preview_pixels + MAX_THREADS_PER_BLOCK - 1) / MAX_THREADS_PER_BLOCK;

      __FAILURE_HANDLE(kernel_execute_custom(
        device->cuda_kernels[CUDA_KERNEL_TYPE_CONVERT_TEXTURE_RGBF_TO_ARGB8], MAX_THREADS_PER_BLOCK, 1, 1, preview_blocks, 1, 1,
        &convert_args, device->stream_main));

      __FAILURE_HANDLE(device_download(host_preview_buffer, device_preview_buffer, 0, preview_buffer_size, device->stream_main));
      CUDA_FAILURE_HANDLE(cuStreamSynchronize(device->stream_main));

      __FAILURE_HANDLE(progress_callback(user_data, host_preview_buffer, preview_properties.width, preview_properties.height, progress));
    }
  }

  if (device_preview_buffer != (DEVICE ARGB8*) 0) {
    __FAILURE_HANDLE(device_free(&device_preview_buffer));
  }

  if (host_preview_buffer != (ARGB8*) 0) {
    __FAILURE_HANDLE(host_free(&host_preview_buffer));
  }

  __FAILURE_HANDLE(device_download2D(
    hdri->color_tex->data, device_hdri->color_tex->cuda_memory, device_hdri->color_tex->pitch, hdri->width * sizeof(RGBAF), hdri->height,
    device->stream_main));
  __FAILURE_HANDLE(device_download2D(
    hdri->shadow_tex->data, device_hdri->shadow_tex->cuda_memory, device_hdri->shadow_tex->pitch, hdri->width * sizeof(float), hdri->height,
    device->stream_main));

  device_hdri->force_device_update = true;

  return LUMINARY_SUCCESS;
}

DEVICE_CTX_FUNC LuminaryResult sky_hdri_generate(
  SkyHDRI* hdri, Device* device, LuminaryAuxiliaryOutputProperties preview_properties, SkyHDRIProgressCallback progress_callback,
  void* user_data) {
  __CHECK_NULL_ARGUMENT(hdri);
  __CHECK_NULL_ARGUMENT(device);

  if (hdri->sky_is_dirty) {
    hdri->computed_sample_count = 0;
  }

  const bool requires_rendering = hdri->output_is_dirty || (hdri->computed_sample_count < hdri->sample_count);

  if (requires_rendering) {
    hdri->id++;

    if (hdri->output_is_dirty) {
      if (hdri->color_tex) {
        __FAILURE_HANDLE(texture_destroy(&hdri->color_tex));
      }

      if (hdri->shadow_tex) {
        __FAILURE_HANDLE(texture_destroy(&hdri->shadow_tex));
      }
    }

    if (hdri->sky.mode == LUMINARY_SKY_MODE_HDRI) {
      if (hdri->output_is_dirty) {
        __FAILURE_HANDLE(texture_create(&hdri->color_tex));
        __FAILURE_HANDLE(texture_create(&hdri->shadow_tex));

        __FAILURE_HANDLE(texture_fill(hdri->color_tex, hdri->width, hdri->height, 1, (void*) 0, TEXTURE_DATA_TYPE_FP32, 4));
        __FAILURE_HANDLE(texture_fill(hdri->shadow_tex, hdri->width, hdri->height, 1, (void*) 0, TEXTURE_DATA_TYPE_FP32, 1));

        hdri->color_tex->filter  = TEXTURE_FILTER_MODE_POINT;
        hdri->shadow_tex->filter = TEXTURE_FILTER_MODE_POINT;

        __FAILURE_HANDLE(host_malloc(&hdri->color_tex->data, hdri->color_tex->width * sizeof(RGBAF) * hdri->color_tex->height));
        __FAILURE_HANDLE(host_malloc(&hdri->shadow_tex->data, hdri->shadow_tex->width * sizeof(float) * hdri->shadow_tex->height));
      }

      __FAILURE_HANDLE(_sky_hdri_compute(hdri, device, preview_properties, progress_callback, user_data));
    }

    hdri->sky_is_dirty = false;
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult sky_hdri_destroy(SkyHDRI** hdri) {
  __CHECK_NULL_ARGUMENT(hdri);
  __CHECK_NULL_ARGUMENT(*hdri);

  if ((*hdri)->color_tex) {
    __FAILURE_HANDLE(texture_destroy(&(*hdri)->color_tex));
  }

  if ((*hdri)->shadow_tex) {
    __FAILURE_HANDLE(texture_destroy(&(*hdri)->shadow_tex));
  }

  __FAILURE_HANDLE(host_free(hdri));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_sky_hdri_create(DeviceSkyHDRI** hdri) {
  __CHECK_NULL_ARGUMENT(hdri);

  __FAILURE_HANDLE(host_malloc(hdri, sizeof(DeviceSkyHDRI)));
  memset(*hdri, 0, sizeof(DeviceSkyHDRI));

  (*hdri)->reference_id = 0;

  (*hdri)->color_tex  = (DeviceTexture*) 0;
  (*hdri)->shadow_tex = (DeviceTexture*) 0;

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_sky_hdri_free(DeviceSkyHDRI* hdri) {
  __CHECK_NULL_ARGUMENT(hdri);

  if (hdri->color_tex) {
    __FAILURE_HANDLE(device_texture_destroy(&hdri->color_tex));
  }

  if (hdri->shadow_tex) {
    __FAILURE_HANDLE(device_texture_destroy(&hdri->shadow_tex));
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult device_sky_hdri_update(DeviceSkyHDRI* hdri, Device* device, const SkyHDRI* shared_hdri, bool* buffers_have_changed) {
  __CHECK_NULL_ARGUMENT(hdri);
  __CHECK_NULL_ARGUMENT(device);
  __CHECK_NULL_ARGUMENT(shared_hdri);

  *buffers_have_changed = false;

  if (shared_hdri->id != hdri->reference_id) {
    __FAILURE_HANDLE(_device_sky_hdri_free(hdri));

    if (shared_hdri->sky.mode == LUMINARY_SKY_MODE_HDRI) {
      __FAILURE_HANDLE(device_texture_create(&hdri->color_tex, shared_hdri->color_tex, device, device->stream_main));
      __FAILURE_HANDLE(device_texture_create(&hdri->shadow_tex, shared_hdri->shadow_tex, device, device->stream_main));

      __FAILURE_HANDLE(device_struct_texture_object_convert(hdri->color_tex, &hdri->color_tex_obj));
      __FAILURE_HANDLE(device_struct_texture_object_convert(hdri->shadow_tex, &hdri->shadow_tex_obj));

      *buffers_have_changed = true;
    }

    hdri->reference_id = shared_hdri->id;
  }

  if (hdri->force_device_update) {
    *buffers_have_changed     = true;
    hdri->force_device_update = false;
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult device_sky_hdri_get_ptrs(DeviceSkyHDRI* hdri, DeviceSkyHDRIPtrs* ptrs) {
  __CHECK_NULL_ARGUMENT(hdri);
  __CHECK_NULL_ARGUMENT(ptrs);

  ptrs->color_tex_obj  = hdri->color_tex_obj;
  ptrs->shadow_tex_obj = hdri->shadow_tex_obj;

  return LUMINARY_SUCCESS;
}

LuminaryResult device_sky_hdri_destroy(DeviceSkyHDRI** hdri) {
  __CHECK_NULL_ARGUMENT(hdri);
  __CHECK_NULL_ARGUMENT(*hdri);

  __FAILURE_HANDLE(_device_sky_hdri_free(*hdri));

  __FAILURE_HANDLE(host_free(hdri));

  return LUMINARY_SUCCESS;
}

#define STARS_GRID_X STARS_GRID_LD
#define STARS_GRID_Y 32

LuminaryResult sky_stars_create(SkyStars** stars) {
  __CHECK_NULL_ARGUMENT(stars);

  __FAILURE_HANDLE(host_malloc(stars, sizeof(SkyStars)));
  memset(*stars, 0, sizeof(SkyStars));

  __FAILURE_HANDLE(host_malloc(&(*stars)->offsets, sizeof(uint32_t) * (STARS_GRID_X * STARS_GRID_Y + 1)));

  return LUMINARY_SUCCESS;
}

// @ Lycium: Don't you dare judge me. This is some 2021 code.
static float _sky_stars_random_float() {
  return (float) (((double) rand()) / RAND_MAX);
}

static LuminaryResult _sky_stars_generate(SkyStars* stars) {
  __CHECK_NULL_ARGUMENT(stars);

  srand(stars->seed);

  LOCAL Star* star_buffer;
  __FAILURE_HANDLE(host_malloc_local(&star_buffer, sizeof(Star) * stars->count));

  LOCAL uint32_t* counts;
  __FAILURE_HANDLE(host_malloc_local(&counts, sizeof(uint32_t) * STARS_GRID_X * STARS_GRID_Y));

  memset(counts, 0, sizeof(uint32_t) * STARS_GRID_X * STARS_GRID_Y);

  for (uint32_t i = 0; i < stars->count; i++) {
    const Star s = {
      .altitude  = -PI * 0.5f + PI * (1.0f - sqrtf(_sky_stars_random_float())),
      .azimuth   = 2.0f * PI * _sky_stars_random_float(),
      .radius    = 0.0001f + 0.0004f * (1.0f - sqrtf(_sky_stars_random_float())),
      .intensity = 0.0001f + 0.0015f * (0.1f + 0.9f * (1.0f - sqrtf(_sky_stars_random_float())))};

    const uint32_t x = (uint32_t) (s.azimuth * 10.0f);
    const uint32_t y = (uint32_t) ((s.altitude + PI * 0.5f) * 10.0f);

    if (x >= STARS_GRID_X || y >= STARS_GRID_Y) {
      __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Star generation exception.");
    }

    counts[x + y * STARS_GRID_X]++;

    star_buffer[i] = s;
  }

  uint32_t offset = 0;
  for (uint32_t i = 0; i < STARS_GRID_X * STARS_GRID_Y; i++) {
    stars->offsets[i] = offset;
    offset += counts[i];
    counts[i] = 0;
  }

  stars->offsets[STARS_GRID_X * STARS_GRID_Y] = offset;

  for (uint32_t i = 0; i < stars->count; i++) {
    const Star s = star_buffer[i];

    const uint32_t x = (uint32_t) (s.azimuth * 10.0f);
    const uint32_t y = (uint32_t) ((s.altitude + PI * 0.5f) * 10.0f);

    const uint32_t p = x + y * STARS_GRID_X;
    const uint32_t o = stars->offsets[p];
    const uint32_t c = counts[p]++;

    stars->data[o + c] = s;
  }

  __FAILURE_HANDLE(host_free_local(&star_buffer));
  __FAILURE_HANDLE(host_free_local(&counts));

  return LUMINARY_SUCCESS;
}

LuminaryResult sky_stars_update(SkyStars* stars, const Sky* sky) {
  __CHECK_NULL_ARGUMENT(stars);
  __CHECK_NULL_ARGUMENT(sky);

  const bool seed_changed  = stars->seed != sky->stars_seed;
  const bool count_changed = stars->count != sky->stars_count;

  if (seed_changed || count_changed) {
    stars->seed  = sky->stars_seed;
    stars->count = sky->stars_count;

    if (count_changed) {
      if (stars->data) {
        __FAILURE_HANDLE(host_free(&stars->data));
      }

      __FAILURE_HANDLE(host_malloc(&stars->data, stars->count * sizeof(Star)));
    }

    __FAILURE_HANDLE(_sky_stars_generate(stars));
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult sky_stars_destroy(SkyStars** stars) {
  __CHECK_NULL_ARGUMENT(stars);
  __CHECK_NULL_ARGUMENT(*stars);

  if ((*stars)->data) {
    __FAILURE_HANDLE(host_free(&(*stars)->data));
  }

  __FAILURE_HANDLE(host_free(&(*stars)->offsets));

  __FAILURE_HANDLE(host_free(stars));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_sky_stars_create(DeviceSkyStars** stars) {
  __CHECK_NULL_ARGUMENT(stars);

  __FAILURE_HANDLE(host_malloc(stars, sizeof(DeviceSkyStars)));
  memset(*stars, 0, sizeof(DeviceSkyStars));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_sky_stars_update(DeviceSkyStars* stars, Device* device, const SkyStars* shared_stars, bool* buffers_have_changed) {
  __CHECK_NULL_ARGUMENT(stars);
  __CHECK_NULL_ARGUMENT(device);
  __CHECK_NULL_ARGUMENT(shared_stars);
  __CHECK_NULL_ARGUMENT(buffers_have_changed);

  *buffers_have_changed = false;

  const bool seed_changed  = stars->seed != shared_stars->seed;
  const bool count_changed = stars->count != shared_stars->count;

  if (seed_changed || count_changed) {
    stars->seed  = shared_stars->seed;
    stars->count = shared_stars->count;

    if (stars->offsets == (DEVICE uint32_t*) 0) {
      __FAILURE_HANDLE(device_malloc(&stars->offsets, sizeof(uint32_t) * (STARS_GRID_X * STARS_GRID_Y + 1)));
    }

    if (count_changed) {
      if (stars->data) {
        __FAILURE_HANDLE(device_free(&stars->data));
      }

      __FAILURE_HANDLE(device_malloc(&stars->data, sizeof(Star) * stars->count));

      *buffers_have_changed = true;
    }

    __FAILURE_HANDLE(device_staging_manager_register(
      device->staging_manager, shared_stars->data, (DEVICE void*) stars->data, 0, sizeof(Star) * stars->count));
    __FAILURE_HANDLE(device_staging_manager_register(
      device->staging_manager, shared_stars->offsets, (DEVICE void*) stars->offsets, 0,
      sizeof(uint32_t) * (STARS_GRID_X * STARS_GRID_Y + 1)));
  }

  return LUMINARY_SUCCESS;
}

DEVICE_CTX_FUNC LuminaryResult device_sky_stars_get_ptrs(DeviceSkyStars* stars, DeviceSkyStarsPtrs* ptrs) {
  __CHECK_NULL_ARGUMENT(stars);
  __CHECK_NULL_ARGUMENT(ptrs);

  ptrs->data    = DEVICE_CUPTR(stars->data);
  ptrs->offsets = DEVICE_CUPTR(stars->offsets);

  return LUMINARY_SUCCESS;
}

LuminaryResult device_sky_stars_destroy(DeviceSkyStars** stars) {
  __CHECK_NULL_ARGUMENT(stars);

  if ((*stars)->offsets) {
    __FAILURE_HANDLE(device_free(&(*stars)->offsets));
  }

  if ((*stars)->data) {
    __FAILURE_HANDLE(device_free(&(*stars)->data));
  }

  __FAILURE_HANDLE(host_free(stars));

  return LUMINARY_SUCCESS;
}
