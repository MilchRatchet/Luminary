#ifndef CU_LUMINARY_ADAPTIVE_SAMPLING_H
#define CU_LUMINARY_ADAPTIVE_SAMPLING_H

#include "math.cuh"
#include "memory.cuh"
#include "tonemap.cuh"
#include "utils.cuh"

LUMINARY_FUNCTION float adaptive_sampling_compute_tonemap_compression_factor(const RGBF color, const float exposure) {
  const RGBF exposed_color    = scale_color(color, exposure);
  const RGBF tonemapped_color = tonemap_apply_transform(exposed_color);

  const float exposed_value    = color_luminance(exposed_color);
  const float tonemapped_value = color_luminance(tonemapped_color);

  const float compression = (exposed_value > 0.0f) ? tonemapped_value / exposed_value : 1.0f;

  return compression * compression;
}

LUMINARY_FUNCTION float adaptive_sampling_compute_coefficient_of_variation(const float variance, const float mean) {
  return sqrtf(variance / (mean * mean + FLT_EPSILON));
}

LUMINARY_FUNCTION uint32_t
  adaptive_sampling_find_block(const uint32_t task_id, const uint32_t block_start, const uint32_t block_end, uint32_t& offset) {
  uint32_t left  = block_start;
  uint32_t right = block_end;

  while (left < right) {
    const uint32_t mid = (left + right) >> 1;

    const uint32_t block_offset = device.ptrs.adaptive_sampling_block_task_offsets[mid];

    if (task_id < block_offset) {
      right = mid;
    }
    else {
      left = mid + 1;
    }
  }

  const uint32_t block_id = left;

  offset = (block_id > 0) ? device.ptrs.adaptive_sampling_block_task_offsets[block_id - 1] : 0;

  return block_id;
}

LUMINARY_FUNCTION uint32_t adaptive_sampling_get_block_index(const uint32_t x, const uint32_t y) {
  return (x - device.settings.window_x) + (y - device.settings.window_y) * device.settings.window_width;
}

LUMINARY_FUNCTION ARGB8 adaptive_sampling_get_device_color(const uint8_t color_slot) {
  ARGB8 color;
  color.a = 0xFF;
  switch (color_slot & 3u) {
    case 0:
      // Main device: Mandarin Duck MD_COLOR_ACCENT_LIGHT_1 (0xFFF0BB78)
      color.r = 0xF0;
      color.g = 0xBB;
      color.b = 0x78;
      break;
    case 1:
      // Secondary device 1: Mandarin Duck MD_COLOR_ACCENT_LIGHT_2 (0xFFEFB6C8)
      color.r = 0xEF;
      color.g = 0xB6;
      color.b = 0xC8;
      break;
    case 2:
      // Secondary device 2: Mandarin Duck MD_COLOR_ACCENT_2 (0xFFAA5486)
      color.r = 0xAA;
      color.g = 0x54;
      color.b = 0x86;
      break;
    default:
      // Secondary device 3: darker shade of MD_COLOR_ACCENT_2 (0xFF6B3254)
      color.r = 0x6B;
      color.g = 0x32;
      color.b = 0x54;
      break;
  }
  return color;
}

LUMINARY_FUNCTION uint32_t adaptive_sampling_get_sample_offset() {
  return device.state.sample_allocation.stage_sample_offsets[0];
}

LUMINARY_FUNCTION uint32_t adaptive_sampling_get_sample_count() {
  return min(device.state.adaptive_sampling_accumulated_stages[0] + 1u, MAX_NUM_GLOBAL_SAMPLES);
}

LUMINARY_FUNCTION float adaptive_sampling_get_pixel_variance(const uint32_t x, const uint32_t y, const float inv_n, float& luminance) {
  const bool pixel_in_frame =
    (x - device.settings.window_x < device.settings.window_width) && (y - device.settings.window_y < device.settings.window_height);
  if (pixel_in_frame == false) {
    luminance = 0.0f;
    return 0.0f;
  }

  const uint32_t index = x + y * device.settings.width;

  const float red1   = __ldg(device.ptrs.frame_first_moment[FRAME_CHANNEL_RED] + index) * inv_n;
  const float green1 = __ldg(device.ptrs.frame_first_moment[FRAME_CHANNEL_GREEN] + index) * inv_n;
  const float blue1  = __ldg(device.ptrs.frame_first_moment[FRAME_CHANNEL_BLUE] + index) * inv_n;

  luminance = color_luminance(get_color(red1, green1, blue1));

  const float luminance2   = __ldg(device.ptrs.frame_second_moment_luminance + index) * inv_n;
  const float luminance_sq = luminance * luminance;

  return fmaxf(luminance2 - luminance_sq, 0.0f);
}

LUMINARY_FUNCTION float adaptive_sampling_get_pixel_variance_and_color(const uint32_t x, const uint32_t y, const float inv_n, RGBF& color) {
  const bool pixel_in_frame =
    (x - device.settings.window_x < device.settings.window_width) && (y - device.settings.window_y < device.settings.window_height);
  if (pixel_in_frame == false) {
    color = splat_color(0.0f);
    return 0.0f;
  }

  const uint32_t index = x + y * device.settings.width;

  const float red1   = __ldg(device.ptrs.frame_first_moment[FRAME_CHANNEL_RED] + index) * inv_n;
  const float green1 = __ldg(device.ptrs.frame_first_moment[FRAME_CHANNEL_GREEN] + index) * inv_n;
  const float blue1  = __ldg(device.ptrs.frame_first_moment[FRAME_CHANNEL_BLUE] + index) * inv_n;

  color = get_color(red1, green1, blue1);

  const float luminance2   = __ldg(device.ptrs.frame_second_moment_luminance + index) * inv_n;
  const float luminance    = color_luminance(color);
  const float luminance_sq = luminance * luminance;

  return fmaxf(luminance2 - luminance_sq, 0.0f);
}

LUMINARY_KERNEL void adaptive_sampling_compute_block_sum(const KernelArgsAdaptiveSamplingComputeBlockSum args) {
  uint32_t thread_value = 0;
  if (THREAD_ID < args.thread_count)
    thread_value = args.thread_prefix_sum[THREAD_ID];

  const uint32_t warp_value = warp_reduce_sum(thread_value);

  if (THREAD_ID_IN_WARP == 0 && (WARP_ID < args.warp_count))
    args.warp_prefix_sum[WARP_ID] = warp_value;
}

LUMINARY_KERNEL void adaptive_sampling_compute_prefix_sum(const KernelArgsAdaptiveSamplingComputePrefixSum args) {
  uint32_t thread_value = 0;
  if (THREAD_ID < args.thread_count)
    thread_value = args.thread_prefix_sum[THREAD_ID];

  uint32_t thread_prefix_sum = warp_reduce_prefixsum(thread_value);

  uint32_t warp_prefix_sum = 0;
  if (WARP_ID > 0 && WARP_ID < args.warp_count)
    warp_prefix_sum = args.warp_prefix_sum[WARP_ID - 1];

  thread_prefix_sum += warp_prefix_sum;

  if (THREAD_ID < args.thread_count)
    args.thread_prefix_sum[THREAD_ID] = thread_prefix_sum;
}

LUMINARY_KERNEL void adaptive_sampling_compute_tile_block_ranges(const KernelArgsAdaptiveSamplingComputeTileBlockRanges args) {
  const uint32_t tile_id = WARP_ID;

  if (tile_id >= args.tile_count)
    return;

  if (args.block_count == 0) {
    args.dst[THREAD_ID] = 0;
    return;
  }

  const uint32_t subtile_id = THREAD_ID_IN_WARP;

  const uint32_t tasks_per_subtile = (args.tasks_per_tile + WARP_SIZE - 1) >> WARP_SIZE_LOG;

  uint32_t last_task_id;
  if (subtile_id < WARP_SIZE - 1) {
    last_task_id = tile_id * args.tasks_per_tile + tasks_per_subtile * (subtile_id + 1);
  }
  else {
    last_task_id = (tile_id + 1) * args.tasks_per_tile;
  }

  uint32_t left  = 0;
  uint32_t right = args.block_count - 1;

  while (left < right) {
    const uint32_t mid = (left + right) >> 1;

    const uint32_t block_offset = args.block_prefix_sum[mid];

    if (last_task_id < block_offset) {
      right = mid;
    }
    else {
      left = mid + 1;
    }
  }

  const uint32_t tile_end_block = left;

  args.dst[THREAD_ID] = tile_end_block;
}

LUMINARY_KERNEL void adaptive_sampling_compute_error_threshold_chunk(const KernelArgsAdaptiveSamplingComputeErrorThresholdChunk args) {
  const uint32_t slot = THREAD_ID;

  if (args.init_only != 0) {
    const bool is_empty       = (slot < args.slot_count) && (__ldg(device.ptrs.adaptive_sampling_slot_block_ids + slot) == UINT32_MAX);
    const uint32_t empty_mask = __ballot_sync(0xFFFFFFFFu, is_empty);
    const uint32_t warp_empty = __popc(empty_mask);
    uint32_t warp_base        = 0u;
    if (THREAD_ID_IN_WARP == 0 && warp_empty > 0u) {
      warp_base = atomicAdd(args.chunk_stats + 3, warp_empty);
    }
    warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);

    if (is_empty) {
      const uint32_t rank = __popc(empty_mask & ((1u << THREAD_ID_IN_WARP) - 1u));
      const uint32_t idx  = warp_base + rank;
      if (idx < args.claimed_count) {
        const uint32_t global_block                                     = __ldg(args.src_claimed_block_ids + idx);
        const uint32_t q                                                = min(args.initial_samples, MAX_NUM_GLOBAL_SAMPLES);
        device.ptrs.adaptive_sampling_slot_block_ids[slot]              = global_block;
        device.ptrs.adaptive_sampling_chunk_block_sample_offsets[slot]  = 0u;
        device.ptrs.adaptive_sampling_block_sample_counts[global_block] = q;
        args.dst_block_task_counts[slot]                                = q;
      }
      else {
        args.dst_block_task_counts[slot] = 0u;
      }
    }
    return;
  }

  uint32_t q         = 0u;
  uint32_t converged = 0u;
  bool is_empty      = false;

  if (slot < args.slot_count) {
    uint32_t global_block = __ldg(device.ptrs.adaptive_sampling_slot_block_ids + slot);
    uint32_t n            = 0u;

    if (global_block != UINT32_MAX) {
      n = __ldg(device.ptrs.adaptive_sampling_block_sample_counts + global_block);

      if (n < MAX_NUM_GLOBAL_SAMPLES) {
        if (n < args.initial_samples) {
          q = args.initial_samples - n;
        }
        else {
          const float inv_n      = 1.0f / (float) n;
          const uint32_t block_y = global_block / args.block_grid_width;
          const uint32_t block_x = global_block - block_y * args.block_grid_width;
          const uint32_t x       = block_x + device.settings.window_x;
          const uint32_t y       = block_y + device.settings.window_y;

          float luminance;
          const float variance = adaptive_sampling_get_pixel_variance(x, y, inv_n, luminance);
          const float pixel_cv = adaptive_sampling_compute_coefficient_of_variation(variance, luminance);
          const float rse      = sqrtf(inv_n) * pixel_cv;

          if (rse > args.error_threshold) {
            const float threshold         = fmaxf(args.error_threshold, 1e-6f);
            const float ratio             = rse / threshold;
            const float estimated_total_f = ceilf((float) n * ratio * ratio);
            const uint32_t estimated_total =
              (estimated_total_f > (float) MAX_NUM_GLOBAL_SAMPLES) ? MAX_NUM_GLOBAL_SAMPLES : (uint32_t) estimated_total_f;
            const uint32_t additional = (estimated_total > n) ? (estimated_total - n) : 1u;
            const uint32_t cap        = min(ADAPTIVE_SAMPLING_ERROR_THRESHOLD_MAX_PASS_SAMPLES, MAX_NUM_GLOBAL_SAMPLES - n);
            q                         = min(additional, cap);
          }
        }
      }

      // Pixel converged (or hit max samples) -> vacate slot so the host scheduler can assign the next pixel.
      if (q == 0u) {
        converged                                                       = 1u;
        device.ptrs.adaptive_sampling_block_sample_counts[global_block] = n | ADAPTIVE_SAMPLING_BLOCK_CONVERGED_BIT;
        global_block                                                    = UINT32_MAX;
      }
    }

    is_empty                                                       = (global_block == UINT32_MAX);
    device.ptrs.adaptive_sampling_slot_block_ids[slot]             = global_block;
    device.ptrs.adaptive_sampling_chunk_block_sample_offsets[slot] = n;
    if (q > 0u) {
      device.ptrs.adaptive_sampling_block_sample_counts[global_block] = n + q;
    }

    args.dst_block_task_counts[slot] = q;
  }

  // Aggregate per-warp totals so only one thread per warp issues each global atomicAdd.
  const uint32_t warp_tasks     = warp_reduce_sum(q);
  const uint32_t warp_converged = __popc(__ballot_sync(0xFFFFFFFFu, converged != 0u));
  const uint32_t warp_empty     = __popc(__ballot_sync(0xFFFFFFFFu, is_empty));
  if (THREAD_ID_IN_WARP == 0) {
    if (warp_converged > 0u) {
      atomicAdd(args.chunk_stats + 0, warp_converged);
    }
    if (warp_tasks > 0u) {
      atomicAdd(args.chunk_stats + 1, warp_tasks);
    }
    if (warp_empty > 0u) {
      atomicAdd(args.chunk_stats + 2, warp_empty);
    }
  }
}

#endif /* CU_LUMINARY_ADAPTIVE_SAMPLING_H */
