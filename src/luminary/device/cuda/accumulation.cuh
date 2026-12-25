#ifndef CU_LUMINARY_ACCUMULATION_H
#define CU_LUMINARY_ACCUMULATION_H

#include "adaptive_sampling.cuh"
#include "math.cuh"
#include "memory.cuh"
#include "utils.cuh"

LUMINARY_FUNCTION bool accumulation_reduce_sample(RGBF value, const uint32_t index, RGBF& first_moment, float& second_moment_lumiance) {
  const uint32_t index_mask  = __match_any_sync(__activemask(), index);
  const bool is_first_thread = (__ffs(index_mask) - 1) == THREAD_ID_IN_WARP;

  float luminance = color_luminance(value);
  if (is_non_finite(luminance)) {
    value     = UTILS_DEBUG_NAN_COLOR;
    luminance = 0.0f;
  }

  first_moment           = value;
  second_moment_lumiance = luminance * luminance;

  if (index_mask == 0xFFFFFFFF) {
    first_moment.r = warp_reduce_sum(first_moment.r);
    first_moment.g = warp_reduce_sum(first_moment.g);
    first_moment.b = warp_reduce_sum(first_moment.b);

    second_moment_lumiance = warp_reduce_sum(second_moment_lumiance);
  }
  else {
    for (uint32_t mask = index_mask & ~(1u << THREAD_ID_IN_WARP); mask != 0; mask &= mask - 1) {
      uint32_t other_thread_id = __ffs(mask) - 1;

      const float red   = __shfl_sync(index_mask, value.r, other_thread_id);
      const float green = __shfl_sync(index_mask, value.g, other_thread_id);
      const float blue  = __shfl_sync(index_mask, value.b, other_thread_id);

      const RGBF color = get_color(red, green, blue);

      const float luminance = color_luminance(color);

      first_moment = add_color(first_moment, color);
      second_moment_lumiance += luminance * luminance;
    }
  }

  return is_first_thread;
}

template <bool FIRST_SAMPLE>
LUMINARY_FUNCTION void accumulation_collect_finished_paths() {
  HANDLE_DEVICE_ABORT();

  DeviceTaskQueue queue      = device.ptrs.task_queues[THREAD_ID];
  uint32_t surviving_results = 0;

  for (uint32_t remaining = queue.occupied_results; remaining != 0; remaining &= remaining - 1) {
    const uint32_t result_id                = __ffs(remaining) - 1;
    const uint32_t task_result_base_address = task_get_base_address<DeviceTaskResult>(result_id, TASK_STATE_BUFFER_INDEX_RESULT);

    if ((queue.pending_splits & (1u << result_id)) != 0 || device.ptrs.task_result_live[task_result_base_address]) {
      surviving_results |= 1u << result_id;
      continue;
    }

    const DeviceTaskResult result = task_result_load(task_result_base_address);

    if constexpr (FIRST_SAMPLE) {
      float luminance   = color_luminance(result.color);
      RGBF first_moment = result.color;
      if (is_non_finite(luminance)) {
        first_moment = UTILS_DEBUG_NAN_COLOR;
        luminance    = 0.0f;
      }

      const float second_moment_luminance = luminance * luminance;

      __stcs(device.ptrs.frame_first_moment[FRAME_CHANNEL_RED] + result.index, first_moment.r);
      __stcs(device.ptrs.frame_first_moment[FRAME_CHANNEL_GREEN] + result.index, first_moment.g);
      __stcs(device.ptrs.frame_first_moment[FRAME_CHANNEL_BLUE] + result.index, first_moment.b);
      __stcs(device.ptrs.frame_second_moment_luminance + result.index, second_moment_luminance);
    }
    else {
      RGBF first_moment;
      float second_moment_luminance;
      const bool is_first_thread = accumulation_reduce_sample(result.color, result.index, first_moment, second_moment_luminance);

      if (is_first_thread) {
        atomicAdd(device.ptrs.frame_first_moment[FRAME_CHANNEL_RED] + result.index, first_moment.r);
        atomicAdd(device.ptrs.frame_first_moment[FRAME_CHANNEL_GREEN] + result.index, first_moment.g);
        atomicAdd(device.ptrs.frame_first_moment[FRAME_CHANNEL_BLUE] + result.index, first_moment.b);
        atomicAdd(device.ptrs.frame_second_moment_luminance + result.index, second_moment_luminance);
      }
    }
  }

  device.ptrs.task_queues[THREAD_ID].occupied_results = surviving_results;
  const bool has_surviving                            = __syncthreads_or(surviving_results != 0u);
  const bool has_unspawned                            = __syncthreads_or(queue.next_task != UINT32_MAX);
  if (threadIdx.x == 0 && (has_surviving || has_unspawned)) {
    const uint32_t flags = (has_surviving ? 1u : 0u) | (has_unspawned ? 2u : 0u);
    atomicOr(device.ptrs.task_work_pending, flags);
  }
}

LUMINARY_KERNEL void accumulation_collect_results() {
  accumulation_collect_finished_paths<false>();
}

LUMINARY_KERNEL void accumulation_collect_results_first_sample() {
  accumulation_collect_finished_paths<true>();
}

template <bool REPLAY, bool CAPTURE>
LUMINARY_FUNCTION void accumulation_generate_result_impl(DeviceOutputPixel* snapshot) {
  HANDLE_DEVICE_ABORT();

  const uint32_t width  = device.settings.window_width;
  const uint32_t height = device.settings.window_height;

  const uint32_t offset_x = device.settings.window_x;
  const uint32_t offset_y = device.settings.window_y;

  const uint32_t amount     = width * height;
  const uint32_t mode       = device.settings.adaptive_sampling_output_mode;
  const bool minimize_error = device.camera.use_local_error_minimization && mode == LUMINARY_ADAPTIVE_SAMPLING_OUTPUT_MODE_BEAUTY;
  [[maybe_unused]] const bool use_error_threshold = device.settings.use_error_threshold != 0;

  for (uint32_t window_index = THREAD_ID; window_index < amount; window_index += NUM_THREADS) {
    HANDLE_DEVICE_ABORT();

    const uint32_t y = offset_y + window_index / width;
    const uint32_t x = offset_x + window_index - (y - offset_y) * width;

    const uint32_t index = x + y * device.settings.width;

    DeviceOutputPixel pixel = {};
    if constexpr (REPLAY) {
      pixel = snapshot[window_index];
    }
    else {
      if (use_error_threshold) {
        const uint32_t raw_count = __ldg(device.ptrs.adaptive_sampling_block_sample_counts + window_index);
        pixel.sample_count =
          ((raw_count & ADAPTIVE_SAMPLING_BLOCK_CONVERGED_BIT) != 0) ? (raw_count & ADAPTIVE_SAMPLING_BLOCK_SAMPLE_COUNT_MASK) : 0u;
      }
      else {
        pixel.sample_count = adaptive_sampling_get_sample_count();
      }

      if (pixel.sample_count > 0) {
        const float normalization = 1.0f / pixel.sample_count;

        if (CAPTURE || minimize_error || mode == LUMINARY_ADAPTIVE_SAMPLING_OUTPUT_MODE_ERROR) {
          pixel.variance = adaptive_sampling_get_pixel_variance_and_color(x, y, normalization, pixel.color);
        }
        else if (mode == LUMINARY_ADAPTIVE_SAMPLING_OUTPUT_MODE_BEAUTY) {
          pixel.color.r = __ldcs(device.ptrs.frame_first_moment[FRAME_CHANNEL_RED] + index) * normalization;
          pixel.color.g = __ldcs(device.ptrs.frame_first_moment[FRAME_CHANNEL_GREEN] + index) * normalization;
          pixel.color.b = __ldcs(device.ptrs.frame_first_moment[FRAME_CHANNEL_BLUE] + index) * normalization;
        }
      }

      if (CAPTURE || mode == LUMINARY_ADAPTIVE_SAMPLING_OUTPUT_MODE_SAMPLE_DISTRIBUTION) {
        pixel.tasks_per_pixel = pixel.sample_count;
      }

      if constexpr (CAPTURE)
        snapshot[window_index] = pixel;
    }

    if (pixel.sample_count == 0) {
      __stcs(device.ptrs.frame_result[FRAME_CHANNEL_RED] + index, 0.0f);
      __stcs(device.ptrs.frame_result[FRAME_CHANNEL_GREEN] + index, 0.0f);
      __stcs(device.ptrs.frame_result[FRAME_CHANNEL_BLUE] + index, 0.0f);
      continue;
    }

    const float normalization = 1.0f / pixel.sample_count;
    RGBF result;
    switch (mode) {
      case LUMINARY_ADAPTIVE_SAMPLING_OUTPUT_MODE_BEAUTY: {
        result = pixel.color;
        if (minimize_error) {
          const float center_error = pixel.variance * normalization;

          const uint32_t window_x_end = offset_x + width - 1;
          const uint32_t window_y_end = offset_y + height - 1;
          const uint32_t xi_start     = max(x, offset_x + 1) - 1;
          const uint32_t xi_end       = (x < window_x_end) ? x + 1 : x;

          const uint32_t yi_start = max(y, offset_y + 1) - 1;
          const uint32_t yi_end   = (y < window_y_end) ? y + 1 : y;

          RGBF neighbour_mean      = splat_color(0.0f);
          float neighbour_error    = 0.0f;
          uint32_t neighbour_count = 0;
          for (uint32_t yi = yi_start; yi <= yi_end; yi++) {
            for (uint32_t xi = xi_start; xi <= xi_end; xi++) {
              if (xi == x && yi == y)
                continue;

              RGBF color;
              float variance;
              float norm_neighbour;
              if constexpr (REPLAY) {
                const DeviceOutputPixel neighbour = snapshot[(xi - offset_x) + (yi - offset_y) * width];
                if (neighbour.sample_count == 0)
                  continue;
                color          = neighbour.color;
                variance       = neighbour.variance;
                norm_neighbour = 1.0f / neighbour.sample_count;
              }
              else {
                uint32_t neighbour_samples;
                if (use_error_threshold) {
                  const uint32_t neighbour_window_index = (xi - offset_x) + (yi - offset_y) * width;
                  const uint32_t raw_neighbour          = __ldg(device.ptrs.adaptive_sampling_block_sample_counts + neighbour_window_index);
                  neighbour_samples                     = ((raw_neighbour & ADAPTIVE_SAMPLING_BLOCK_CONVERGED_BIT) != 0)
                                                            ? (raw_neighbour & ADAPTIVE_SAMPLING_BLOCK_SAMPLE_COUNT_MASK)
                                                            : 0u;
                }
                else {
                  neighbour_samples = adaptive_sampling_get_sample_count();
                }
                if (neighbour_samples == 0)
                  continue;
                norm_neighbour = 1.0f / neighbour_samples;
                variance       = adaptive_sampling_get_pixel_variance_and_color(xi, yi, norm_neighbour, color);
              }

              neighbour_mean = add_color(neighbour_mean, color);

              // TODO: Use coefficient of variation
              neighbour_error += variance * norm_neighbour;
              neighbour_count++;
            }
          }

          if (neighbour_count > 0) {
            const float neighbour_norm = 1.0f / neighbour_count;
            neighbour_mean             = scale_color(neighbour_mean, neighbour_norm);
            neighbour_error *= neighbour_norm;

            const float t = remap01(center_error, 0.0f, 8.0f * neighbour_error);
            result        = lerp_color(pixel.color, neighbour_mean, t);
          }
        }
      } break;
      case LUMINARY_ADAPTIVE_SAMPLING_OUTPUT_MODE_ERROR: {
        const float coeff_variation = adaptive_sampling_compute_coefficient_of_variation(pixel.variance, color_luminance(pixel.color));

        // Relative standard error (RSE)
        const float rse = sqrtf(normalization) * coeff_variation;

        const float value = sqrtf(__saturatef(rse));
        const float red   = __saturatef(2.0f * value);
        const float green = __saturatef(2.0f * (value - 0.5f));
        const float blue  = __saturatef((value > 0.5f) ? 4.0f * (0.25f - fabsf(value - 1.0f)) : 4.0f * (0.25f - fabsf(value - 0.25f)));

        result = get_color(red, green, blue);
      } break;
      case LUMINARY_ADAPTIVE_SAMPLING_OUTPUT_MODE_SAMPLE_DISTRIBUTION: {
        const float rel_value = ((float) pixel.tasks_per_pixel) / ADAPTIVE_SAMPLING_MAX_SAMPLING_RATE;

        result = splat_color(rel_value);
      } break;
    }

    __stcs(device.ptrs.frame_result[FRAME_CHANNEL_RED] + index, result.r);
    __stcs(device.ptrs.frame_result[FRAME_CHANNEL_GREEN] + index, result.g);
    __stcs(device.ptrs.frame_result[FRAME_CHANNEL_BLUE] + index, result.b);
  }
}

LUMINARY_KERNEL void accumulation_generate_result(const KernelArgsAccumulationGenerateResult args) {
  if (args.replay)
    accumulation_generate_result_impl<true, false>(args.snapshot);
  else if (args.snapshot != nullptr)
    accumulation_generate_result_impl<false, true>(args.snapshot);
  else
    accumulation_generate_result_impl<false, false>(nullptr);
}

LUMINARY_FUNCTION RGBF
  accumulation_load_undersampling_pixel(const uint16_t base_x, const uint16_t base_y, const uint32_t scale, const uint32_t sample_id) {
  const uint32_t offset_x = (sample_id & 0b01) ? 0 : scale >> 1;
  const uint32_t offset_y = (sample_id & 0b10) ? 0 : scale >> 1;

  const uint32_t pixel_x = min(base_x + offset_x, device.settings.width - 1);
  const uint32_t pixel_y = min(base_y + offset_y, device.settings.height - 1);

  const uint32_t index = pixel_x + pixel_y * device.settings.width;

  const float red   = __ldg(device.ptrs.frame_first_moment[FRAME_CHANNEL_RED] + index);
  const float green = __ldg(device.ptrs.frame_first_moment[FRAME_CHANNEL_GREEN] + index);
  const float blue  = __ldg(device.ptrs.frame_first_moment[FRAME_CHANNEL_BLUE] + index);

  return get_color(red, green, blue);
}

LUMINARY_KERNEL void accumulation_generate_result_undersampling(const KernelArgsAccumulationGenerateResult args) {
  HANDLE_DEVICE_ABORT();

  const uint32_t undersampling_stage     = (args.undersampling & UNDERSAMPLING_STAGE_MASK) >> UNDERSAMPLING_STAGE_SHIFT;
  const uint32_t undersampling_iteration = args.undersampling & UNDERSAMPLING_ITERATION_MASK;

  LUMINARY_ASSUME(undersampling_stage > 0);

  const uint32_t scale = 1u << undersampling_stage;

  // During undersampling we always copy the whole screen because
  // we dynamically change the memory layout based on undersampling stage.
  // We ignore render regions because they are not of interest here.
  const uint32_t width  = (device.settings.width + (1 << undersampling_stage) - 1) >> undersampling_stage;
  const uint32_t height = (device.settings.height + (1 << undersampling_stage) - 1) >> undersampling_stage;

  const uint32_t amount = width * height;

  const float color_scale = 1.0f / (4 - undersampling_iteration);

  for (uint32_t index = THREAD_ID; index < amount; index += NUM_THREADS) {
    HANDLE_DEVICE_ABORT();

    RGBF result;
    if (args.replay) {
      result = args.snapshot[index].color;
    }
    else {
      const uint32_t dst_y = index / width;
      const uint32_t dst_x = index - dst_y * width;

      const uint32_t base_x = dst_x << undersampling_stage;
      const uint32_t base_y = dst_y << undersampling_stage;

      result = splat_color(0.0f);
      for (uint32_t sample_id = undersampling_iteration; sample_id < 4; sample_id++) {
        const RGBF pixel = accumulation_load_undersampling_pixel(base_x, base_y, scale, sample_id);
        result           = add_color(result, pixel);
      }

      result = scale_color(result, color_scale);

      if (args.snapshot != nullptr)
        args.snapshot[index].color = result;
    }

    __stcs(device.ptrs.frame_result[FRAME_CHANNEL_RED] + index, result.r);
    __stcs(device.ptrs.frame_result[FRAME_CHANNEL_GREEN] + index, result.g);
    __stcs(device.ptrs.frame_result[FRAME_CHANNEL_BLUE] + index, result.b);
  }
}

#endif /* CU_LUMINARY_ACCUMULATION_H */
