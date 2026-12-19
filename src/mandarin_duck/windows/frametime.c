#include "frametime.h"

#include <float.h>
#include <stdio.h>
#include <string.h>

#include "display.h"
#include "elements/text.h"

static void _window_frametime_format_duration(char* dst, size_t dst_size, double seconds) {
  if (seconds >= 3600.0) {
    const uint32_t hours   = (uint32_t) (seconds / 3600.0);
    const uint32_t minutes = (uint32_t) ((seconds - hours * 3600.0) / 60.0);
    const uint32_t secs    = (uint32_t) (seconds - hours * 3600.0 - minutes * 60.0);
    snprintf(dst, dst_size, "%uh %02um %02us", hours, minutes, secs);
  }
  else if (seconds >= 60.0) {
    const uint32_t minutes = (uint32_t) (seconds / 60.0);
    const uint32_t secs    = (uint32_t) (seconds - minutes * 60.0);
    snprintf(dst, dst_size, "%um %02us", minutes, secs);
  }
  else {
    snprintf(dst, dst_size, "%.1fs", seconds);
  }
}

static void _window_frametime_action(Window* window, Display* display, LuminaryHost* host, const MouseState* mouse_state) {
  MD_CHECK_NULL_ARGUMENT(window);
  MD_CHECK_NULL_ARGUMENT(display);
  MD_CHECK_NULL_ARGUMENT(host);

  LuminaryRenderStats stats;
  LUM_FAILURE_HANDLE(luminary_host_get_render_stats(host, &stats));

  if (stats.final_frame.active) {
    char text[256];

    window_push_section(window, 24, 0);
    {
      window_margin(window, 8);

      element_text(
        window, display, mouse_state,
        (ElementTextArgs) {.color        = 0xFFFFFFFF,
                           .size         = (ElementSize) {.rel_width = 0.28f, .rel_height = 1.0f},
                           .text         = "Converged:",
                           .center_x     = false,
                           .center_y     = true,
                           .highlighting = false,
                           .cache_text   = true,
                           .auto_size    = false,
                           .is_clickable = false});

      snprintf(
        text, sizeof(text), "%llu / %llu", (unsigned long long) stats.final_frame.converged_pixels,
        (unsigned long long) stats.final_frame.total_pixels);

      element_text(
        window, display, mouse_state,
        (ElementTextArgs) {.color        = 0xFFFFFFFF,
                           .size         = (ElementSize) {.rel_width = 0.47f, .rel_height = 1.0f},
                           .text         = text,
                           .center_x     = false,
                           .center_y     = true,
                           .highlighting = false,
                           .cache_text   = false,
                           .auto_size    = false,
                           .is_clickable = false});

      snprintf(text, sizeof(text), "(%.1f%%)", stats.final_frame.progress);

      element_text(
        window, display, mouse_state,
        (ElementTextArgs) {.color        = 0xFFFFFFFF,
                           .size         = (ElementSize) {.rel_width = 0.25f, .rel_height = 1.0f},
                           .text         = text,
                           .center_x     = false,
                           .center_y     = true,
                           .highlighting = false,
                           .cache_text   = false,
                           .auto_size    = false,
                           .is_clickable = false});
    }
    window_pop_section(window);

    window_push_section(window, 24, 0);
    {
      window_margin(window, 8);

      element_text(
        window, display, mouse_state,
        (ElementTextArgs) {.color        = 0xFFFFFFFF,
                           .size         = (ElementSize) {.rel_width = 0.28f, .rel_height = 1.0f},
                           .text         = "Time:",
                           .center_x     = false,
                           .center_y     = true,
                           .highlighting = false,
                           .cache_text   = true,
                           .auto_size    = false,
                           .is_clickable = false});

      _window_frametime_format_duration(text, sizeof(text), stats.final_frame.elapsed_time);

      element_text(
        window, display, mouse_state,
        (ElementTextArgs) {.color        = 0xFFFFFFFF,
                           .size         = (ElementSize) {.rel_width = 0.36f, .rel_height = 1.0f},
                           .text         = text,
                           .center_x     = false,
                           .center_y     = true,
                           .highlighting = false,
                           .cache_text   = false,
                           .auto_size    = false,
                           .is_clickable = false});

      if (stats.final_frame.converged_pixels >= stats.final_frame.total_pixels && stats.final_frame.total_pixels > 0) {
        snprintf(text, sizeof(text), "Done");
      }
      else if (stats.final_frame.converged_pixels > 0) {
        char eta_text[64];
        _window_frametime_format_duration(eta_text, sizeof(eta_text), stats.final_frame.estimated_remaining_time);
        snprintf(text, sizeof(text), "ETA %s", eta_text);
      }
      else {
        snprintf(text, sizeof(text), "ETA --");
      }

      element_text(
        window, display, mouse_state,
        (ElementTextArgs) {.color        = 0xFFFFFFFF,
                           .size         = (ElementSize) {.rel_width = 0.36f, .rel_height = 1.0f},
                           .text         = text,
                           .center_x     = false,
                           .center_y     = true,
                           .highlighting = false,
                           .cache_text   = false,
                           .auto_size    = false,
                           .is_clickable = false});
    }
    window_pop_section(window);
  }
  else {
    window_push_section(window, 24, 0);
    {
      window_margin(window, 8);

      element_text(
        window, display, mouse_state,
        (ElementTextArgs) {.color        = 0xFFFFFFFF,
                           .size         = (ElementSize) {.rel_width = 0.35f, .rel_height = 1.0f},
                           .text         = "Luminary:",
                           .center_x     = false,
                           .center_y     = true,
                           .highlighting = false,
                           .cache_text   = true,
                           .auto_size    = false,
                           .is_clickable = false});

      char text[256];

      const double time = stats.current_sample_time;

      sprintf(text, "%.1f SPPPS", 1.0 / time);

      element_text(
        window, display, mouse_state,
        (ElementTextArgs) {.color        = 0xFFFFFFFF,
                           .size         = (ElementSize) {.rel_width = 0.325f, .rel_height = 1.0f},
                           .text         = text,
                           .center_x     = false,
                           .center_y     = true,
                           .highlighting = false,
                           .cache_text   = false,
                           .auto_size    = false,
                           .is_clickable = false});

      sprintf(text, "(%.2fms)", 1000.0 * time);

      element_text(
        window, display, mouse_state,
        (ElementTextArgs) {.color        = 0xFFFFFFFF,
                           .size         = (ElementSize) {.rel_width = 0.325f, .rel_height = 1.0f},
                           .text         = text,
                           .center_x     = false,
                           .center_y     = true,
                           .highlighting = false,
                           .cache_text   = false,
                           .auto_size    = false,
                           .is_clickable = false});
    }
    window_pop_section(window);
  }

  window_push_section(window, 24, 0);
  {
    window_margin(window, 8);

    element_text(
      window, display, mouse_state,
      (ElementTextArgs) {.color        = 0xFFFFFFFF,
                         .size         = (ElementSize) {.rel_width = 0.35f, .rel_height = 1.0f},
                         .text         = "Mandarin Duck:",
                         .center_x     = false,
                         .center_y     = true,
                         .highlighting = false,
                         .cache_text   = true,
                         .auto_size    = false,
                         .is_clickable = false});

    char text[256];

    sprintf(text, "%.1f FPS", 1.0 / display->frametime);

    element_text(
      window, display, mouse_state,
      (ElementTextArgs) {.color        = 0xFFFFFFFF,
                         .size         = (ElementSize) {.rel_width = 0.325f, .rel_height = 1.0f},
                         .text         = text,
                         .center_x     = false,
                         .center_y     = true,
                         .highlighting = false,
                         .cache_text   = false,
                         .auto_size    = false,
                         .is_clickable = false});

    sprintf(text, "(%.2fms)", 1000.0 * display->frametime);

    element_text(
      window, display, mouse_state,
      (ElementTextArgs) {.color        = 0xFFFFFFFF,
                         .size         = (ElementSize) {.rel_width = 0.325f, .rel_height = 1.0f},
                         .text         = text,
                         .center_x     = false,
                         .center_y     = true,
                         .highlighting = false,
                         .cache_text   = false,
                         .auto_size    = false,
                         .is_clickable = false});
  }
  window_pop_section(window);
}

void window_frametime_create(Window** window) {
  MD_CHECK_NULL_ARGUMENT(window);

  window_create(window);

  (*window)->type            = WINDOW_TYPE_FRAMETIME;
  (*window)->visibility_mask = WINDOW_VISIBILITY_STATUS;
  (*window)->x               = 0;
  (*window)->y               = 0;
  (*window)->width           = 420;
  (*window)->height          = 48;
  (*window)->padding         = 0;
  (*window)->is_horizontal   = false;
  (*window)->is_visible      = true;
  (*window)->is_movable      = false;
  (*window)->background      = true;
  (*window)->auto_size       = true;
  (*window)->auto_align      = true;
  (*window)->margins =
    (WindowMargins) {.margin_bottom = 32, .margin_left = 32, .margin_right = WINDOW_MARGIN_INVALID, .margin_top = WINDOW_MARGIN_INVALID};
  (*window)->action_func = _window_frametime_action;
  (*window)->fixed_depth = true;

  window_allocate_memory(*window);
}
