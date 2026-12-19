#include "auxiliary_output.h"

#include <stdio.h>
#include <string.h>

#include "display.h"
#include "elements/text.h"

#define AUX_PREVIEW_WINDOW_WIDTH 512
#define AUX_PREVIEW_MARGIN_RIGHT 32
#define AUX_PREVIEW_MARGIN_BOTTOM 96

struct AuxiliaryPreviewElementData {
  const uint32_t* pixels;
  uint32_t width;
  uint32_t height;
} typedef AuxiliaryPreviewElementData;

struct AuxiliaryOutputSlotBuffer {
  uint32_t pixels[AUX_PREVIEW_WIDTH * AUX_PREVIEW_HEIGHT];
} typedef AuxiliaryOutputSlotBuffer;

// Static per-type thumbnail buffers so preview pixel memory stays valid between input and render.
static AuxiliaryOutputSlotBuffer g_auxiliary_preview_buffers[LUMINARY_AUXILIARY_OUTPUT_COUNT];

static const char* _window_auxiliary_output_get_name(LuminaryAuxiliaryOutputType type) {
  switch (type) {
    case LUMINARY_AUXILIARY_OUTPUT_SKY_HDRI:
      return "Sky HDRI";
    default:
      return "Auxiliary";
  }
}

static void _element_auxiliary_preview_render(Element* element, Display* display) {
  MD_CHECK_NULL_ARGUMENT(element);
  MD_CHECK_NULL_ARGUMENT(display);

  if (display->buffer == NULL)
    return;

  const AuxiliaryPreviewElementData* data = (const AuxiliaryPreviewElementData*) element->data;
  if (data->pixels == NULL || data->width == 0 || data->height == 0)
    return;

  const uint32_t max_x = min(element->x + data->width, display->width);
  const uint32_t max_y = min(element->y + data->height, display->height);

  for (uint32_t y = element->y; y < max_y; y++) {
    uint32_t* dst_row       = (uint32_t*) (display->buffer + (size_t) y * display->pitch);
    const uint32_t* src_row = data->pixels + (size_t) (y - element->y) * data->width;

    for (uint32_t x = element->x; x < max_x; x++) {
      dst_row[x] = src_row[x - element->x];
    }
  }
}

static void _window_auxiliary_output_copy(
  const LuminaryImage* src, uint32_t* dst, uint32_t width, uint32_t height) {
  const LuminaryARGB8* src_pixels = (const LuminaryARGB8*) src->buffer;

  for (uint32_t y = 0; y < height; y++) {
    const LuminaryARGB8* src_row = src_pixels + (size_t) y * src->ld;
    uint32_t* dst_row            = dst + (size_t) y * width;

    for (uint32_t x = 0; x < width; x++) {
      const LuminaryARGB8 p = src_row[x];
      dst_row[x]            = ((uint32_t) p.a << 24) | ((uint32_t) p.r << 16) | ((uint32_t) p.g << 8) | (uint32_t) p.b;
    }
  }
}

static void _window_auxiliary_output_action(Window* window, Display* display, LuminaryHost* host, const MouseState* mouse_state) {
  MD_CHECK_NULL_ARGUMENT(window);
  MD_CHECK_NULL_ARGUMENT(display);
  MD_CHECK_NULL_ARGUMENT(host);

  bool has_any_active = false;

  for (uint32_t type_index = 0; type_index < LUMINARY_AUXILIARY_OUTPUT_COUNT; type_index++) {
    const LuminaryAuxiliaryOutputType type = (LuminaryAuxiliaryOutputType) type_index;

    LuminaryOutputHandle handle = LUMINARY_OUTPUT_HANDLE_INVALID;
    LUM_FAILURE_HANDLE(luminary_host_acquire_auxiliary_output(host, type, &handle));

    if (handle == LUMINARY_OUTPUT_HANDLE_INVALID)
      continue;

    LuminaryImage image;
    LUM_FAILURE_HANDLE(luminary_host_get_image(host, handle, &image));

    if (image.buffer == NULL || image.width == 0 || image.height == 0) {
      LUM_FAILURE_HANDLE(luminary_host_release_output(host, handle));
      continue;
    }

    has_any_active = true;

    const float progress = image.meta_data.progress;
    const uint32_t dst_w = min(image.width, AUX_PREVIEW_WIDTH);
    const uint32_t dst_h = min(image.height, AUX_PREVIEW_HEIGHT);

    uint32_t* preview_pixels = g_auxiliary_preview_buffers[type_index].pixels;
    _window_auxiliary_output_copy(&image, preview_pixels, dst_w, dst_h);

    LUM_FAILURE_HANDLE(luminary_host_release_output(host, handle));

    window_push_section(window, 24, 0);
    {
      window_margin(window, 8);

      element_text(
        window, display, mouse_state,
        (ElementTextArgs) {
          .color        = 0xFFFFFFFF,
          .size         = (ElementSize) {.rel_width = 0.65f, .height = 24},
          .text         = _window_auxiliary_output_get_name(type),
          .center_x     = false,
          .center_y     = true,
          .highlighting = false,
          .cache_text   = true,
          .auto_size    = false,
          .is_clickable = false,
        });

      char progress_text[64];
      sprintf(progress_text, "(%3.0f%%)", progress * 100.0f);

      element_text(
        window, display, mouse_state,
        (ElementTextArgs) {
          .color        = 0xFFFFFFFF,
          .size         = (ElementSize) {.rel_width = 0.35f, .height = 24},
          .text         = progress_text,
          .center_x     = false,
          .center_y     = true,
          .highlighting = false,
          .cache_text   = false,
          .auto_size    = false,
          .is_clickable = false,
        });
    }
    window_pop_section(window);

    window_push_section(window, dst_h + 8, 0);
    {
      window_margin(window, 8);

      WindowContext* context = window->context_stack + window->context_stack_ptr;

      Element element;
      memset(&element, 0, sizeof(Element));
      element.type        = ELEMENT_TYPE_COUNT;
      element.x           = context->x + context->fill;
      element.y           = context->y;
      element.width       = dst_w;
      element.height      = dst_h;
      element.render_func = _element_auxiliary_preview_render;

      AuxiliaryPreviewElementData data = {
        .pixels = preview_pixels,
        .width  = dst_w,
        .height = dst_h,
      };
      memcpy(element.data, &data, sizeof(AuxiliaryPreviewElementData));

      window_push_element(window, &element);
      context->fill += dst_w;
    }
    window_pop_section(window);
  }

  window->background = has_any_active;
}

void window_auxiliary_output_create(Window** window) {
  MD_CHECK_NULL_ARGUMENT(window);

  window_create(window);

  (*window)->type            = WINDOW_TYPE_AUXILIARY_OUTPUT;
  (*window)->visibility_mask = WINDOW_VISIBILITY_STATUS;
  (*window)->x               = 0;
  (*window)->y               = 0;
  (*window)->width           = AUX_PREVIEW_WINDOW_WIDTH;
  (*window)->height          = 0;
  (*window)->padding         = 0;
  (*window)->is_horizontal   = false;
  (*window)->is_visible      = true;
  (*window)->is_movable      = false;
  (*window)->background      = false;
  (*window)->auto_size       = true;
  (*window)->auto_align      = true;
  (*window)->margins         = (WindowMargins) {
            .margin_bottom = AUX_PREVIEW_MARGIN_BOTTOM,
            .margin_right  = AUX_PREVIEW_MARGIN_RIGHT,
            .margin_left   = WINDOW_MARGIN_INVALID,
            .margin_top    = WINDOW_MARGIN_INVALID,
  };
  (*window)->action_func = _window_auxiliary_output_action;
  (*window)->fixed_depth = true;

  window_allocate_memory(*window);
}
