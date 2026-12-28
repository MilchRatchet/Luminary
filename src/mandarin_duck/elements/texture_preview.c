#include "texture_preview.h"

#include "display.h"

static void _element_texture_preview_render_func(Element* element, Display* display) {
  MD_CHECK_NULL_ARGUMENT(element);
  MD_CHECK_NULL_ARGUMENT(display);

  if (display->buffer == NULL) {
    return;
  }

  const ElementTexturePreviewData* data = (const ElementTexturePreviewData*) &element->data;
  if (data->pixels == NULL || data->src_width == 0 || data->src_height == 0 || element->width == 0 || element->height == 0) {
    return;
  }

  if (data->draw_border) {
    ui_renderer_render_rounded_box(
      display->ui_renderer, display, element->width, element->height, element->x, element->y, 0, MD_COLOR_BORDER, MD_COLOR_DARKGRAY,
      UI_RENDERER_BACKGROUND_MODE_OPAQUE);
  }

  const uint32_t inner_w = (data->draw_border && element->width > 2) ? (element->width - 2) : element->width;
  const uint32_t inner_h = (data->draw_border && element->height > 2) ? (element->height - 2) : element->height;
  const uint32_t inner   = min(inner_w, inner_h);

  uint32_t draw_w = inner;
  uint32_t draw_h = inner;

  if (data->src_width >= data->src_height) {
    draw_h = (uint32_t) ((float) inner * (float) data->src_height / (float) data->src_width);
  }
  else {
    draw_w = (uint32_t) ((float) inner * (float) data->src_width / (float) data->src_height);
  }

  if (draw_w == 0) {
    draw_w = 1;
  }
  if (draw_h == 0) {
    draw_h = 1;
  }

  const uint32_t dst_x0 = element->x + ((element->width - draw_w) >> 1);
  const uint32_t dst_y0 = element->y + ((element->height - draw_h) >> 1);
  const uint32_t max_x  = min(dst_x0 + draw_w, display->width);
  const uint32_t max_y  = min(dst_y0 + draw_h, display->height);

  for (uint32_t y = dst_y0; y < max_y; y++) {
    const uint32_t sy = ((y - dst_y0) * data->src_height) / draw_h;
    uint32_t* dst_row = (uint32_t*) (display->buffer + (size_t) y * display->pitch);

    for (uint32_t x = dst_x0; x < max_x; x++) {
      const uint32_t sx  = ((x - dst_x0) * data->src_width) / draw_w;
      const uint32_t src = data->pixels[(size_t) sy * data->src_width + sx];

      if (data->alpha_blend == false) {
        dst_row[x] = 0xFF000000u | (src & 0x00FFFFFFu);
        continue;
      }

      const uint32_t sa = (src >> 24) & 0xFFu;
      if (sa == 0) {
        continue;
      }

      if (sa == 255) {
        dst_row[x] = src;
        continue;
      }

      const uint32_t dst    = dst_row[x];
      const uint32_t inv_sa = 255u - sa;
      const uint32_t r      = (((src >> 16) & 0xFFu) * sa + ((dst >> 16) & 0xFFu) * inv_sa) / 255u;
      const uint32_t g      = (((src >> 8) & 0xFFu) * sa + ((dst >> 8) & 0xFFu) * inv_sa) / 255u;
      const uint32_t b      = ((src & 0xFFu) * sa + (dst & 0xFFu) * inv_sa) / 255u;

      dst_row[x] = 0xFF000000u | (r << 16) | (g << 8) | b;
    }
  }
}

bool element_texture_preview(Window* window, const MouseState* mouse_state, ElementTexturePreviewArgs args) {
  MD_CHECK_NULL_ARGUMENT(window);
  MD_CHECK_NULL_ARGUMENT(mouse_state);

  WindowContext* context = window->context_stack + window->context_stack_ptr;

  Element preview;
  preview.type        = ELEMENT_TYPE_TEXTURE_PREVIEW;
  preview.render_func = _element_texture_preview_render_func;
  preview.hash        = 0;

  ElementMouseResult mouse_result;
  element_apply_context(&preview, context, &args.size, mouse_state, &mouse_result);

  ElementTexturePreviewData* data = (ElementTexturePreviewData*) &preview.data;
  data->pixels                    = args.pixels;
  data->src_width                 = args.src_width;
  data->src_height                = args.src_height;
  data->draw_border               = args.draw_border;
  data->alpha_blend               = args.alpha_blend;

  window->status.received_hover |= mouse_result.is_hovered;
  window->status.received_mouse_action |= mouse_result.is_clicked;

  window_push_element(window, &preview);

  return mouse_result.is_clicked;
}
