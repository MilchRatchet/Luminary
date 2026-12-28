#ifndef MANDARIN_DUCK_ELEMENTS_TEXTURE_PREVIEW_H
#define MANDARIN_DUCK_ELEMENTS_TEXTURE_PREVIEW_H

#include <assert.h>

#include "elements_common.h"
#include "utils.h"

struct ElementTexturePreviewData {
  const uint32_t* pixels;
  uint32_t src_width;
  uint32_t src_height;
  bool draw_border;
  bool alpha_blend;
} typedef ElementTexturePreviewData;
static_assert(sizeof(ElementTexturePreviewData) <= ELEMENT_DATA_SECTION_SIZE, "Element data exceeds allocated size.");

struct ElementTexturePreviewArgs {
  ElementSize size;
  const uint32_t* pixels;
  uint32_t src_width;
  uint32_t src_height;
  bool draw_border;
  bool alpha_blend;
} typedef ElementTexturePreviewArgs;

bool element_texture_preview(Window* window, const MouseState* mouse_state, ElementTexturePreviewArgs args);

#endif /* MANDARIN_DUCK_ELEMENTS_TEXTURE_PREVIEW_H */
