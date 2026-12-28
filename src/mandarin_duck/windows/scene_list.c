#include "scene_list.h"

#include <stdio.h>
#include <string.h>

#include "display.h"
#include "elements/separator.h"
#include "elements/text.h"
#include "elements/texture_preview.h"

#define SCENE_LIST_MAX_VISIBLE_ITEMS 16
#define SCENE_LIST_MATERIAL_MAX_VISIBLE_ITEMS 12
#define SCENE_LIST_SCROLL_STEP 3
#define SCENE_LIST_ROW_HEIGHT 24
#define SCENE_LIST_MATERIAL_ROW_HEIGHT 36
#define SCENE_LIST_PREVIEW_SIZE 32
#define SCENE_LIST_PREVIEW_GAP 8
#define SCENE_LIST_SCROLLBAR_WIDTH 10
#define SCENE_LIST_SCROLLBAR_GAP 6
#define SCENE_LIST_SCROLLBAR_MIN_THUMB_HEIGHT 24

struct SceneListScrollbarData {
  uint32_t thumb_y;
  uint32_t thumb_height;
  uint32_t thumb_color;
} typedef SceneListScrollbarData;
static_assert(sizeof(SceneListScrollbarData) <= ELEMENT_DATA_SECTION_SIZE, "Element data exceeds allocated size.");

struct MaterialPreviewSlot {
  bool initialized;
  LuminaryMaterial material_snapshot;
  bool has_image;
  bool in_flight;
  LuminaryPromise* promise;
  uint32_t pixels[SCENE_LIST_PREVIEW_SIZE * SCENE_LIST_PREVIEW_SIZE];
} typedef MaterialPreviewSlot;

static MaterialPreviewSlot** g_material_previews = NULL;

struct WindowSceneListData {
  WindowSceneListType type;
  uint32_t scroll_offset;
  bool is_dragging_scrollbar;
} typedef WindowSceneListData;
static_assert(sizeof(WindowSceneListData) <= WINDOW_DATA_SECTION_SIZE, "Window data exceeds allocated size.");

static const char* const _window_scene_list_titles[WINDOW_SCENE_LIST_TYPE_COUNT] = {
  [WINDOW_SCENE_LIST_TYPE_INSTANCES] = "Instances",
  [WINDOW_SCENE_LIST_TYPE_MESHES]    = "Meshes",
  [WINDOW_SCENE_LIST_TYPE_MATERIALS] = "Materials",
};

static const char* const _window_scene_list_empty_text[WINDOW_SCENE_LIST_TYPE_COUNT] = {
  [WINDOW_SCENE_LIST_TYPE_INSTANCES] = "No instances in scene.",
  [WINDOW_SCENE_LIST_TYPE_MESHES]    = "No meshes in scene.",
  [WINDOW_SCENE_LIST_TYPE_MATERIALS] = "No materials in scene.",
};

static uint32_t _scene_list_get_max_visible(WindowSceneListType type) {
  return (type == WINDOW_SCENE_LIST_TYPE_MATERIALS) ? SCENE_LIST_MATERIAL_MAX_VISIBLE_ITEMS : SCENE_LIST_MAX_VISIBLE_ITEMS;
}

static uint32_t _scene_list_get_row_height(WindowSceneListType type) {
  return (type == WINDOW_SCENE_LIST_TYPE_MATERIALS) ? SCENE_LIST_MATERIAL_ROW_HEIGHT : SCENE_LIST_ROW_HEIGHT;
}

static void _scene_list_update_all_material_previews(LuminaryHost* host, uint32_t item_count) {
  if (g_material_previews == NULL) {
    LUM_FAILURE_HANDLE(array_create(&g_material_previews, sizeof(MaterialPreviewSlot*), max(item_count, 16u)));
  }

  uint32_t current_count = 0;
  LUM_FAILURE_HANDLE(array_get_num_elements(g_material_previews, &current_count));

  while (current_count < item_count) {
    MaterialPreviewSlot* new_slot = NULL;
    LUM_FAILURE_HANDLE(host_malloc(&new_slot, sizeof(MaterialPreviewSlot)));
    memset(new_slot, 0, sizeof(MaterialPreviewSlot));
    LUM_FAILURE_HANDLE(array_push(&g_material_previews, &new_slot));
    current_count++;
  }

  for (uint32_t id = 0; id < item_count; id++) {
    MaterialPreviewSlot* slot = g_material_previews[id];

    if (slot->in_flight && slot->promise != NULL) {
      bool completed = false;
      LUM_FAILURE_HANDLE(luminary_promise_try_await(slot->promise, &completed));
      if (completed) {
        LUM_FAILURE_HANDLE(luminary_promise_release(&slot->promise));
        slot->in_flight = false;
        slot->has_image = true;
      }
    }

    LuminaryMaterial current_mat;
    LUM_FAILURE_HANDLE(luminary_host_get_material(host, (uint16_t) id, &current_mat));

    const bool material_changed =
      (slot->initialized == false) || (memcmp(&slot->material_snapshot, &current_mat, sizeof(LuminaryMaterial)) != 0);

    if (material_changed && (slot->in_flight == false)) {
      slot->initialized        = true;
      slot->material_snapshot  = current_mat;
      const LuminaryResult res = luminary_host_request_material_preview(
        host, (uint16_t) id, SCENE_LIST_PREVIEW_SIZE, SCENE_LIST_PREVIEW_SIZE, slot->pixels, &slot->promise);
      if (res == LUMINARY_SUCCESS) {
        slot->in_flight = true;
      }
    }
  }
}

static void _scene_list_scrollbar_render_func(Element* scrollbar, Display* display) {
  SceneListScrollbarData* data = (SceneListScrollbarData*) &scrollbar->data;

  ui_renderer_render_rounded_box(
    display->ui_renderer, display, scrollbar->width, scrollbar->height, scrollbar->x, scrollbar->y, 0, MD_COLOR_BORDER, MD_COLOR_DARKGRAY,
    UI_RENDERER_BACKGROUND_MODE_SEMITRANSPARENT);

  ui_renderer_render_rounded_box(
    display->ui_renderer, display, scrollbar->width, data->thumb_height, scrollbar->x, data->thumb_y, 0, 0, data->thumb_color,
    UI_RENDERER_BACKGROUND_MODE_OPAQUE);
}

static void _scene_list_handle_scrollbar(
  Window* window, Display* display, const MouseState* mouse_state, WindowSceneListData* window_data, uint32_t item_count,
  uint32_t visible_count, uint32_t max_offset) {
  WindowContext* context = window->context_stack + window->context_stack_ptr;

  Element scrollbar;
  scrollbar.type        = ELEMENT_TYPE_COLOR;
  scrollbar.render_func = _scene_list_scrollbar_render_func;
  scrollbar.hash        = 0;

  ElementSize size = {.width = SCENE_LIST_SCROLLBAR_WIDTH, .height = context->height};
  ElementMouseResult mouse_result;
  element_apply_context(&scrollbar, context, &size, mouse_state, &mouse_result);

  uint32_t thumb_height = (uint32_t) (((float) visible_count / (float) item_count) * (float) scrollbar.height);
  if (thumb_height < SCENE_LIST_SCROLLBAR_MIN_THUMB_HEIGHT) {
    thumb_height = SCENE_LIST_SCROLLBAR_MIN_THUMB_HEIGHT;
  }
  if (thumb_height > scrollbar.height) {
    thumb_height = scrollbar.height;
  }

  const uint32_t track_travel = scrollbar.height - thumb_height;

  if (mouse_state->down == false) {
    window_data->is_dragging_scrollbar = false;
  }

  if (mouse_result.is_hovered && mouse_state->phase == MOUSE_PHASE_PRESSED) {
    window_data->is_dragging_scrollbar = true;
    window->status.received_mouse_action |= true;
  }

  if (window_data->is_dragging_scrollbar && mouse_state->down) {
    if (track_travel > 0) {
      const float thumb_center_min = (float) scrollbar.y + (float) thumb_height * 0.5f;
      const float norm             = fmaxf(0.0f, fminf(1.0f, (mouse_state->y - thumb_center_min) / (float) track_travel));
      window_data->scroll_offset   = (uint32_t) roundf(norm * (float) max_offset);
    }
    else {
      window_data->scroll_offset = 0;
    }

    window->element_has_hover            = true;
    window->status.received_mouse_action = true;
    display_set_cursor(display, SDL_SYSTEM_CURSOR_POINTER);
  }
  else if (mouse_result.is_hovered) {
    window->element_has_hover = true;
    window->status.received_hover |= true;
    display_set_cursor(display, SDL_SYSTEM_CURSOR_POINTER);
  }

  const float ratio = (max_offset > 0) ? ((float) window_data->scroll_offset / (float) max_offset) : 0.0f;

  SceneListScrollbarData* scrollbar_data = (SceneListScrollbarData*) &scrollbar.data;
  scrollbar_data->thumb_height           = thumb_height;
  scrollbar_data->thumb_y                = scrollbar.y + (uint32_t) roundf(ratio * (float) track_travel);
  scrollbar_data->thumb_color = (window_data->is_dragging_scrollbar || mouse_result.is_hovered) ? MD_COLOR_ACCENT_LIGHT_2 : MD_COLOR_GRAY;

  window_push_element(window, &scrollbar);
}

static void _scene_list_render_rows(
  Window* window, Display* display, LuminaryHost* host, const MouseState* mouse_state, WindowSceneListData* data, uint32_t start_index,
  uint32_t end_index) {
  const bool selectable    = (data->type == WINDOW_SCENE_LIST_TYPE_INSTANCES) || (data->type == WINDOW_SCENE_LIST_TYPE_MATERIALS);
  const bool show_previews = (data->type == WINDOW_SCENE_LIST_TYPE_MATERIALS);
  const uint32_t row_h     = _scene_list_get_row_height(data->type);

  for (uint32_t id = start_index; id < end_index; id++) {
    const char* name = NULL;
    bool is_selected = false;

    switch (data->type) {
      case WINDOW_SCENE_LIST_TYPE_INSTANCES:
        LUM_FAILURE_HANDLE(luminary_host_get_instance_name(host, id, &name));
        is_selected = display->select_pixel_data.pixel_query_is_valid && (display->select_pixel_data.instance_id == id);
        break;
      case WINDOW_SCENE_LIST_TYPE_MESHES:
        LUM_FAILURE_HANDLE(luminary_host_get_mesh_name(host, id, &name));
        break;
      case WINDOW_SCENE_LIST_TYPE_MATERIALS:
        LUM_FAILURE_HANDLE(luminary_host_get_material_name(host, (uint16_t) id, &name));
        is_selected = display->select_pixel_data.pixel_query_is_valid && (display->select_pixel_data.material_id == (uint16_t) id);
        break;
      default:
        break;
    }

    char label[256];
    snprintf(label, sizeof(label), "%u: %s", id, (name != NULL) ? name : "<unnamed>");

    if (show_previews) {
      MaterialPreviewSlot* preview_slot = (g_material_previews != NULL) ? g_material_previews[id] : NULL;

      bool row_clicked = false;

      window_push_section(window, row_h, 0);
      {
        if (preview_slot != NULL && preview_slot->has_image) {
          element_texture_preview(
            window, mouse_state,
            (ElementTexturePreviewArgs) {
              .size        = (ElementSize) {.width = SCENE_LIST_PREVIEW_SIZE, .height = SCENE_LIST_PREVIEW_SIZE},
              .pixels      = preview_slot->pixels,
              .src_width   = SCENE_LIST_PREVIEW_SIZE,
              .src_height  = SCENE_LIST_PREVIEW_SIZE,
              .draw_border = false,
              .alpha_blend = true,
            });
          window_margin(window, SCENE_LIST_PREVIEW_GAP);
        }
        else {
          window_margin(window, SCENE_LIST_PREVIEW_SIZE + SCENE_LIST_PREVIEW_GAP);
        }

        row_clicked = element_text(
          window, display, mouse_state,
          (ElementTextArgs) {
            .text             = label,
            .size             = (ElementSize) {.rel_width = 1.0f, .height = row_h},
            .color            = is_selected ? MD_COLOR_ACCENT_LIGHT_2 : MD_COLOR_GRAY,
            .center_x         = false,
            .center_y         = true,
            .highlighting     = selectable,
            .cache_text       = true,
            .auto_size        = false,
            .is_clickable     = selectable,
            .use_custom_color = is_selected,
          });
      }
      window_pop_section(window);

      if (row_clicked) {
        display->select_pixel_data.pixel_query_is_valid = true;
        display->select_pixel_data.material_id          = (uint16_t) id;
      }
    }
    else {
      if (
        element_text(
          window, display, mouse_state,
          (ElementTextArgs) {
            .text             = label,
            .size             = (ElementSize) {.rel_width = 1.0f, .height = row_h},
            .color            = is_selected ? MD_COLOR_ACCENT_LIGHT_2 : MD_COLOR_GRAY,
            .center_x         = false,
            .center_y         = true,
            .highlighting     = selectable,
            .cache_text       = true,
            .auto_size        = false,
            .is_clickable     = selectable,
            .use_custom_color = is_selected,
          })) {
        if (data->type == WINDOW_SCENE_LIST_TYPE_INSTANCES) {
          display->select_pixel_data.pixel_query_is_valid = true;
          display->select_pixel_data.instance_id          = id;
        }
      }
    }
  }
}

static void _window_scene_list_action(Window* window, Display* display, LuminaryHost* host, const MouseState* mouse_state) {
  MD_CHECK_NULL_ARGUMENT(window);
  MD_CHECK_NULL_ARGUMENT(display);
  MD_CHECK_NULL_ARGUMENT(host);

  WindowSceneListData* data = (WindowSceneListData*) window->data;

  bool lock_acquired = false;
  LUM_FAILURE_HANDLE(luminary_host_acquire_scene_lock(host, &lock_acquired));

  if (lock_acquired == false) {
    element_separator(
      window, mouse_state,
      (ElementSeparatorArgs) {.text = _window_scene_list_titles[data->type], .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});
    element_text(
      window, display, mouse_state,
      (ElementTextArgs) {
        .color        = MD_COLOR_WHITE,
        .size         = (ElementSize) {.rel_width = 1.0f, .height = SCENE_LIST_ROW_HEIGHT},
        .text         = "Loading scene...",
        .center_x     = true,
        .center_y     = true,
        .highlighting = false,
        .cache_text   = true,
        .auto_size    = false,
        .is_clickable = false,
      });
    return;
  }

  uint32_t item_count = 0;

  switch (data->type) {
    case WINDOW_SCENE_LIST_TYPE_INSTANCES:
      LUM_FAILURE_HANDLE(luminary_host_get_num_instances(host, &item_count));
      break;
    case WINDOW_SCENE_LIST_TYPE_MESHES:
      LUM_FAILURE_HANDLE(luminary_host_get_num_meshes(host, &item_count));
      break;
    case WINDOW_SCENE_LIST_TYPE_MATERIALS:
      LUM_FAILURE_HANDLE(luminary_host_get_num_materials(host, &item_count));
      break;
    default:
      break;
  }

  char header[64];
  snprintf(header, sizeof(header), "%s (%u)", _window_scene_list_titles[data->type], item_count);

  element_separator(window, mouse_state, (ElementSeparatorArgs) {.text = header, .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

  if (item_count == 0) {
    data->scroll_offset         = 0;
    data->is_dragging_scrollbar = false;

    element_text(
      window, display, mouse_state,
      (ElementTextArgs) {
        .color        = MD_COLOR_WHITE,
        .size         = (ElementSize) {.rel_width = 1.0f, .height = SCENE_LIST_ROW_HEIGHT},
        .text         = _window_scene_list_empty_text[data->type],
        .center_x     = true,
        .center_y     = true,
        .highlighting = false,
        .cache_text   = true,
        .auto_size    = false,
        .is_clickable = false,
      });

    LUM_FAILURE_HANDLE(luminary_host_release_scene_lock(host));
    return;
  }

  const uint32_t max_visible = _scene_list_get_max_visible(data->type);
  const uint32_t row_height  = _scene_list_get_row_height(data->type);
  const uint32_t max_offset  = (item_count > max_visible) ? (item_count - max_visible) : 0;
  const bool needs_scrollbar = item_count > max_visible;

  if (data->type == WINDOW_SCENE_LIST_TYPE_MATERIALS) {
    _scene_list_update_all_material_previews(host, item_count);
  }

  if (needs_scrollbar == false) {
    data->is_dragging_scrollbar = false;
  }

  if (window_is_mouse_hover(window, display, mouse_state) && mouse_state->wheel_motion != 0.0f) {
    if (mouse_state->wheel_motion > 0.0f) {
      data->scroll_offset = (data->scroll_offset > SCENE_LIST_SCROLL_STEP) ? (data->scroll_offset - SCENE_LIST_SCROLL_STEP) : 0;
    }
    else {
      data->scroll_offset += SCENE_LIST_SCROLL_STEP;
    }

    window->status.received_mouse_action |= true;
  }

  if (data->scroll_offset > max_offset) {
    data->scroll_offset = max_offset;
  }

  const uint32_t start_index   = data->scroll_offset;
  const uint32_t end_index     = (start_index + max_visible < item_count) ? (start_index + max_visible) : item_count;
  const uint32_t visible_count = end_index - start_index;

  if (needs_scrollbar) {
    const uint32_t body_height = visible_count * row_height;
    const uint32_t inner_width = window->width - 2 * window->padding;
    const uint32_t list_width  = inner_width - SCENE_LIST_SCROLLBAR_WIDTH - SCENE_LIST_SCROLLBAR_GAP;

    window_push_section(window, body_height, 0);
    {
      window_push_section(window, list_width, 0);
      {
        _scene_list_render_rows(window, display, host, mouse_state, data, start_index, end_index);
      }
      window_pop_section(window);

      window_margin(window, SCENE_LIST_SCROLLBAR_GAP);
      _scene_list_handle_scrollbar(window, display, mouse_state, data, item_count, visible_count, max_offset);
    }
    window_pop_section(window);

    char footer[64];
    snprintf(footer, sizeof(footer), "Showing %u-%u of %u", start_index + 1, end_index, item_count);

    element_text(
      window, display, mouse_state,
      (ElementTextArgs) {
        .color            = MD_COLOR_GRAY,
        .size             = (ElementSize) {.rel_width = 1.0f, .height = SCENE_LIST_ROW_HEIGHT},
        .text             = footer,
        .center_x         = true,
        .center_y         = true,
        .highlighting     = false,
        .cache_text       = true,
        .auto_size        = false,
        .is_clickable     = false,
        .use_custom_color = true,
      });
  }
  else {
    _scene_list_render_rows(window, display, host, mouse_state, data, start_index, end_index);
  }

  LUM_FAILURE_HANDLE(luminary_host_release_scene_lock(host));
}

void window_scene_list_create(Window** window, WindowSceneListType type) {
  MD_CHECK_NULL_ARGUMENT(window);

  if (type >= WINDOW_SCENE_LIST_TYPE_COUNT) {
    crash_message("Invalid scene list window type was passed.");
  }

  window_create(window);

  (*window)->type            = WINDOW_TYPE_SCENE_LIST;
  (*window)->visibility_mask = WINDOW_VISIBILITY_UTILITIES;
  (*window)->x               = 128 + (((uint32_t) type) * 64);
  (*window)->y               = 192 + (((uint32_t) type) * 64);
  (*window)->width           = 384;
  (*window)->height          = 256;
  (*window)->padding         = 8;
  (*window)->is_horizontal   = false;
  (*window)->is_visible      = false;
  (*window)->is_movable      = true;
  (*window)->background      = true;
  (*window)->auto_size       = true;
  (*window)->action_func     = _window_scene_list_action;
  (*window)->fixed_depth     = false;

  WindowSceneListData* data   = (WindowSceneListData*) (*window)->data;
  data->type                  = type;
  data->scroll_offset         = 0;
  data->is_dragging_scrollbar = false;

  window_create_subwindow(*window);

  window_allocate_memory(*window);
}

void window_scene_list_release_previews(void) {
  if (g_material_previews == NULL) {
    return;
  }

  uint32_t count = 0;
  LUM_FAILURE_HANDLE(array_get_num_elements(g_material_previews, &count));

  for (uint32_t i = 0; i < count; i++) {
    MaterialPreviewSlot* slot = g_material_previews[i];
    if (slot == NULL) {
      continue;
    }

    if (slot->promise != NULL) {
      LUM_FAILURE_HANDLE(luminary_promise_await(slot->promise));
      LUM_FAILURE_HANDLE(luminary_promise_release(&slot->promise));
    }

    LUM_FAILURE_HANDLE(host_free(&slot));
  }

  LUM_FAILURE_HANDLE(array_destroy(&g_material_previews));
}
