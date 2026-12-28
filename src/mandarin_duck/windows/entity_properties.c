#include "entity_properties.h"

#include <float.h>
#include <stdio.h>

#include "display.h"
#include "elements/button.h"
#include "elements/checkbox.h"
#include "elements/color.h"
#include "elements/dropdown.h"
#include "elements/file_dialog.h"
#include "elements/separator.h"
#include "elements/slider.h"
#include "elements/text.h"
#include "elements/texture_preview.h"

struct WindowEntityPropertiesPassingData {
  Window* window;
  Display* display;
  const MouseState* mouse_state;
  const KeyboardState* keyboard_state;
  bool write_access;
} typedef WindowEntityPropertiesPassingData;

enum EntityPropertyButtonFunction {
  ENTITY_PROPERTY_BUTTON_FUNCTION_COMPUTE_HDRI,
  ENTITY_PROPERTY_BUTTON_FUNCTION_COUNT
} typedef EntityPropertyButtonFunction;

struct WindowEntityPropertiesSliderArgsV2 {
  const char* text;
  void* data_binding;
  ElementSliderDataType data_type;
  float min;
  float max;
  float change_rate;
  SliderValueStringifyFunc value_string_func;
} typedef WindowEntityPropertiesSliderArgsV2;

static bool _window_entity_properties_add_slider_v2(WindowEntityPropertiesPassingData data, const WindowEntityPropertiesSliderArgsV2 args) {
  bool update_data = false;

  window_push_section(data.window, 32, 0);
  {
    element_text(
      data.window, data.display, data.mouse_state,
      (ElementTextArgs) {
        .color        = 0xFFFFFFFF,
        .size         = (ElementSize) {.rel_width = 0.4f, .rel_height = 0.75f},
        .text         = args.text,
        .center_x     = false,
        .center_y     = true,
        .highlighting = false,
        .cache_text   = true,
        .auto_size    = false,
        .is_clickable = false,
      });

    if (args.data_type == ELEMENT_SLIDER_DATA_TYPE_RGB) {
      LuminaryRGBF color = *(LuminaryRGBF*) args.data_binding;

      uint32_t color_bits = 0xFF000000;

      color_bits |= ((uint32_t) fminf(255.0f, fmaxf(0.0f, (color.r * 255.0f)))) << 16;
      color_bits |= ((uint32_t) fminf(255.0f, fmaxf(0.0f, (color.g * 255.0f)))) << 8;
      color_bits |= ((uint32_t) fminf(255.0f, fmaxf(0.0f, (color.b * 255.0f)))) << 0;

      element_color(
        data.window, data.mouse_state, (ElementColorArgs) {.size = (ElementSize) {.width = 24, .height = 24}, .color = color_bits});

      window_margin(data.window, 4);
    }

    if (
      element_slider(
        data.window, data.display, data.mouse_state, data.keyboard_state,
        (ElementSliderArgs) {
          .identifier        = args.text,
          .type              = args.data_type,
          .size              = (ElementSize) {.rel_width = 1.0f, .rel_height = 0.75f},
          .data_binding      = args.data_binding,
          .min               = args.min,
          .max               = args.max,
          .change_rate       = args.change_rate,
          .component_padding = 4,
          .margins           = 4,
          .center_x          = true,
          .center_y          = true,
          .write_access      = data.write_access,
          .value_string_func = args.value_string_func,
        })) {
      update_data = true;
    }
  }
  window_pop_section(data.window);

  return update_data;
}

static bool _window_entity_properties_add_slider(
  WindowEntityPropertiesPassingData data, const char* text, void* data_binding, ElementSliderDataType data_type, float min, float max,
  float change_rate) {
  return _window_entity_properties_add_slider_v2(
    data, (WindowEntityPropertiesSliderArgsV2) {
            .text         = text,
            .data_binding = data_binding,
            .data_type    = data_type,
            .min          = min,
            .max          = max,
            .change_rate  = change_rate,
          });
}

static bool _window_entity_properties_add_checkbox(WindowEntityPropertiesPassingData data, const char* text, void* data_binding) {
  bool update_data = false;

  window_push_section(data.window, 32, 0);
  {
    element_text(
      data.window, data.display, data.mouse_state,
      (ElementTextArgs) {
        .color        = 0xFFFFFFFF,
        .size         = (ElementSize) {.rel_width = 0.4f, .rel_height = 0.75f},
        .text         = text,
        .center_x     = false,
        .center_y     = true,
        .highlighting = false,
        .cache_text   = true,
        .auto_size    = false,
        .is_clickable = false,
      });

    if (
      element_checkbox(
        data.window, data.display, data.mouse_state,
        (ElementCheckBoxArgs) {
          .size         = (ElementSize) {.width = 24, .height = 24},
          .data_binding = data_binding,
          .write_access = data.write_access,
        })) {
      update_data = true;
    }
  }
  window_pop_section(data.window);

  return update_data;
}

static bool _window_entity_properties_add_button(WindowEntityPropertiesPassingData data, const char* text) {
  bool update_data = false;

  window_push_section(data.window, 32, 0);
  {
    element_text(
      data.window, data.display, data.mouse_state,
      (ElementTextArgs) {
        .color        = 0xFFFFFFFF,
        .size         = (ElementSize) {.rel_width = 0.4f, .rel_height = 0.75f},
        .text         = text,
        .center_x     = false,
        .center_y     = true,
        .highlighting = false,
        .cache_text   = true,
        .auto_size    = false,
        .is_clickable = false,
      });

    if (
      element_button(
        data.window, data.display, data.mouse_state,
        (ElementButtonArgs) {
          .size         = (ElementSize) {.width = 24, .height = 24},
          .shape        = ELEMENT_BUTTON_SHAPE_IMAGE,
          .image        = ELEMENT_BUTTON_IMAGE_SYNC,
          .color        = MD_COLOR_GRAY,
          .hover_color  = MD_COLOR_ACCENT_LIGHT_2,
          .press_color  = MD_COLOR_WHITE,
          .tooltip_text = text,
          .inactive     = data.write_access == false,
        })) {
      update_data = true;
    }
  }
  window_pop_section(data.window);

  return update_data;
}

static bool _window_entity_properties_add_dropdown(
  WindowEntityPropertiesPassingData data, const char* text, uint32_t num_strings, char** strings, uint32_t* selected_index) {
  bool update_data = false;

  window_push_section(data.window, 32, 0);
  {
    element_text(
      data.window, data.display, data.mouse_state,
      (ElementTextArgs) {
        .color        = 0xFFFFFFFF,
        .size         = (ElementSize) {.rel_width = 0.4f, .rel_height = 0.75f},
        .text         = text,
        .center_x     = false,
        .center_y     = true,
        .highlighting = false,
        .cache_text   = true,
        .auto_size    = false,
        .is_clickable = false,
      });

    if (
      element_dropdown(
        data.window, data.display, data.mouse_state,
        (ElementDropdownArgs) {
          .identifier     = text,
          .size           = (ElementSize) {.rel_width = 1.0f, .rel_height = 0.75f},
          .selected_index = selected_index,
          .num_strings    = num_strings,
          .strings        = strings,
          .write_access   = data.write_access,
        })) {
      update_data = true;
    }
  }
  window_pop_section(data.window);

  return update_data;
}

static bool _window_entity_properties_add_file_dialog(
  WindowEntityPropertiesPassingData data, const char* text, FileDialogHandler* handler, const char* window_title) {
  bool update_data = false;

  window_push_section(data.window, 32, 0);
  {
    element_text(
      data.window, data.display, data.mouse_state,
      (ElementTextArgs) {
        .color        = 0xFFFFFFFF,
        .size         = (ElementSize) {.rel_width = 0.4f, .rel_height = 0.75f},
        .text         = text,
        .center_x     = false,
        .center_y     = true,
        .highlighting = false,
        .cache_text   = true,
        .auto_size    = false,
        .is_clickable = false,
      });

    element_file_dialog(
      data.window, data.display, data.mouse_state,
      (ElementFileDialogArgs) {
        .file_dialog_handler = handler,
        .window_title        = window_title,
        .size                = (ElementSize) {.rel_width = 1.0f, .rel_height = 0.75f},
        .dialog_type         = SDL_FILEDIALOG_OPENFILE,
      });
  }
  window_pop_section(data.window);

  return update_data;
}

static void _window_entity_properties_global_action(Window* window, Display* display, LuminaryHost* host, const MouseState* mouse_state) {
  MD_CHECK_NULL_ARGUMENT(window);
  MD_CHECK_NULL_ARGUMENT(display);
  MD_CHECK_NULL_ARGUMENT(host);

  WindowEntityPropertiesPassingData data = {
    .window         = window,
    .display        = display,
    .mouse_state    = mouse_state,
    .keyboard_state = display->keyboard_state,
    .write_access   = true,
  };

  element_separator(
    window, mouse_state, (ElementSeparatorArgs) {.text = "Devices", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

  uint32_t device_count;
  LUM_FAILURE_HANDLE(luminary_host_get_device_count(host, &device_count));

  for (uint32_t device_id = 0; device_id < device_count; device_id++) {
    LuminaryDeviceInfo device_info;
    LUM_FAILURE_HANDLE(luminary_host_get_device_info(host, device_id, &device_info));

    bool device_active = device_info.is_enabled;

    window_push_section(window, 32, 4);
    {
      if (device_info.is_unavailable) {
        element_button(
          window, display, mouse_state,
          (ElementButtonArgs) {
            .shape              = ELEMENT_BUTTON_SHAPE_IMAGE,
            .image              = ELEMENT_BUTTON_IMAGE_ERROR,
            .size               = (ElementSize) {.width = 24, .height = 24},
            .color              = MD_COLOR_ACCENT_LIGHT_2,
            .tooltip_text       = "Device is unavailable, see logs.",
            .is_not_interactive = true,
          });
      }
      else if (device_info.is_main_device) {
        element_button(
          window, display, mouse_state,
          (ElementButtonArgs) {
            .shape              = ELEMENT_BUTTON_SHAPE_IMAGE,
            .image              = ELEMENT_BUTTON_IMAGE_STAR,
            .size               = (ElementSize) {.width = 24, .height = 24},
            .color              = MD_COLOR_ACCENT_LIGHT_1,
            .tooltip_text       = "Main device",
            .is_not_interactive = true,
          });
      }
      else {
        element_checkbox(
          window, display, mouse_state,
          (ElementCheckBoxArgs) {.size = (ElementSize) {.width = 24, .height = 24}, .data_binding = &device_active});
      }

      element_text(
        window, display, mouse_state,
        (ElementTextArgs) {
          .color        = 0xFFFFFFFF,
          .size         = (ElementSize) {.rel_width = 0.7f, .rel_height = 1.0f},
          .text         = device_info.name,
          .center_x     = false,
          .center_y     = true,
          .highlighting = false,
          .cache_text   = true,
          .auto_size    = false,
          .is_clickable = false,
        });

      char memory_string[64];

      if (device_info.is_unavailable) {
        sprintf(memory_string, "N/A");
      }
      else {
        sprintf(
          memory_string, "%.1f GB / %.1f GB", device_info.allocated_memory_size * (1.0 / (1024.0 * 1024.0 * 1024.0)),
          device_info.memory_size * (1.0 / (1024.0 * 1024.0 * 1024.0)));
      }

      element_text(
        window, display, mouse_state,
        (ElementTextArgs) {
          .color        = 0xFFFFFFFF,
          .size         = (ElementSize) {.rel_width = 0.25f, .rel_height = 1.0f},
          .text         = memory_string,
          .center_x     = false,
          .center_y     = true,
          .highlighting = false,
          .cache_text   = true,
          .auto_size    = false,
          .is_clickable = false,
        });
    }
    window_pop_section(window);

    if (device_info.is_unavailable == false && device_active != device_info.is_enabled) {
      LUM_FAILURE_HANDLE(luminary_host_set_device_enable(host, device_id, device_active));
    }
  }

  element_separator(
    window, mouse_state, (ElementSeparatorArgs) {.text = "Global", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

  uint32_t image_file_format = (uint32_t) display->image_file_format;

  bool update_data = false;

  update_data |= _window_entity_properties_add_dropdown(
    data, "Image Save Format", LUMINARY_IMAGE_FILE_FORMAT_COUNT, (char**) luminary_strings_image_file_format, &image_file_format);

  if (update_data) {
    display->image_file_format = (LuminaryImageFileFormat) image_file_format;
  }
}

static void _window_entity_properties_renderer_settings_action(
  Window* window, Display* display, LuminaryHost* host, const MouseState* mouse_state) {
  MD_CHECK_NULL_ARGUMENT(window);
  MD_CHECK_NULL_ARGUMENT(display);
  MD_CHECK_NULL_ARGUMENT(host);

  WindowEntityPropertiesPassingData data = {
    .window         = window,
    .display        = display,
    .mouse_state    = mouse_state,
    .keyboard_state = display->keyboard_state,
  };

  LUM_FAILURE_HANDLE(luminary_host_acquire_scene_lock(host, &data.write_access));

  data.write_access &= display->mouse_mode != DISPLAY_MOUSE_MODE_LOCK;

  LuminaryRendererSettings settings;
  LUM_FAILURE_HANDLE(luminary_host_get_settings(host, &settings));

  uint32_t adaptive_sampling_output_mode = (uint32_t) settings.adaptive_sampling_settings.output_mode;
  uint32_t shading_mode                  = (uint32_t) settings.shading_mode;

  element_separator(
    window, mouse_state, (ElementSeparatorArgs) {.text = "Renderer Settings", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

  bool update_data = false;

  update_data |= _window_entity_properties_add_slider(data, "Width", &settings.width, ELEMENT_SLIDER_DATA_TYPE_UINT, 1.0f, 16535.0f, 1.0f);
  update_data |=
    _window_entity_properties_add_slider(data, "Height", &settings.height, ELEMENT_SLIDER_DATA_TYPE_UINT, 1.0f, 16535.0f, 1.0f);

  update_data |=
    _window_entity_properties_add_slider(data, "Max Depth", &settings.max_ray_depth, ELEMENT_SLIDER_DATA_TYPE_UINT, 0.0f, 63.0f, 1.0f);
  update_data |= _window_entity_properties_add_slider(
    data, "First Hit Splits", &settings.first_hit_split_count, ELEMENT_SLIDER_DATA_TYPE_UINT, 1.0f, 64.0f, 1.0f);
  update_data |= _window_entity_properties_add_slider(
    data, "Bridges Max Num Vertices", &settings.bridge_max_num_vertices, ELEMENT_SLIDER_DATA_TYPE_UINT, 1.0f, 15.0f, 1.0f);
  update_data |=
    _window_entity_properties_add_slider(data, "Undersampling", &settings.undersampling, ELEMENT_SLIDER_DATA_TYPE_UINT, 0.0f, 6.0f, 1.0f);
  update_data |=
    _window_entity_properties_add_slider(data, "Supersampling", &settings.supersampling, ELEMENT_SLIDER_DATA_TYPE_UINT, 0.0f, 3.0f, 1.0f);

  update_data |= _window_entity_properties_add_slider(
    data, "Russian Roulette Threshold", &settings.russian_roulette_threshold, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
  update_data |= _window_entity_properties_add_slider(
    data, "Emission Scale", &settings.geometry_emission_scale, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 0.1f);

  element_separator(
    window, mouse_state, (ElementSeparatorArgs) {.text = "Adaptive Sampling", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

  update_data |= _window_entity_properties_add_checkbox(data, "Enable", &settings.adaptive_sampling_settings.enable);

  if (settings.adaptive_sampling_settings.enable) {
    update_data |= _window_entity_properties_add_slider(
      data, "Error Threshold", &settings.adaptive_sampling_settings.error_threshold, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, 1.0f, 0.001f);
    update_data |= _window_entity_properties_add_slider(
      data, "Minimum Sample Count", &settings.adaptive_sampling_settings.update_interval, ELEMENT_SLIDER_DATA_TYPE_UINT, 4.0f, 4096.0f,
      1.0f);
    update_data |= _window_entity_properties_add_dropdown(
      data, "Output Mode", LUMINARY_ADAPTIVE_SAMPLING_OUTPUT_MODE_COUNT, (char**) luminary_strings_adaptive_sampling_output_mode,
      &adaptive_sampling_output_mode);
  }

  element_separator(window, mouse_state, (ElementSeparatorArgs) {.text = "Debug", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

  update_data |= _window_entity_properties_add_dropdown(
    data, "Shading Mode", LUMINARY_SHADING_MODE_COUNT, (char**) luminary_strings_shading_mode, &shading_mode);

  if (update_data) {
    settings.adaptive_sampling_settings.output_mode = (LuminaryAdaptiveSamplingOutputMode) adaptive_sampling_output_mode;
    settings.shading_mode                           = (LuminaryShadingMode) shading_mode;

    LUM_FAILURE_HANDLE(luminary_host_set_settings(host, &settings));
  }

  LUM_FAILURE_HANDLE(luminary_host_release_scene_lock(host));
}

static void _window_entity_properties_slider_value_string_func_millimeter(char* text, const void* data, ElementSliderDataType data_type) {
  if (data_type != ELEMENT_SLIDER_DATA_TYPE_FLOAT)
    crash_message("Expected float data type.");

  const float value = *(const float*) data;
  sprintf(text, "%.2fmm", value);
}

static void _window_entity_properties_slider_value_string_func_micrometer(char* text, const void* data, ElementSliderDataType data_type) {
  if (data_type != ELEMENT_SLIDER_DATA_TYPE_FLOAT)
    crash_message("Expected float data type.");

  const float value = *(const float*) data;
  sprintf(text, "%.1fum", value);
}

static void _window_entity_properties_slider_value_string_func_grain_amplitude(
  char* text, const void* data, ElementSliderDataType data_type) {
  if (data_type != ELEMENT_SLIDER_DATA_TYPE_FLOAT)
    crash_message("Expected float data type.");

  const float value = *(const float*) data;
  sprintf(text, "%.2fx", value);
}

static void _window_entity_properties_slider_value_string_func_percent(char* text, const void* data, ElementSliderDataType data_type) {
  if (data_type != ELEMENT_SLIDER_DATA_TYPE_FLOAT)
    crash_message("Expected float data type.");

  const float value = *(const float*) data;
  sprintf(text, "%.1f%%", value);
}

static void _window_entity_properties_slider_value_string_func_stops(char* text, const void* data, ElementSliderDataType data_type) {
  if (data_type != ELEMENT_SLIDER_DATA_TYPE_FLOAT)
    crash_message("Expected float data type.");

  const float value = *(const float*) data;
  sprintf(text, "%+.1f stops", value);
}

static void _window_entity_properties_slider_value_string_func_f_stop(char* text, const void* data, ElementSliderDataType data_type) {
  if (data_type != ELEMENT_SLIDER_DATA_TYPE_FLOAT)
    crash_message("Expected float data type.");

  const float value = *(const float*) data;
  if (value < 32.0f * 1024.0f)
    sprintf(text, "f/%.2f", value);
  else
    sprintf(text, "f/INFINITY");
}

static void _window_entity_properties_slider_value_string_func_shutter_speed(
  char* text, const void* data, ElementSliderDataType data_type) {
  if (data_type != ELEMENT_SLIDER_DATA_TYPE_FLOAT)
    crash_message("Expected float data type.");

  const float value = *(const float*) data;
  if (value < 32.0f * 1024.0f)
    sprintf(text, "1/%.2fs", value);
  else
    sprintf(text, "0s");
}

static void _window_entity_properties_camera_action(Window* window, Display* display, LuminaryHost* host, const MouseState* mouse_state) {
  MD_CHECK_NULL_ARGUMENT(window);
  MD_CHECK_NULL_ARGUMENT(display);
  MD_CHECK_NULL_ARGUMENT(host);

  WindowEntityPropertiesPassingData data = {
    .window         = window,
    .display        = display,
    .mouse_state    = mouse_state,
    .keyboard_state = display->keyboard_state,
  };

  LUM_FAILURE_HANDLE(luminary_host_acquire_scene_lock(host, &data.write_access));

  data.write_access &= display->mouse_mode != DISPLAY_MOUSE_MODE_LOCK;

  LuminaryCamera camera;
  LUM_FAILURE_HANDLE(luminary_host_get_camera(host, &camera));

  uint32_t lens_template  = (uint32_t) camera.lens_template;
  uint32_t tonemap        = (uint32_t) camera.tonemap;
  uint32_t glow_mode      = (uint32_t) camera.glow_mode;
  uint32_t aperture_shape = (uint32_t) camera.aperture_shape;

  element_separator(
    window, mouse_state, (ElementSeparatorArgs) {.text = "Camera", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

  bool update_data = false;

  update_data |=
    _window_entity_properties_add_slider(data, "Position", &camera.pos, ELEMENT_SLIDER_DATA_TYPE_VECTOR, -FLT_MAX, FLT_MAX, 1.0f);
  update_data |=
    _window_entity_properties_add_slider(data, "Rotation", &camera.rotation, ELEMENT_SLIDER_DATA_TYPE_VECTOR, -FLT_MAX, FLT_MAX, 1.0f);

  element_separator(window, mouse_state, (ElementSeparatorArgs) {.text = "Lens", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

  update_data |= _window_entity_properties_add_dropdown(
    data, "Template", LUMINARY_LENS_TEMPLATE_COUNT, (char**) luminary_strings_lens_template, &lens_template);

  if (lens_template == LUMINARY_LENS_TEMPLATE_THIN_LENS) {
    update_data |= _window_entity_properties_add_slider_v2(
      data, (WindowEntityPropertiesSliderArgsV2) {
              .text              = "Aperture Size",
              .data_binding      = &camera.thin_lens.aperture_size,
              .data_type         = ELEMENT_SLIDER_DATA_TYPE_FLOAT,
              .min               = 0.0f,
              .max               = FLT_MAX,
              .change_rate       = 1.0f,
              .value_string_func = _window_entity_properties_slider_value_string_func_millimeter,
            });

    update_data |= _window_entity_properties_add_dropdown(
      data, "Aperture Shape", LUMINARY_APERTURE_COUNT, (char**) luminary_strings_aperture, &aperture_shape);

    if (aperture_shape == (uint32_t) LUMINARY_APERTURE_BLADED) {
      update_data |= _window_entity_properties_add_slider(
        data, "Aperture Blade Count", &camera.aperture_blade_count, ELEMENT_SLIDER_DATA_TYPE_UINT, 1.0f, FLT_MAX, 5.0f);
    }

    update_data |= _window_entity_properties_add_slider(
      data, "Object Distance", &camera.thin_lens.object_distance, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.01f, FLT_MAX, 1.0f);
  }
  else {
    update_data |= _window_entity_properties_add_slider_v2(
      data, (WindowEntityPropertiesSliderArgsV2) {
              .text              = "Aperture Stop",
              .data_binding      = &camera.lens.f_stop,
              .data_type         = ELEMENT_SLIDER_DATA_TYPE_FLOAT,
              .min               = 1.0f,
              .max               = 32.0f * 1024.0f,
              .change_rate       = 1.0f,
              .value_string_func = _window_entity_properties_slider_value_string_func_f_stop,
            });

    update_data |= _window_entity_properties_add_dropdown(
      data, "Aperture Shape", LUMINARY_APERTURE_COUNT, (char**) luminary_strings_aperture, &aperture_shape);

    if (aperture_shape == (uint32_t) LUMINARY_APERTURE_BLADED) {
      update_data |= _window_entity_properties_add_slider(
        data, "Aperture Blade Count", &camera.aperture_blade_count, ELEMENT_SLIDER_DATA_TYPE_UINT, 3.0f, 15.0f, 1.0f);
    }

    update_data |= _window_entity_properties_add_checkbox(data, "Auto Focus", &camera.lens.use_auto_focus);

    if (camera.lens.use_auto_focus) {
      update_data |= _window_entity_properties_add_slider(
        data, "Object Distance", &camera.lens.object_distance, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.01f, FLT_MAX, 1.0f);
    }
    else {
      update_data |= _window_entity_properties_add_slider_v2(
        data, (WindowEntityPropertiesSliderArgsV2) {
                .text              = "Sensor Distance",
                .data_binding      = &camera.lens.sensor_distance,
                .data_type         = ELEMENT_SLIDER_DATA_TYPE_FLOAT,
                .min               = 0.0f,
                .max               = FLT_MAX,
                .change_rate       = 1.0f,
                .value_string_func = _window_entity_properties_slider_value_string_func_millimeter,
              });
    }

    update_data |=
      _window_entity_properties_add_slider(data, "Scale", &camera.lens.scale, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.01f, FLT_MAX, 0.1f);
    update_data |= _window_entity_properties_add_checkbox(data, "Reflections", &camera.lens.allow_reflections);
    update_data |= _window_entity_properties_add_checkbox(data, "Spectral", &camera.lens.use_spectral_rendering);
    update_data |= _window_entity_properties_add_checkbox(data, "Diffraction", &camera.lens.enable_diffraction);
  }

  element_separator(
    window, mouse_state, (ElementSeparatorArgs) {.text = "Sensor", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

  if (lens_template == LUMINARY_LENS_TEMPLATE_THIN_LENS) {
    update_data |=
      _window_entity_properties_add_slider(data, "FoV", &camera.thin_lens.fov, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.01f, FLT_MAX, 0.1f);
  }
  else {
    update_data |= _window_entity_properties_add_slider_v2(
      data, (WindowEntityPropertiesSliderArgsV2) {
              .text              = "Diameter",
              .data_binding      = &camera.sensor.diagonal_size,
              .data_type         = ELEMENT_SLIDER_DATA_TYPE_FLOAT,
              .min               = 0.01f,
              .max               = FLT_MAX,
              .change_rate       = 1.0f,
              .value_string_func = _window_entity_properties_slider_value_string_func_millimeter,
            });
  }

  update_data |= _window_entity_properties_add_slider_v2(
    data, (WindowEntityPropertiesSliderArgsV2) {
            .text              = "Shutter Speed",
            .data_binding      = &camera.shutter_speed,
            .data_type         = ELEMENT_SLIDER_DATA_TYPE_FLOAT,
            .min               = 1.0f,
            .max               = 32.0f * 1024.0f,
            .change_rate       = 5.0f,
            .value_string_func = _window_entity_properties_slider_value_string_func_shutter_speed,
          });

  update_data |=
    _window_entity_properties_add_slider(data, "ISO", &camera.sensor.iso, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 50.0f, 1600.0f, 10.0f);

  update_data |= _window_entity_properties_add_checkbox(data, "Native Aspect Ratio", &camera.sensor.use_aspect_ratio_from_resolution);

  if (camera.sensor.use_aspect_ratio_from_resolution == false)
    update_data |= _window_entity_properties_add_slider(
      data, "Aspect Ratio", &camera.sensor.aspect_ratio, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.01f, FLT_MAX, 1.0f);

  update_data |= _window_entity_properties_add_slider(
    data, "Grain Amount", &camera.sensor.film_grain_strength, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, 1.0f, 0.5f);

  update_data |= _window_entity_properties_add_slider_v2(
    data, (WindowEntityPropertiesSliderArgsV2) {
            .text              = "Grain Size",
            .data_binding      = &camera.sensor.film_grain_size,
            .data_type         = ELEMENT_SLIDER_DATA_TYPE_FLOAT,
            .min               = 1.0f,
            .max               = 100.0f,
            .change_rate       = 0.5f,
            .value_string_func = _window_entity_properties_slider_value_string_func_micrometer,
          });

  update_data |= _window_entity_properties_add_slider_v2(
    data, (WindowEntityPropertiesSliderArgsV2) {
            .text              = "Grain Amplitude",
            .data_binding      = &camera.sensor.film_grain_amplitude,
            .data_type         = ELEMENT_SLIDER_DATA_TYPE_FLOAT,
            .min               = 0.1f,
            .max               = 4.0f,
            .change_rate       = 0.1f,
            .value_string_func = _window_entity_properties_slider_value_string_func_grain_amplitude,
          });

  uint32_t response_model = (uint32_t) camera.sensor.response_model;
  update_data |= _window_entity_properties_add_dropdown(
    data, "Response Model", LUMINARY_SENSOR_RESPONSE_COUNT, (char**) luminary_strings_sensor_response_model, &response_model);

  if (response_model == LUMINARY_SENSOR_RESPONSE_FILM) {
    update_data |= _window_entity_properties_add_slider(
      data, "Film Thickness", &camera.sensor.film_thickness, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 0.5f);
  }
  else if (response_model == LUMINARY_SENSOR_RESPONSE_DIGITAL) {
    update_data |= _window_entity_properties_add_slider_v2(
      data, (WindowEntityPropertiesSliderArgsV2) {
              .text         = "Microlens Acceptance Angle",
              .data_binding = &camera.sensor.microlens_acceptance_angle,
              .data_type    = ELEMENT_SLIDER_DATA_TYPE_FLOAT,
              .min          = 0.01f,
              .max          = 1.57079632679f,
              .change_rate  = 0.1f,
            });
  }

  element_separator(
    window, mouse_state, (ElementSeparatorArgs) {.text = "Post Process", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

  update_data |=
    _window_entity_properties_add_slider(data, "Exposure", &camera.exposure, ELEMENT_SLIDER_DATA_TYPE_FLOAT, -16.0f, 16.0f, 1.0f);

  update_data |=
    _window_entity_properties_add_dropdown(data, "Glow", LUMINARY_GLOW_MODE_COUNT, (char**) luminary_strings_glow_mode, &glow_mode);

  if (glow_mode != LUMINARY_GLOW_MODE_NONE) {
    update_data |=
      _window_entity_properties_add_slider(data, "Glow Strength", &camera.glow_strength, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, 1.0f, 1.0f);
  }
  if (glow_mode == LUMINARY_GLOW_MODE_TRICHROMATIC) {
    update_data |=
      _window_entity_properties_add_slider(data, "Glow Color", &camera.glow_color, ELEMENT_SLIDER_DATA_TYPE_RGB, 0.0f, 1.0f, 1.0f);
  }

  update_data |=
    _window_entity_properties_add_dropdown(data, "Tonemap", LUMINARY_TONEMAP_COUNT, (char**) luminary_strings_tonemap, &tonemap);

  update_data |= _window_entity_properties_add_slider(
    data, "Highlights", &camera.tonemap_params.highlights, ELEMENT_SLIDER_DATA_TYPE_FLOAT, -1.0f, 1.0f, 1.0f);
  update_data |= _window_entity_properties_add_slider(
    data, "Shadows", &camera.tonemap_params.shadows, ELEMENT_SLIDER_DATA_TYPE_FLOAT, -1.0f, 1.0f, 1.0f);
  update_data |= _window_entity_properties_add_slider(
    data, "Saturation", &camera.tonemap_params.saturation, ELEMENT_SLIDER_DATA_TYPE_FLOAT, -1.0f, 1.0f, 1.0f);
  update_data |= _window_entity_properties_add_slider(
    data, "Dynamic Range", &camera.tonemap_params.dynamic_range, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 100.0f, 400.0f, 50.0f);

  update_data |= _window_entity_properties_add_slider(
    data, "WB Red-Cyan", &camera.tonemap_params.white_balance_red_cyan, ELEMENT_SLIDER_DATA_TYPE_FLOAT, -1.0f, 1.0f, 0.5f);
  update_data |= _window_entity_properties_add_slider(
    data, "WB Blue-Yellow", &camera.tonemap_params.white_balance_blue_yellow, ELEMENT_SLIDER_DATA_TYPE_FLOAT, -1.0f, 1.0f, 0.5f);

  update_data |= _window_entity_properties_add_checkbox(data, "Local Error Minimization", &camera.use_local_error_minimization);

  update_data |= _window_entity_properties_add_checkbox(data, "Purkinje Shift", &camera.purkinje);

  if (camera.purkinje) {
    float strength_percent = 100.0f * camera.purkinje_strength;
    if (
      _window_entity_properties_add_slider_v2(
        data, (WindowEntityPropertiesSliderArgsV2) {
                .text              = "Purkinje Strength",
                .data_binding      = &strength_percent,
                .data_type         = ELEMENT_SLIDER_DATA_TYPE_FLOAT,
                .min               = 0.0f,
                .max               = 100.0f,
                .change_rate       = 25.0f,
                .value_string_func = _window_entity_properties_slider_value_string_func_percent,
              })) {
      camera.purkinje_strength = strength_percent / 100.0f;
      update_data              = true;
    }
    update_data |= _window_entity_properties_add_slider_v2(
      data, (WindowEntityPropertiesSliderArgsV2) {
              .text              = "Purkinje Range",
              .data_binding      = &camera.purkinje_range_stops,
              .data_type         = ELEMENT_SLIDER_DATA_TYPE_FLOAT,
              .min               = -4.0f,
              .max               = 4.0f,
              .change_rate       = 2.0f,
              .value_string_func = _window_entity_properties_slider_value_string_func_stops,
            });
    update_data |= _window_entity_properties_add_slider(
      data, "Rod-L/M Coupling", &camera.purkinje_rod_lm_coupling, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 0.5f);
    update_data |= _window_entity_properties_add_slider(
      data, "Rod-S Coupling", &camera.purkinje_rod_s_coupling, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 0.5f);
  }

  update_data |= _window_entity_properties_add_checkbox(data, "Dithering", &camera.dithering);

  if (update_data) {
    camera.lens_template         = (LuminaryLensTemplate) lens_template;
    camera.tonemap               = (LuminaryToneMap) tonemap;
    camera.glow_mode             = (LuminaryGlowMode) glow_mode;
    camera.aperture_shape        = (LuminaryApertureShape) aperture_shape;
    camera.sensor.response_model = (LuminarySensorResponseModel) response_model;

    LUM_FAILURE_HANDLE(luminary_host_set_camera(host, &camera));
  }

  LUM_FAILURE_HANDLE(luminary_host_release_scene_lock(host));
}

static void _window_entity_properties_ocean_action(Window* window, Display* display, LuminaryHost* host, const MouseState* mouse_state) {
  MD_CHECK_NULL_ARGUMENT(window);
  MD_CHECK_NULL_ARGUMENT(display);
  MD_CHECK_NULL_ARGUMENT(host);

  WindowEntityPropertiesPassingData data = {
    .window         = window,
    .display        = display,
    .mouse_state    = mouse_state,
    .keyboard_state = display->keyboard_state,
  };

  LUM_FAILURE_HANDLE(luminary_host_acquire_scene_lock(host, &data.write_access));

  data.write_access &= display->mouse_mode != DISPLAY_MOUSE_MODE_LOCK;

  LuminaryOcean ocean;
  LUM_FAILURE_HANDLE(luminary_host_get_ocean(host, &ocean));

  uint32_t water_type = (uint32_t) ocean.water_type;

  element_separator(window, mouse_state, (ElementSeparatorArgs) {.text = "Ocean", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

  bool update_data = false;

  update_data |= _window_entity_properties_add_checkbox(data, "Active", &ocean.active);

  if (ocean.active) {
    update_data |=
      _window_entity_properties_add_slider(data, "Height", &ocean.height, ELEMENT_SLIDER_DATA_TYPE_FLOAT, -FLT_MAX, FLT_MAX, 1.0f);
    update_data |=
      _window_entity_properties_add_slider(data, "Amplitude", &ocean.amplitude, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, 1.0f, 1.0f);
    update_data |=
      _window_entity_properties_add_slider(data, "Frequency", &ocean.frequency, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
    update_data |=
      _window_entity_properties_add_slider(data, "IOR", &ocean.refractive_index, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 1.0f, 3.0f, 1.0f);
    update_data |= _window_entity_properties_add_dropdown(
      data, "Jerlov Water Type", LUMINARY_JERLOV_WATER_TYPE_COUNT, (char**) luminary_strings_jerlov_water_type, &water_type);

    update_data |= _window_entity_properties_add_checkbox(data, "Caustics", &ocean.caustics_active);

    if (ocean.caustics_active) {
      update_data |= _window_entity_properties_add_slider(
        data, "Caustics RIS Samples", &ocean.caustics_ris_sample_count, ELEMENT_SLIDER_DATA_TYPE_UINT, 1.0f, 128.0f, 1.0f);
      update_data |= _window_entity_properties_add_slider(
        data, "Caustics Domain Scale", &ocean.caustics_domain_scale, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
    }

    update_data |= _window_entity_properties_add_checkbox(data, "Multiscattering", &ocean.multiscattering);
    update_data |= _window_entity_properties_add_checkbox(data, "Triangle Light Contribution", &ocean.triangle_light_contribution);
  }

  if (update_data) {
    ocean.water_type = (LuminaryJerlovWaterType) water_type;

    LUM_FAILURE_HANDLE(luminary_host_set_ocean(host, &ocean));
  }

  LUM_FAILURE_HANDLE(luminary_host_release_scene_lock(host));
}

static void _window_entity_properties_sky_action(Window* window, Display* display, LuminaryHost* host, const MouseState* mouse_state) {
  MD_CHECK_NULL_ARGUMENT(window);
  MD_CHECK_NULL_ARGUMENT(display);
  MD_CHECK_NULL_ARGUMENT(host);

  WindowEntityPropertiesPassingData data = {
    .window         = window,
    .display        = display,
    .mouse_state    = mouse_state,
    .keyboard_state = display->keyboard_state,
  };

  LUM_FAILURE_HANDLE(luminary_host_acquire_scene_lock(host, &data.write_access));

  data.write_access &= display->mouse_mode != DISPLAY_MOUSE_MODE_LOCK;

  LuminarySky sky;
  LUM_FAILURE_HANDLE(luminary_host_get_sky(host, &sky));

  uint32_t mode = (uint32_t) sky.mode;

  element_separator(window, mouse_state, (ElementSeparatorArgs) {.text = "Sky", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

  bool update_data = false;

  update_data |= _window_entity_properties_add_dropdown(data, "Mode", LUMINARY_SKY_MODE_COUNT, (char**) luminary_strings_sky_mode, &mode);

  switch ((LuminarySkyMode) mode) {
    case LUMINARY_SKY_MODE_HDRI:
      element_separator(
        window, mouse_state, (ElementSeparatorArgs) {.text = "HDRI Settings", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

      update_data |=
        _window_entity_properties_add_slider(data, "Resolution", &sky.hdri_dim, ELEMENT_SLIDER_DATA_TYPE_UINT, 1.0f, FLT_MAX, 1.0f);
      update_data |=
        _window_entity_properties_add_slider(data, "Sample Count", &sky.hdri_samples, ELEMENT_SLIDER_DATA_TYPE_UINT, 0, FLT_MAX, 1.0f);
      if (_window_entity_properties_add_button(data, "Build")) {
        LUM_FAILURE_HANDLE(luminary_host_request_sky_hdri_build(host));
      }
    case LUMINARY_SKY_MODE_DEFAULT:
    default:
      element_separator(
        window, mouse_state, (ElementSeparatorArgs) {.text = "General", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

      update_data |= _window_entity_properties_add_slider(
        data, "Geometry Offset", &sky.geometry_offset, ELEMENT_SLIDER_DATA_TYPE_VECTOR, -FLT_MAX, FLT_MAX, 1.0f);

      element_separator(
        window, mouse_state, (ElementSeparatorArgs) {.text = "Sun", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

      update_data |=
        _window_entity_properties_add_slider(data, "Azimuth", &sky.azimuth, ELEMENT_SLIDER_DATA_TYPE_FLOAT, -FLT_MAX, FLT_MAX, 1.0f);
      update_data |=
        _window_entity_properties_add_slider(data, "Altitude", &sky.altitude, ELEMENT_SLIDER_DATA_TYPE_FLOAT, -FLT_MAX, FLT_MAX, 1.0f);
      update_data |=
        _window_entity_properties_add_slider(data, "Intensity", &sky.sun_strength, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);

      element_separator(
        window, mouse_state, (ElementSeparatorArgs) {.text = "Moon", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

      update_data |=
        _window_entity_properties_add_slider(data, "Azimuth", &sky.moon_azimuth, ELEMENT_SLIDER_DATA_TYPE_FLOAT, -FLT_MAX, FLT_MAX, 1.0f);
      update_data |=
        _window_entity_properties_add_slider(data, "Altitude", &sky.moon_altitude, ELEMENT_SLIDER_DATA_TYPE_FLOAT, -FLT_MAX, FLT_MAX, 1.0f);
      update_data |= _window_entity_properties_add_slider(
        data, "Texture Offset", &sky.moon_tex_offset, ELEMENT_SLIDER_DATA_TYPE_FLOAT, -FLT_MAX, FLT_MAX, 1.0f);

      element_separator(
        window, mouse_state, (ElementSeparatorArgs) {.text = "Stars", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

      update_data |=
        _window_entity_properties_add_slider(data, "Seed", &sky.stars_seed, ELEMENT_SLIDER_DATA_TYPE_UINT, 0.0f, FLT_MAX, 1.0f);
      update_data |=
        _window_entity_properties_add_slider(data, "Count", &sky.stars_count, ELEMENT_SLIDER_DATA_TYPE_UINT, 0.0f, FLT_MAX, 1.0f);
      update_data |=
        _window_entity_properties_add_slider(data, "Intensity", &sky.stars_intensity, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);

      element_separator(
        window, mouse_state, (ElementSeparatorArgs) {.text = "Atmosphere", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

      update_data |=
        _window_entity_properties_add_slider(data, "Density", &sky.base_density, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);

      update_data |=
        _window_entity_properties_add_slider(data, "Num Steps", &sky.steps, ELEMENT_SLIDER_DATA_TYPE_UINT, 0.0f, FLT_MAX, 1.0f);

      update_data |= _window_entity_properties_add_slider(
        data, "Rayleigh Density", &sky.rayleigh_density, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
      update_data |= _window_entity_properties_add_slider(
        data, "Rayleigh Falloff", &sky.rayleigh_falloff, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);

      update_data |=
        _window_entity_properties_add_slider(data, "Mie Density", &sky.mie_density, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
      update_data |=
        _window_entity_properties_add_slider(data, "Mie Falloff", &sky.mie_falloff, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
      update_data |=
        _window_entity_properties_add_slider(data, "Mie Diameter", &sky.mie_diameter, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);

      update_data |= _window_entity_properties_add_checkbox(data, "Ozone Absorption", &sky.ozone_absorption);

      if (sky.ozone_absorption) {
        update_data |= _window_entity_properties_add_slider(
          data, "Ozone Density", &sky.ozone_density, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
        update_data |= _window_entity_properties_add_slider(
          data, "Ozone Layer Thickness", &sky.ozone_layer_thickness, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
      }

      update_data |= _window_entity_properties_add_slider(
        data, "Ground Visibility", &sky.ground_visibility, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
      update_data |= _window_entity_properties_add_slider(
        data, "Multiscattering Factor", &sky.multiscattering_factor, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);

      update_data |= _window_entity_properties_add_checkbox(data, "Aerial Perspective", &sky.aerial_perspective);
      break;
    case LUMINARY_SKY_MODE_CONSTANT_COLOR:
      update_data |=
        _window_entity_properties_add_slider(data, "Color", &sky.constant_color, ELEMENT_SLIDER_DATA_TYPE_RGB, 0.0f, FLT_MAX, 1.0f);
      break;
  }

  if (update_data) {
    sky.mode = (LuminarySkyMode) mode;

    LUM_FAILURE_HANDLE(luminary_host_set_sky(host, &sky));
  }

  LUM_FAILURE_HANDLE(luminary_host_release_scene_lock(host));
}

static bool _window_entity_properties_cloud_layer_action(
  Window* window, Display* display, LuminaryHost* host, LuminaryCloudLayer* layer, const MouseState* mouse_state) {
  MD_CHECK_NULL_ARGUMENT(window);
  MD_CHECK_NULL_ARGUMENT(display);
  MD_CHECK_NULL_ARGUMENT(host);
  MD_CHECK_NULL_ARGUMENT(layer);

  bool write_access;
  LUM_FAILURE_HANDLE(luminary_host_acquire_scene_lock(host, &write_access));

  write_access &= display->mouse_mode != DISPLAY_MOUSE_MODE_LOCK;

  WindowEntityPropertiesPassingData data = {
    .window         = window,
    .display        = display,
    .mouse_state    = mouse_state,
    .keyboard_state = display->keyboard_state,
    .write_access   = write_access,
  };

  bool update_data = false;

  update_data |= _window_entity_properties_add_checkbox(data, "Layer Active", &layer->active);

  if (layer->active) {
    update_data |=
      _window_entity_properties_add_slider(data, "Height Max", &layer->height_max, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
    update_data |=
      _window_entity_properties_add_slider(data, "Height Min", &layer->height_min, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
    update_data |=
      _window_entity_properties_add_slider(data, "Coverage", &layer->coverage, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
    update_data |=
      _window_entity_properties_add_slider(data, "Coverage Min", &layer->coverage_min, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
    update_data |= _window_entity_properties_add_slider(data, "Type", &layer->type, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
    update_data |=
      _window_entity_properties_add_slider(data, "Type Min", &layer->type_min, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
    update_data |=
      _window_entity_properties_add_slider(data, "Wind Speed", &layer->wind_speed, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
    update_data |=
      _window_entity_properties_add_slider(data, "Wind Angle", &layer->wind_angle, ELEMENT_SLIDER_DATA_TYPE_FLOAT, -FLT_MAX, FLT_MAX, 1.0f);
  }

  return update_data;
}

static void _window_entity_properties_cloud_action(Window* window, Display* display, LuminaryHost* host, const MouseState* mouse_state) {
  MD_CHECK_NULL_ARGUMENT(window);
  MD_CHECK_NULL_ARGUMENT(display);
  MD_CHECK_NULL_ARGUMENT(host);

  WindowEntityPropertiesPassingData data = {
    .window         = window,
    .display        = display,
    .mouse_state    = mouse_state,
    .keyboard_state = display->keyboard_state,
  };

  LUM_FAILURE_HANDLE(luminary_host_acquire_scene_lock(host, &data.write_access));

  data.write_access &= display->mouse_mode != DISPLAY_MOUSE_MODE_LOCK;

  LuminaryCloud cloud;
  LUM_FAILURE_HANDLE(luminary_host_get_cloud(host, &cloud));

  element_separator(
    window, mouse_state, (ElementSeparatorArgs) {.text = "Procedural Clouds", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

  bool update_data = false;

  update_data |= _window_entity_properties_add_checkbox(data, "Active", &cloud.active);

  if (cloud.active) {
    update_data |=
      _window_entity_properties_add_slider(data, "Iterations", &cloud.steps, ELEMENT_SLIDER_DATA_TYPE_UINT, 1.0f, 512.0f, 1.0f);
    update_data |= _window_entity_properties_add_slider(
      data, "Shadow Iterations", &cloud.shadow_steps, ELEMENT_SLIDER_DATA_TYPE_UINT, 1.0f, 512.0f, 1.0f);
    update_data |=
      _window_entity_properties_add_slider(data, "Offset X", &cloud.offset_x, ELEMENT_SLIDER_DATA_TYPE_FLOAT, -FLT_MAX, FLT_MAX, 1.0f);
    update_data |=
      _window_entity_properties_add_slider(data, "Offset Z", &cloud.offset_z, ELEMENT_SLIDER_DATA_TYPE_FLOAT, -FLT_MAX, FLT_MAX, 1.0f);
    update_data |=
      _window_entity_properties_add_slider(data, "Density", &cloud.density, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
    update_data |= _window_entity_properties_add_slider(
      data, "Droplet Diameter", &cloud.droplet_diameter, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
    update_data |= _window_entity_properties_add_slider(
      data, "Shape Scale", &cloud.noise_shape_scale, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
    update_data |= _window_entity_properties_add_slider(
      data, "Detail Scale", &cloud.noise_detail_scale, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
    update_data |= _window_entity_properties_add_slider(
      data, "Weather Scale", &cloud.noise_weather_scale, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);

    element_separator(
      window, mouse_state, (ElementSeparatorArgs) {.text = "Top Layer", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});
    update_data |= _window_entity_properties_cloud_layer_action(window, display, host, &cloud.top, mouse_state);

    element_separator(
      window, mouse_state, (ElementSeparatorArgs) {.text = "Mid Layer", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});
    update_data |= _window_entity_properties_cloud_layer_action(window, display, host, &cloud.mid, mouse_state);

    element_separator(
      window, mouse_state, (ElementSeparatorArgs) {.text = "Bottom Layer", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});
    update_data |= _window_entity_properties_cloud_layer_action(window, display, host, &cloud.low, mouse_state);
  }

  if (update_data) {
    LUM_FAILURE_HANDLE(luminary_host_set_cloud(host, &cloud));
  }

  LUM_FAILURE_HANDLE(luminary_host_release_scene_lock(host));
}

static void _window_entity_properties_fog_action(Window* window, Display* display, LuminaryHost* host, const MouseState* mouse_state) {
  MD_CHECK_NULL_ARGUMENT(window);
  MD_CHECK_NULL_ARGUMENT(display);
  MD_CHECK_NULL_ARGUMENT(host);

  bool write_access;
  LUM_FAILURE_HANDLE(luminary_host_acquire_scene_lock(host, &write_access));

  write_access &= display->mouse_mode != DISPLAY_MOUSE_MODE_LOCK;

  WindowEntityPropertiesPassingData data = {
    .window         = window,
    .display        = display,
    .mouse_state    = mouse_state,
    .keyboard_state = display->keyboard_state,
    .write_access   = write_access,
  };

  LuminaryFog fog;
  LUM_FAILURE_HANDLE(luminary_host_get_fog(host, &fog));

  element_separator(window, mouse_state, (ElementSeparatorArgs) {.text = "Fog", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

  bool update_data = false;

  update_data |= _window_entity_properties_add_checkbox(data, "Active", &fog.active);

  if (fog.active) {
    update_data |= _window_entity_properties_add_slider(data, "Density", &fog.density, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
    update_data |=
      _window_entity_properties_add_slider(data, "Height", &fog.height, ELEMENT_SLIDER_DATA_TYPE_FLOAT, -FLT_MAX, FLT_MAX, 1.0f);
    update_data |= _window_entity_properties_add_slider(data, "Distance", &fog.dist, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
    update_data |= _window_entity_properties_add_slider(
      data, "Droplet Diameter", &fog.droplet_diameter, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
  }

  if (update_data) {
    LUM_FAILURE_HANDLE(luminary_host_set_fog(host, &fog));
  }

  LUM_FAILURE_HANDLE(luminary_host_release_scene_lock(host));
}

static void _window_entity_properties_particles_action(
  Window* window, Display* display, LuminaryHost* host, const MouseState* mouse_state) {
  MD_CHECK_NULL_ARGUMENT(window);
  MD_CHECK_NULL_ARGUMENT(display);
  MD_CHECK_NULL_ARGUMENT(host);

  WindowEntityPropertiesPassingData data = {
    .window         = window,
    .display        = display,
    .mouse_state    = mouse_state,
    .keyboard_state = display->keyboard_state,
  };

  LUM_FAILURE_HANDLE(luminary_host_acquire_scene_lock(host, &data.write_access));

  data.write_access &= display->mouse_mode != DISPLAY_MOUSE_MODE_LOCK;

  LuminaryParticles particles;
  LUM_FAILURE_HANDLE(luminary_host_get_particles(host, &particles));

  element_separator(
    window, mouse_state, (ElementSeparatorArgs) {.text = "Procedural Particles", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

  bool update_data = false;

  update_data |= _window_entity_properties_add_checkbox(data, "Active", &particles.active);

  if (particles.active) {
    uint32_t particle_type = (uint32_t) particles.type;

    update_data |= _window_entity_properties_add_dropdown(
      data, "Type", LUMINARY_PARTICLE_TYPE_COUNT, (char**) luminary_strings_particle_type, &particle_type);
    update_data |=
      _window_entity_properties_add_slider(data, "Count", &particles.count, ELEMENT_SLIDER_DATA_TYPE_UINT, 0.0f, 32767.0f, 1.0f);
    update_data |= _window_entity_properties_add_slider(data, "Seed", &particles.seed, ELEMENT_SLIDER_DATA_TYPE_UINT, 0.0f, FLT_MAX, 1.0f);
    update_data |= _window_entity_properties_add_slider(
      data, "Fall Speed (m/s)", &particles.fall_speed, ELEMENT_SLIDER_DATA_TYPE_FLOAT, -FLT_MAX, FLT_MAX, 1.0f);
    update_data |= _window_entity_properties_add_slider(
      data, "Wind Speed (m/s)", &particles.wind_speed, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
    update_data |= _window_entity_properties_add_slider(
      data, "Wind Direction (rad)", &particles.wind_direction, ELEMENT_SLIDER_DATA_TYPE_FLOAT, -FLT_MAX, FLT_MAX, 1.0f);
    update_data |= _window_entity_properties_add_slider(
      data, "Phase Diameter (um)", &particles.phase_diameter, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
    update_data |= _window_entity_properties_add_slider(
      data, "Tile Size (m)", &particles.tile_size, ELEMENT_SLIDER_DATA_TYPE_FLOAT, FLT_EPSILON, FLT_MAX, 1.0f);
    update_data |=
      _window_entity_properties_add_slider(data, "Diameter (mm)", &particles.diameter, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);
    update_data |= _window_entity_properties_add_slider(
      data, "Diameter Variation (mm)", &particles.diameter_variation, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, FLT_MAX, 1.0f);

    if (update_data) {
      particles.type = (LuminaryParticleType) particle_type;
    }
  }

  if (update_data) {
    LUM_FAILURE_HANDLE(luminary_host_set_particles(host, &particles));
  }

  LUM_FAILURE_HANDLE(luminary_host_release_scene_lock(host));
}

#define MATERIAL_PROPERTIES_PREVIEW_SIZE 128
#define MATERIAL_PROPERTIES_TEXTURE_PREVIEW_SIZE 44

static void _window_entity_properties_add_texture_preview(
  WindowEntityPropertiesPassingData data, LuminaryHost* host, const char* text, uint16_t tex_id) {
  const uint32_t* pixels = NULL;
  uint32_t tex_w         = 0;
  uint32_t tex_h         = 0;
  LUM_FAILURE_HANDLE(luminary_host_get_texture_preview(host, tex_id, &pixels, &tex_w, &tex_h));

  window_push_section(data.window, MATERIAL_PROPERTIES_TEXTURE_PREVIEW_SIZE + 4, 0);
  {
    element_text(
      data.window, data.display, data.mouse_state,
      (ElementTextArgs) {
        .color        = 0xFFFFFFFF,
        .size         = (ElementSize) {.rel_width = 0.4f, .rel_height = 1.0f},
        .text         = text,
        .center_x     = false,
        .center_y     = true,
        .highlighting = false,
        .cache_text   = true,
        .auto_size    = false,
        .is_clickable = false,
      });

    if (pixels != NULL && tex_w > 0 && tex_h > 0) {
      element_texture_preview(
        data.window, data.mouse_state,
        (ElementTexturePreviewArgs) {
          .size   = (ElementSize) {.width = MATERIAL_PROPERTIES_TEXTURE_PREVIEW_SIZE, .height = MATERIAL_PROPERTIES_TEXTURE_PREVIEW_SIZE},
          .pixels = pixels,
          .src_width   = tex_w,
          .src_height  = tex_h,
          .draw_border = true,
          .alpha_blend = false,
        });
    }
    else {
      element_text(
        data.window, data.display, data.mouse_state,
        (ElementTextArgs) {
          .color            = MD_COLOR_GRAY,
          .size             = (ElementSize) {.rel_width = 0.6f, .rel_height = 1.0f},
          .text             = "Loading...",
          .center_x         = false,
          .center_y         = true,
          .highlighting     = false,
          .cache_text       = true,
          .auto_size        = false,
          .is_clickable     = false,
          .use_custom_color = true,
        });
    }
  }
  window_pop_section(data.window);
}

struct MaterialPropertiesPreviewState {
  bool initialized;
  uint16_t material_id;
  LuminaryMaterial material_snapshot;
  bool has_image;
  bool in_flight;
  LuminaryPromise* promise;
  uint32_t pixels[MATERIAL_PROPERTIES_PREVIEW_SIZE * MATERIAL_PROPERTIES_PREVIEW_SIZE];
} typedef MaterialPropertiesPreviewState;

static MaterialPropertiesPreviewState g_material_properties_preview;

static void _window_entity_properties_material_action(Window* window, Display* display, LuminaryHost* host, const MouseState* mouse_state) {
  MD_CHECK_NULL_ARGUMENT(window);
  MD_CHECK_NULL_ARGUMENT(display);
  MD_CHECK_NULL_ARGUMENT(host);

  element_separator(
    window, mouse_state, (ElementSeparatorArgs) {.text = "Material", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

  const bool material_is_selected = display->select_pixel_data.pixel_query_is_valid && display->select_pixel_data.material_id != 0xFFFF;

  if (!material_is_selected) {
    element_text(
      window, display, mouse_state,
      (ElementTextArgs) {
        .color        = 0xFFFFFFFF,
        .size         = (ElementSize) {.rel_width = 1.0f, .height = 24},
        .text         = "No material is selected.",
        .center_x     = true,
        .center_y     = true,
        .highlighting = false,
        .cache_text   = true,
        .auto_size    = false,
        .is_clickable = false});

    return;
  }

  WindowEntityPropertiesPassingData data = {
    .window         = window,
    .display        = display,
    .mouse_state    = mouse_state,
    .keyboard_state = display->keyboard_state,
  };

  LUM_FAILURE_HANDLE(luminary_host_acquire_scene_lock(host, &data.write_access));

  data.write_access &= display->mouse_mode != DISPLAY_MOUSE_MODE_LOCK;

  LuminaryMaterial material;
  LUM_FAILURE_HANDLE(luminary_host_get_material(host, display->select_pixel_data.material_id, &material));

  const uint16_t selected_material_id = display->select_pixel_data.material_id;
  if (g_material_properties_preview.in_flight && g_material_properties_preview.promise != NULL) {
    bool completed = false;
    LUM_FAILURE_HANDLE(luminary_promise_try_await(g_material_properties_preview.promise, &completed));
    if (completed) {
      LUM_FAILURE_HANDLE(luminary_promise_release(&g_material_properties_preview.promise));
      g_material_properties_preview.in_flight = false;
      g_material_properties_preview.has_image = true;
    }
  }

  const bool preview_needs_update = (g_material_properties_preview.initialized == false)
                                    || (g_material_properties_preview.material_id != selected_material_id)
                                    || (memcmp(&g_material_properties_preview.material_snapshot, &material, sizeof(LuminaryMaterial)) != 0);

  if (preview_needs_update && g_material_properties_preview.in_flight == false) {
    if (g_material_properties_preview.material_id != selected_material_id) {
      g_material_properties_preview.has_image = false;
    }
    g_material_properties_preview.initialized       = true;
    g_material_properties_preview.material_id       = selected_material_id;
    g_material_properties_preview.material_snapshot = material;

    const LuminaryResult res = luminary_host_request_material_preview(
      host, selected_material_id, MATERIAL_PROPERTIES_PREVIEW_SIZE, MATERIAL_PROPERTIES_PREVIEW_SIZE, g_material_properties_preview.pixels,
      &g_material_properties_preview.promise);
    if (res == LUMINARY_SUCCESS) {
      g_material_properties_preview.in_flight = true;
    }
  }

  window_push_section(window, MATERIAL_PROPERTIES_PREVIEW_SIZE, 0);
  {
    WindowContext* preview_context = window->context_stack + window->context_stack_ptr;

    if (g_material_properties_preview.has_image) {
      if (preview_context->width > MATERIAL_PROPERTIES_PREVIEW_SIZE) {
        window_margin(window, (preview_context->width - MATERIAL_PROPERTIES_PREVIEW_SIZE) >> 1);
      }

      element_texture_preview(
        window, mouse_state,
        (ElementTexturePreviewArgs) {
          .size        = (ElementSize) {.width = MATERIAL_PROPERTIES_PREVIEW_SIZE, .height = MATERIAL_PROPERTIES_PREVIEW_SIZE},
          .pixels      = g_material_properties_preview.pixels,
          .src_width   = MATERIAL_PROPERTIES_PREVIEW_SIZE,
          .src_height  = MATERIAL_PROPERTIES_PREVIEW_SIZE,
          .draw_border = false,
          .alpha_blend = true,
        });
    }
  }
  window_pop_section(window);

  window_margin(window, 8);

  uint32_t base_substrate = (uint32_t) material.base_substrate;

  bool update_data = false;

  update_data |= _window_entity_properties_add_dropdown(
    data, "Base Substrate", LUMINARY_MATERIAL_BASE_SUBSTRATE_COUNT, (char**) luminary_strings_material_base_substrate, &base_substrate);

  if (material.albedo_tex == 0xFFFF) {
    update_data |= _window_entity_properties_add_slider(data, "Albedo", &material.albedo, ELEMENT_SLIDER_DATA_TYPE_RGB, 0.0f, 1.0f, 1.0f);
    update_data |=
      _window_entity_properties_add_slider(data, "Opacity", &material.opacity, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, 1.0f, 1.0f);
  }
  else {
    _window_entity_properties_add_texture_preview(data, host, "Albedo", material.albedo_tex);
  }

  update_data |= _window_entity_properties_add_checkbox(data, "Emission Active", &material.emission_active);

  if (material.emission_active) {
    if (material.luminance_tex != 0xFFFF) {
      _window_entity_properties_add_texture_preview(data, host, "Emission", material.luminance_tex);
      update_data |= _window_entity_properties_add_slider(
        data, "Emission Scale", &material.emission_scale, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, 1023.0f, 1.0f);
    }
    else {
      update_data |=
        _window_entity_properties_add_slider(data, "Emission", &material.emission, ELEMENT_SLIDER_DATA_TYPE_RGB, 0.0f, 1023.0f, 1.0f);
    }

    update_data |= _window_entity_properties_add_checkbox(data, "Bidirectional Emission", &material.bidirectional_emission);
  }

  if (material.roughness_tex == 0xFFFF) {
    update_data |=
      _window_entity_properties_add_slider(data, "Roughness", &material.roughness, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, 1.0f, 1.0f);
  }
  else {
    _window_entity_properties_add_texture_preview(data, host, "Roughness", material.roughness_tex);
  }

  if ((LuminaryMaterialBaseSubstrate) base_substrate == LUMINARY_MATERIAL_BASE_SUBSTRATE_OPAQUE) {
    if (material.metallic_tex == 0xFFFF) {
      update_data |= _window_entity_properties_add_checkbox(data, "Metallic", &material.metallic);
    }
    else {
      _window_entity_properties_add_texture_preview(data, host, "Metallic", material.metallic_tex);
    }
    if (material.metallic == false) {
      update_data |= _window_entity_properties_add_slider(
        data, "Reflection Color", &material.reflection_color, ELEMENT_SLIDER_DATA_TYPE_RGB, 0.0f, 1.0f, 1.0f);
    }
  }

  update_data |= _window_entity_properties_add_slider(
    data, "Roughness Clamp", &material.roughness_clamp, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 0.0f, 1.0f, 1.0f);

  if (((LuminaryMaterialBaseSubstrate) base_substrate == LUMINARY_MATERIAL_BASE_SUBSTRATE_TRANSLUCENT) || (material.metallic == false)) {
    update_data |=
      _window_entity_properties_add_slider(data, "IOR", &material.refraction_index, ELEMENT_SLIDER_DATA_TYPE_FLOAT, 1.0f, 3.0f, 1.0f);
  }

  if (material.normal_tex != 0xFFFF) {
    _window_entity_properties_add_texture_preview(data, host, "Normal", material.normal_tex);
    update_data |= _window_entity_properties_add_checkbox(data, "Compressed Normal Map", &material.normal_map_is_compressed);
  }

  update_data |= _window_entity_properties_add_checkbox(data, "Colored Transparency", &material.colored_transparency);
  update_data |= _window_entity_properties_add_checkbox(data, "Roughness as Smoothness", &material.roughness_as_smoothness);

  if (update_data) {
    material.base_substrate = (LuminaryMaterialBaseSubstrate) base_substrate;

    LUM_FAILURE_HANDLE(luminary_host_set_material(host, display->select_pixel_data.material_id, &material));
  }

  LUM_FAILURE_HANDLE(luminary_host_release_scene_lock(host));

  return;
}

static void _window_entity_properties_instance_action(Window* window, Display* display, LuminaryHost* host, const MouseState* mouse_state) {
  MD_CHECK_NULL_ARGUMENT(window);
  MD_CHECK_NULL_ARGUMENT(display);
  MD_CHECK_NULL_ARGUMENT(host);

  element_separator(
    window, mouse_state, (ElementSeparatorArgs) {.text = "Instance", .size = (ElementSize) {.rel_width = 1.0f, .height = 32}});

  const bool instance_is_selected = display->select_pixel_data.pixel_query_is_valid && display->select_pixel_data.instance_id != 0xFFFFFFFF;

  if (!instance_is_selected) {
    element_text(
      window, display, mouse_state,
      (ElementTextArgs) {
        .color        = 0xFFFFFFFF,
        .size         = (ElementSize) {.rel_width = 1.0f, .height = 24},
        .text         = "No instance is selected.",
        .center_x     = true,
        .center_y     = true,
        .highlighting = false,
        .cache_text   = true,
        .auto_size    = false,
        .is_clickable = false});

    return;
  }

  WindowEntityPropertiesPassingData data = {
    .window         = window,
    .display        = display,
    .mouse_state    = mouse_state,
    .keyboard_state = display->keyboard_state,
  };

  LUM_FAILURE_HANDLE(luminary_host_acquire_scene_lock(host, &data.write_access));

  data.write_access &= display->mouse_mode != DISPLAY_MOUSE_MODE_LOCK;

  LuminaryInstance instance;
  LUM_FAILURE_HANDLE(luminary_host_get_instance(host, display->select_pixel_data.instance_id, &instance));

  static const char* const gizmo_mode_names[TRANSFORM_GIZMO_MODE_COUNT] = {
    [TRANSFORM_GIZMO_MODE_TRANSLATE] = "Translate (G)",
    [TRANSFORM_GIZMO_MODE_ROTATE]    = "Rotate (R)",
    [TRANSFORM_GIZMO_MODE_SCALE]     = "Scale (S)",
  };

  bool prev_write_access = data.write_access;
  data.write_access      = true;
  uint32_t gizmo_mode    = (uint32_t) display->transform_gizmo->mode;
  if (_window_entity_properties_add_dropdown(data, "Gizmo Mode", TRANSFORM_GIZMO_MODE_COUNT, (char**) gizmo_mode_names, &gizmo_mode)) {
    transform_gizmo_set_mode(display->transform_gizmo, (TransformGizmoMode) gizmo_mode);
  }
  data.write_access = prev_write_access;

  bool update_data = false;

  update_data |=
    _window_entity_properties_add_slider(data, "Position", &instance.position, ELEMENT_SLIDER_DATA_TYPE_VECTOR, -FLT_MAX, FLT_MAX, 1.0f);
  update_data |=
    _window_entity_properties_add_slider(data, "Rotation", &instance.rotation, ELEMENT_SLIDER_DATA_TYPE_VECTOR, -FLT_MAX, FLT_MAX, 1.0f);
  update_data |=
    _window_entity_properties_add_slider(data, "Scale", &instance.scale, ELEMENT_SLIDER_DATA_TYPE_VECTOR, -FLT_MAX, FLT_MAX, 1.0f);

  if (update_data) {
    LUM_FAILURE_HANDLE(luminary_host_set_instance(host, display->select_pixel_data.instance_id, &instance));
  }

  LUM_FAILURE_HANDLE(luminary_host_release_scene_lock(host));

  return;
}

static void (*const action_funcs[WINDOW_ENTITY_PROPERTIES_TYPE_COUNT])(
  Window* window, Display* display, LuminaryHost* host, const MouseState* mouse_state) = {
  [WINDOW_ENTITY_PROPERTIES_TYPE_GLOBAL]    = _window_entity_properties_global_action,
  [WINDOW_ENTITY_PROPERTIES_TYPE_SETTINGS]  = _window_entity_properties_renderer_settings_action,
  [WINDOW_ENTITY_PROPERTIES_TYPE_CAMERA]    = _window_entity_properties_camera_action,
  [WINDOW_ENTITY_PROPERTIES_TYPE_OCEAN]     = _window_entity_properties_ocean_action,
  [WINDOW_ENTITY_PROPERTIES_TYPE_SKY]       = _window_entity_properties_sky_action,
  [WINDOW_ENTITY_PROPERTIES_TYPE_CLOUD]     = _window_entity_properties_cloud_action,
  [WINDOW_ENTITY_PROPERTIES_TYPE_FOG]       = _window_entity_properties_fog_action,
  [WINDOW_ENTITY_PROPERTIES_TYPE_PARTICLES] = _window_entity_properties_particles_action,
  [WINDOW_ENTITY_PROPERTIES_TYPE_MATERIAL]  = _window_entity_properties_material_action,
  [WINDOW_ENTITY_PROPERTIES_TYPE_INSTANCE]  = _window_entity_properties_instance_action};

void window_entity_properties_create(Window** window, WindowEntityPropertiesType type) {
  MD_CHECK_NULL_ARGUMENT(window);

  if (type >= WINDOW_ENTITY_PROPERTIES_TYPE_COUNT) {
    crash_message("Invalid entity properties window type was passed.");
  }

  window_create(window);

  (*window)->type            = WINDOW_TYPE_ENTITY_PROPERTIES;
  (*window)->visibility_mask = WINDOW_VISIBILITY_UTILITIES;
  (*window)->x               = 128 + (((uint32_t) type) * 64);
  (*window)->y               = 128 + (((uint32_t) type) * 64);
  (*window)->width           = 512;
  (*window)->height          = 512;
  (*window)->padding         = 8;
  (*window)->is_horizontal   = false;
  (*window)->is_visible      = false;
  (*window)->is_movable      = true;
  (*window)->background      = true;
  (*window)->auto_size       = true;
  (*window)->action_func     = action_funcs[type];
  (*window)->fixed_depth     = false;

  window_create_subwindow(*window);

  window_allocate_memory(*window);
}

void window_entity_properties_release_previews(void) {
  if (g_material_properties_preview.promise != NULL) {
    LUM_FAILURE_HANDLE(luminary_promise_await(g_material_properties_preview.promise));
    LUM_FAILURE_HANDLE(luminary_promise_release(&g_material_properties_preview.promise));
  }
  g_material_properties_preview.initialized = false;
  g_material_properties_preview.has_image   = false;
  g_material_properties_preview.in_flight   = false;
}
