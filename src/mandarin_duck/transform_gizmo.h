#ifndef MANDARIN_DUCK_TRANSFORM_GIZMO_H
#define MANDARIN_DUCK_TRANSFORM_GIZMO_H

#include "utils.h"

struct Display;
typedef struct Display Display;

enum TransformGizmoMode {
  TRANSFORM_GIZMO_MODE_TRANSLATE,
  TRANSFORM_GIZMO_MODE_ROTATE,
  TRANSFORM_GIZMO_MODE_SCALE,
  TRANSFORM_GIZMO_MODE_COUNT
} typedef TransformGizmoMode;

enum TransformGizmoAxis {
  TRANSFORM_GIZMO_AXIS_NONE,
  TRANSFORM_GIZMO_AXIS_X,
  TRANSFORM_GIZMO_AXIS_Y,
  TRANSFORM_GIZMO_AXIS_Z,
  TRANSFORM_GIZMO_AXIS_ALL
} typedef TransformGizmoAxis;

struct TransformGizmo {
  TransformGizmoMode mode;
  TransformGizmoAxis hovered_axis;
  TransformGizmoAxis active_axis;
  bool is_dragging;
  bool is_hovered;

  uint32_t drag_instance_id;
  LuminaryInstance drag_start_instance;
  LuminaryVec3 drag_start_world_center;
  LuminaryVec3 drag_start_local_center;
  LuminaryVec3 drag_axis_dir;
  float drag_start_mouse_x;
  float drag_start_mouse_y;
  float drag_start_axis_t;
  float drag_start_angle;
  float drag_gizmo_size;
} typedef TransformGizmo;

void transform_gizmo_create(TransformGizmo** gizmo);
void transform_gizmo_destroy(TransformGizmo** gizmo);

void transform_gizmo_set_mode(TransformGizmo* gizmo, TransformGizmoMode mode);

/* Returns true if the gizmo consumed mouse input (hover or drag). */
bool transform_gizmo_handle_inputs(TransformGizmo* gizmo, Display* display, LuminaryHost* host, bool block_interaction);

void transform_gizmo_render(TransformGizmo* gizmo, Display* display, LuminaryHost* host);

#endif /* MANDARIN_DUCK_TRANSFORM_GIZMO_H */
