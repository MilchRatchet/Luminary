#include "transform_gizmo.h"

#include <float.h>
#include <math.h>
#include <string.h>

#include "display.h"

#define GIZMO_SCREEN_RADIUS_PX 86.0f
#define GIZMO_HIT_THRESHOLD_PX 11.0f
#define GIZMO_CENTER_HANDLE_RADIUS_PX 8.0f
#define GIZMO_SHAFT_THICKNESS_PX 2.6f
#define GIZMO_RING_THICKNESS_PX 2.4f
#define GIZMO_ARROW_LENGTH_PX 16.0f
#define GIZMO_ARROW_HALF_WIDTH_PX 6.0f
#define GIZMO_SCALE_BOX_HALF_PX 5.5f
#define GIZMO_RING_SEGMENTS 48
#define GIZMO_PI 3.14159265358979323846f

#define GIZMO_COLOR_X 0xFFE84A5F
#define GIZMO_COLOR_Y 0xFF66D16E
#define GIZMO_COLOR_Z 0xFF4C9AFF
#define GIZMO_COLOR_ALL 0xFFE6E6E6
#define GIZMO_COLOR_HIGHLIGHT 0xFFFFE066
#define GIZMO_COLOR_CENTER_FILL 0xFF202530

struct GizmoQuat {
  float x;
  float y;
  float z;
  float w;
} typedef GizmoQuat;

struct GizmoVec2 {
  float x;
  float y;
} typedef GizmoVec2;

struct GizmoCamera {
  LuminaryVec3 pos;
  GizmoQuat rot;
  GizmoQuat rot_inv;
  float focal_x;
  float focal_y;
  float image_width;
  float image_height;
  float zoom_scale;
  float offset_x;
  float offset_y;
} typedef GizmoCamera;

////////////////////////////////////////////////////////////////////
// Math helpers (matching Luminary's host_math.c & optix_bvh.c)
////////////////////////////////////////////////////////////////////

static inline LuminaryVec3 _gizmo_vec3_add(LuminaryVec3 a, LuminaryVec3 b) {
  return (LuminaryVec3) {.x = a.x + b.x, .y = a.y + b.y, .z = a.z + b.z};
}

static inline LuminaryVec3 _gizmo_vec3_sub(LuminaryVec3 a, LuminaryVec3 b) {
  return (LuminaryVec3) {.x = a.x - b.x, .y = a.y - b.y, .z = a.z - b.z};
}

static inline LuminaryVec3 _gizmo_vec3_scale(LuminaryVec3 v, float s) {
  return (LuminaryVec3) {.x = v.x * s, .y = v.y * s, .z = v.z * s};
}

static inline float _gizmo_vec3_dot(LuminaryVec3 a, LuminaryVec3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline LuminaryVec3 _gizmo_vec3_cross(LuminaryVec3 a, LuminaryVec3 b) {
  return (LuminaryVec3) {
    .x = a.y * b.z - a.z * b.y,
    .y = a.z * b.x - a.x * b.z,
    .z = a.x * b.y - a.y * b.x,
  };
}

static inline float _gizmo_vec3_length(LuminaryVec3 v) {
  return sqrtf(_gizmo_vec3_dot(v, v));
}

static inline LuminaryVec3 _gizmo_vec3_normalize(LuminaryVec3 v) {
  const float len = _gizmo_vec3_length(v);
  if (len <= 1e-8f)
    return (LuminaryVec3) {.x = 0.0f, .y = 0.0f, .z = 0.0f};
  return _gizmo_vec3_scale(v, 1.0f / len);
}

static inline GizmoQuat _gizmo_quat_conj(GizmoQuat q) {
  return (GizmoQuat) {.x = -q.x, .y = -q.y, .z = -q.z, .w = q.w};
}

static inline GizmoQuat _gizmo_quat_normalize(GizmoQuat q) {
  const float len = sqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  if (len <= 1e-8f)
    return (GizmoQuat) {.x = 0.0f, .y = 0.0f, .z = 0.0f, .w = 1.0f};
  const float inv = 1.0f / len;
  return (GizmoQuat) {.x = q.x * inv, .y = q.y * inv, .z = q.z * inv, .w = q.w * inv};
}

static inline GizmoQuat _gizmo_quat_mul(GizmoQuat a, GizmoQuat b) {
  return (GizmoQuat) {
    .x = a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    .y = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    .z = a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    .w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
  };
}

static GizmoQuat _gizmo_quat_from_axis_angle(LuminaryVec3 axis, float angle) {
  const float half = angle * 0.5f;
  const float s    = sinf(half);
  const float c    = cosf(half);
  return _gizmo_quat_normalize((GizmoQuat) {.x = axis.x * s, .y = axis.y * s, .z = axis.z * s, .w = c});
}

static GizmoQuat _gizmo_euler_to_quat(LuminaryVec3 rotation) {
  const float cr = cosf(rotation.x * 0.5f);
  const float sr = sinf(rotation.x * 0.5f);
  const float cp = cosf(rotation.y * 0.5f);
  const float sp = sinf(rotation.y * 0.5f);
  const float cy = cosf(rotation.z * 0.5f);
  const float sy = sinf(rotation.z * 0.5f);

  return (GizmoQuat) {
    .x = sr * cp * cy - cr * sp * sy,
    .y = cr * sp * cy + sr * cp * sy,
    .z = cr * cp * sy - sr * sp * cy,
    .w = cr * cp * cy + sr * sp * sy,
  };
}

static LuminaryVec3 _gizmo_quat_to_euler(GizmoQuat q) {
  q = _gizmo_quat_normalize(q);

  LuminaryVec3 angles;
  const float sinr_cosp = 2.0f * (q.w * q.x + q.y * q.z);
  const float cosr_cosp = 1.0f - 2.0f * (q.x * q.x + q.y * q.y);
  angles.x              = atan2f(sinr_cosp, cosr_cosp);

  const float sp_term = 2.0f * (q.w * q.y - q.x * q.z);
  const float sinp    = sqrtf(fmaxf(0.0f, 1.0f + sp_term));
  const float cosp    = sqrtf(fmaxf(0.0f, 1.0f - sp_term));
  angles.y            = 2.0f * atan2f(sinp, cosp) - GIZMO_PI * 0.5f;

  const float siny_cosp = 2.0f * (q.w * q.z + q.x * q.y);
  const float cosy_cosp = 1.0f - 2.0f * (q.y * q.y + q.z * q.z);
  angles.z              = atan2f(siny_cosp, cosy_cosp);

  return angles;
}

static LuminaryVec3 _gizmo_rotate_vec3(LuminaryVec3 v, GizmoQuat q) {
  const LuminaryVec3 u  = {.x = q.x, .y = q.y, .z = q.z};
  const float s         = q.w;
  const float dot_uv    = _gizmo_vec3_dot(u, v);
  const float dot_uu    = _gizmo_vec3_dot(u, u);
  const LuminaryVec3 cx = _gizmo_vec3_cross(u, v);

  return (LuminaryVec3) {
    .x = 2.0f * dot_uv * u.x + (s * s - dot_uu) * v.x + 2.0f * s * cx.x,
    .y = 2.0f * dot_uv * u.y + (s * s - dot_uu) * v.y + 2.0f * s * cx.y,
    .z = 2.0f * dot_uv * u.z + (s * s - dot_uu) * v.z + 2.0f * s * cx.z,
  };
}

/* Matches optix_bvh.c transform convention: world = R_inv(instance.rotation) * (scale * local) + position. */
static LuminaryVec3 _gizmo_instance_local_to_world(const LuminaryInstance* instance, LuminaryVec3 local_pt) {
  const LuminaryVec3 scaled = {
    .x = local_pt.x * instance->scale.x,
    .y = local_pt.y * instance->scale.y,
    .z = local_pt.z * instance->scale.z,
  };
  const GizmoQuat q_inv = _gizmo_quat_conj(_gizmo_euler_to_quat(instance->rotation));
  return _gizmo_vec3_add(_gizmo_rotate_vec3(scaled, q_inv), instance->position);
}

static LuminaryVec3 _gizmo_axis_unit_vec(TransformGizmoAxis axis) {
  switch (axis) {
    case TRANSFORM_GIZMO_AXIS_X:
      return (LuminaryVec3) {.x = 1.0f, .y = 0.0f, .z = 0.0f};
    case TRANSFORM_GIZMO_AXIS_Y:
      return (LuminaryVec3) {.x = 0.0f, .y = 1.0f, .z = 0.0f};
    case TRANSFORM_GIZMO_AXIS_Z:
      return (LuminaryVec3) {.x = 0.0f, .y = 0.0f, .z = 1.0f};
    default:
      return (LuminaryVec3) {.x = 0.0f, .y = 0.0f, .z = 0.0f};
  }
}

static LuminaryVec3 _gizmo_get_axis_direction(const LuminaryInstance* instance, TransformGizmoMode mode, TransformGizmoAxis axis) {
  const LuminaryVec3 unit = _gizmo_axis_unit_vec(axis);
  if (mode == TRANSFORM_GIZMO_MODE_SCALE) {
    /* Scale always operates along the instance's local axes. */
    const GizmoQuat q_inv = _gizmo_quat_conj(_gizmo_euler_to_quat(instance->rotation));
    return _gizmo_vec3_normalize(_gizmo_rotate_vec3(unit, q_inv));
  }
  return unit;
}

////////////////////////////////////////////////////////////////////
// Approximate pinhole camera projection matching Luminary
////////////////////////////////////////////////////////////////////

static float _gizmo_get_physical_focal_length_mm(LuminaryLensTemplate lens_template) {
  switch (lens_template) {
    case LUMINARY_LENS_TEMPLATE_PHYSICAL_A:
      return 50.0f;
    case LUMINARY_LENS_TEMPLATE_PHYSICAL_B:
      return 50.0f;
    case LUMINARY_LENS_TEMPLATE_PHYSICAL_C:
      return 20.0f;
    case LUMINARY_LENS_TEMPLATE_PHYSICAL_D:
      return 120.0f;
    case LUMINARY_LENS_TEMPLATE_PHYSICAL_E:
      return 100.0f;
    case LUMINARY_LENS_TEMPLATE_PHYSICAL_F:
      return 800.0f;
    case LUMINARY_LENS_TEMPLATE_PHYSICAL_G:
      return 50.0f;
    case LUMINARY_LENS_TEMPLATE_PHYSICAL_H:
      return 50.0f;
    case LUMINARY_LENS_TEMPLATE_PHYSICAL_I:
      return 50.0f;
    case LUMINARY_LENS_TEMPLATE_PHYSICAL_J:
      return 50.0f;
    case LUMINARY_LENS_TEMPLATE_PHYSICAL_K:
      return 35.0f;
    default:
      return 50.0f;
  }
}

static bool _gizmo_build_camera(const Display* display, LuminaryHost* host, GizmoCamera* out_cam) {
  LuminaryCamera camera;
  LuminaryRendererSettings settings;
  LUM_FAILURE_HANDLE(luminary_host_get_camera(host, &camera));
  LUM_FAILURE_HANDLE(luminary_host_get_settings(host, &settings));

  if (settings.width == 0 || settings.height == 0)
    return false;

  const float aspect_ratio =
    (camera.sensor.use_aspect_ratio_from_resolution) ? ((float) settings.width / (float) settings.height) : camera.sensor.aspect_ratio;
  if (aspect_ratio <= 0.0f || isfinite(aspect_ratio) == false)
    return false;

  float sensor_height;
  float sensor_distance;

  if (camera.lens_template == LUMINARY_LENS_TEMPLATE_THIN_LENS) {
    const float fov = fmaxf(0.01f, fminf(GIZMO_PI - 0.05f, camera.thin_lens.fov));
    sensor_distance = 1.0f;
    sensor_height   = 2.0f * tanf(fov * 0.5f) * sensor_distance;
  }
  else {
    sensor_distance = _gizmo_get_physical_focal_length_mm(camera.lens_template);
    sensor_height   = fmaxf(1e-4f, camera.sensor.diagonal_size) / sqrtf(aspect_ratio * aspect_ratio + 1.0f);
  }

  const float sensor_width = aspect_ratio * sensor_height;
  if (sensor_width <= 1e-6f || sensor_height <= 1e-6f)
    return false;

  out_cam->pos          = camera.pos;
  out_cam->rot          = _gizmo_euler_to_quat(camera.rotation);
  out_cam->rot_inv      = _gizmo_quat_conj(out_cam->rot);
  out_cam->focal_x      = sensor_distance / sensor_width;
  out_cam->focal_y      = sensor_distance / sensor_height;
  out_cam->image_width  = (float) settings.width;
  out_cam->image_height = (float) settings.height;

  const int32_t scale = display->zoom_handler->scale;
  out_cam->zoom_scale = (scale >= 0) ? (float) (1u << scale) : (1.0f / (float) (1u << -scale));
  out_cam->offset_x   = (float) display->zoom_handler->offset_x;
  out_cam->offset_y   = (float) display->zoom_handler->offset_y;

  return true;
}

static bool _gizmo_project(const GizmoCamera* cam, LuminaryVec3 world_pt, GizmoVec2* out_screen, float* out_depth) {
  const LuminaryVec3 rel = _gizmo_vec3_sub(world_pt, cam->pos);
  const LuminaryVec3 p   = _gizmo_rotate_vec3(rel, cam->rot_inv);
  const float depth      = -p.z;

  if (depth <= 1e-4f || isfinite(depth) == false)
    return false;

  const float u = 0.5f + (p.x / depth) * cam->focal_x;
  const float v = 0.5f - (p.y / depth) * cam->focal_y;

  const float img_x = u * cam->image_width;
  const float img_y = v * cam->image_height;

  out_screen->x = (img_x - cam->offset_x) * cam->zoom_scale;
  out_screen->y = (img_y - cam->offset_y) * cam->zoom_scale;
  if (out_depth != NULL)
    *out_depth = depth;

  return isfinite(out_screen->x) && isfinite(out_screen->y);
}

static void _gizmo_screen_to_ray(const GizmoCamera* cam, float screen_x, float screen_y, LuminaryVec3* out_origin, LuminaryVec3* out_dir) {
  const float img_x = (screen_x / cam->zoom_scale) + cam->offset_x;
  const float img_y = (screen_y / cam->zoom_scale) + cam->offset_y;

  const float u = img_x / cam->image_width;
  const float v = img_y / cam->image_height;

  const LuminaryVec3 local_dir = {
    .x = (u - 0.5f) / cam->focal_x,
    .y = (0.5f - v) / cam->focal_y,
    .z = -1.0f,
  };

  *out_origin = cam->pos;
  *out_dir    = _gizmo_vec3_normalize(_gizmo_rotate_vec3(local_dir, cam->rot));
}

static float _gizmo_compute_world_size(const GizmoCamera* cam, LuminaryVec3 world_center) {
  const LuminaryVec3 rel = _gizmo_vec3_sub(world_center, cam->pos);
  const LuminaryVec3 p   = _gizmo_rotate_vec3(rel, cam->rot_inv);
  const float depth      = fmaxf(-p.z, 0.05f);

  const float px_per_unit_y = (cam->image_height * cam->zoom_scale * cam->focal_y) / depth;
  if (px_per_unit_y <= 1e-4f)
    return 1.0f;

  return fmaxf(1e-3f, GIZMO_SCREEN_RADIUS_PX / px_per_unit_y);
}

static bool _gizmo_closest_param_on_axis(
  LuminaryVec3 ray_origin, LuminaryVec3 ray_dir, LuminaryVec3 axis_origin, LuminaryVec3 axis_dir, float* out_t) {
  const LuminaryVec3 w0 = _gizmo_vec3_sub(axis_origin, ray_origin);
  const float b         = _gizmo_vec3_dot(axis_dir, ray_dir);
  const float d         = _gizmo_vec3_dot(axis_dir, w0);
  const float e         = _gizmo_vec3_dot(ray_dir, w0);
  const float denom     = 1.0f - b * b;

  if (denom < 1e-4f)
    return false;

  *out_t = (b * e - d) / denom;
  return isfinite(*out_t);
}

static bool _gizmo_get_selected_instance(
  const Display* display, LuminaryHost* host, uint32_t* out_instance_id, LuminaryInstance* out_instance, LuminaryVec3* out_local_center,
  LuminaryVec3* out_world_center) {
  if (display->select_pixel_data.pixel_query_is_valid == false || display->select_pixel_data.instance_id == 0xFFFFFFFF)
    return false;

  const uint32_t instance_id = display->select_pixel_data.instance_id;

  uint32_t num_instances = 0;
  LUM_FAILURE_HANDLE(luminary_host_get_num_instances(host, &num_instances));
  if (instance_id >= num_instances)
    return false;

  LuminaryInstance instance;
  LUM_FAILURE_HANDLE(luminary_host_get_instance(host, instance_id, &instance));

  uint32_t num_meshes = 0;
  LUM_FAILURE_HANDLE(luminary_host_get_num_meshes(host, &num_meshes));
  if (instance.mesh_id >= num_meshes)
    return false;

  LuminaryMeshProperties props;
  LUM_FAILURE_HANDLE(luminary_host_get_mesh_properties(host, instance.mesh_id, &props));

  *out_instance_id  = instance_id;
  *out_instance     = instance;
  *out_local_center = props.center;
  *out_world_center = _gizmo_instance_local_to_world(&instance, props.center);
  return true;
}

////////////////////////////////////////////////////////////////////
// Screen-space hit testing
////////////////////////////////////////////////////////////////////

static float _gizmo_dist_point_to_segment(float px, float py, GizmoVec2 a, GizmoVec2 b) {
  const float abx  = b.x - a.x;
  const float aby  = b.y - a.y;
  const float len2 = abx * abx + aby * aby;
  if (len2 <= 1e-6f) {
    const float dx = px - a.x;
    const float dy = py - a.y;
    return sqrtf(dx * dx + dy * dy);
  }
  const float t  = fmaxf(0.0f, fminf(1.0f, ((px - a.x) * abx + (py - a.y) * aby) / len2));
  const float cx = a.x + abx * t;
  const float cy = a.y + aby * t;
  const float dx = px - cx;
  const float dy = py - cy;
  return sqrtf(dx * dx + dy * dy);
}

static void _gizmo_ring_basis(TransformGizmoAxis axis, LuminaryVec3* out_u, LuminaryVec3* out_v) {
  switch (axis) {
    case TRANSFORM_GIZMO_AXIS_X:
      *out_u = (LuminaryVec3) {.x = 0.0f, .y = 1.0f, .z = 0.0f};
      *out_v = (LuminaryVec3) {.x = 0.0f, .y = 0.0f, .z = 1.0f};
      break;
    case TRANSFORM_GIZMO_AXIS_Y:
      *out_u = (LuminaryVec3) {.x = 1.0f, .y = 0.0f, .z = 0.0f};
      *out_v = (LuminaryVec3) {.x = 0.0f, .y = 0.0f, .z = 1.0f};
      break;
    case TRANSFORM_GIZMO_AXIS_Z:
    default:
      *out_u = (LuminaryVec3) {.x = 1.0f, .y = 0.0f, .z = 0.0f};
      *out_v = (LuminaryVec3) {.x = 0.0f, .y = 1.0f, .z = 0.0f};
      break;
  }
}

static TransformGizmoAxis _gizmo_hit_test(
  const TransformGizmo* gizmo, const GizmoCamera* cam, const LuminaryInstance* instance, LuminaryVec3 center, float world_size,
  float mouse_x, float mouse_y) {
  GizmoVec2 center_2d;
  if (_gizmo_project(cam, center, &center_2d, NULL) == false)
    return TRANSFORM_GIZMO_AXIS_NONE;

  if (gizmo->mode == TRANSFORM_GIZMO_MODE_SCALE) {
    const float dx = mouse_x - center_2d.x;
    const float dy = mouse_y - center_2d.y;
    if (sqrtf(dx * dx + dy * dy) <= GIZMO_CENTER_HANDLE_RADIUS_PX + 4.0f)
      return TRANSFORM_GIZMO_AXIS_ALL;
  }

  float best_dist              = GIZMO_HIT_THRESHOLD_PX;
  TransformGizmoAxis best_axis = TRANSFORM_GIZMO_AXIS_NONE;

  const TransformGizmoAxis axes[3] = {TRANSFORM_GIZMO_AXIS_X, TRANSFORM_GIZMO_AXIS_Y, TRANSFORM_GIZMO_AXIS_Z};

  if (gizmo->mode == TRANSFORM_GIZMO_MODE_ROTATE) {
    for (int i = 0; i < 3; i++) {
      LuminaryVec3 u, v;
      _gizmo_ring_basis(axes[i], &u, &v);

      for (int s = 0; s < GIZMO_RING_SEGMENTS; s++) {
        const float a0 = (2.0f * GIZMO_PI * (float) s) / (float) GIZMO_RING_SEGMENTS;
        const float a1 = (2.0f * GIZMO_PI * (float) (s + 1)) / (float) GIZMO_RING_SEGMENTS;

        const LuminaryVec3 p0 = _gizmo_vec3_add(
          center, _gizmo_vec3_add(_gizmo_vec3_scale(u, cosf(a0) * world_size), _gizmo_vec3_scale(v, sinf(a0) * world_size)));
        const LuminaryVec3 p1 = _gizmo_vec3_add(
          center, _gizmo_vec3_add(_gizmo_vec3_scale(u, cosf(a1) * world_size), _gizmo_vec3_scale(v, sinf(a1) * world_size)));

        GizmoVec2 s0, s1;
        if (_gizmo_project(cam, p0, &s0, NULL) && _gizmo_project(cam, p1, &s1, NULL)) {
          const float d = _gizmo_dist_point_to_segment(mouse_x, mouse_y, s0, s1);
          if (d < best_dist) {
            best_dist = d;
            best_axis = axes[i];
          }
        }
      }
    }
  }
  else {
    for (int i = 0; i < 3; i++) {
      const LuminaryVec3 dir = _gizmo_get_axis_direction(instance, gizmo->mode, axes[i]);
      const LuminaryVec3 tip = _gizmo_vec3_add(center, _gizmo_vec3_scale(dir, world_size));

      GizmoVec2 tip_2d;
      if (_gizmo_project(cam, tip, &tip_2d, NULL)) {
        const float d = _gizmo_dist_point_to_segment(mouse_x, mouse_y, center_2d, tip_2d);
        if (d < best_dist) {
          best_dist = d;
          best_axis = axes[i];
        }
      }
    }
  }

  return best_axis;
}

////////////////////////////////////////////////////////////////////
// Software rasterizer (anti-aliased alpha-blended ARGB8 primitives)
////////////////////////////////////////////////////////////////////

static inline void _gizmo_blend_pixel(Display* display, int32_t x, int32_t y, uint32_t argb, float coverage) {
  if (x < 0 || y < 0 || x >= (int32_t) display->width || y >= (int32_t) display->height || coverage <= 0.0f)
    return;

  const float src_a = ((float) ((argb >> 24) & 0xFF) / 255.0f) * fminf(1.0f, coverage);
  if (src_a <= 0.002f)
    return;

  uint32_t* dst_ptr = (uint32_t*) (display->buffer + (size_t) y * display->pitch) + x;
  const uint32_t d  = *dst_ptr;

  const float sr = (float) ((argb >> 16) & 0xFF);
  const float sg = (float) ((argb >> 8) & 0xFF);
  const float sb = (float) (argb & 0xFF);

  const float inv_a = 1.0f - src_a;
  const uint32_t r  = (uint32_t) (sr * src_a + (float) ((d >> 16) & 0xFF) * inv_a + 0.5f);
  const uint32_t g  = (uint32_t) (sg * src_a + (float) ((d >> 8) & 0xFF) * inv_a + 0.5f);
  const uint32_t b  = (uint32_t) (sb * src_a + (float) (d & 0xFF) * inv_a + 0.5f);

  *dst_ptr = 0xFF000000u | (r << 16) | (g << 8) | b;
}

static void _gizmo_draw_line(Display* display, GizmoVec2 a, GizmoVec2 b, float thickness, uint32_t color, float alpha_scale) {
  const float half_w = thickness * 0.5f;
  const float pad    = half_w + 1.5f;

  int32_t min_x = (int32_t) floorf(fminf(a.x, b.x) - pad);
  int32_t max_x = (int32_t) ceilf(fmaxf(a.x, b.x) + pad);
  int32_t min_y = (int32_t) floorf(fminf(a.y, b.y) - pad);
  int32_t max_y = (int32_t) ceilf(fmaxf(a.y, b.y) + pad);

  if (max_x < 0 || max_y < 0 || min_x >= (int32_t) display->width || min_y >= (int32_t) display->height)
    return;

  min_x = max(0, min_x);
  min_y = max(0, min_y);
  max_x = min((int32_t) display->width - 1, max_x);
  max_y = min((int32_t) display->height - 1, max_y);

  for (int32_t y = min_y; y <= max_y; y++) {
    for (int32_t x = min_x; x <= max_x; x++) {
      const float d = _gizmo_dist_point_to_segment((float) x + 0.5f, (float) y + 0.5f, a, b);
      const float c = fminf(1.0f, fmaxf(0.0f, half_w + 0.75f - d));
      if (c > 0.0f) {
        _gizmo_blend_pixel(display, x, y, color, c * alpha_scale);
      }
    }
  }
}

static void _gizmo_draw_disk(Display* display, GizmoVec2 center, float radius, uint32_t color) {
  const float pad = radius + 1.5f;
  int32_t min_x   = max(0, (int32_t) floorf(center.x - pad));
  int32_t max_x   = min((int32_t) display->width - 1, (int32_t) ceilf(center.x + pad));
  int32_t min_y   = max(0, (int32_t) floorf(center.y - pad));
  int32_t max_y   = min((int32_t) display->height - 1, (int32_t) ceilf(center.y + pad));

  for (int32_t y = min_y; y <= max_y; y++) {
    for (int32_t x = min_x; x <= max_x; x++) {
      const float dx = ((float) x + 0.5f) - center.x;
      const float dy = ((float) y + 0.5f) - center.y;
      const float d  = sqrtf(dx * dx + dy * dy);
      const float c  = fminf(1.0f, fmaxf(0.0f, radius + 0.75f - d));
      if (c > 0.0f) {
        _gizmo_blend_pixel(display, x, y, color, c);
      }
    }
  }
}

static void _gizmo_draw_square(Display* display, GizmoVec2 center, float half_size, uint32_t color) {
  int32_t min_x = max(0, (int32_t) floorf(center.x - half_size));
  int32_t max_x = min((int32_t) display->width - 1, (int32_t) ceilf(center.x + half_size));
  int32_t min_y = max(0, (int32_t) floorf(center.y - half_size));
  int32_t max_y = min((int32_t) display->height - 1, (int32_t) ceilf(center.y + half_size));

  for (int32_t y = min_y; y <= max_y; y++) {
    for (int32_t x = min_x; x <= max_x; x++) {
      _gizmo_blend_pixel(display, x, y, color, 1.0f);
    }
  }
}

static inline float _gizmo_edge_fn(GizmoVec2 a, GizmoVec2 b, float px, float py) {
  return (px - a.x) * (b.y - a.y) - (py - a.y) * (b.x - a.x);
}

static void _gizmo_draw_triangle(Display* display, GizmoVec2 a, GizmoVec2 b, GizmoVec2 c, uint32_t color) {
  int32_t min_x = max(0, (int32_t) floorf(fminf(a.x, fminf(b.x, c.x)) - 1.0f));
  int32_t max_x = min((int32_t) display->width - 1, (int32_t) ceilf(fmaxf(a.x, fmaxf(b.x, c.x)) + 1.0f));
  int32_t min_y = max(0, (int32_t) floorf(fminf(a.y, fminf(b.y, c.y)) - 1.0f));
  int32_t max_y = min((int32_t) display->height - 1, (int32_t) ceilf(fmaxf(a.y, fmaxf(b.y, c.y)) + 1.0f));

  const float area = _gizmo_edge_fn(a, b, c.x, c.y);
  if (fabsf(area) < 1e-4f)
    return;

  const float sign = (area > 0.0f) ? 1.0f : -1.0f;

  for (int32_t y = min_y; y <= max_y; y++) {
    for (int32_t x = min_x; x <= max_x; x++) {
      const float px = (float) x + 0.5f;
      const float py = (float) y + 0.5f;
      const float w0 = _gizmo_edge_fn(a, b, px, py) * sign;
      const float w1 = _gizmo_edge_fn(b, c, px, py) * sign;
      const float w2 = _gizmo_edge_fn(c, a, px, py) * sign;
      if (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f) {
        _gizmo_blend_pixel(display, x, y, color, 1.0f);
      }
    }
  }
}

static uint32_t _gizmo_axis_color(const TransformGizmo* gizmo, TransformGizmoAxis axis) {
  const TransformGizmoAxis focused = gizmo->is_dragging ? gizmo->active_axis : gizmo->hovered_axis;
  if (focused == axis)
    return GIZMO_COLOR_HIGHLIGHT;

  switch (axis) {
    case TRANSFORM_GIZMO_AXIS_X:
      return GIZMO_COLOR_X;
    case TRANSFORM_GIZMO_AXIS_Y:
      return GIZMO_COLOR_Y;
    case TRANSFORM_GIZMO_AXIS_Z:
      return GIZMO_COLOR_Z;
    case TRANSFORM_GIZMO_AXIS_ALL:
      return GIZMO_COLOR_ALL;
    default:
      return GIZMO_COLOR_ALL;
  }
}

////////////////////////////////////////////////////////////////////
// Public API
////////////////////////////////////////////////////////////////////

void transform_gizmo_create(TransformGizmo** gizmo) {
  MD_CHECK_NULL_ARGUMENT(gizmo);

  LUM_FAILURE_HANDLE(host_malloc(gizmo, sizeof(TransformGizmo)));
  memset(*gizmo, 0, sizeof(TransformGizmo));

  (*gizmo)->mode         = TRANSFORM_GIZMO_MODE_TRANSLATE;
  (*gizmo)->hovered_axis = TRANSFORM_GIZMO_AXIS_NONE;
  (*gizmo)->active_axis  = TRANSFORM_GIZMO_AXIS_NONE;
}

void transform_gizmo_destroy(TransformGizmo** gizmo) {
  MD_CHECK_NULL_ARGUMENT(gizmo);
  MD_CHECK_NULL_ARGUMENT(*gizmo);

  LUM_FAILURE_HANDLE(host_free(gizmo));
}

void transform_gizmo_set_mode(TransformGizmo* gizmo, TransformGizmoMode mode) {
  MD_CHECK_NULL_ARGUMENT(gizmo);

  if (mode >= TRANSFORM_GIZMO_MODE_COUNT)
    return;

  gizmo->mode = mode;
}

bool transform_gizmo_handle_inputs(TransformGizmo* gizmo, Display* display, LuminaryHost* host, bool block_interaction) {
  MD_CHECK_NULL_ARGUMENT(gizmo);
  MD_CHECK_NULL_ARGUMENT(display);
  MD_CHECK_NULL_ARGUMENT(host);

  gizmo->is_hovered = false;

  const bool can_interact =
    display->show_ui && (display->active_camera_movement == false) && (display->mouse_mode != DISPLAY_MOUSE_MODE_LOCK);

  if (can_interact == false) {
    gizmo->is_dragging  = false;
    gizmo->hovered_axis = TRANSFORM_GIZMO_AXIS_NONE;
    gizmo->active_axis  = TRANSFORM_GIZMO_AXIS_NONE;
    return false;
  }

  /* Mode switching hotkeys: G = Translate, R = Rotate, S = Scale (without Ctrl). */
  const bool ctrl_down = display->keyboard_state->keys[SDL_SCANCODE_LCTRL].down || display->keyboard_state->keys[SDL_SCANCODE_RCTRL].down;
  if (block_interaction == false && ctrl_down == false) {
    if (display->keyboard_state->keys[SDL_SCANCODE_G].phase == KEY_PHASE_PRESSED) {
      gizmo->mode = TRANSFORM_GIZMO_MODE_TRANSLATE;
    }
    else if (display->keyboard_state->keys[SDL_SCANCODE_R].phase == KEY_PHASE_PRESSED) {
      gizmo->mode = TRANSFORM_GIZMO_MODE_ROTATE;
    }
    else if (display->keyboard_state->keys[SDL_SCANCODE_S].phase == KEY_PHASE_PRESSED) {
      gizmo->mode = TRANSFORM_GIZMO_MODE_SCALE;
    }
  }

  uint32_t instance_id = 0;
  LuminaryInstance instance;
  LuminaryVec3 local_center;
  LuminaryVec3 world_center;
  if (_gizmo_get_selected_instance(display, host, &instance_id, &instance, &local_center, &world_center) == false) {
    gizmo->is_dragging  = false;
    gizmo->hovered_axis = TRANSFORM_GIZMO_AXIS_NONE;
    gizmo->active_axis  = TRANSFORM_GIZMO_AXIS_NONE;
    return false;
  }

  GizmoCamera cam;
  if (_gizmo_build_camera(display, host, &cam) == false) {
    gizmo->is_dragging  = false;
    gizmo->hovered_axis = TRANSFORM_GIZMO_AXIS_NONE;
    return false;
  }

  const float mouse_x  = display->mouse_state->x;
  const float mouse_y  = display->mouse_state->y;
  const bool alt_down  = display->keyboard_state->keys[SDL_SCANCODE_LALT].down;
  const bool left_down = display->mouse_state->down;

  if (gizmo->is_dragging) {
    if (left_down == false || gizmo->drag_instance_id != instance_id) {
      gizmo->is_dragging = false;
      gizmo->active_axis = TRANSFORM_GIZMO_AXIS_NONE;
      return false;
    }

    bool scene_locked = false;
    LUM_FAILURE_HANDLE(luminary_host_acquire_scene_lock(host, &scene_locked));
    if (scene_locked) {
      LuminaryInstance updated = gizmo->drag_start_instance;

      if (gizmo->mode == TRANSFORM_GIZMO_MODE_TRANSLATE) {
        LuminaryVec3 ray_origin, ray_dir;
        _gizmo_screen_to_ray(&cam, mouse_x, mouse_y, &ray_origin, &ray_dir);

        float t = 0.0f;
        if (_gizmo_closest_param_on_axis(ray_origin, ray_dir, gizmo->drag_start_world_center, gizmo->drag_axis_dir, &t)) {
          const float delta = t - gizmo->drag_start_axis_t;
          updated.position  = _gizmo_vec3_add(gizmo->drag_start_instance.position, _gizmo_vec3_scale(gizmo->drag_axis_dir, delta));
        }
      }
      else if (gizmo->mode == TRANSFORM_GIZMO_MODE_ROTATE) {
        GizmoVec2 center_2d;
        if (_gizmo_project(&cam, gizmo->drag_start_world_center, &center_2d, NULL)) {
          const float angle = atan2f(mouse_y - center_2d.y, mouse_x - center_2d.x);
          float delta_angle = angle - gizmo->drag_start_angle;

          /* Flip sign when viewing the axis from behind so dragging tracks cursor naturally. */
          const LuminaryVec3 to_cam = _gizmo_vec3_sub(cam.pos, gizmo->drag_start_world_center);
          if (_gizmo_vec3_dot(gizmo->drag_axis_dir, to_cam) < 0.0f) {
            delta_angle = -delta_angle;
          }

          const GizmoQuat q_delta = _gizmo_quat_from_axis_angle(gizmo->drag_axis_dir, -delta_angle);
          const GizmoQuat q_old   = _gizmo_quat_conj(_gizmo_euler_to_quat(gizmo->drag_start_instance.rotation));
          const GizmoQuat q_new   = _gizmo_quat_normalize(_gizmo_quat_mul(q_delta, q_old));
          updated.rotation        = _gizmo_quat_to_euler(_gizmo_quat_conj(q_new));

          /* Keep the visual mesh center pinned to the gizmo while rotating. */
          const LuminaryVec3 new_center_no_shift = _gizmo_instance_local_to_world(&updated, gizmo->drag_start_local_center);
          const LuminaryVec3 drift               = _gizmo_vec3_sub(new_center_no_shift, gizmo->drag_start_world_center);
          updated.position                       = _gizmo_vec3_sub(updated.position, drift);
        }
      }
      else if (gizmo->mode == TRANSFORM_GIZMO_MODE_SCALE) {
        float scale_factor = 1.0f;

        if (gizmo->active_axis == TRANSFORM_GIZMO_AXIS_ALL) {
          const float delta_px = (mouse_x - gizmo->drag_start_mouse_x) - (mouse_y - gizmo->drag_start_mouse_y);
          scale_factor         = fmaxf(0.01f, 1.0f + delta_px * 0.01f);
          updated.scale.x      = gizmo->drag_start_instance.scale.x * scale_factor;
          updated.scale.y      = gizmo->drag_start_instance.scale.y * scale_factor;
          updated.scale.z      = gizmo->drag_start_instance.scale.z * scale_factor;
        }
        else {
          GizmoVec2 c2d, t2d;
          const LuminaryVec3 tip =
            _gizmo_vec3_add(gizmo->drag_start_world_center, _gizmo_vec3_scale(gizmo->drag_axis_dir, gizmo->drag_gizmo_size));
          if (_gizmo_project(&cam, gizmo->drag_start_world_center, &c2d, NULL) && _gizmo_project(&cam, tip, &t2d, NULL)) {
            const float ax   = t2d.x - c2d.x;
            const float ay   = t2d.y - c2d.y;
            const float len2 = ax * ax + ay * ay;
            if (len2 > 1e-4f) {
              const float dx   = mouse_x - gizmo->drag_start_mouse_x;
              const float dy   = mouse_y - gizmo->drag_start_mouse_y;
              const float proj = (dx * ax + dy * ay) / len2;
              scale_factor     = fmaxf(0.01f, 1.0f + proj);
            }
          }

          if (gizmo->active_axis == TRANSFORM_GIZMO_AXIS_X)
            updated.scale.x = gizmo->drag_start_instance.scale.x * scale_factor;
          else if (gizmo->active_axis == TRANSFORM_GIZMO_AXIS_Y)
            updated.scale.y = gizmo->drag_start_instance.scale.y * scale_factor;
          else if (gizmo->active_axis == TRANSFORM_GIZMO_AXIS_Z)
            updated.scale.z = gizmo->drag_start_instance.scale.z * scale_factor;
        }

        /* Keep the visual mesh center pinned to the gizmo while scaling. */
        const LuminaryVec3 new_center_no_shift = _gizmo_instance_local_to_world(&updated, gizmo->drag_start_local_center);
        const LuminaryVec3 drift               = _gizmo_vec3_sub(new_center_no_shift, gizmo->drag_start_world_center);
        updated.position                       = _gizmo_vec3_sub(updated.position, drift);
      }

      LUM_FAILURE_HANDLE(luminary_host_set_instance(host, instance_id, &updated));
      LUM_FAILURE_HANDLE(luminary_host_release_scene_lock(host));
    }

    display_set_cursor(display, SDL_SYSTEM_CURSOR_MOVE);
    gizmo->is_hovered = true;
    return true;
  }

  if (block_interaction || alt_down) {
    gizmo->hovered_axis = TRANSFORM_GIZMO_AXIS_NONE;
    return false;
  }

  const float world_size = _gizmo_compute_world_size(&cam, world_center);
  gizmo->hovered_axis    = _gizmo_hit_test(gizmo, &cam, &instance, world_center, world_size, mouse_x, mouse_y);
  gizmo->is_hovered      = (gizmo->hovered_axis != TRANSFORM_GIZMO_AXIS_NONE);

  if (gizmo->is_hovered) {
    display_set_cursor(display, SDL_SYSTEM_CURSOR_POINTER);

    if (display->mouse_state->phase == MOUSE_PHASE_PRESSED) {
      gizmo->is_dragging             = true;
      gizmo->active_axis             = gizmo->hovered_axis;
      gizmo->drag_instance_id        = instance_id;
      gizmo->drag_start_instance     = instance;
      gizmo->drag_start_world_center = world_center;
      gizmo->drag_start_local_center = local_center;
      gizmo->drag_axis_dir           = _gizmo_get_axis_direction(&instance, gizmo->mode, gizmo->active_axis);
      gizmo->drag_start_mouse_x      = mouse_x;
      gizmo->drag_start_mouse_y      = mouse_y;
      gizmo->drag_gizmo_size         = world_size;
      gizmo->drag_start_axis_t       = 0.0f;
      gizmo->drag_start_angle        = 0.0f;

      if (gizmo->mode == TRANSFORM_GIZMO_MODE_TRANSLATE) {
        LuminaryVec3 ray_origin, ray_dir;
        _gizmo_screen_to_ray(&cam, mouse_x, mouse_y, &ray_origin, &ray_dir);
        _gizmo_closest_param_on_axis(ray_origin, ray_dir, world_center, gizmo->drag_axis_dir, &gizmo->drag_start_axis_t);
      }
      else if (gizmo->mode == TRANSFORM_GIZMO_MODE_ROTATE) {
        GizmoVec2 center_2d;
        if (_gizmo_project(&cam, world_center, &center_2d, NULL)) {
          gizmo->drag_start_angle = atan2f(mouse_y - center_2d.y, mouse_x - center_2d.x);
        }
      }
    }

    return true;
  }

  return false;
}

void transform_gizmo_render(TransformGizmo* gizmo, Display* display, LuminaryHost* host) {
  MD_CHECK_NULL_ARGUMENT(gizmo);
  MD_CHECK_NULL_ARGUMENT(display);
  MD_CHECK_NULL_ARGUMENT(host);

  if (display->show_ui == false || display->buffer == NULL || display->mouse_mode == DISPLAY_MOUSE_MODE_LOCK)
    return;

  uint32_t instance_id = 0;
  LuminaryInstance instance;
  LuminaryVec3 local_center;
  LuminaryVec3 world_center;
  if (_gizmo_get_selected_instance(display, host, &instance_id, &instance, &local_center, &world_center) == false)
    return;

  GizmoCamera cam;
  if (_gizmo_build_camera(display, host, &cam) == false)
    return;

  GizmoVec2 center_2d;
  float center_depth = 0.0f;
  if (_gizmo_project(&cam, world_center, &center_2d, &center_depth) == false)
    return;

  const float world_size           = _gizmo_compute_world_size(&cam, world_center);
  const TransformGizmoAxis axes[3] = {TRANSFORM_GIZMO_AXIS_X, TRANSFORM_GIZMO_AXIS_Y, TRANSFORM_GIZMO_AXIS_Z};

  if (gizmo->mode == TRANSFORM_GIZMO_MODE_ROTATE) {
    for (int i = 0; i < 3; i++) {
      const uint32_t color = _gizmo_axis_color(gizmo, axes[i]);
      LuminaryVec3 u, v;
      _gizmo_ring_basis(axes[i], &u, &v);

      for (int s = 0; s < GIZMO_RING_SEGMENTS; s++) {
        const float a0 = (2.0f * GIZMO_PI * (float) s) / (float) GIZMO_RING_SEGMENTS;
        const float a1 = (2.0f * GIZMO_PI * (float) (s + 1)) / (float) GIZMO_RING_SEGMENTS;

        const LuminaryVec3 p0 = _gizmo_vec3_add(
          world_center, _gizmo_vec3_add(_gizmo_vec3_scale(u, cosf(a0) * world_size), _gizmo_vec3_scale(v, sinf(a0) * world_size)));
        const LuminaryVec3 p1 = _gizmo_vec3_add(
          world_center, _gizmo_vec3_add(_gizmo_vec3_scale(u, cosf(a1) * world_size), _gizmo_vec3_scale(v, sinf(a1) * world_size)));

        GizmoVec2 s0, s1;
        float d0 = 0.0f, d1 = 0.0f;
        if (_gizmo_project(&cam, p0, &s0, &d0) && _gizmo_project(&cam, p1, &s1, &d1)) {
          const float avg_depth   = 0.5f * (d0 + d1);
          const float alpha_scale = (avg_depth <= center_depth + 0.001f) ? 0.95f : 0.38f;
          _gizmo_draw_line(display, s0, s1, GIZMO_RING_THICKNESS_PX, color, alpha_scale);
        }
      }
    }

    _gizmo_draw_disk(display, center_2d, 4.0f, GIZMO_COLOR_ALL);
  }
  else {
    for (int i = 0; i < 3; i++) {
      const LuminaryVec3 dir = _gizmo_get_axis_direction(&instance, gizmo->mode, axes[i]);
      const LuminaryVec3 tip = _gizmo_vec3_add(world_center, _gizmo_vec3_scale(dir, world_size));

      GizmoVec2 tip_2d;
      if (_gizmo_project(&cam, tip, &tip_2d, NULL) == false)
        continue;

      const uint32_t color = _gizmo_axis_color(gizmo, axes[i]);
      _gizmo_draw_line(display, center_2d, tip_2d, GIZMO_SHAFT_THICKNESS_PX, color, 0.95f);

      if (gizmo->mode == TRANSFORM_GIZMO_MODE_TRANSLATE) {
        const float dx  = tip_2d.x - center_2d.x;
        const float dy  = tip_2d.y - center_2d.y;
        const float len = sqrtf(dx * dx + dy * dy);
        if (len > 4.0f) {
          const float ux = dx / len;
          const float uy = dy / len;
          const float px = -uy;
          const float py = ux;

          const GizmoVec2 base_left = {
            .x = tip_2d.x - ux * GIZMO_ARROW_LENGTH_PX + px * GIZMO_ARROW_HALF_WIDTH_PX,
            .y = tip_2d.y - uy * GIZMO_ARROW_LENGTH_PX + py * GIZMO_ARROW_HALF_WIDTH_PX};
          const GizmoVec2 base_right = {
            .x = tip_2d.x - ux * GIZMO_ARROW_LENGTH_PX - px * GIZMO_ARROW_HALF_WIDTH_PX,
            .y = tip_2d.y - uy * GIZMO_ARROW_LENGTH_PX - py * GIZMO_ARROW_HALF_WIDTH_PX};
          _gizmo_draw_triangle(display, tip_2d, base_left, base_right, color);
        }
      }
      else if (gizmo->mode == TRANSFORM_GIZMO_MODE_SCALE) {
        _gizmo_draw_square(display, tip_2d, GIZMO_SCALE_BOX_HALF_PX, color);
      }
    }

    if (gizmo->mode == TRANSFORM_GIZMO_MODE_SCALE) {
      const uint32_t center_color = _gizmo_axis_color(gizmo, TRANSFORM_GIZMO_AXIS_ALL);
      _gizmo_draw_square(display, center_2d, GIZMO_CENTER_HANDLE_RADIUS_PX, center_color);
      _gizmo_draw_square(display, center_2d, GIZMO_CENTER_HANDLE_RADIUS_PX - 2.0f, GIZMO_COLOR_CENTER_FILL);
    }
    else {
      _gizmo_draw_disk(display, center_2d, 5.5f, GIZMO_COLOR_ALL);
      _gizmo_draw_disk(display, center_2d, 3.2f, GIZMO_COLOR_CENTER_FILL);
    }
  }
}
