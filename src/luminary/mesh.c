#include "mesh.h"

#define _USE_MATH_DEFINES
#include <float.h>
#include <math.h>
#include <string.h>

#include "bvh.h"
#include "device/device_light.h"
#include "internal_error.h"

// TODO: Make per host instance
static uint32_t mesh_id_counter = 0;

LuminaryResult mesh_create(Mesh** mesh) {
  __CHECK_NULL_ARGUMENT(mesh);

  __FAILURE_HANDLE(host_malloc(mesh, sizeof(Mesh)));
  memset(*mesh, 0, sizeof(Mesh));

  (*mesh)->id = mesh_id_counter++;

  return LUMINARY_SUCCESS;
}

LuminaryResult mesh_destroy(Mesh** mesh) {
  __CHECK_NULL_ARGUMENT(mesh);

  if ((*mesh)->data.vertex_buffer)
    __FAILURE_HANDLE(host_free(&(*mesh)->data.vertex_buffer));

  if ((*mesh)->data.uv_buffer)
    __FAILURE_HANDLE(host_free(&(*mesh)->data.uv_buffer));

  if ((*mesh)->data.normal_buffer)
    __FAILURE_HANDLE(host_free(&(*mesh)->data.normal_buffer));

  if ((*mesh)->data.material_id_buffer)
    __FAILURE_HANDLE(host_free(&(*mesh)->data.material_id_buffer));

  __FAILURE_HANDLE(host_free(mesh));

  return LUMINARY_SUCCESS;
}

LuminaryResult mesh_compute_properties(Mesh* mesh) {
  __CHECK_NULL_ARGUMENT(mesh);

  const uint32_t triangle_count = mesh->data.triangle_count;
  if (triangle_count == 0 || mesh->data.vertex_buffer == NULL) {
    memset(&mesh->properties, 0, sizeof(LuminaryMeshProperties));
    return LUMINARY_SUCCESS;
  }

  vec3 bounds_min = {.x = FLT_MAX, .y = FLT_MAX, .z = FLT_MAX};
  vec3 bounds_max = {.x = -FLT_MAX, .y = -FLT_MAX, .z = -FLT_MAX};

  const uint32_t vertex_count = triangle_count * 3;
  const float* vertices       = mesh->data.vertex_buffer;

  for (uint32_t i = 0; i < vertex_count; i++) {
    const float x = vertices[i * 3 + 0];
    const float y = vertices[i * 3 + 1];
    const float z = vertices[i * 3 + 2];

    if (x < bounds_min.x)
      bounds_min.x = x;
    if (y < bounds_min.y)
      bounds_min.y = y;
    if (z < bounds_min.z)
      bounds_min.z = z;

    if (x > bounds_max.x)
      bounds_max.x = x;
    if (y > bounds_max.y)
      bounds_max.y = y;
    if (z > bounds_max.z)
      bounds_max.z = z;
  }

  mesh->properties.bounds_min = bounds_min;
  mesh->properties.bounds_max = bounds_max;
  mesh->properties.center     = (vec3) {
    .x = 0.5f * (bounds_min.x + bounds_max.x),
    .y = 0.5f * (bounds_min.y + bounds_max.y),
    .z = 0.5f * (bounds_min.z + bounds_max.z),
  };

  return LUMINARY_SUCCESS;
}

LuminaryResult mesh_instance_get_default(MeshInstance* instance) {
  __CHECK_NULL_ARGUMENT(instance);

  memset(instance, 0, sizeof(MeshInstance));

  instance->active  = false;
  instance->scale.x = 1.0f;
  instance->scale.y = 1.0f;
  instance->scale.z = 1.0f;
  instance->mesh_id = MESH_ID_INVALID;

  return LUMINARY_SUCCESS;
}

#define __INSTANCE_DIRTY(var)     \
  {                               \
    if (input->var != old->var) { \
      *dirty = true;              \
      return LUMINARY_SUCCESS;    \
    }                             \
  }

LuminaryResult mesh_instance_check_for_dirty(const MeshInstance* input, const MeshInstance* old, bool* dirty) {
  __CHECK_NULL_ARGUMENT(input);
  __CHECK_NULL_ARGUMENT(old);
  __CHECK_NULL_ARGUMENT(dirty);

  *dirty = false;

  __INSTANCE_DIRTY(active);

  if (input->active) {
    __INSTANCE_DIRTY(translation.x);
    __INSTANCE_DIRTY(translation.y);
    __INSTANCE_DIRTY(translation.z);

    __INSTANCE_DIRTY(scale.x);
    __INSTANCE_DIRTY(scale.y);
    __INSTANCE_DIRTY(scale.z);

    __INSTANCE_DIRTY(rotation.x);
    __INSTANCE_DIRTY(rotation.y);
    __INSTANCE_DIRTY(rotation.z);

    __INSTANCE_DIRTY(mesh_id);
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult mesh_instance_from_public_api_instance(MeshInstance* mesh_instance, const LuminaryInstance* instance) {
  __CHECK_NULL_ARGUMENT(mesh_instance);
  __CHECK_NULL_ARGUMENT(instance);

  mesh_instance->mesh_id     = instance->mesh_id;
  mesh_instance->translation = instance->position;
  mesh_instance->scale       = instance->scale;
  mesh_instance->rotation    = instance->rotation;
  mesh_instance->active      = (instance->mesh_id != MESH_ID_INVALID);

  return LUMINARY_SUCCESS;
}

LuminaryResult mesh_instance_to_public_api_instance(LuminaryInstance* instance, const MeshInstance* mesh_instance) {
  __CHECK_NULL_ARGUMENT(instance);
  __CHECK_NULL_ARGUMENT(mesh_instance);

  const LuminaryInstance converted_instance = (LuminaryInstance) {
    .mesh_id  = mesh_instance->mesh_id,
    .position = mesh_instance->translation,
    .scale    = mesh_instance->scale,
    .rotation = mesh_instance->rotation};

  memcpy(instance, &converted_instance, sizeof(LuminaryInstance));

  return LUMINARY_SUCCESS;
}
