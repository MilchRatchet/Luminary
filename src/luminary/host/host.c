#include <assert.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#include "camera.h"
#include "host_material_preview.h"
#include "internal_error.h"
#include "internal_host.h"
#include "internal_path.h"
#include "lum.h"
#include "lum/lum_serializer.h"
#include "material.h"
#include "mesh.h"
#include "png.h"
#include "promise.h"
#include "wavefront.h"

static _Atomic uint64_t _host_id_allocator_counter = 0;

#define HOST_RINGBUFFER_SIZE (0x100000ull)
#define HOST_QUEUE_SIZE (0x400ull)
#define HOST_NUM_SECONDARY_QUEUE_WORKERS (16)

// Host Main + Device manager Main + Host Secondary
#define LUMINARY_TOTAL_NUM_QUEUE_WORKERS (1 + 1 + HOST_NUM_SECONDARY_QUEUE_WORKERS)

static bool _host_queue_entry_equal_operator(QueueEntry* left, QueueEntry* right) {
  return (left->function == right->function);
}

////////////////////////////////////////////////////////////////////
// Queue work functions
////////////////////////////////////////////////////////////////////

static LuminaryResult _host_start_new_render(Host* host, void* args) {
  __CHECK_NULL_ARGUMENT(host);
  LUM_UNUSED(args);

  __FAILURE_HANDLE(scene_set_dirty_flags(host->scene_caller, SCENE_DIRTY_FLAG_INTEGRATION));
  __FAILURE_HANDLE(host_update_scene(host));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _host_load_obj_file(Host* host, HostLoadObjArgs* args) {
  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(args);

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(scene_lock(host->scene_caller, SCENE_ENTITY_TYPE_LIST));

  __FAILURE_HANDLE(host_load_obj_file(host, args->path, args->wavefront_args));

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(scene_unlock(host->scene_caller, SCENE_ENTITY_TYPE_LIST));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  // Clean up
  __FAILURE_HANDLE(luminary_path_destroy(&args->path));
  __FAILURE_HANDLE(ringbuffer_release_entry(host->ringbuffer, sizeof(HostLoadObjArgs)));

  return LUMINARY_SUCCESS;
}

struct HostLoadLumFileArgs {
  Path* path;
  Promise* completion;
} typedef HostLoadLumFileArgs;

static LuminaryResult _host_apply_lum_file(Host* host, Path* path) {
  LumFile* lum_file;
  __FAILURE_HANDLE(lum_file_create(&lum_file));
  __FAILURE_HANDLE(lum_file_parse(lum_file, path));

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(scene_lock_all(host->scene_caller));

  __FAILURE_HANDLE_CRITICAL(lum_file_apply(lum_file, host));

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(scene_unlock_all(host->scene_caller));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  __FAILURE_HANDLE(lum_file_destroy(&lum_file));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _host_load_lum_file(Host* host, HostLoadLumFileArgs* args) {
  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(args);

  LuminaryResult result               = _host_apply_lum_file(host, args->path);
  const LuminaryResult destroy_result = luminary_path_destroy(&args->path);
  if (result == LUMINARY_SUCCESS)
    result = destroy_result;

  if (args->completion) {
    __FAILURE_HANDLE(promise_resolve(args->completion, result));
    __FAILURE_HANDLE(luminary_promise_release(&args->completion));
  }

  __FAILURE_HANDLE(host_free(&args));

  return result;
}

static LuminaryResult _host_propagate_scene_changes_queue_work(Host* host, void* args) {
  LUM_UNUSED(args);

  __CHECK_NULL_ARGUMENT(host);

  __FAILURE_HANDLE(scene_propagate_changes(host->scene_host, host->scene_caller));

  __FAILURE_HANDLE(device_manager_update_scene(host->device_manager));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _host_copy_output_queue_work(Host* host, OutputDescriptor* args) {
  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(args);

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE(vault_handle_lock(args->data_handle));

  STAGING void* data;
  __FAILURE_HANDLE_CRITICAL(vault_handle_get(args->data_handle, &data));

  // If the data pointer is NULL, then it was freed and we need to drop this output.
  if (data != (STAGING void*) 0) {
    uint32_t handle;
    if (args->is_recurring_output) {
      __FAILURE_HANDLE_CRITICAL(output_handler_acquire_new(host->output_handler, *args, &handle));
    }
    else {
      __FAILURE_HANDLE_CRITICAL(output_handler_acquire_from_request_new(host->output_handler, *args, &handle));
    }

    Image dst;
    __FAILURE_HANDLE_CRITICAL(output_handler_get_image(host->output_handler, handle, &dst));

    memcpy(dst.buffer, data, args->meta_data.width * args->meta_data.height * sizeof(ARGB8));

    __FAILURE_HANDLE_CRITICAL(output_handler_release_new(host->output_handler, handle));
  }

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(vault_handle_unlock(args->data_handle));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  return LUMINARY_SUCCESS;
}

static LuminaryResult _host_copy_output_clear_work(Host* host, OutputDescriptor* args) {
  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(args);

  const bool is_non_recurring = args->is_recurring_output == false;
  const uint32_t device_index = args->device_index;
  const uint64_t request_id   = args->output_request_id;

  __FAILURE_HANDLE(vault_handle_destroy(&args->data_handle));
  __FAILURE_HANDLE(ringbuffer_release_entry(host->ringbuffer, sizeof(OutputDescriptor)));

  if (is_non_recurring) {
    __FAILURE_HANDLE(device_manager_complete_output_request(host->device_manager, device_index, request_id));
  }

  return LUMINARY_SUCCESS;
}

struct HostAddOutputRequestArgs {
  OutputRequestProperties props;
  uint32_t promise_handle;
} typedef HostAddOutputRequestArgs;

static LuminaryResult _host_add_output_request_clear_work(Host* host, HostAddOutputRequestArgs* args) {
  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(args);

  __FAILURE_HANDLE(ringbuffer_release_entry(host->ringbuffer, sizeof(HostAddOutputRequestArgs)));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _host_add_output_request_queue_work(Host* host, HostAddOutputRequestArgs* args) {
  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(args);

  __FAILURE_HANDLE(device_manager_add_output_request(host->device_manager, args->props, args->promise_handle));

  return LUMINARY_SUCCESS;
}

struct HostEnableDeviceArgs {
  bool enable;
  uint32_t device_id;
} typedef HostEnableDeviceArgs;

static LuminaryResult _host_enable_device_clear_work(Host* host, HostEnableDeviceArgs* args) {
  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(args);

  __FAILURE_HANDLE(ringbuffer_release_entry(host->ringbuffer, sizeof(HostEnableDeviceArgs)));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _host_enable_device_queue_work(Host* host, HostEnableDeviceArgs* args) {
  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(args);

  __FAILURE_HANDLE(device_manager_enable_device(host->device_manager, args->device_id, args->enable));

  return LUMINARY_SUCCESS;
}

////////////////////////////////////////////////////////////////////
// Internal implementation
////////////////////////////////////////////////////////////////////

LuminaryResult host_load_obj_file(Host* host, Path* path, WavefrontArguments* wavefront_args) {
  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(path);
  __CHECK_NULL_ARGUMENT(wavefront_args);

  WavefrontContent* wavefront_content;

  __FAILURE_HANDLE(wavefront_create(&wavefront_content, wavefront_args));
  __FAILURE_HANDLE(wavefront_read_file(wavefront_content, path, host->secondary_work_queue));

  // TODO: Lum v5 files contain materials already, figure out how to handle materials coming from mtl files then.

  uint32_t material_offset;
  __FAILURE_HANDLE(scene_get_entry_count(host->scene_caller, SCENE_ENTITY_MATERIALS, &material_offset));

  uint32_t num_meshes_before;
  __FAILURE_HANDLE(array_get_num_elements(host->meshes, &num_meshes_before));

  __FAILURE_HANDLE(wavefront_content_get_meshes(wavefront_content, &host->meshes, host->mesh_name_dict, material_offset));

  uint32_t num_meshes_after;
  __FAILURE_HANDLE(array_get_num_elements(host->meshes, &num_meshes_after));

  __FAILURE_HANDLE(
    device_manager_add_meshes(host->device_manager, (const Mesh**) host->meshes + num_meshes_before, num_meshes_after - num_meshes_before));

  uint32_t num_textures_before;
  __FAILURE_HANDLE(array_get_num_elements(host->textures, &num_textures_before));

  __FAILURE_HANDLE(wavefront_content_get_textures(wavefront_content, &host->textures, host->texture_name_dict));

  uint32_t num_textures_after;
  __FAILURE_HANDLE(array_get_num_elements(host->textures, &num_textures_after));

  __FAILURE_HANDLE(device_manager_add_textures(
    host->device_manager, (const Texture**) host->textures + num_textures_before, num_textures_after - num_textures_before));

  __FAILURE_HANDLE(wavefront_content_get_materials(wavefront_content, host->scene_caller, host->material_name_dict, num_textures_before));

  __FAILURE_HANDLE(wavefront_destroy(&wavefront_content));

  __FAILURE_HANDLE(scene_propagate_changes(host->scene_host, host->scene_caller));

  // Add obj file to history
  HostLoadObjArgs args;
  memset(&args, 0, sizeof(HostLoadObjArgs));

  args.wavefront_args = wavefront_args;
  __FAILURE_HANDLE(path_copy(&args.path, path));

  __FAILURE_HANDLE(array_push(&host->loaded_obj_files, &args));

  return LUMINARY_SUCCESS;
}

LuminaryResult host_update_scene(Host* host) {
  __CHECK_NULL_ARGUMENT(host);

  QueueEntry entry;
  memset(&entry, 0, sizeof(QueueEntry));

  entry.name              = "Updating scene";
  entry.function          = (QueueEntryFunction) _host_propagate_scene_changes_queue_work;
  entry.clear_func        = (QueueEntryFunction) 0;
  entry.args              = (void*) 0;
  entry.remove_duplicates = true;

  // TODO: Abstract this like in the device_manager.
  bool already_queued;
  __FAILURE_HANDLE(queue_push_unique(host->work_queue, &entry, (LuminaryEqOp) _host_queue_entry_equal_operator, &already_queued));

  return LUMINARY_SUCCESS;
}

LuminaryResult host_add_meshes(Host* host, ARRAY Mesh** meshes, Dictionary* mesh_name_dict) {
  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(meshes);
  __CHECK_NULL_ARGUMENT(mesh_name_dict);

  uint32_t num_added_meshes;
  __FAILURE_HANDLE(array_get_num_elements(meshes, &num_added_meshes));

  if (num_added_meshes == 0)
    return LUMINARY_SUCCESS;

  uint32_t num_meshes_before;
  __FAILURE_HANDLE(array_get_num_elements(host->meshes, &num_meshes_before));

  __FAILURE_HANDLE(array_append(&host->meshes, meshes));
  __FAILURE_HANDLE(dictionary_move_entries(host->mesh_name_dict, mesh_name_dict, num_meshes_before));

  __FAILURE_HANDLE(device_manager_add_meshes(host->device_manager, (const Mesh**) host->meshes + num_meshes_before, num_added_meshes));

  return LUMINARY_SUCCESS;
}

LuminaryResult host_add_textures(Host* host, ARRAY Texture** textures, Dictionary* texture_name_dict, uint32_t* texture_offset) {
  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(textures);
  __CHECK_NULL_ARGUMENT(texture_name_dict);
  __CHECK_NULL_ARGUMENT(texture_offset);

  uint32_t num_added_textures;
  __FAILURE_HANDLE(array_get_num_elements(textures, &num_added_textures));

  uint32_t num_textures_before;
  __FAILURE_HANDLE(array_get_num_elements(host->textures, &num_textures_before));
  *texture_offset = num_textures_before;

  if (num_added_textures == 0)
    return LUMINARY_SUCCESS;

  if (num_textures_before >= TEXTURE_ID_INVALID || num_added_textures > TEXTURE_ID_INVALID - num_textures_before) {
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Too many textures.");
  }

  __FAILURE_HANDLE(array_append(&host->textures, textures));
  __FAILURE_HANDLE(dictionary_move_entries(host->texture_name_dict, texture_name_dict, num_textures_before));

  __FAILURE_HANDLE(
    device_manager_add_textures(host->device_manager, (const Texture**) host->textures + num_textures_before, num_added_textures));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _host_set_scene_entity(Host* host, void* object, SceneEntity entity) {
  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(object);

  bool scene_changed = false;
  __FAILURE_HANDLE(scene_update(host->scene_caller, object, entity, &scene_changed));

  // If there are no changes, skip the propagation to avoid hammering the queue.
  if (scene_changed) {
    __FAILURE_HANDLE(host_update_scene(host));
  }

  return LUMINARY_SUCCESS;
}

static LuminaryResult _host_set_scene_entity_entry(Host* host, void* object, SceneEntity entity, uint32_t id) {
  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(object);

  bool scene_changed = false;
  __FAILURE_HANDLE(scene_update_entry(host->scene_caller, object, entity, id, &scene_changed));

  // If there are no changes, skip the propagation to avoid hammering the queue.
  if (scene_changed) {
    __FAILURE_HANDLE(host_update_scene(host));
  }

  return LUMINARY_SUCCESS;
}

////////////////////////////////////////////////////////////////////
// External API implementation
////////////////////////////////////////////////////////////////////

LuminaryResult luminary_host_create(Host** host, LuminaryHostCreateInfo info) {
  error_registry_make_host_current(LUMINARY_HOST_ID_UNKNOWN);

  __CHECK_NULL_ARGUMENT(host);

  __FAILURE_HANDLE(host_malloc(host, sizeof(Host)));
  memset(*host, 0, sizeof(Host));

  (*host)->id = atomic_fetch_add_explicit(&_host_id_allocator_counter, 1, memory_order_relaxed);
  error_registry_make_host_current((*host)->id);

  __FAILURE_HANDLE(output_handler_create(&(*host)->output_handler));

  __FAILURE_HANDLE(array_create(&(*host)->meshes, sizeof(Mesh*), 16));
  __FAILURE_HANDLE(array_create(&(*host)->textures, sizeof(Texture*), 16));

  __FAILURE_HANDLE(scene_create(&(*host)->scene_caller));
  __FAILURE_HANDLE(scene_create(&(*host)->scene_host));

  __FAILURE_HANDLE(queue_create(&(*host)->work_queue, sizeof(QueueEntry), HOST_QUEUE_SIZE));
  __FAILURE_HANDLE(queue_create(&(*host)->secondary_work_queue, sizeof(QueueEntry), HOST_QUEUE_SIZE));
  __FAILURE_HANDLE(ringbuffer_create(&(*host)->ringbuffer, HOST_RINGBUFFER_SIZE));

  __FAILURE_HANDLE(dictionary_create(&(*host)->mesh_instance_name_dict));
  __FAILURE_HANDLE(dictionary_create(&(*host)->material_name_dict));
  __FAILURE_HANDLE(dictionary_create(&(*host)->mesh_name_dict));
  __FAILURE_HANDLE(dictionary_create(&(*host)->texture_name_dict));

  __FAILURE_HANDLE(array_create(&(*host)->loaded_obj_files, sizeof(HostLoadObjArgs), 16));

  DeviceManagerCreateInfo device_manager_create_info;
  device_manager_create_info.device_mask = info.device_mask;

  __FAILURE_HANDLE(device_manager_create(&(*host)->device_manager, *host, device_manager_create_info));

  (*host)->enable_output = false;

  __FAILURE_HANDLE(queue_worker_create(&(*host)->queue_worker_main));
  __FAILURE_HANDLE(queue_worker_start((*host)->queue_worker_main, "Host", (*host)->work_queue, *host, (*host)->id));

  __FAILURE_HANDLE(array_create(&(*host)->queue_worker_secondary, sizeof(QueueWorker*), HOST_NUM_SECONDARY_QUEUE_WORKERS));

  for (uint32_t queue_worker_id = 0; queue_worker_id < HOST_NUM_SECONDARY_QUEUE_WORKERS; queue_worker_id++) {
    QueueWorker* queue_worker;
    __FAILURE_HANDLE(queue_worker_create(&queue_worker));

    char queue_worker_name[256];
    sprintf(queue_worker_name, "Worker %u", queue_worker_id);

    __FAILURE_HANDLE(queue_worker_start(queue_worker, queue_worker_name, (*host)->secondary_work_queue, *host, (*host)->id));

    __FAILURE_HANDLE(array_push(&(*host)->queue_worker_secondary, &queue_worker));
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_destroy(Host** host) {
  error_registry_make_host_current((host && *host) ? (*host)->id : LUMINARY_HOST_ID_UNKNOWN);

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(*host);

  ////////////////////////////////////////////////////////////////////
  // Shutdown device thread queue
  ////////////////////////////////////////////////////////////////////

  __FAILURE_HANDLE(device_manager_shutdown((*host)->device_manager));

  ////////////////////////////////////////////////////////////////////
  // Shutdown host thread queue
  ////////////////////////////////////////////////////////////////////

  __FAILURE_HANDLE(queue_set_is_blocking((*host)->secondary_work_queue, false));

  for (uint32_t queue_worker_id = 0; queue_worker_id < HOST_NUM_SECONDARY_QUEUE_WORKERS; queue_worker_id++) {
    __FAILURE_HANDLE(queue_worker_shutdown((*host)->queue_worker_secondary[queue_worker_id]));
  }

  __FAILURE_HANDLE(queue_set_is_blocking((*host)->work_queue, false));
  __FAILURE_HANDLE(queue_worker_shutdown((*host)->queue_worker_main));

  ////////////////////////////////////////////////////////////////////
  // Destroy member
  ////////////////////////////////////////////////////////////////////

  uint32_t num_loaded_objs;
  __FAILURE_HANDLE(array_get_num_elements((*host)->loaded_obj_files, &num_loaded_objs));

  for (uint32_t obj_id = 0; obj_id < num_loaded_objs; obj_id++) {
    __FAILURE_HANDLE(luminary_path_destroy(&(*host)->loaded_obj_files[obj_id].path));
    __FAILURE_HANDLE(wavefront_arguments_destroy(&(*host)->loaded_obj_files[obj_id].wavefront_args));
  }

  __FAILURE_HANDLE(array_destroy(&(*host)->loaded_obj_files));

  __FAILURE_HANDLE(device_manager_destroy(&(*host)->device_manager));

  __FAILURE_HANDLE(dictionary_destroy(&(*host)->mesh_instance_name_dict));
  __FAILURE_HANDLE(dictionary_destroy(&(*host)->material_name_dict));
  __FAILURE_HANDLE(dictionary_destroy(&(*host)->mesh_name_dict));
  __FAILURE_HANDLE(dictionary_destroy(&(*host)->texture_name_dict));

  __FAILURE_HANDLE(ringbuffer_destroy(&(*host)->ringbuffer));
  __FAILURE_HANDLE(queue_destroy(&(*host)->work_queue));
  __FAILURE_HANDLE(queue_destroy(&(*host)->secondary_work_queue));

  __FAILURE_HANDLE(queue_worker_destroy(&(*host)->queue_worker_main));

  for (uint32_t queue_worker_id = 0; queue_worker_id < HOST_NUM_SECONDARY_QUEUE_WORKERS; queue_worker_id++) {
    __FAILURE_HANDLE(queue_worker_destroy(&(*host)->queue_worker_secondary[queue_worker_id]));
  }

  __FAILURE_HANDLE(array_destroy(&(*host)->queue_worker_secondary));

  uint32_t mesh_count;
  __FAILURE_HANDLE(array_get_num_elements((*host)->meshes, &mesh_count));

  for (uint32_t mesh_id = 0; mesh_id < mesh_count; mesh_id++) {
    __FAILURE_HANDLE(mesh_destroy(&(*host)->meshes[mesh_id]));
  }

  __FAILURE_HANDLE(array_destroy(&(*host)->meshes));

  uint32_t texture_count;
  __FAILURE_HANDLE(array_get_num_elements((*host)->textures, &texture_count));

  for (uint32_t tex_id = 0; tex_id < texture_count; tex_id++) {
    __FAILURE_HANDLE(texture_destroy(&(*host)->textures[tex_id]));
  }

  __FAILURE_HANDLE(array_destroy(&(*host)->textures));

  __FAILURE_HANDLE(scene_destroy(&(*host)->scene_caller));
  __FAILURE_HANDLE(scene_destroy(&(*host)->scene_host));

  __FAILURE_HANDLE(output_handler_destroy(&(*host)->output_handler));

  __FAILURE_HANDLE(host_free(host));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_start_new_render(LuminaryHost* host) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);

  QueueEntry entry;
  memset(&entry, 0, sizeof(QueueEntry));

  entry.name              = "Starting new render";
  entry.function          = (QueueEntryFunction) _host_start_new_render;
  entry.clear_func        = (QueueEntryFunction) 0;
  entry.args              = (void*) 0;
  entry.remove_duplicates = true;

  __FAILURE_HANDLE(queue_push(host->work_queue, &entry));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_device_count(LuminaryHost* host, uint32_t* device_count) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(device_count);

  __FAILURE_HANDLE(array_get_num_elements(host->device_manager->devices, device_count));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_device_info(LuminaryHost* host, uint32_t device_id, LuminaryDeviceInfo* info) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(info);

  uint32_t num_devices;
  __FAILURE_HANDLE(array_get_num_elements(host->device_manager->devices, &num_devices));

  if (device_id >= num_devices) {
    __RETURN_ERROR(LUMINARY_ERROR_INVALID_DEVICE, "Device ID exceeds number of devices.");
  }

  Device* device = host->device_manager->devices[device_id];

  info->is_main_device = device->is_main_device;
  info->is_unavailable = device->state == DEVICE_STATE_UNAVAILABLE;
  info->is_enabled     = device->state == DEVICE_STATE_ENABLED;

  static_assert(sizeof(info->name) >= 256 && sizeof(device->properties.name) >= 256, "Name buffers are too small.");
  memcpy(info->name, device->properties.name, 256);

  __FAILURE_HANDLE(device_memory_get_total_allocation_size(device->cuda_device, &info->allocated_memory_size));

  info->memory_size = device->properties.memory_size;

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_set_device_enable(LuminaryHost* host, uint32_t device_id, bool enable) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);

  uint32_t num_devices;
  __FAILURE_HANDLE(array_get_num_elements(host->device_manager->devices, &num_devices));

  if (device_id >= num_devices) {
    __RETURN_ERROR(LUMINARY_ERROR_INVALID_DEVICE, "Device ID exceeds number of devices.");
  }

  Device* device = host->device_manager->devices[device_id];

  if (device->is_main_device && enable == false) {
    __RETURN_ERROR(LUMINARY_ERROR_INVALID_API_ARGUMENT, "Main device cannot be disabled.");
  }

  // Device is already in the requested state
  if ((device->state == DEVICE_STATE_ENABLED) == enable)
    return LUMINARY_SUCCESS;

  if (device->state == DEVICE_STATE_UNAVAILABLE) {
    __RETURN_ERROR(LUMINARY_ERROR_INVALID_API_ARGUMENT, "Device is not available.");
  }

  // TODO: This needs to do the following: Queue a job that sets the state and then sets the Integration dirty flag.
  device->state = (enable) ? DEVICE_STATE_ENABLED : DEVICE_STATE_DISABLED;

  HostEnableDeviceArgs* args;
  __FAILURE_HANDLE(ringbuffer_allocate_entry(host->ringbuffer, sizeof(HostEnableDeviceArgs), (void**) &args));

  args->enable    = enable;
  args->device_id = device_id;

  QueueEntry entry;
  memset(&entry, 0, sizeof(QueueEntry));

  entry.name       = "Enabling device";
  entry.function   = (QueueEntryFunction) _host_enable_device_queue_work;
  entry.clear_func = (QueueEntryFunction) _host_enable_device_clear_work;
  entry.args       = args;

  __FAILURE_HANDLE(queue_push(host->work_queue, &entry));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _host_queue_load_obj_file(Host* host, Path* path, WavefrontArguments* wavefront_args) {
  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(path);
  __CHECK_NULL_ARGUMENT(wavefront_args);

  HostLoadObjArgs* args;
  __FAILURE_HANDLE(ringbuffer_allocate_entry(host->ringbuffer, sizeof(HostLoadObjArgs), (void**) &args));

  __FAILURE_HANDLE(path_copy(&args->path, path));

  args->wavefront_args = wavefront_args;

  QueueEntry entry;
  memset(&entry, 0, sizeof(QueueEntry));

  entry.name       = "Loading Obj";
  entry.function   = (QueueEntryFunction) _host_load_obj_file;
  entry.clear_func = (QueueEntryFunction) 0;
  entry.args       = args;

  __FAILURE_HANDLE(queue_push(host->work_queue, &entry));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_load_obj_file(Host* host, Path* path) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(path);

  WavefrontArguments* args;
  __FAILURE_HANDLE(wavefront_arguments_create(&args));

  __FAILURE_HANDLE(_host_queue_load_obj_file(host, path, args));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_load_lum_file(Host* host, const Path* path, LuminaryPromise** promise) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(path);

  HostLoadLumFileArgs* args;
  __FAILURE_HANDLE(host_malloc(&args, sizeof(HostLoadLumFileArgs)));
  __FAILURE_HANDLE(path_copy(&args->path, path));

  Promise* completion = NULL;
  args->completion    = NULL;
  if (promise) {
    __FAILURE_HANDLE(promise_create(&completion));
    __FAILURE_HANDLE(promise_retain(completion));
    args->completion = completion;
  }

  QueueEntry entry = {.name = "Loading Lum File", .function = (QueueEntryFunction) _host_load_lum_file, .args = args};
  __FAILURE_HANDLE(queue_push(host->work_queue, &entry));

  if (promise)
    *promise = completion;

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_current_sample_time(Host* host, double* time) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);

  __FAILURE_HANDLE(sample_time_get_time(host->device_manager->sample_time, time));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_render_stats(Host* host, LuminaryRenderStats* stats) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(stats);

  memset(stats, 0, sizeof(LuminaryRenderStats));

  __FAILURE_HANDLE(sample_time_get_time(host->device_manager->sample_time, &stats->current_sample_time));

  DeviceManager* dm = host->device_manager;
  if (dm && dm->devices) {
    uint32_t device_count = 0;
    __FAILURE_HANDLE(array_get_num_elements(dm->devices, &device_count));
    if (dm->main_device_index < device_count) {
      Device* main_device = dm->devices[dm->main_device_index];
      if (main_device && main_device->context && main_device->context->renderer) {
        __FAILURE_HANDLE(device_renderer_get_final_frame_stats(main_device->context->renderer, &stats->final_frame));
      }
    }
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_num_queue_workers(const LuminaryHost* host, uint32_t* num_queue_workers) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(num_queue_workers);

  *num_queue_workers = LUMINARY_TOTAL_NUM_QUEUE_WORKERS;

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_queue_worker_name(const LuminaryHost* host, uint32_t queue_worker_id, const char** string) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(string);

  if (queue_worker_id >= LUMINARY_TOTAL_NUM_QUEUE_WORKERS) {
    __RETURN_ERROR(LUMINARY_ERROR_INVALID_API_ARGUMENT, "Queue worker ID %u is invalid.", queue_worker_id);
  }

  QueueWorker* queue_worker;

  switch (queue_worker_id) {
    case 0:
      queue_worker = host->queue_worker_main;
      break;
    case 1:
      queue_worker = host->device_manager->queue_worker_main;
      break;
    default:
      queue_worker = host->queue_worker_secondary[queue_worker_id - 2];
      break;
  }

  __FAILURE_HANDLE(thread_status_get_worker_name(queue_worker->thread_status, string));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_queue_worker_string(const LuminaryHost* host, uint32_t queue_worker_id, const char** string) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(string);

  if (queue_worker_id >= LUMINARY_TOTAL_NUM_QUEUE_WORKERS) {
    __RETURN_ERROR(LUMINARY_ERROR_INVALID_API_ARGUMENT, "Queue worker ID %u is invalid.", queue_worker_id);
  }

  QueueWorker* queue_worker;

  switch (queue_worker_id) {
    case 0:
      queue_worker = host->queue_worker_main;
      break;
    case 1:
      queue_worker = host->device_manager->queue_worker_main;
      break;
    default:
      queue_worker = host->queue_worker_secondary[queue_worker_id - 2];
      break;
  }

  __FAILURE_HANDLE(thread_status_get_string(queue_worker->thread_status, string));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_queue_worker_time(const Host* host, uint32_t queue_worker_id, double* time) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(time);

  if (queue_worker_id >= LUMINARY_TOTAL_NUM_QUEUE_WORKERS) {
    __RETURN_ERROR(LUMINARY_ERROR_INVALID_API_ARGUMENT, "Queue worker ID %u is invalid.", queue_worker_id);
  }

  QueueWorker* queue_worker;

  switch (queue_worker_id) {
    case 0:
      queue_worker = host->queue_worker_main;
      break;
    case 1:
      queue_worker = host->device_manager->queue_worker_main;
      break;
    default:
      queue_worker = host->queue_worker_secondary[queue_worker_id - 2];
      break;
  }

  __FAILURE_HANDLE(thread_status_get_time(queue_worker->thread_status, time));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_acquire_scene_lock(Host* host, bool* success) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(success);

  if (host->scene_locked_by_caller) {
    *success = true;
    return LUMINARY_SUCCESS;
  }

  scene_lock_all_non_blocking(host->scene_caller, success);

  host->scene_locked_by_caller = *success;

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_release_scene_lock(Host* host) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);

  if (host->scene_locked_by_caller) {
    __FAILURE_HANDLE(scene_unlock_all(host->scene_caller));
    host->scene_locked_by_caller = false;
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_settings(Host* host, RendererSettings* settings) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(settings);

  __FAILURE_HANDLE(scene_get(host->scene_caller, settings, SCENE_ENTITY_SETTINGS));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_set_settings(Host* host, const RendererSettings* settings) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(settings);

  __FAILURE_HANDLE(_host_set_scene_entity(host, (void*) settings, SCENE_ENTITY_SETTINGS));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_camera(Host* host, Camera* camera) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(camera);

  __FAILURE_HANDLE(scene_get(host->scene_caller, camera, SCENE_ENTITY_CAMERA));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_set_camera(Host* host, const Camera* camera) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(camera);

  __FAILURE_HANDLE(_host_set_scene_entity(host, (void*) camera, SCENE_ENTITY_CAMERA));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_ocean(Host* host, Ocean* ocean) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(ocean);

  __FAILURE_HANDLE(scene_get(host->scene_caller, ocean, SCENE_ENTITY_OCEAN));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_set_ocean(Host* host, const Ocean* ocean) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(ocean);

  __FAILURE_HANDLE(_host_set_scene_entity(host, (void*) ocean, SCENE_ENTITY_OCEAN));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_sky(Host* host, Sky* sky) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(sky);

  __FAILURE_HANDLE(scene_get(host->scene_caller, sky, SCENE_ENTITY_SKY));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_set_sky(Host* host, const Sky* sky) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(sky);

  __FAILURE_HANDLE(_host_set_scene_entity(host, (void*) sky, SCENE_ENTITY_SKY));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_cloud(Host* host, Cloud* cloud) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(cloud);

  __FAILURE_HANDLE(scene_get(host->scene_caller, cloud, SCENE_ENTITY_CLOUD));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_set_cloud(Host* host, const Cloud* cloud) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(cloud);

  __FAILURE_HANDLE(_host_set_scene_entity(host, (void*) cloud, SCENE_ENTITY_CLOUD));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_fog(Host* host, Fog* fog) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(fog);

  __FAILURE_HANDLE(scene_get(host->scene_caller, fog, SCENE_ENTITY_FOG));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_set_fog(Host* host, const Fog* fog) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(fog);

  __FAILURE_HANDLE(_host_set_scene_entity(host, (void*) fog, SCENE_ENTITY_FOG));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_particles(Host* host, Particles* particles) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(particles);

  __FAILURE_HANDLE(scene_get(host->scene_caller, particles, SCENE_ENTITY_PARTICLES));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_set_particles(Host* host, const Particles* particles) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(particles);

  __FAILURE_HANDLE(_host_set_scene_entity(host, (void*) particles, SCENE_ENTITY_PARTICLES));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_material(Host* host, uint16_t id, LuminaryMaterial* material) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(material);

  __FAILURE_HANDLE(scene_get_entry(host->scene_caller, material, SCENE_ENTITY_MATERIALS, id));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_set_material(Host* host, uint16_t id, const LuminaryMaterial* material) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(material);

  __FAILURE_HANDLE(_host_set_scene_entity_entry(host, (void*) material, SCENE_ENTITY_MATERIALS, id));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_material_from_name(Host* host, const char* name, uint16_t* id) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(name);
  __CHECK_NULL_ARGUMENT(id);

  uint32_t dict_id;
  bool found;
  __FAILURE_HANDLE(dictionary_find_by_name(host->material_name_dict, name, &dict_id, &found));

  if (found) {
    __DEBUG_ASSERT(dict_id < 0x10000);

    *id = (uint16_t) dict_id;

    return LUMINARY_SUCCESS;
  }

  Material mat;
  __FAILURE_HANDLE(material_get_default(&mat));

  uint32_t new_id;
  __FAILURE_HANDLE(scene_add_entry(host->scene_caller, &mat, SCENE_ENTITY_MATERIALS, &new_id));

  if (new_id >= MATERIAL_ID_INVALID)
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Exceeded max number of materials.");

  __FAILURE_HANDLE(dictionary_add_entry(host->material_name_dict, new_id, name));

  *id = (uint16_t) new_id;

  __FAILURE_HANDLE(host_update_scene(host));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_material_name(Host* host, uint16_t id, const char** name) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(name);

  *name = NULL;

  bool found;
  __FAILURE_HANDLE(dictionary_find_by_id(host->material_name_dict, id, name, &found));

  if (found == false) {
    *name = NULL;
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_request_material_preview(
  Host* host, uint16_t material_id, uint32_t width, uint32_t height, uint32_t* pixels, LuminaryPromise** promise) {
  LUMINARY_HOST_API_ENTRY

  return host_material_preview_request(host, material_id, width, height, pixels, promise);
}

LuminaryResult luminary_host_get_instance(Host* host, uint32_t id, LuminaryInstance* instance) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(instance);

  MeshInstance mesh_instance;
  __FAILURE_HANDLE(scene_get_entry(host->scene_caller, &mesh_instance, SCENE_ENTITY_INSTANCES, id));

  __FAILURE_HANDLE(mesh_instance_to_public_api_instance(instance, &mesh_instance));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_set_instance(Host* host, uint32_t id, const LuminaryInstance* instance) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(instance);

  MeshInstance mesh_instance;
  __FAILURE_HANDLE(mesh_instance_from_public_api_instance(&mesh_instance, instance));

  __FAILURE_HANDLE(_host_set_scene_entity_entry(host, (void*) &mesh_instance, SCENE_ENTITY_INSTANCES, id));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_instance_from_name(LuminaryHost* host, const char* name, uint32_t* id) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(name);
  __CHECK_NULL_ARGUMENT(id);

  uint32_t dict_id;
  bool found;
  __FAILURE_HANDLE(dictionary_find_by_name(host->mesh_instance_name_dict, name, &dict_id, &found));

  if (found) {
    *id = dict_id;
    return LUMINARY_SUCCESS;
  }

  MeshInstance instance;
  __FAILURE_HANDLE(mesh_instance_get_default(&instance));

  uint32_t new_id;
  __FAILURE_HANDLE(scene_add_entry(host->scene_caller, &instance, SCENE_ENTITY_INSTANCES, &new_id));

  __FAILURE_HANDLE(dictionary_add_entry(host->mesh_instance_name_dict, new_id, name));

  *id = new_id;

  __FAILURE_HANDLE(host_update_scene(host));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_instance_name(Host* host, uint32_t id, const char** name) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(name);

  *name = NULL;

  bool found;
  __FAILURE_HANDLE(dictionary_find_by_id(host->mesh_instance_name_dict, id, name, &found));

  if (found == false) {
    *name = NULL;
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_mesh_from_name(LuminaryHost* host, const char* name, uint32_t* id) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(name);
  __CHECK_NULL_ARGUMENT(id);

  bool found;
  __FAILURE_HANDLE(dictionary_find_by_name(host->mesh_name_dict, name, id, &found));

  if (found == false) {
    *id = MESH_ID_INVALID;
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_mesh_name(Host* host, uint32_t id, const char** name) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(name);

  *name = NULL;

  bool found;
  __FAILURE_HANDLE(dictionary_find_by_id(host->mesh_name_dict, id, name, &found));

  if (found == false) {
    *name = NULL;
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_mesh_properties(Host* host, uint32_t id, LuminaryMeshProperties* properties) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(properties);

  uint32_t num_meshes;
  __FAILURE_HANDLE(array_get_num_elements(host->meshes, &num_meshes));

  if (id >= num_meshes) {
    __RETURN_ERROR(LUMINARY_ERROR_INVALID_API_ARGUMENT, "Mesh ID %u is out of bounds (num_meshes=%u).", id, num_meshes);
  }

  *properties = host->meshes[id]->properties;

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_num_meshes(Host* host, uint32_t* num_meshes) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(num_meshes);

  __FAILURE_HANDLE(array_get_num_elements(host->meshes, num_meshes));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_num_materials(Host* host, uint32_t* num_materials) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(num_materials);

  __FAILURE_HANDLE(scene_get_entry_count(host->scene_caller, SCENE_ENTITY_MATERIALS, num_materials));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_num_instances(Host* host, uint32_t* num_instances) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(num_instances);

  __FAILURE_HANDLE(scene_get_entry_count(host->scene_caller, SCENE_ENTITY_INSTANCES, num_instances));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_output_properties(LuminaryHost* host, LuminaryOutputProperties* properties) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(properties);

  __FAILURE_HANDLE(output_handler_get_properties(host->output_handler, properties));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_set_output_properties(Host* host, LuminaryOutputProperties properties) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);

  __FAILURE_HANDLE(output_handler_set_properties(host->output_handler, properties));
  __FAILURE_HANDLE(device_manager_set_output_properties(host->device_manager, properties));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_auxiliary_output_properties(
  Host* host, LuminaryAuxiliaryOutputType auxiliary_type, LuminaryAuxiliaryOutputProperties* properties) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(properties);

  __FAILURE_HANDLE(output_handler_get_auxiliary_properties(host->output_handler, (uint32_t) auxiliary_type, properties));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_set_auxiliary_output_properties(
  Host* host, LuminaryAuxiliaryOutputType auxiliary_type, LuminaryAuxiliaryOutputProperties properties) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);

  __FAILURE_HANDLE(output_handler_set_auxiliary_properties(host->output_handler, (uint32_t) auxiliary_type, properties));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_request_output(
  Host* host, LuminaryOutputRequestProperties properties, LuminaryPromise** promise, LuminaryOutputRequestHandle* request_handle) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(promise);
  __CHECK_NULL_ARGUMENT(request_handle);

  uint32_t promise_handle;
  LuminaryOutputRequestHandle new_handle;
  Promise* completion;
  __FAILURE_HANDLE(output_handler_add_request(host->output_handler, &promise_handle, &completion, &new_handle));

  HostAddOutputRequestArgs* args;
  __FAILURE_HANDLE(ringbuffer_allocate_entry(host->ringbuffer, sizeof(HostAddOutputRequestArgs), (void**) &args));

  args->props          = properties;
  args->promise_handle = promise_handle;

  QueueEntry entry;
  memset(&entry, 0, sizeof(QueueEntry));

  entry.name       = "Add Output Request";
  entry.function   = (QueueEntryFunction) _host_add_output_request_queue_work;
  entry.clear_func = (QueueEntryFunction) _host_add_output_request_clear_work;
  entry.args       = (void*) args;

  __FAILURE_HANDLE(queue_push(host->work_queue, &entry));

  *promise        = completion;
  *request_handle = new_handle;

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_retrieve_output(Host* host, LuminaryOutputRequestHandle request_handle, LuminaryOutputHandle* output_handle) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(output_handle);

  return output_handler_retrieve(host->output_handler, request_handle, output_handle);
}

LuminaryResult luminary_host_acquire_output(Host* host, LuminaryOutputHandle* output_handle) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(output_handle);

  __FAILURE_HANDLE(output_handler_acquire_recurring(host->output_handler, output_handle));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_acquire_auxiliary_output(
  Host* host, LuminaryAuxiliaryOutputType auxiliary_type, LuminaryOutputHandle* output_handle) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(output_handle);

  __FAILURE_HANDLE(output_handler_acquire_auxiliary_recurring(host->output_handler, (uint32_t) auxiliary_type, output_handle));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_image(LuminaryHost* host, LuminaryOutputHandle output_handle, Image* image) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(image);

  __FAILURE_HANDLE(output_handler_get_image(host->output_handler, output_handle, image));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_release_output(Host* host, LuminaryOutputHandle output_handle) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);

  __FAILURE_HANDLE(output_handler_release(host->output_handler, output_handle));

  return LUMINARY_SUCCESS;
}

static float _host_bfloat16_to_float32(uint16_t val) {
  float float32;

  memset(&float32, 0, sizeof(float));

#if ENDIAN_ORDER == BIG_ENDIAN
  memcpy(&float32, &val, sizeof(uint16_t));
#else
  memcpy(((uint8_t*) (&float32)) + sizeof(float) - sizeof(uint16_t), &val, sizeof(uint16_t));
#endif

  return float32;
}

LuminaryResult luminary_host_get_pixel_info(Host* host, uint16_t x, uint16_t y, LuminaryPixelQueryResult* result) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(result);

  Device* device = host->device_manager->devices[host->device_manager->main_device_index];

  GBufferMetaData meta_data;
  __FAILURE_HANDLE(device_get_gbuffer_meta(device, x, y, &meta_data));

  const LuminaryVec3 rel_hit_pos = {
    .x = _host_bfloat16_to_float32(meta_data.rel_hit_x_bfloat16),
    .y = _host_bfloat16_to_float32(meta_data.rel_hit_y_bfloat16),
    .z = _host_bfloat16_to_float32(meta_data.rel_hit_z_bfloat16)};

  const bool depth_is_valid       = isfinite(meta_data.depth) && (meta_data.depth != DEPTH_INVALID);
  const bool rel_hit_pos_is_valid = isfinite(rel_hit_pos.x) && isfinite(rel_hit_pos.y) && isfinite(rel_hit_pos.z);

  result->pixel_query_is_valid =
    rel_hit_pos_is_valid && (depth_is_valid || (meta_data.instance_id != 0xFFFFFFFF) || (meta_data.material_id != MATERIAL_ID_INVALID));

  if (result->pixel_query_is_valid) {
    result->depth       = depth_is_valid ? meta_data.depth : DEPTH_INVALID;
    result->instance_id = meta_data.instance_id;
    result->material_id = meta_data.material_id;
    result->rel_hit_pos = rel_hit_pos;
  }
  else {
    result->depth       = DEPTH_INVALID;
    result->instance_id = 0xFFFFFFFF;
    result->material_id = MATERIAL_ID_INVALID;
    result->rel_hit_pos = (LuminaryVec3) {.x = 0.0f, .y = 0.0f, .z = 0.0f};
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult host_queue_output_copy_from_device(Host* host, OutputDescriptor descriptor) {
  __CHECK_NULL_ARGUMENT(host);

  OutputDescriptor* args;
  __FAILURE_HANDLE(ringbuffer_allocate_entry(host->ringbuffer, sizeof(OutputDescriptor), (void**) &args));

  memcpy(args, &descriptor, sizeof(OutputDescriptor));

  QueueEntry entry;
  memset(&entry, 0, sizeof(QueueEntry));

  entry.name       = "Copy Output";
  entry.function   = (QueueEntryFunction) _host_copy_output_queue_work;
  entry.clear_func = (QueueEntryFunction) _host_copy_output_clear_work;
  entry.args       = (void*) args;

  LuminaryResult result = queue_push(host->work_queue, &entry);
  if (result != LUMINARY_SUCCESS) {
    LuminaryResult release_result = ringbuffer_release_entry(host->ringbuffer, sizeof(OutputDescriptor));
    return (release_result != LUMINARY_SUCCESS) ? release_result : result;
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult host_get_auxiliary_output_properties(
  Host* host, LuminaryAuxiliaryOutputType auxiliary_type, LuminaryAuxiliaryOutputProperties* properties) {
  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(properties);

  return output_handler_get_auxiliary_properties(host->output_handler, (uint32_t) auxiliary_type, properties);
}

LuminaryResult host_publish_auxiliary_output(
  Host* host, LuminaryAuxiliaryOutputType auxiliary_type, const ARGB8* data, uint32_t width, uint32_t height, float progress, float time) {
  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(data);

  OutputDescriptor descriptor;
  memset(&descriptor, 0, sizeof(OutputDescriptor));
  descriptor.is_recurring_output   = true;
  descriptor.is_auxiliary_output   = true;
  descriptor.auxiliary_output_type = (uint32_t) auxiliary_type;
  descriptor.promise_handle        = LUMINARY_OUTPUT_HANDLE_INVALID;
  descriptor.meta_data.width       = width;
  descriptor.meta_data.height      = height;
  descriptor.meta_data.progress    = progress;
  descriptor.meta_data.time        = time;

  uint32_t handle;
  __FAILURE_HANDLE(output_handler_acquire_new(host->output_handler, descriptor, &handle));

  Image dst;
  __FAILURE_HANDLE(output_handler_get_image(host->output_handler, handle, &dst));

  memcpy(dst.buffer, data, (size_t) width * height * sizeof(ARGB8));

  __FAILURE_HANDLE(output_handler_release_new(host->output_handler, handle));
  __FAILURE_HANDLE(output_handler_set_auxiliary_active(host->output_handler, (uint32_t) auxiliary_type, true));

  return LUMINARY_SUCCESS;
}

LuminaryResult host_set_auxiliary_output_active(Host* host, LuminaryAuxiliaryOutputType auxiliary_type, bool active) {
  __CHECK_NULL_ARGUMENT(host);

  return output_handler_set_auxiliary_active(host->output_handler, (uint32_t) auxiliary_type, active);
}

LuminaryResult luminary_host_get_texture(LuminaryHost* host, LuminaryPath* path, uint16_t* id) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(path);
  __CHECK_NULL_ARGUMENT(id);

  const char* tex_file_path;
  __FAILURE_HANDLE(luminary_path_apply(path, (const char*) 0, &tex_file_path));

  uint32_t existing_tex_id;
  bool found;
  __FAILURE_HANDLE(dictionary_find_by_name(host->texture_name_dict, tex_file_path, &existing_tex_id, &found));

  if (found) {
    __DEBUG_ASSERT(existing_tex_id < TEXTURE_ID_INVALID);

    *id = existing_tex_id;

    return LUMINARY_SUCCESS;
  }

  Texture* tex;
  __FAILURE_HANDLE(texture_create(&tex));

  uint32_t new_texture_id;
  __FAILURE_HANDLE(array_get_num_elements(host->textures, &new_texture_id));

  if (new_texture_id >= TEXTURE_ID_INVALID) {
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Too many textures.");
  }

  __FAILURE_HANDLE(dictionary_add_entry(host->texture_name_dict, new_texture_id, tex_file_path));

  __FAILURE_HANDLE(array_push(&host->textures, &tex));

  tex->mipmap = TEXTURE_MIPMAP_MODE_GENERATE;

  __FAILURE_HANDLE(texture_load_async(tex, host->work_queue, tex_file_path));

  *id = new_texture_id;

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_texture_preview(Host* host, uint16_t id, const uint32_t** pixels, uint32_t* width, uint32_t* height) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(pixels);
  __CHECK_NULL_ARGUMENT(width);
  __CHECK_NULL_ARGUMENT(height);

  *pixels = NULL;
  *width  = 0;
  *height = 0;

  if (id == TEXTURE_ID_INVALID || host->textures == NULL) {
    return LUMINARY_SUCCESS;
  }

  uint32_t tex_count = 0;
  __FAILURE_HANDLE(array_get_num_elements(host->textures, &tex_count));

  if (id >= tex_count) {
    return LUMINARY_SUCCESS;
  }

  atomic_thread_fence(memory_order_acquire);

  const Texture* tex = host->textures[id];
  if (tex == NULL || tex->status != TEXTURE_STATUS_NONE || tex->preview_pixels == NULL) {
    return LUMINARY_SUCCESS;
  }

  *pixels = tex->preview_pixels;
  *width  = tex->preview_width;
  *height = tex->preview_height;

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_save_as_lumV5(Host* host, Path* path) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);
  __CHECK_NULL_ARGUMENT(path);

  LumSerializer* serializer;
  __FAILURE_HANDLE(lum_serializer_create(&serializer));
  __FAILURE_HANDLE(lum_serializer_serialize(serializer, host, path));
  __FAILURE_HANDLE(lum_serializer_store(serializer, path));
  __FAILURE_HANDLE(lum_serializer_destroy(&serializer));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_request_sky_hdri_build(Host* host) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);

  __FAILURE_HANDLE(scene_set_hdri_dirty(host->scene_caller));
  __FAILURE_HANDLE(host_update_scene(host));

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_host_get_last_error(Host* host) {
  LUMINARY_HOST_API_ENTRY

  __CHECK_NULL_ARGUMENT(host);

  LuminaryResult result;
  error_registry_get_last(host->id, &result);

  return result;
}
