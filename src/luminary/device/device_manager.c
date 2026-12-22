#include "device_manager.h"

#include "device_structs.h"
#include "device_utils.h"
#include "host/internal_host.h"
#include "internal_error.h"
#include "scene.h"

#define DEVICE_MANAGER_RINGBUFFER_SIZE (0x100000ull)
#define DEVICE_MANAGER_QUEUE_SIZE (0x400ull)

static bool _device_manager_queue_entry_equal_operator(QueueEntry* left, QueueEntry* right) {
  return (left->function == right->function);
}

////////////////////////////////////////////////////////////////////
// Internal utility functions
////////////////////////////////////////////////////////////////////

static LuminaryResult _device_manager_select_main_device(DeviceManager* device_manager) {
  __CHECK_NULL_ARGUMENT(device_manager);

  uint32_t num_devices;
  __FAILURE_HANDLE(array_get_num_elements(device_manager->devices, &num_devices));

  DeviceArch max_arch      = DEVICE_ARCH_UNKNOWN;
  size_t max_memory        = 0;
  uint32_t selected_device = 0xFFFFFFFF;

  for (uint32_t device_id = 0; device_id < num_devices; device_id++) {
    const Device* device = device_manager->devices[device_id];

    if (device->state != DEVICE_STATE_ENABLED)
      continue;

    if ((device->properties.arch > max_arch) || (device->properties.arch == max_arch && device->properties.memory_size > max_memory)) {
      max_arch   = device->properties.arch;
      max_memory = device->properties.memory_size;

      selected_device = device_id;
    }
  }

  if (selected_device == 0xFFFFFFFF) {
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "No device could be selected as the main device.");
  }

  device_manager->main_device_index = selected_device;

  __FAILURE_HANDLE(device_register_as_main(device_manager->devices[device_manager->main_device_index]));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_manager_update_scene_entity_on_devices(DeviceManager* device_manager, void* object, SceneEntity entity) {
  __CHECK_NULL_ARGUMENT(device_manager);
  __CHECK_NULL_ARGUMENT(object);

  uint32_t device_count;
  __FAILURE_HANDLE(array_get_num_elements(device_manager->devices, &device_count));

  for (uint32_t device_id = 0; device_id < device_count; device_id++) {
    __FAILURE_HANDLE(device_update_scene_entity(device_manager->devices[device_id], object, entity));
  }

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_manager_handle_device_material_updates(DeviceManager* device_manager) {
  __CHECK_NULL_ARGUMENT(device_manager);

  ARRAY MaterialUpdate* material_updates;
  __FAILURE_HANDLE(scene_get_list_changes(device_manager->scene_device, (void**) &material_updates, SCENE_ENTITY_MATERIALS));

  __FAILURE_HANDLE(material_manager_add_updates(device_manager->materials, material_updates));

  uint32_t device_count;
  __FAILURE_HANDLE(array_get_num_elements(device_manager->devices, &device_count));

  for (uint32_t device_id = 0; device_id < device_count; device_id++) {
    __FAILURE_HANDLE(device_update_materials(device_manager->devices[device_id], device_manager->materials));
  }

  __FAILURE_HANDLE(material_manager_clear_updates(device_manager->materials));

  uint32_t num_material_updates;
  __FAILURE_HANDLE(array_get_num_elements(material_updates, &num_material_updates));

  for (uint32_t material_update_id = 0; material_update_id < num_material_updates; material_update_id++) {
    __FAILURE_HANDLE(light_tree_update_cache_material(device_manager->light_tree, material_updates + material_update_id));
  }

  __FAILURE_HANDLE(array_destroy(&material_updates));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_manager_handle_device_instance_updates(DeviceManager* device_manager) {
  __CHECK_NULL_ARGUMENT(device_manager);

  ARRAY MeshInstanceUpdate* instance_updates;
  __FAILURE_HANDLE(scene_get_list_changes(device_manager->scene_device, (void**) &instance_updates, SCENE_ENTITY_INSTANCES));

  __FAILURE_HANDLE(mesh_instance_manager_add_updates(device_manager->instances, instance_updates));

  uint32_t device_count;
  __FAILURE_HANDLE(array_get_num_elements(device_manager->devices, &device_count));

  for (uint32_t device_id = 0; device_id < device_count; device_id++) {
    __FAILURE_HANDLE(device_update_instances(device_manager->devices[device_id], device_manager->instances));
  }

  __FAILURE_HANDLE(mesh_instance_manager_clear_updates(device_manager->instances));

  uint32_t num_instance_updates;
  __FAILURE_HANDLE(array_get_num_elements(instance_updates, &num_instance_updates));

  for (uint32_t instance_update_id = 0; instance_update_id < num_instance_updates; instance_update_id++) {
    __FAILURE_HANDLE(light_tree_update_cache_instance(device_manager->light_tree, instance_updates + instance_update_id));
  }

  __FAILURE_HANDLE(array_destroy(&instance_updates));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_manager_handle_device_render_continue(DeviceManager* device_manager, DeviceRenderCallbackData* data) {
  __CHECK_NULL_ARGUMENT(device_manager);
  __CHECK_NULL_ARGUMENT(data);

  Device* device = device_manager->devices[data->common.device_index];

  bool callback_is_valid = false;
  __FAILURE_HANDLE(device_validate_render_callback(device, data, &callback_is_valid));

  if (callback_is_valid == false)
    return LUMINARY_SUCCESS;

  if (device->is_main_device) {
    __FAILURE_HANDLE(device_handle_result_sharing(device, device_manager->result_interface));
    __FAILURE_HANDLE(device_finish_render_iteration(device, device_manager->adaptive_sampler, data));
  }
  else {
    __FAILURE_HANDLE(device_finish_render_iteration(device, device_manager->adaptive_sampler, data));
    __FAILURE_HANDLE(device_handle_result_sharing(device, device_manager->result_interface));
  }

  if (device->context->renderer->args.enable_error_threshold && device->context->renderer->error_threshold.finished) {
    bool all_flushed = false;
    __FAILURE_HANDLE(adaptive_sampler_mark_error_threshold_device_flushed(device_manager->adaptive_sampler, device->index, &all_flushed));

    Device* main_device = device_manager->devices[device_manager->main_device_index];
    if (all_flushed && main_device->context->renderer->error_threshold.finished) {
      CUDA_FAILURE_HANDLE(cuCtxPushCurrent(main_device->cuda_ctx));
      __FAILURE_HANDLE(device_result_interface_gather_results(device_manager->result_interface, main_device));
      CUDA_FAILURE_HANDLE(cuCtxPopCurrent(&main_device->cuda_ctx));

      const uint32_t output_event_id = (main_device->context->renderer->event_id > 0) ? (main_device->context->renderer->event_id - 1) : 0;
      __FAILURE_HANDLE(device_context_output_sample(main_device->context, output_event_id));
    }

    return LUMINARY_SUCCESS;
  }

  __FAILURE_HANDLE(device_continue_render(device));

  return LUMINARY_SUCCESS;
}

static void _device_manager_render_continue_callback(DeviceRenderCallbackData* data) {
  // Ignore callbacks if we are shutting down.
  if (data->common.device_manager->is_shutdown)
    return;

  QueueEntry entry;
  memset(&entry, 0, sizeof(QueueEntry));

  entry.name                  = "Handle Device Render Continue";
  entry.function              = (QueueEntryFunction) _device_manager_handle_device_render_continue;
  entry.clear_func            = (QueueEntryFunction) 0;
  entry.args                  = (void*) data;
  entry.queuer_cannot_execute = true;

  LuminaryResult result = device_manager_queue_work(data->common.device_manager, &entry);

  if (result) {
    // TODO: Do proper handling.
    error_message("Failed to queue _device_manager_handle_device_render_continue.");
  }
}

static LuminaryResult _device_manager_handle_device_render_finished(DeviceManager* device_manager, DeviceRenderCallbackData* data) {
  __CHECK_NULL_ARGUMENT(device_manager);
  __CHECK_NULL_ARGUMENT(data);

  Device* device = device_manager->devices[data->common.device_index];

  if (device->state != DEVICE_STATE_ENABLED)
    return LUMINARY_SUCCESS;

  if (device->state_abort && device->is_main_device == false)
    return LUMINARY_SUCCESS;

  __FAILURE_HANDLE(device_update_render_time(device, data));
  __FAILURE_HANDLE(sample_time_set_time(device_manager->sample_time, data->common.device_index, device->context->renderer->last_time));

  return LUMINARY_SUCCESS;
}

static void _device_manager_render_finished_callback(DeviceRenderCallbackData* data) {
  // Ignore callbacks if we are shutting down.
  if (data->common.device_manager->is_shutdown)
    return;

  QueueEntry entry;
  memset(&entry, 0, sizeof(QueueEntry));

  entry.name                  = "Handle Device Render Finished";
  entry.function              = (QueueEntryFunction) _device_manager_handle_device_render_finished;
  entry.clear_func            = (QueueEntryFunction) 0;
  entry.args                  = (void*) data;
  entry.queuer_cannot_execute = true;

  LuminaryResult result = device_manager_queue_work(data->common.device_manager, &entry);

  if (result) {
    // TODO: Do proper handling.
    error_message("Failed to queue _device_manager_handle_device_render_finished.");
  }
}

static LuminaryResult _device_manager_handle_device_output_queue_work(DeviceManager* device_manager, DeviceOutputCallbackData* data) {
  __CHECK_NULL_ARGUMENT(device_manager);
  __CHECK_NULL_ARGUMENT(data);

  Device* device = device_manager->devices[data->common.device_index];

  __FAILURE_HANDLE(device_renderer_get_render_time(device->context->renderer, data->render_event_id, &data->descriptor.meta_data.time));
  __FAILURE_HANDLE(host_queue_output_copy_from_device(device_manager->host, data->descriptor));

  // The host is now the owner of the handle.
  data->descriptor.data_handle = (VaultHandle*) 0;

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_manager_handle_device_output_clear_work(DeviceManager* device_manager, DeviceOutputCallbackData* data) {
  __CHECK_NULL_ARGUMENT(device_manager);
  __CHECK_NULL_ARGUMENT(data);

  // If we skipped execution, it is our job to destroy the handle, else the handle would be destroyed by the host.
  if (data->descriptor.data_handle != (VaultHandle*) 0) {
    __FAILURE_HANDLE(vault_handle_destroy(&data->descriptor.data_handle));
  }

  if (data->descriptor.is_recurring_output == false) {
    __FAILURE_HANDLE(host_free(&data));
  }

  return LUMINARY_SUCCESS;
}

static void _device_manager_output_callback(DeviceOutputCallbackData* data) {
  // Don't output aborted outputs unless it is the first output.
  const bool skip_execution =
    data->common.device_manager->devices[data->common.device_index]->state_abort && !data->descriptor.meta_data.is_first_output;

  QueueEntry entry;
  memset(&entry, 0, sizeof(QueueEntry));

  entry.name                  = "Handle Device Output";
  entry.function              = (QueueEntryFunction) _device_manager_handle_device_output_queue_work;
  entry.clear_func            = (QueueEntryFunction) _device_manager_handle_device_output_clear_work;
  entry.args                  = (void*) data;
  entry.queuer_cannot_execute = true;
  entry.skip_execution        = skip_execution;

  LuminaryResult result = device_manager_queue_work(data->common.device_manager, &entry);

  if (result) {
    // TODO: Do proper handling.
    error_message("Failed to queue _device_manager_handle_device_output.");
  }
}

////////////////////////////////////////////////////////////////////
// Queue work functions
////////////////////////////////////////////////////////////////////

static LuminaryResult _device_manager_sky_hdri_progress_callback(
  void* user_data, const ARGB8* image, uint32_t width, uint32_t height, float progress) {
  DeviceManager* device_manager = (DeviceManager*) user_data;
  __CHECK_NULL_ARGUMENT(device_manager);

  return host_publish_auxiliary_output(device_manager->host, LUMINARY_AUXILIARY_OUTPUT_SKY_HDRI, image, width, height, progress, 0.0f);
}

static LuminaryResult _device_manager_handle_scene_updates_deferred_work(DeviceManager* device_manager, void* args, bool* defer_execution) {
  __CHECK_NULL_ARGUMENT(device_manager);

  LUM_UNUSED(args);

  Device* device = device_manager->devices[device_manager->main_device_index];

  uint32_t renderer_status;
  __FAILURE_HANDLE(device_renderer_get_status(device->context->renderer, &renderer_status));

  *defer_execution = (renderer_status & DEVICE_RENDERER_STATUS_FLAG_FIRST_SAMPLE) != 0;

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_manager_handle_scene_updates_queue_work(DeviceManager* device_manager, void* args) {
  __CHECK_NULL_ARGUMENT(device_manager);

  LUM_UNUSED(args);

  Scene* scene = device_manager->scene_device;

  SceneEntityCover entity_buffer;
  DeviceSceneEntityCover device_entity_buffer;

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(scene_lock_all(scene));

  uint32_t device_count;
  __FAILURE_HANDLE_CRITICAL(array_get_num_elements(device_manager->devices, &device_count));

  SceneDirtyFlags flags;
  __FAILURE_HANDLE_CRITICAL(scene_get_dirty_flags(scene, &flags));

  if (flags & SCENE_DIRTY_FLAG_INTEGRATION) {
    for (uint32_t device_id = 0; device_id < device_count; device_id++) {
      __FAILURE_HANDLE_CRITICAL(device_context_request_abort(device_manager->devices[device_id]->context));
    }

    for (uint32_t device_id = 0; device_id < device_count; device_id++) {
      __FAILURE_HANDLE_CRITICAL(device_context_wait_for_abort_submission(device_manager->devices[device_id]->context));
    }
  }

  uint64_t current_entity = SCENE_ENTITY_GLOBAL_START;
  while (flags && current_entity <= SCENE_ENTITY_GLOBAL_END) {
    if (flags & SCENE_ENTITY_TO_DIRTY(current_entity)) {
      __FAILURE_HANDLE_CRITICAL(scene_get(scene, &entity_buffer, current_entity));
      __FAILURE_HANDLE_CRITICAL(device_struct_scene_entity_convert(&entity_buffer, &device_entity_buffer, current_entity));
      __FAILURE_HANDLE_CRITICAL(_device_manager_update_scene_entity_on_devices(device_manager, &device_entity_buffer, current_entity));
    }

    current_entity++;
  }

  if (flags & SCENE_ENTITY_TO_DIRTY(SCENE_ENTITY_CAMERA)) {
    Camera camera;
    __FAILURE_HANDLE_CRITICAL(scene_get(scene, &camera, SCENE_ENTITY_CAMERA));

    for (uint32_t device_id = 0; device_id < device_count; device_id++) {
      Device* device = device_manager->devices[device_id];

      __FAILURE_HANDLE_CRITICAL(device_update_post(device, &camera));
      __FAILURE_HANDLE_CRITICAL(device_update_output_camera_params(device, &camera));
    }
  }

  if (flags & SCENE_ENTITY_TO_DIRTY(SCENE_ENTITY_SKY)) {
    Sky sky;
    __FAILURE_HANDLE_CRITICAL(scene_get(scene, &sky, SCENE_ENTITY_SKY));

    __FAILURE_HANDLE_CRITICAL(sky_lut_update(device_manager->sky_lut, &sky));
    __FAILURE_HANDLE_CRITICAL(device_build_sky_lut(device_manager->devices[device_manager->main_device_index], device_manager->sky_lut));

    __FAILURE_HANDLE_CRITICAL(sky_stars_update(device_manager->sky_stars, &sky));

    for (uint32_t device_id = 0; device_id < device_count; device_id++) {
      Device* device = device_manager->devices[device_id];

      __FAILURE_HANDLE_CRITICAL(device_update_sky_lut(device, device_manager->sky_lut));
      __FAILURE_HANDLE_CRITICAL(device_update_sky_stars(device, device_manager->sky_stars));
    }
  }

  if (flags & SCENE_ENTITY_TO_DIRTY(SCENE_ENTITY_CLOUD)) {
    Cloud cloud;
    __FAILURE_HANDLE_CRITICAL(scene_get(scene, &cloud, SCENE_ENTITY_CLOUD));

    for (uint32_t device_id = 0; device_id < device_count; device_id++) {
      Device* device = device_manager->devices[device_id];

      __FAILURE_HANDLE_CRITICAL(device_update_cloud_noise(device, &cloud));
    }
  }

  if (flags & (SCENE_ENTITY_TO_DIRTY(SCENE_ENTITY_SKY) | SCENE_ENTITY_TO_DIRTY(SCENE_ENTITY_CLOUD))) {
    for (uint32_t device_id = 0; device_id < device_count; device_id++) {
      Device* device = device_manager->devices[device_id];

      __FAILURE_HANDLE_CRITICAL(device_update_cloud_shadow_map(device));
    }
  }

  if (flags & SCENE_DIRTY_FLAG_HDRI) {
    Sky sky;
    __FAILURE_HANDLE_CRITICAL(scene_get(scene, &sky, SCENE_ENTITY_SKY));

    Camera camera;
    __FAILURE_HANDLE_CRITICAL(scene_get(scene, &camera, SCENE_ENTITY_CAMERA));

    LuminaryAuxiliaryOutputProperties preview_properties;
    __FAILURE_HANDLE_CRITICAL(
      host_get_auxiliary_output_properties(device_manager->host, LUMINARY_AUXILIARY_OUTPUT_SKY_HDRI, &preview_properties));

    __FAILURE_HANDLE_CRITICAL(sky_hdri_update(device_manager->sky_hdri, &sky, &camera));
    __FAILURE_HANDLE_CRITICAL(device_build_sky_hdri(
      device_manager->devices[device_manager->main_device_index], device_manager->sky_hdri, preview_properties,
      _device_manager_sky_hdri_progress_callback, device_manager));
    __FAILURE_HANDLE_CRITICAL(host_set_auxiliary_output_active(device_manager->host, LUMINARY_AUXILIARY_OUTPUT_SKY_HDRI, false));

    for (uint32_t device_id = 0; device_id < device_count; device_id++) {
      Device* device = device_manager->devices[device_id];

      __FAILURE_HANDLE_CRITICAL(device_update_sky_hdri(device, device_manager->sky_hdri));
    }
  }

  if (flags & SCENE_ENTITY_TO_DIRTY(SCENE_ENTITY_PARTICLES)) {
    Particles particles;
    __FAILURE_HANDLE_CRITICAL(scene_get(scene, &particles, SCENE_ENTITY_PARTICLES));

    for (uint32_t device_id = 0; device_id < device_count; device_id++) {
      Device* device = device_manager->devices[device_id];

      __FAILURE_HANDLE_CRITICAL(device_update_particles(device, &particles));
    }
  }

  if (flags & SCENE_DIRTY_FLAG_BUFFERS) {
    for (uint32_t device_id = 0; device_id < device_count; device_id++) {
      Device* device = device_manager->devices[device_id];
      __FAILURE_HANDLE_CRITICAL(device_allocate_work_buffers(device));
    }

    uint32_t width;
    uint32_t height;
    __FAILURE_HANDLE_CRITICAL(device_get_internal_resolution(device_manager->devices[device_manager->main_device_index], &width, &height));

    bool result_entries_must_be_freed;
    __FAILURE_HANDLE_CRITICAL(
      device_result_interface_set_pixel_count(device_manager->result_interface, width, height, &result_entries_must_be_freed));

    if (result_entries_must_be_freed) {
      for (uint32_t device_id = 0; device_id < device_count; device_id++) {
        Device* device = device_manager->devices[device_id];
        __FAILURE_HANDLE_CRITICAL(device_free_result_sharing_entries(device, device_manager->result_interface));
      }
    }
  }

  if ((flags & SCENE_DIRTY_FLAG_OUTPUT) != 0 && (flags & SCENE_DIRTY_FLAG_INTEGRATION) == 0) {
    __FAILURE_HANDLE_CRITICAL(device_set_output_dirty(device_manager->devices[device_manager->main_device_index]));
  }

  if (flags & SCENE_DIRTY_FLAG_MATERIALS) {
    __FAILURE_HANDLE_CRITICAL(_device_manager_handle_device_material_updates(device_manager));
  }

  if (flags & SCENE_DIRTY_FLAG_INSTANCES) {
    __FAILURE_HANDLE_CRITICAL(_device_manager_handle_device_instance_updates(device_manager));
  }

  if (flags & SCENE_DIRTY_FLAG_CAMERA_TEMPLATE) {
    __FAILURE_HANDLE(physical_camera_generate(device_manager->physical_camera, &scene->camera));

    for (uint32_t device_id = 0; device_id < device_count; device_id++) {
      Device* device = device_manager->devices[device_id];
      __FAILURE_HANDLE_CRITICAL(device_update_physical_camera(device, device_manager->physical_camera));
    }
  }

  if (flags & SCENE_DIRTY_FLAG_INTEGRATION) {
    Device* main_device = device_manager->devices[device_manager->main_device_index];

    const uint32_t previous_light_tree_build_id = device_manager->light_tree->build_id;
    __FAILURE_HANDLE_CRITICAL(device_build_light_tree(main_device, device_manager->light_tree));

    if (previous_light_tree_build_id != device_manager->light_tree->build_id) {
      for (uint32_t device_id = 0; device_id < device_count; device_id++) {
        Device* device = device_manager->devices[device_id];
        __FAILURE_HANDLE_CRITICAL(device_update_light_tree_data(device, device_manager->light_tree));
      }
    }

    AdaptiveSamplerSetupInfo setup_info;
    setup_info.enabled             = scene->settings.adaptive_sampling_settings.enable;
    setup_info.use_error_threshold = scene->settings.adaptive_sampling_settings.use_error_threshold;
    setup_info.error_threshold     = scene->settings.adaptive_sampling_settings.error_threshold;
    setup_info.max_sampling_rate   = scene->settings.adaptive_sampling_settings.max_sampling_rate;
    setup_info.avg_sampling_rate   = scene->settings.adaptive_sampling_settings.avg_sampling_rate;
    setup_info.update_interval     = scene->settings.adaptive_sampling_settings.update_interval;

    __FAILURE_HANDLE_CRITICAL(device_get_internal_resolution(main_device, &setup_info.width, &setup_info.height));
    __FAILURE_HANDLE_CRITICAL(device_get_internal_render_resolution(main_device, &setup_info.render_width, &setup_info.render_height));

    __FAILURE_HANDLE_CRITICAL(adaptive_sampler_setup(device_manager->adaptive_sampler, &setup_info));

    uint32_t num_initial_samples =
      (scene->settings.adaptive_sampling_settings.enable) ? scene->settings.adaptive_sampling_settings.update_interval : 4;

    // Main device always computes the first samples
    __FAILURE_HANDLE_CRITICAL(device_setup_undersampling(main_device, &scene->settings));
    __FAILURE_HANDLE_CRITICAL(adaptive_sampler_allocate_sample(
      device_manager->adaptive_sampler, &main_device->context->renderer->sample_allocation, num_initial_samples));

    DeviceRendererQueueArgs render_args;
    render_args.max_depth                = min(scene->settings.max_ray_depth, PATH_ID_DEPTH_MASK);
    render_args.enable_adaptive_sampling = scene->settings.adaptive_sampling_settings.enable;
    render_args.enable_error_threshold =
      scene->settings.adaptive_sampling_settings.enable && scene->settings.adaptive_sampling_settings.use_error_threshold;
    render_args.error_threshold                   = scene->settings.adaptive_sampling_settings.error_threshold;
    render_args.max_sampling_rate                 = scene->settings.adaptive_sampling_settings.max_sampling_rate;
    render_args.render_clouds                     = scene->cloud.active && scene->sky.mode == LUMINARY_SKY_MODE_DEFAULT;
    render_args.render_inscattering               = scene->sky.aerial_perspective && scene->sky.mode != LUMINARY_SKY_MODE_CONSTANT_COLOR;
    render_args.render_ocean                      = scene->ocean.active;
    render_args.render_particles                  = scene->particles.active;
    render_args.render_volumes                    = scene->fog.active || scene->ocean.active;
    render_args.render_lights                     = true;
    render_args.render_procedural_sky             = true;  // TODO: If possible do non procedural sky in another kernel.
    render_args.adaptive_sampling_update_interval = scene->settings.adaptive_sampling_settings.update_interval;
    render_args.shading_mode                      = scene->settings.shading_mode;
    render_args.shared_sampler                    = device_manager->adaptive_sampler;

    if (render_args.enable_error_threshold) {
      __FAILURE_HANDLE_CRITICAL(adaptive_sampler_reset_error_threshold(device_manager->adaptive_sampler));
    }

    for (uint32_t device_id = 0; device_id < device_count; device_id++) {
      Device* device = device_manager->devices[device_id];

      if (render_args.enable_error_threshold) {
        __FAILURE_HANDLE_CRITICAL(adaptive_sampler_set_error_threshold_device_active(
          device_manager->adaptive_sampler, device->index, device->state == DEVICE_STATE_ENABLED));
      }

      if (device->state != DEVICE_STATE_ENABLED)
        continue;

      if (device->is_main_device == false) {
        uint32_t recommended_sample_count;
        __FAILURE_HANDLE_CRITICAL(device_get_recommended_sample_queue_counts(device, &recommended_sample_count));

        __FAILURE_HANDLE_CRITICAL(adaptive_sampler_allocate_sample(
          device_manager->adaptive_sampler, &device->context->renderer->sample_allocation, recommended_sample_count));
      }

      __FAILURE_HANDLE_CRITICAL(device_unset_abort(device));
      __FAILURE_HANDLE_CRITICAL(device_reset_adaptive_sampling(device));
      __FAILURE_HANDLE_CRITICAL(device_update_adaptive_sampling(device, device_manager->adaptive_sampler));
      __FAILURE_HANDLE_CRITICAL(device_start_render(device, &render_args));
    }
  }

  __FAILURE_HANDLE_CRITICAL(scene_apply_changes(device_manager->scene_device));

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(scene_unlock_all(device_manager->scene_device));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  return LUMINARY_SUCCESS;
}

struct DeviceManagerEnableDeviceArgs {
  uint32_t device_id;
  bool enable;
} typedef DeviceManagerEnableDeviceArgs;

static LuminaryResult _device_manager_enable_device_clear_work(DeviceManager* device_manager, DeviceManagerEnableDeviceArgs* args) {
  __CHECK_NULL_ARGUMENT(device_manager);
  __CHECK_NULL_ARGUMENT(args);

  __FAILURE_HANDLE(ringbuffer_release_entry(device_manager->ringbuffer, sizeof(DeviceManagerEnableDeviceArgs)));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_manager_enable_device_queue_work(DeviceManager* device_manager, DeviceManagerEnableDeviceArgs* args) {
  __CHECK_NULL_ARGUMENT(device_manager);
  __CHECK_NULL_ARGUMENT(args);

  Device* device = device_manager->devices[args->device_id];

  if (device->state == DEVICE_STATE_UNAVAILABLE && args->enable) {
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Tried to enable an unavailable device.");
  }

  const bool integration_dirty = ((device->state == DEVICE_STATE_ENABLED) != args->enable);

  bool select_new_main_device = false;

  if (device->is_main_device && args->enable == false) {
    __FAILURE_HANDLE(device_unregister_as_main(device));
    select_new_main_device = true;
  }

  __FAILURE_HANDLE(device_set_enable(device, args->enable));

  if (select_new_main_device) {
    __FAILURE_HANDLE(_device_manager_select_main_device(device_manager));
  }

  if (integration_dirty == false)
    return LUMINARY_SUCCESS;

  __FAILURE_HANDLE(scene_set_dirty_flags(device_manager->scene_device, SCENE_DIRTY_FLAG_INTEGRATION));

  QueueEntry entry;
  memset(&entry, 0, sizeof(QueueEntry));

  entry.name              = "Update device scene";
  entry.function          = (QueueEntryFunction) _device_manager_handle_scene_updates_queue_work;
  entry.clear_func        = (QueueEntryFunction) 0;
  entry.deferring_func    = (QueueEntryDeferringFunction) _device_manager_handle_scene_updates_deferred_work;
  entry.args              = (void*) 0;
  entry.remove_duplicates = true;

  __FAILURE_HANDLE(device_manager_queue_work(device_manager, &entry));

  return LUMINARY_SUCCESS;
}

struct DeviceManagerSetOutputPropertiesArgs {
  LuminaryOutputProperties properties;
} typedef DeviceManagerSetOutputPropertiesArgs;

static LuminaryResult _device_manager_set_output_properties_clear_work(
  DeviceManager* device_manager, DeviceManagerSetOutputPropertiesArgs* args) {
  __CHECK_NULL_ARGUMENT(device_manager);
  __CHECK_NULL_ARGUMENT(args);

  __FAILURE_HANDLE(ringbuffer_release_entry(device_manager->ringbuffer, sizeof(DeviceManagerSetOutputPropertiesArgs)));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_manager_set_output_properties_queue_work(
  DeviceManager* device_manager, DeviceManagerSetOutputPropertiesArgs* args) {
  __CHECK_NULL_ARGUMENT(device_manager);
  __CHECK_NULL_ARGUMENT(args);

  Device* device = device_manager->devices[device_manager->main_device_index];

  __FAILURE_HANDLE(device_update_output_properties(device, args->properties));

  return LUMINARY_SUCCESS;
}

struct DeviceManagerAddOutputRequestArgs {
  OutputRequestProperties props;
  uint32_t promise_handle;
} typedef DeviceManagerAddOutputRequestArgs;

struct DeviceManagerCompleteOutputRequestArgs {
  uint32_t device_index;
  uint64_t request_id;
} typedef DeviceManagerCompleteOutputRequestArgs;

static LuminaryResult _device_manager_complete_output_request_clear_work(
  DeviceManager* device_manager, DeviceManagerCompleteOutputRequestArgs* args) {
  __CHECK_NULL_ARGUMENT(device_manager);
  __CHECK_NULL_ARGUMENT(args);

  __FAILURE_HANDLE(ringbuffer_release_entry(device_manager->ringbuffer, sizeof(DeviceManagerCompleteOutputRequestArgs)));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_manager_complete_output_request_queue_work(
  DeviceManager* device_manager, DeviceManagerCompleteOutputRequestArgs* args) {
  __CHECK_NULL_ARGUMENT(device_manager);
  __CHECK_NULL_ARGUMENT(args);

  Device* device = device_manager->devices[args->device_index];

  __FAILURE_HANDLE(device_retire_output_request(device, args->request_id));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_manager_add_output_request_clear_work(
  DeviceManager* device_manager, DeviceManagerAddOutputRequestArgs* args) {
  __CHECK_NULL_ARGUMENT(device_manager);
  __CHECK_NULL_ARGUMENT(args);

  __FAILURE_HANDLE(ringbuffer_release_entry(device_manager->ringbuffer, sizeof(DeviceManagerAddOutputRequestArgs)));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_manager_add_output_request_queue_work(
  DeviceManager* device_manager, DeviceManagerAddOutputRequestArgs* args) {
  __CHECK_NULL_ARGUMENT(device_manager);
  __CHECK_NULL_ARGUMENT(args);

  Device* device = device_manager->devices[device_manager->main_device_index];

  __FAILURE_HANDLE(device_add_output_request(device, args->props, args->promise_handle));

  if (
    device->state_abort == false && device->context->renderer->args.enable_error_threshold
    && device->context->renderer->error_threshold.finished) {
    bool all_flushed = false;
    __FAILURE_HANDLE(adaptive_sampler_error_threshold_all_flushed(device_manager->adaptive_sampler, &all_flushed));

    if (all_flushed) {
      const uint32_t output_event_id = (device->context->renderer->event_id > 0) ? (device->context->renderer->event_id - 1) : 0;
      __FAILURE_HANDLE(device_context_output_sample(device->context, output_event_id));
    }
  }

  return LUMINARY_SUCCESS;
}

struct DeviceManagerAddMeshesArgs {
  const Mesh** meshes;
  uint32_t num_meshes;
} typedef DeviceManagerAddMeshesArgs;

static LuminaryResult _device_manager_add_meshes_clear(DeviceManager* device_manager, DeviceManagerAddMeshesArgs* args) {
  __CHECK_NULL_ARGUMENT(device_manager);
  __CHECK_NULL_ARGUMENT(args);

  __FAILURE_HANDLE(ringbuffer_release_entry(device_manager->ringbuffer, sizeof(DeviceManagerAddMeshesArgs)));
  __FAILURE_HANDLE(ringbuffer_release_entry(device_manager->ringbuffer, sizeof(Mesh*) * args->num_meshes));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_manager_add_meshes(DeviceManager* device_manager, DeviceManagerAddMeshesArgs* args) {
  __CHECK_NULL_ARGUMENT(device_manager);
  __CHECK_NULL_ARGUMENT(args);

  uint32_t device_count;
  __FAILURE_HANDLE(array_get_num_elements(device_manager->devices, &device_count));

  for (uint32_t device_id = 0; device_id < device_count; device_id++) {
    Device* device = device_manager->devices[device_id];

    for (uint32_t mesh_id = 0; mesh_id < args->num_meshes; mesh_id++) {
      __FAILURE_HANDLE(device_add_mesh(device, args->meshes[mesh_id]));
    }
  }

  for (uint32_t mesh_id = 0; mesh_id < args->num_meshes; mesh_id++) {
    __FAILURE_HANDLE(light_tree_update_cache_mesh(device_manager->light_tree, args->meshes[mesh_id]));
  }

  return LUMINARY_SUCCESS;
}

struct DeviceManagerAddTexturesArgs {
  const Texture** textures;
  uint32_t num_textures;
} typedef DeviceManagerAddTexturesArgs;

static LuminaryResult _device_manager_add_textures_clear(DeviceManager* device_manager, DeviceManagerAddTexturesArgs* args) {
  __CHECK_NULL_ARGUMENT(device_manager);
  __CHECK_NULL_ARGUMENT(args);

  __FAILURE_HANDLE(host_free(&args->textures));
  __FAILURE_HANDLE(ringbuffer_release_entry(device_manager->ringbuffer, sizeof(DeviceManagerAddTexturesArgs)));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_manager_add_textures(DeviceManager* device_manager, DeviceManagerAddTexturesArgs* args) {
  __CHECK_NULL_ARGUMENT(device_manager);
  __CHECK_NULL_ARGUMENT(args);

  uint32_t device_count;
  __FAILURE_HANDLE(array_get_num_elements(device_manager->devices, &device_count));

  for (uint32_t device_id = 0; device_id < device_count; device_id++) {
    __FAILURE_HANDLE(device_add_textures(device_manager->devices[device_id], args->textures, args->num_textures));
  }

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_manager_generate_bsdf_luts(DeviceManager* device_manager) {
  __CHECK_NULL_ARGUMENT(device_manager);

  __FAILURE_HANDLE(device_build_bsdf_lut(device_manager->devices[device_manager->main_device_index], device_manager->bsdf_lut));

  uint32_t device_count;
  __FAILURE_HANDLE(array_get_num_elements(device_manager->devices, &device_count));

  for (uint32_t device_id = 0; device_id < device_count; device_id++) {
    __FAILURE_HANDLE(device_update_bsdf_lut(device_manager->devices[device_id], device_manager->bsdf_lut));
  }

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_manager_compile_kernels(DeviceManager* device_manager) {
  __CHECK_NULL_ARGUMENT(device_manager);

  ////////////////////////////////////////////////////////////////////
  // Load CUBINs for each present architecture
  ////////////////////////////////////////////////////////////////////

  uint32_t device_count;
  __FAILURE_HANDLE(array_get_num_elements(device_manager->devices, &device_count));

  for (uint32_t device_id = 0; device_id < device_count; device_id++) {
    Device* device = device_manager->devices[device_id];

    __FAILURE_HANDLE(device_library_add(device_manager->library, device->properties.major, device->properties.minor));
  }

  ////////////////////////////////////////////////////////////////////
  // Compile kernels
  ////////////////////////////////////////////////////////////////////

  for (uint32_t device_id = 0; device_id < device_count; device_id++) {
    Device* device = device_manager->devices[device_id];

    CUlibrary cuda_library;
    __FAILURE_HANDLE(device_library_get(device_manager->library, device->properties.major, device->properties.minor, &cuda_library));

    __FAILURE_HANDLE(device_compile_kernels(device, cuda_library));
  }

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_manager_initialize_devices(DeviceManager* device_manager) {
  __CHECK_NULL_ARGUMENT(device_manager);

  uint32_t device_count;
  __FAILURE_HANDLE(array_get_num_elements(device_manager->devices, &device_count));

  for (uint32_t device_id = 0; device_id < device_count; device_id++) {
    Device* device = device_manager->devices[device_id];

    __FAILURE_HANDLE(device_load_embedded_data(device));

    DeviceCommonCallbackData callback_data;

    callback_data.device_manager = device_manager;
    callback_data.device_index   = device_id;

    DeviceRegisterCallbackFuncs callback_funcs;
    callback_funcs.output_callback_func          = (CUhostFn) _device_manager_output_callback;
    callback_funcs.render_continue_callback_func = (CUhostFn) _device_manager_render_continue_callback;
    callback_funcs.render_finished_callback_func = (CUhostFn) _device_manager_render_finished_callback;

    __FAILURE_HANDLE(device_register_callbacks(device, callback_funcs, callback_data));
  }

  __FAILURE_HANDLE(_device_manager_generate_bsdf_luts(device_manager));

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_manager_init(DeviceManager* device_manager, DeviceManagerCreateInfo* args) {
  __CHECK_NULL_ARGUMENT(device_manager);

  _device_init();

  __FAILURE_HANDLE(device_library_create(&device_manager->library));

  int32_t device_count;
  CUDA_FAILURE_HANDLE(cuDeviceGetCount(&device_count));

  if (device_count > LUMINARY_MAX_NUM_DEVICES) {
    warn_message("CUDA reported %d devices but Luminary only supports %u devices.", device_count, LUMINARY_MAX_NUM_DEVICES);
    device_count = LUMINARY_MAX_NUM_DEVICES;
  }

  __FAILURE_HANDLE(array_create(&device_manager->devices, sizeof(Device*), device_count));

  for (int32_t device_id = 0; device_id < device_count; device_id++) {
    // Skip devices that are not supposed to be used.
    if ((args->device_mask & (1 << device_id)) == 0)
      continue;

    Device* device;
    __FAILURE_HANDLE(device_create(&device, device_id, device_manager->host->id));

    __FAILURE_HANDLE(array_push(&device_manager->devices, &device));
  }

  ////////////////////////////////////////////////////////////////////
  // Create internal members
  ////////////////////////////////////////////////////////////////////

  __FAILURE_HANDLE(device_result_interface_create(&device_manager->result_interface));
  __FAILURE_HANDLE(adaptive_sampler_create(&device_manager->adaptive_sampler));
  __FAILURE_HANDLE(light_tree_create(&device_manager->light_tree));
  __FAILURE_HANDLE(sky_lut_create(&device_manager->sky_lut));
  __FAILURE_HANDLE(sky_hdri_create(&device_manager->sky_hdri));
  __FAILURE_HANDLE(sky_stars_create(&device_manager->sky_stars));
  __FAILURE_HANDLE(bsdf_lut_create(&device_manager->bsdf_lut));
  __FAILURE_HANDLE(physical_camera_create(&device_manager->physical_camera));
  __FAILURE_HANDLE(material_manager_create(&device_manager->materials));
  __FAILURE_HANDLE(mesh_instance_manager_create(&device_manager->instances));

  ////////////////////////////////////////////////////////////////////
  // Setup
  ////////////////////////////////////////////////////////////////////

  __FAILURE_HANDLE(_device_manager_compile_kernels(device_manager));
  __FAILURE_HANDLE(_device_manager_select_main_device(device_manager));
  __FAILURE_HANDLE(_device_manager_initialize_devices(device_manager));

  __FAILURE_HANDLE(ringbuffer_release_entry(device_manager->ringbuffer, sizeof(DeviceManagerCreateInfo)));

  return LUMINARY_SUCCESS;
}

////////////////////////////////////////////////////////////////////
// API functions
////////////////////////////////////////////////////////////////////

LuminaryResult device_manager_create(DeviceManager** _device_manager, Host* host, DeviceManagerCreateInfo info) {
  __CHECK_NULL_ARGUMENT(_device_manager);
  __CHECK_NULL_ARGUMENT(host);

  DeviceManager* device_manager;
  __FAILURE_HANDLE(host_malloc(&device_manager, sizeof(DeviceManager)));
  memset(device_manager, 0, sizeof(DeviceManager));

  device_manager->host        = host;
  device_manager->is_shutdown = false;

  ////////////////////////////////////////////////////////////////////
  // Create exposed members
  ////////////////////////////////////////////////////////////////////

  __FAILURE_HANDLE(sample_time_create(&device_manager->sample_time));
  __FAILURE_HANDLE(scene_create(&device_manager->scene_device));

  ////////////////////////////////////////////////////////////////////
  // Create work queue
  ////////////////////////////////////////////////////////////////////

  __FAILURE_HANDLE(queue_create(&device_manager->work_queue, sizeof(QueueEntry), DEVICE_MANAGER_QUEUE_SIZE));
  __FAILURE_HANDLE(ringbuffer_create(&device_manager->ringbuffer, DEVICE_MANAGER_RINGBUFFER_SIZE));
  __FAILURE_HANDLE(queue_worker_create(&device_manager->queue_worker_main));

  __FAILURE_HANDLE(device_manager_start_queue(device_manager));

  ////////////////////////////////////////////////////////////////////
  // Queue setup functions
  ////////////////////////////////////////////////////////////////////

  DeviceManagerCreateInfo* args;
  __FAILURE_HANDLE(ringbuffer_allocate_entry(device_manager->ringbuffer, sizeof(DeviceManagerCreateInfo), (void**) &args));

  *args = info;

  QueueEntry entry;
  memset(&entry, 0, sizeof(QueueEntry));

  entry.name       = "Device Manager Initialization";
  entry.function   = (QueueEntryFunction) _device_manager_init;
  entry.clear_func = (QueueEntryFunction) 0;
  entry.args       = (DeviceManagerCreateInfo*) args;

  __FAILURE_HANDLE(device_manager_queue_work(device_manager, &entry));

  ////////////////////////////////////////////////////////////////////
  // Finalize
  ////////////////////////////////////////////////////////////////////

  *_device_manager = device_manager;

  return LUMINARY_SUCCESS;
}

LuminaryResult device_manager_start_queue(DeviceManager* device_manager) {
  __CHECK_NULL_ARGUMENT(device_manager);

  bool main_queue_worker_is_running;
  __FAILURE_HANDLE(queue_worker_is_running(device_manager->queue_worker_main, &main_queue_worker_is_running));

  if (main_queue_worker_is_running)
    return LUMINARY_SUCCESS;

  __FAILURE_HANDLE(queue_set_is_blocking(device_manager->work_queue, true));
  __FAILURE_HANDLE(
    queue_worker_start(device_manager->queue_worker_main, "Device", device_manager->work_queue, device_manager, device_manager->host->id));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_manager_queue_work(DeviceManager* device_manager, QueueEntry* entry) {
  __CHECK_NULL_ARGUMENT(device_manager);
  __CHECK_NULL_ARGUMENT(entry);

  // TODO: This must be guarded with a mutex for when the device manager is shutting down.

  const bool is_shutdown        = device_manager->is_shutdown;
  bool cannot_execute           = is_shutdown;
  bool device_thread_is_running = is_shutdown == false;

  if (is_shutdown == false) {
    __FAILURE_HANDLE(queue_worker_is_running(device_manager->queue_worker_main, &device_thread_is_running));

    cannot_execute |= (device_thread_is_running == false) && (entry->queuer_cannot_execute == true);
  }

  if (cannot_execute || entry->skip_execution) {
    if (entry->clear_func) {
      __FAILURE_HANDLE(entry->clear_func(device_manager, entry->args));
    }

    return LUMINARY_SUCCESS;
  }

  if (entry->remove_duplicates) {
    bool entry_already_queued = false;
    __FAILURE_HANDLE(queue_push_unique(
      device_manager->work_queue, entry, (LuminaryEqOp) _device_manager_queue_entry_equal_operator, &entry_already_queued));

    if (entry_already_queued) {
      if (entry->clear_func) {
        __FAILURE_HANDLE(entry->clear_func(device_manager, entry->args));
      }

      return LUMINARY_SUCCESS;
    }
  }
  else {
    __FAILURE_HANDLE(queue_push(device_manager->work_queue, entry));
  }

  // If the device thread is not running, execute on current thread.
  if (device_thread_is_running == false) {
    __FAILURE_HANDLE(queue_worker_start_synchronous(
      device_manager->queue_worker_main, "Device", device_manager->work_queue, device_manager, device_manager->host->id));
  }

  return LUMINARY_SUCCESS;
}

static LuminaryResult _device_manager_shutdown_renderers(DeviceManager* device_manager, void* args) {
  __CHECK_NULL_ARGUMENT(device_manager);
  LUM_UNUSED(args);

  device_manager->is_shutdown = true;

  uint32_t num_devices;
  __FAILURE_HANDLE(array_get_num_elements(device_manager->devices, &num_devices));

  for (uint32_t device_id = 0; device_id < num_devices; device_id++) {
    const Device* device = device_manager->devices[device_id];

    __FAILURE_HANDLE(device_context_shutdown(device->context));
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult device_manager_shutdown(DeviceManager* device_manager) {
  __CHECK_NULL_ARGUMENT(device_manager);

  bool device_thread_is_running;
  __FAILURE_HANDLE(queue_worker_is_running(device_manager->queue_worker_main, &device_thread_is_running));

  if (device_thread_is_running == false)
    return LUMINARY_SUCCESS;

  QueueEntry entry = {.name = "Shutdown device renderers", .function = (QueueEntryFunction) _device_manager_shutdown_renderers};
  __FAILURE_HANDLE(queue_push(device_manager->work_queue, &entry));
  __FAILURE_HANDLE(queue_set_is_blocking(device_manager->work_queue, false));
  __FAILURE_HANDLE(queue_worker_shutdown(device_manager->queue_worker_main));

  // There could still be some unfinished work that was queued during shutdown, so execute that now.
  __FAILURE_HANDLE(queue_worker_start_synchronous(
    device_manager->queue_worker_main, "Device", device_manager->work_queue, device_manager, device_manager->host->id));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_manager_enable_device(DeviceManager* device_manager, uint32_t device_id, bool enable) {
  __CHECK_NULL_ARGUMENT(device_manager);

  DeviceManagerEnableDeviceArgs* args;
  __FAILURE_HANDLE(ringbuffer_allocate_entry(device_manager->ringbuffer, sizeof(DeviceManagerEnableDeviceArgs), (void**) &args));

  args->device_id = device_id;
  args->enable    = enable;

  QueueEntry entry;
  memset(&entry, 0, sizeof(QueueEntry));

  entry.name       = "Enable device";
  entry.function   = (QueueEntryFunction) _device_manager_enable_device_queue_work;
  entry.clear_func = (QueueEntryFunction) _device_manager_enable_device_clear_work;
  entry.args       = args;

  __FAILURE_HANDLE(device_manager_queue_work(device_manager, &entry));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_manager_update_scene(DeviceManager* device_manager) {
  __CHECK_NULL_ARGUMENT(device_manager);

  __FAILURE_HANDLE(scene_propagate_changes(device_manager->scene_device, device_manager->host->scene_host));

  QueueEntry entry;
  memset(&entry, 0, sizeof(QueueEntry));

  entry.name              = "Update device scene";
  entry.function          = (QueueEntryFunction) _device_manager_handle_scene_updates_queue_work;
  entry.clear_func        = (QueueEntryFunction) 0;
  entry.deferring_func    = (QueueEntryDeferringFunction) _device_manager_handle_scene_updates_deferred_work;
  entry.args              = (void*) 0;
  entry.remove_duplicates = true;

  __FAILURE_HANDLE(device_manager_queue_work(device_manager, &entry));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_manager_set_output_properties(DeviceManager* device_manager, LuminaryOutputProperties properties) {
  __CHECK_NULL_ARGUMENT(device_manager);

  DeviceManagerSetOutputPropertiesArgs* args;
  __FAILURE_HANDLE(ringbuffer_allocate_entry(device_manager->ringbuffer, sizeof(DeviceManagerSetOutputPropertiesArgs), (void**) &args));

  args->properties = properties;

  QueueEntry entry;
  memset(&entry, 0, sizeof(QueueEntry));

  entry.name       = "Set Output Properties";
  entry.function   = (QueueEntryFunction) _device_manager_set_output_properties_queue_work;
  entry.clear_func = (QueueEntryFunction) _device_manager_set_output_properties_clear_work;
  entry.args       = args;

  __FAILURE_HANDLE(device_manager_queue_work(device_manager, &entry));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_manager_add_output_request(
  DeviceManager* device_manager, OutputRequestProperties properties, uint32_t promise_handle) {
  __CHECK_NULL_ARGUMENT(device_manager);

  DeviceManagerAddOutputRequestArgs* args;
  __FAILURE_HANDLE(ringbuffer_allocate_entry(device_manager->ringbuffer, sizeof(DeviceManagerAddOutputRequestArgs), (void**) &args));

  args->props          = properties;
  args->promise_handle = promise_handle;

  QueueEntry entry;
  memset(&entry, 0, sizeof(QueueEntry));

  entry.name       = "Add output request";
  entry.function   = (QueueEntryFunction) _device_manager_add_output_request_queue_work;
  entry.clear_func = (QueueEntryFunction) _device_manager_add_output_request_clear_work;
  entry.args       = args;

  __FAILURE_HANDLE(device_manager_queue_work(device_manager, &entry));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_manager_complete_output_request(DeviceManager* device_manager, uint32_t device_index, uint64_t request_id) {
  __CHECK_NULL_ARGUMENT(device_manager);

  DeviceManagerCompleteOutputRequestArgs* args;
  __FAILURE_HANDLE(ringbuffer_allocate_entry(device_manager->ringbuffer, sizeof(DeviceManagerCompleteOutputRequestArgs), (void**) &args));

  args->device_index = device_index;
  args->request_id   = request_id;

  QueueEntry entry;
  memset(&entry, 0, sizeof(QueueEntry));

  entry.name       = "Complete Output Request";
  entry.function   = (QueueEntryFunction) _device_manager_complete_output_request_queue_work;
  entry.clear_func = (QueueEntryFunction) _device_manager_complete_output_request_clear_work;
  entry.args       = args;

  __FAILURE_HANDLE(device_manager_queue_work(device_manager, &entry));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_manager_add_meshes(DeviceManager* device_manager, const Mesh** meshes, uint32_t num_meshes) {
  __CHECK_NULL_ARGUMENT(device_manager);
  __CHECK_NULL_ARGUMENT(meshes);

  DeviceManagerAddMeshesArgs* args;
  __FAILURE_HANDLE(ringbuffer_allocate_entry(device_manager->ringbuffer, sizeof(DeviceManagerAddMeshesArgs), (void**) &args));

  args->num_meshes = num_meshes;

  __FAILURE_HANDLE(ringbuffer_allocate_entry(device_manager->ringbuffer, sizeof(Mesh*) * num_meshes, (void**) &args->meshes));

  memcpy(args->meshes, meshes, sizeof(Mesh*) * num_meshes);

  QueueEntry entry;
  memset(&entry, 0, sizeof(QueueEntry));

  entry.name       = "Add meshes";
  entry.function   = (QueueEntryFunction) _device_manager_add_meshes;
  entry.clear_func = (QueueEntryFunction) _device_manager_add_meshes_clear;
  entry.args       = args;

  __FAILURE_HANDLE(device_manager_queue_work(device_manager, &entry));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_manager_add_textures(DeviceManager* device_manager, const Texture** textures, uint32_t num_textures) {
  __CHECK_NULL_ARGUMENT(device_manager);
  __CHECK_NULL_ARGUMENT(textures);

  // We need to make a copy because the caller could add textures which could cause a reallocation of the textures array in the host which
  // would invalidate our pointer.
  Texture** textures_copy;
  __FAILURE_HANDLE(host_malloc(&textures_copy, sizeof(Texture*) * num_textures));

  memcpy(textures_copy, textures, sizeof(Texture*) * num_textures);

  DeviceManagerAddTexturesArgs* args;
  __FAILURE_HANDLE(ringbuffer_allocate_entry(device_manager->ringbuffer, sizeof(DeviceManagerAddTexturesArgs), (void**) &args));

  args->textures     = (const Texture**) textures_copy;
  args->num_textures = num_textures;

  QueueEntry entry;
  memset(&entry, 0, sizeof(QueueEntry));

  entry.name       = "Add textures";
  entry.function   = (QueueEntryFunction) _device_manager_add_textures;
  entry.clear_func = (QueueEntryFunction) _device_manager_add_textures_clear;
  entry.args       = (void*) args;

  __FAILURE_HANDLE(device_manager_queue_work(device_manager, &entry));

  return LUMINARY_SUCCESS;
}

LuminaryResult device_manager_destroy(DeviceManager** device_manager) {
  __CHECK_NULL_ARGUMENT(device_manager);
  __CHECK_NULL_ARGUMENT(*device_manager);

  __FAILURE_HANDLE(device_manager_shutdown(*device_manager));

  uint32_t device_count;
  __FAILURE_HANDLE(array_get_num_elements((*device_manager)->devices, &device_count));

  __FAILURE_HANDLE(ringbuffer_destroy(&(*device_manager)->ringbuffer));
  __FAILURE_HANDLE(queue_destroy(&(*device_manager)->work_queue));

  __FAILURE_HANDLE(queue_worker_destroy(&(*device_manager)->queue_worker_main));

  const uint32_t main_device_index = (*device_manager)->main_device_index;

  __FAILURE_HANDLE(device_unload_light_tree((*device_manager)->devices[main_device_index], (*device_manager)->light_tree));
  __FAILURE_HANDLE(light_tree_destroy(&(*device_manager)->light_tree));

  __FAILURE_HANDLE(device_unload_adaptive_sampling((*device_manager)->devices[main_device_index], (*device_manager)->adaptive_sampler));
  __FAILURE_HANDLE(adaptive_sampler_destroy(&(*device_manager)->adaptive_sampler));

  __FAILURE_HANDLE(device_result_interface_destroy(&(*device_manager)->result_interface));

  for (uint32_t device_id = 0; device_id < device_count; device_id++) {
    __FAILURE_HANDLE(device_destroy(&((*device_manager)->devices[device_id])));
  }

  __FAILURE_HANDLE(array_destroy(&(*device_manager)->devices));

  __FAILURE_HANDLE(device_library_destroy(&(*device_manager)->library));

  __FAILURE_HANDLE(sky_lut_destroy(&(*device_manager)->sky_lut));
  __FAILURE_HANDLE(sky_hdri_destroy(&(*device_manager)->sky_hdri));
  __FAILURE_HANDLE(sky_stars_destroy(&(*device_manager)->sky_stars));
  __FAILURE_HANDLE(bsdf_lut_destroy(&(*device_manager)->bsdf_lut));
  __FAILURE_HANDLE(physical_camera_destroy(&(*device_manager)->physical_camera));
  __FAILURE_HANDLE(sample_time_destroy(&(*device_manager)->sample_time));
  __FAILURE_HANDLE(material_manager_destroy(&(*device_manager)->materials));
  __FAILURE_HANDLE(mesh_instance_manager_destroy(&(*device_manager)->instances))

  __FAILURE_HANDLE(scene_destroy(&(*device_manager)->scene_device));

  __FAILURE_HANDLE(host_free(device_manager));

  _device_shutdown();

  return LUMINARY_SUCCESS;
}
