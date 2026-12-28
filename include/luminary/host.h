/*
  Copyright (C) 2021-2025 Max Jenke

  This program is free software: you can redistribute it and/or modify
  it under the terms of the GNU Affero General Public License as published
  by the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  This program is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU Affero General Public License for more details.

  You should have received a copy of the GNU Affero General Public License
  along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

#ifndef LUMINARY_HOST_H
#define LUMINARY_HOST_H

#include <luminary/api_utils.h>
#include <luminary/error.h>
#include <luminary/path.h>
#include <luminary/promise.h>
#include <luminary/structs.h>

struct LuminaryHost;
typedef struct LuminaryHost LuminaryHost;

LUMINARY_API LuminaryResult luminary_host_create(LuminaryHost** host, LuminaryHostCreateInfo info);
LUMINARY_API LuminaryResult luminary_host_destroy(LuminaryHost** host);

LUMINARY_API LuminaryResult luminary_host_start_new_render(LuminaryHost* host);

LUMINARY_API LuminaryResult luminary_host_get_device_count(LuminaryHost* host, uint32_t* device_count);
LUMINARY_API LuminaryResult luminary_host_get_device_info(LuminaryHost* host, uint32_t device_id, LuminaryDeviceInfo* info);
LUMINARY_API LuminaryResult luminary_host_set_device_enable(LuminaryHost* host, uint32_t device_id, bool enable);

LUMINARY_API LuminaryResult luminary_host_start_device(LuminaryHost* host, uint32_t index);
LUMINARY_API LuminaryResult luminary_host_shutdown_device(LuminaryHost* host, uint32_t index);

/*
 * Queues a scene load and copies path. Pass NULL for promise if no completion handle is needed.
 * Release any returned promise with luminary_promise_release. Do not hold the scene lock while awaiting a load.
 */
LUMINARY_API LuminaryResult luminary_host_load_lum_file(LuminaryHost* host, const LuminaryPath* path, LuminaryPromise** promise);

LUMINARY_API LuminaryResult luminary_host_load_obj_file(LuminaryHost* host, LuminaryPath* path);

LUMINARY_API LuminaryResult luminary_host_get_current_sample_time(LuminaryHost* host, double* time);
LUMINARY_API LuminaryResult luminary_host_get_render_stats(LuminaryHost* host, LuminaryRenderStats* stats);

LUMINARY_API LuminaryResult luminary_host_get_num_queue_workers(const LuminaryHost* host, uint32_t* num_queue_workers);

/*
 * Returns the name of the selected queue worker.
 * @param host Host instance.
 * @param queue_worker_id ID of queue worker
 * @param string The destination the address of the string will be written to. If the queue worker is not online, NULL will be written.
 */
LUMINARY_API LuminaryResult luminary_host_get_queue_worker_name(const LuminaryHost* host, uint32_t queue_worker_id, const char** string);

/*
 * Returns the string identifying the selected queue worker's current queue task.
 * @param host Host instance.
 * @param queue_worker_id ID of queue worker
 * @param string The destination the address of the string will be written to. If the queue worker is idle, NULL will be written.
 */
LUMINARY_API LuminaryResult luminary_host_get_queue_worker_string(const LuminaryHost* host, uint32_t queue_worker_id, const char** string);

/*
 * Returns the wall time that the selected queue worker's current queue task has thus far taken up.
 * @param host Host instance.
 * @param queue_worker_id ID of queue worker
 * @param time The destination the time will be written to. The time is given in seconds. If the queue worker is idle, 0.0 will be returned.
 */
LUMINARY_API LuminaryResult luminary_host_get_queue_worker_time(const LuminaryHost* host, uint32_t queue_worker_id, double* time);

LUMINARY_API LuminaryResult luminary_host_get_output_properties(LuminaryHost* host, LuminaryOutputProperties* properties);
LUMINARY_API LuminaryResult luminary_host_set_output_properties(LuminaryHost* host, LuminaryOutputProperties properties);
LUMINARY_API LuminaryResult luminary_host_get_auxiliary_output_properties(
  LuminaryHost* host, LuminaryAuxiliaryOutputType auxiliary_type, LuminaryAuxiliaryOutputProperties* properties);
LUMINARY_API LuminaryResult luminary_host_set_auxiliary_output_properties(
  LuminaryHost* host, LuminaryAuxiliaryOutputType auxiliary_type, LuminaryAuxiliaryOutputProperties properties);

/* Requests an image and returns a readiness promise and a request handle. Release the promise with luminary_promise_release.
 * Do not hold the scene lock or destroy the host while awaiting the output. */
LUMINARY_API LuminaryResult luminary_host_request_output(
  LuminaryHost* host, LuminaryOutputRequestProperties properties, LuminaryPromise** promise, LuminaryOutputRequestHandle* request_handle);

/* Consumes a request handle on the host that issued it. Returns an error if the output is not ready or was already retrieved.
 * Release the retrieved handle with luminary_host_release_output. */
LUMINARY_API LuminaryResult
  luminary_host_retrieve_output(LuminaryHost* host, LuminaryOutputRequestHandle request_handle, LuminaryOutputHandle* output_handle);

/*
 * Returns handle to an output. Every handle acquired must be released by calling luminary_host_release_output. Consecutive calls to
 * luminary_host_acquire_output are not guaranteed to return unique handles.
 * @param host Host instance.
 * @param output_handle The destination the handle will be written to.
 */
LUMINARY_API LuminaryResult luminary_host_acquire_output(LuminaryHost* host, LuminaryOutputHandle* output_handle);
/*
 * Returns handle to the latest auxiliary recurring output of the given type, or LUMINARY_OUTPUT_HANDLE_INVALID if none is active.
 * Every valid handle acquired must be released by calling luminary_host_release_output.
 * @param host Host instance.
 * @param auxiliary_type Auxiliary output type.
 * @param output_handle The destination the handle will be written to.
 */
LUMINARY_API LuminaryResult luminary_host_acquire_auxiliary_output(
  LuminaryHost* host, LuminaryAuxiliaryOutputType auxiliary_type, LuminaryOutputHandle* output_handle);
LUMINARY_API LuminaryResult luminary_host_get_image(LuminaryHost* host, LuminaryOutputHandle output_handle, LuminaryImage* image);
LUMINARY_API LuminaryResult luminary_host_release_output(LuminaryHost* host, LuminaryOutputHandle output_handle);

LUMINARY_API LuminaryResult luminary_host_get_pixel_info(LuminaryHost* host, uint16_t x, uint16_t y, LuminaryPixelQueryResult* result);

/*
 * Acquires a lock on the scene. This function will succeed even if an active lock is owned by the caller. This function will return true if
 * and only if the caller owns a lock on the scene after the execution of this function.
 * Luminary will be unable to complete certain internal procedures while the caller owns the lock, thus it is recommended to minimize lock
 * time.
 * @param host Host instance.
 * @param success The destination the success status will be written to.
 */
LUMINARY_API LuminaryResult luminary_host_acquire_scene_lock(LuminaryHost* host, bool* success);

/*
 * Releases any previously by the caller acquired locks on the scene. This function will succeed even if no active lock is owned by the
 * caller.
 * @param host Host instance.
 */
LUMINARY_API LuminaryResult luminary_host_release_scene_lock(LuminaryHost* host);

LUMINARY_API LuminaryResult luminary_host_get_settings(LuminaryHost* host, LuminaryRendererSettings* settings);
LUMINARY_API LuminaryResult luminary_host_set_settings(LuminaryHost* host, const LuminaryRendererSettings* settings);

LUMINARY_API LuminaryResult luminary_host_get_camera(LuminaryHost* host, LuminaryCamera* camera);
LUMINARY_API LuminaryResult luminary_host_set_camera(LuminaryHost* host, const LuminaryCamera* camera);

LUMINARY_API LuminaryResult luminary_host_get_ocean(LuminaryHost* host, LuminaryOcean* ocean);
LUMINARY_API LuminaryResult luminary_host_set_ocean(LuminaryHost* host, const LuminaryOcean* ocean);

LUMINARY_API LuminaryResult luminary_host_get_sky(LuminaryHost* host, LuminarySky* sky);
LUMINARY_API LuminaryResult luminary_host_set_sky(LuminaryHost* host, const LuminarySky* sky);

LUMINARY_API LuminaryResult luminary_host_get_cloud(LuminaryHost* host, LuminaryCloud* cloud);
LUMINARY_API LuminaryResult luminary_host_set_cloud(LuminaryHost* host, const LuminaryCloud* cloud);

LUMINARY_API LuminaryResult luminary_host_get_fog(LuminaryHost* host, LuminaryFog* fog);
LUMINARY_API LuminaryResult luminary_host_set_fog(LuminaryHost* host, const LuminaryFog* fog);

LUMINARY_API LuminaryResult luminary_host_get_particles(LuminaryHost* host, LuminaryParticles* particles);
LUMINARY_API LuminaryResult luminary_host_set_particles(LuminaryHost* host, const LuminaryParticles* particles);

LUMINARY_API LuminaryResult luminary_host_get_material(LuminaryHost* host, uint16_t id, LuminaryMaterial* material);
LUMINARY_API LuminaryResult luminary_host_set_material(LuminaryHost* host, uint16_t id, const LuminaryMaterial* material);
LUMINARY_API LuminaryResult luminary_host_get_material_from_name(LuminaryHost* host, const char* name, uint16_t* id);
LUMINARY_API LuminaryResult luminary_host_get_material_name(LuminaryHost* host, uint16_t id, const char** name);
/*
 * Requests a deferred material preview render into a caller-provided ARGB8 pixel buffer (width * height pixels, tightly packed).
 * Keep `pixels` valid until the returned promise completes. Release the returned promise with luminary_promise_release.
 */
LUMINARY_API LuminaryResult luminary_host_request_material_preview(
  LuminaryHost* host, uint16_t material_id, uint32_t width, uint32_t height, uint32_t* pixels, LuminaryPromise** promise);

LUMINARY_API LuminaryResult luminary_host_get_instance(LuminaryHost* host, uint32_t id, LuminaryInstance* instance);
LUMINARY_API LuminaryResult luminary_host_set_instance(LuminaryHost* host, uint32_t id, const LuminaryInstance* instance);
LUMINARY_API LuminaryResult luminary_host_get_instance_from_name(LuminaryHost* host, const char* name, uint32_t* id);
LUMINARY_API LuminaryResult luminary_host_get_instance_name(LuminaryHost* host, uint32_t id, const char** name);

LUMINARY_API LuminaryResult luminary_host_get_mesh_from_name(LuminaryHost* host, const char* name, uint32_t* id);
LUMINARY_API LuminaryResult luminary_host_get_mesh_name(LuminaryHost* host, uint32_t id, const char** name);
LUMINARY_API LuminaryResult luminary_host_get_mesh_properties(LuminaryHost* host, uint32_t id, LuminaryMeshProperties* properties);

LUMINARY_API LuminaryResult luminary_host_get_num_meshes(LuminaryHost* host, uint32_t* num_meshes);
LUMINARY_API LuminaryResult luminary_host_get_num_materials(LuminaryHost* host, uint32_t* num_materials);
LUMINARY_API LuminaryResult luminary_host_get_num_instances(LuminaryHost* host, uint32_t* num_instances);

LUMINARY_API LuminaryResult luminary_host_get_texture(LuminaryHost* host, LuminaryPath* path, uint16_t* id);
/*
 * Returns a read-only pointer to a precomputed ARGB8 preview for the given texture ID.
 * If the texture is invalid, still loading, or has no preview, writes NULL to *pixels and 0 to *width and *height.
 */
LUMINARY_API LuminaryResult
  luminary_host_get_texture_preview(LuminaryHost* host, uint16_t id, const uint32_t** pixels, uint32_t* width, uint32_t* height);

LUMINARY_API LuminaryResult luminary_host_save_as_lumV5(LuminaryHost* host, LuminaryPath* path);

/*
 * Calling this function will cause a rebuild of the sky HDRI and a restart of integration.
 * @param host Host instance.
 */
LUMINARY_API LuminaryResult luminary_host_request_sky_hdri_build(LuminaryHost* host);

LUMINARY_API LuminaryResult luminary_host_get_last_error(LuminaryHost* host);

#endif /* LUMINARY_HOST_H */
