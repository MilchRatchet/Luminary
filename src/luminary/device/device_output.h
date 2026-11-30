#ifndef LUMINARY_DEVICE_OUTPUT_H
#define LUMINARY_DEVICE_OUTPUT_H

#include "device_callback.h"
#include "device_memory.h"
#include "device_utils.h"
#include "vault_object.h"

struct Device typedef Device;

#define DEVICE_OUTPUT_BUFFER_COUNT 128
#define DEVICE_OUTPUT_CALLBACK_COUNT 128

struct DeviceOutputRequest {
  uint64_t id;
  uint32_t promise_handle;
  bool queued;
  STAGING void* buffer;
  VaultObject* buffer_object;
  OutputRequestProperties props;
} typedef DeviceOutputRequest;

struct DeviceOutputFrame {
  uint32_t render_event_id;
  uint32_t sample_count;
  uint32_t undersampling;
} typedef DeviceOutputFrame;

struct DeviceOutput {
  bool recurring_outputs_enabled;
  uint32_t width;
  uint32_t height;
  CUevent event_output_ready;
  CUevent event_output_finished;
  uint32_t buffer_allocation_count;
  STAGING void* buffers[DEVICE_OUTPUT_BUFFER_COUNT];
  VaultObject* buffer_objects[DEVICE_OUTPUT_BUFFER_COUNT];
  uint32_t buffer_index;
  DEVICE ARGB8* device_buffer;
  CUhostFn registered_callback_func;
  DeviceCommonCallbackData callback_common;
  DeviceOutputCallbackData callback_data[DEVICE_OUTPUT_CALLBACK_COUNT];
  CUevent event_output_callback;
  uint32_t callback_index;
  uint64_t next_output_request_id;
  ARRAY DeviceOutputRequest* output_requests;
  LuminaryTonemapParams tonemap_params;
} typedef DeviceOutput;

DEVICE_CTX_FUNC LuminaryResult device_output_create(DeviceOutput** output);
LuminaryResult device_output_get_recurring_enabled(DeviceOutput* output, bool* recurring_enabled);
DEVICE_CTX_FUNC LuminaryResult device_output_set_properties(DeviceOutput* output, LuminaryOutputProperties properties);
DEVICE_CTX_FUNC LuminaryResult device_output_set_camera_params(DeviceOutput* output, const Camera* camera);
DEVICE_CTX_FUNC LuminaryResult device_output_add_request(DeviceOutput* output, OutputRequestProperties props, uint32_t promise_handle);
DEVICE_CTX_FUNC LuminaryResult device_output_retire_request(DeviceOutput* output, uint64_t request_id);
DEVICE_CTX_FUNC LuminaryResult device_output_register_callback(DeviceOutput* output, CUhostFn callback_func, DeviceCommonCallbackData data);
LuminaryResult device_output_will_output(DeviceOutput* output, uint32_t sample_count, bool* does_output);
DEVICE_CTX_FUNC LuminaryResult
  device_output_generate_output(DeviceOutput* output, Device* device, DeviceOutputFrame frame, bool recurring_only);
DEVICE_CTX_FUNC LuminaryResult device_output_wait_for_completion(DeviceOutput* output, CUstream stream);
DEVICE_CTX_FUNC LuminaryResult device_output_destroy(DeviceOutput** output);

#endif /* LUMINARY_DEVICE_OUTPUT_H */
