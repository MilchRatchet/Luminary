#ifndef LUMINARY_DEVICE_CONTEXT_H
#define LUMINARY_DEVICE_CONTEXT_H

#include "device_output.h"
#include "device_post.h"
#include "device_renderer.h"
#include "thread.h"

struct DeviceContext {
  DeviceRenderer* renderer;
  DeviceOutput* output;
  DevicePost* post;
  Thread* thread;
  Queue* commands;
  Queue* replies;
  uint64_t host_id;
  DEVICE struct DeviceOutputPixel* output_snapshot;
  size_t output_snapshot_size;
  DeviceOutputFrame last_output_frame;
  bool last_output_frame_valid;
  bool shutdown;
} typedef DeviceContext;

DEVICE_CTX_FUNC LuminaryResult device_context_create(DeviceContext** context, Device* device, uint64_t host_id);
LuminaryResult device_context_start(DeviceContext* context, const DeviceRendererQueueArgs* args);
LuminaryResult device_context_continue(DeviceContext* context);
LuminaryResult device_context_output_sample(DeviceContext* context, uint32_t render_event_id);
LuminaryResult device_context_refresh_output(DeviceContext* context);
DEVICE_CTX_FUNC LuminaryResult device_context_set_output_properties(DeviceContext* context, LuminaryOutputProperties properties);
LuminaryResult device_context_request_abort(DeviceContext* context);
LuminaryResult device_context_wait_for_abort_submission(DeviceContext* context);
LuminaryResult device_context_shutdown(DeviceContext* context);
DEVICE_CTX_FUNC LuminaryResult device_context_destroy(DeviceContext** context);

#endif /* LUMINARY_DEVICE_CONTEXT_H */
