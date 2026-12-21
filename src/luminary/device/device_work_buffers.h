#ifndef LUMINARY_DEVICE_WORK_BUFFERS_H
#define LUMINARY_DEVICE_WORK_BUFFERS_H

#include "device_utils.h"

struct Device typedef Device;

struct DeviceWorkBuffersAllocInfo {
  uint32_t external_pixel_count;
  uint32_t internal_pixel_count;
  uint32_t gbuffer_pixel_count;
  uint32_t thread_count;
  uint32_t task_count;
  uint32_t max_concurrent_blocks;
  bool enable_splitting;
} typedef DeviceWorkBuffersAllocInfo;

struct DeviceWorkBuffersPtrs {
  CUdeviceptr task_states;
  CUdeviceptr split_tasks;
  CUdeviceptr split_progress;
  CUdeviceptr split_replay_masks;
  CUdeviceptr task_direct_light;
  CUdeviceptr task_results;
  CUdeviceptr task_queues;
  CUdeviceptr task_result_live;
  CUdeviceptr task_work_pending;
  CUdeviceptr resident_task_count;
  CUdeviceptr trace_counts;
  CUdeviceptr task_counts;
  CUdeviceptr task_offsets;
  CUdeviceptr frame_first_moment[FRAME_CHANNEL_COUNT];
  CUdeviceptr frame_second_moment_luminance;
  CUdeviceptr frame_result[FRAME_CHANNEL_COUNT];
  CUdeviceptr frame_output[FRAME_CHANNEL_COUNT];
  CUdeviceptr frame_swap;
  CUdeviceptr gbuffer_meta;
} typedef DeviceWorkBuffersPtrs;

struct DeviceWorkBuffers {
  DEVICE DeviceTaskState* task_states;
  DEVICE DeviceTaskState* split_tasks;
  DEVICE uint32_t* split_progress;
  DEVICE uint32_t* split_replay_masks;
  DEVICE DeviceTaskDirectLight* task_direct_light;
  DEVICE DeviceTaskResult* task_results;
  DEVICE DeviceTaskQueue* task_queues;
  DEVICE uint32_t* task_result_live;
  DEVICE uint32_t* task_work_pending;
  DEVICE uint32_t* resident_task_count;
  DEVICE uint16_t* trace_counts;
  DEVICE uint16_t* task_counts;
  DEVICE uint16_t* task_offsets;
  DEVICE float* frame_first_moment[FRAME_CHANNEL_COUNT];
  DEVICE float* frame_second_moment_luminance;
  DEVICE float* frame_result[FRAME_CHANNEL_COUNT];
  DEVICE float* frame_output[FRAME_CHANNEL_COUNT];
  DEVICE void* frame_swap;
  DEVICE GBufferMetaData* gbuffer_meta;

  uint32_t allocated_external_pixel_count;
  uint32_t allocated_internal_pixel_count;
  uint32_t allocated_gbuffer_pixel_count;
  uint32_t allocated_thread_count;
  uint32_t allocated_task_count;
  uint32_t allocated_max_concurrent_blocks;
} typedef DeviceWorkBuffers;

LuminaryResult device_work_buffers_create(DeviceWorkBuffers** buffers);
DEVICE_CTX_FUNC LuminaryResult
  device_work_buffers_update(DeviceWorkBuffers* buffers, const DeviceWorkBuffersAllocInfo* properties, bool* buffers_have_changed);
DEVICE_CTX_FUNC LuminaryResult device_work_buffers_get_ptrs(DeviceWorkBuffers* buffers, DeviceWorkBuffersPtrs* ptrs);
DEVICE_CTX_FUNC LuminaryResult device_work_buffers_destroy(DeviceWorkBuffers** buffers);

#endif /* LUMINARY_DEVICE_WORK_BUFFERS_H */
