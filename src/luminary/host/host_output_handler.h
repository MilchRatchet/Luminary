#ifndef LUMINARY_HOST_OUTPUT_HANDLER_H
#define LUMINARY_HOST_OUTPUT_HANDLER_H

#include "output_descriptor.h"
#include "promise.h"
#include "utils.h"

struct OutputObject {
  bool populated;
  bool allocated;
  uint64_t time_stamp;
  uint32_t reference_count;
  OutputDescriptor descriptor;
  uint32_t promise_reference;
  void* data;
} typedef OutputObject;

struct OutputPromiseSlot {
  Promise* completion;
  uint32_t handle;
  LuminaryOutputRequestHandle request_handle;
} typedef OutputPromiseSlot;

struct OutputHandler {
  OutputProperties properties;
  LuminaryAuxiliaryOutputProperties auxiliary_properties[LUMINARY_AUXILIARY_OUTPUT_COUNT];
  Mutex* mutex;
  ARRAY OutputObject* objects;
  ARRAY OutputPromiseSlot* promises;
  LuminaryOutputRequestHandle next_request_handle;
  bool auxiliary_active[LUMINARY_AUXILIARY_OUTPUT_COUNT];
} typedef OutputHandler;

LuminaryResult output_handler_create(OutputHandler** output);
LuminaryResult output_handler_get_properties(OutputHandler* output, OutputProperties* properties);
LuminaryResult output_handler_set_properties(OutputHandler* output, OutputProperties properties);
LuminaryResult output_handler_get_auxiliary_properties(
  OutputHandler* output, uint32_t auxiliary_type, LuminaryAuxiliaryOutputProperties* properties);
LuminaryResult output_handler_set_auxiliary_properties(
  OutputHandler* output, uint32_t auxiliary_type, LuminaryAuxiliaryOutputProperties properties);
LuminaryResult output_handler_add_request(
  OutputHandler* output, uint32_t* promise_handle, Promise** promise, LuminaryOutputRequestHandle* request_handle);
LuminaryResult output_handler_acquire_recurring(OutputHandler* output, uint32_t* handle);
LuminaryResult output_handler_acquire_auxiliary_recurring(OutputHandler* output, uint32_t auxiliary_type, uint32_t* handle);
LuminaryResult output_handler_set_auxiliary_active(OutputHandler* output, uint32_t auxiliary_type, bool active);
LuminaryResult output_handler_acquire(OutputHandler* output, uint32_t handle);
LuminaryResult output_handler_release(OutputHandler* output, uint32_t handle);
LuminaryResult output_handler_retrieve(OutputHandler* output, LuminaryOutputRequestHandle request_handle, uint32_t* handle);
LuminaryResult output_handler_acquire_new(OutputHandler* output, OutputDescriptor descriptor, uint32_t* handle);
LuminaryResult output_handler_acquire_from_request_new(OutputHandler* output, OutputDescriptor descriptor, uint32_t* handle);
LuminaryResult output_handler_release_new(OutputHandler* output, uint32_t handle);
LuminaryResult output_handler_get_image(OutputHandler* output, uint32_t handle, Image* image);
LuminaryResult output_handler_destroy(OutputHandler** output);

#endif /* LUMINARY_HOST_OUTPUT_HANDLER_H */
