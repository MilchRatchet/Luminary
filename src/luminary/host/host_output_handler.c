#include "host_output_handler.h"

#include <string.h>

#include "internal_error.h"
#include "internal_walltime.h"

#define OUTPUT_HANDLE_INVALID LUMINARY_OUTPUT_HANDLE_INVALID
#define MIN_OUTPUT_HANDLE_COUNT 4

LuminaryResult output_handler_create(OutputHandler** output) {
  __CHECK_NULL_ARGUMENT(output);

  __FAILURE_HANDLE(host_malloc(output, sizeof(OutputHandler)));
  memset(*output, 0, sizeof(OutputHandler));

  __FAILURE_HANDLE(mutex_create(&(*output)->mutex));
  __FAILURE_HANDLE(array_create(&(*output)->objects, sizeof(OutputObject), 16));
  __FAILURE_HANDLE(array_create(&(*output)->promises, sizeof(OutputPromiseSlot), 16));

  for (uint32_t type = 0; type < LUMINARY_AUXILIARY_OUTPUT_COUNT; type++) {
    (*output)->auxiliary_properties[type] = (LuminaryAuxiliaryOutputProperties) {
      .enabled = false,
      .width   = 512,
      .height  = 512,
    };
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult output_handler_get_properties(OutputHandler* output, OutputProperties* properties) {
  __CHECK_NULL_ARGUMENT(output);
  __CHECK_NULL_ARGUMENT(properties);

  *properties = output->properties;

  return LUMINARY_SUCCESS;
}

LuminaryResult output_handler_set_properties(OutputHandler* output, OutputProperties properties) {
  __CHECK_NULL_ARGUMENT(output);

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(output->mutex));

  output->properties = properties;

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(output->mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  return LUMINARY_SUCCESS;
}

LuminaryResult output_handler_get_auxiliary_properties(
  OutputHandler* output, uint32_t auxiliary_type, LuminaryAuxiliaryOutputProperties* properties) {
  __CHECK_NULL_ARGUMENT(output);
  __CHECK_NULL_ARGUMENT(properties);

  if (auxiliary_type >= LUMINARY_AUXILIARY_OUTPUT_COUNT) {
    __RETURN_ERROR(LUMINARY_ERROR_INVALID_API_ARGUMENT, "Invalid auxiliary output type %u.", auxiliary_type);
  }

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(output->mutex));

  *properties = output->auxiliary_properties[auxiliary_type];

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(output->mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  return LUMINARY_SUCCESS;
}

LuminaryResult output_handler_set_auxiliary_properties(
  OutputHandler* output, uint32_t auxiliary_type, LuminaryAuxiliaryOutputProperties properties) {
  __CHECK_NULL_ARGUMENT(output);

  if (auxiliary_type >= LUMINARY_AUXILIARY_OUTPUT_COUNT) {
    __RETURN_ERROR(LUMINARY_ERROR_INVALID_API_ARGUMENT, "Invalid auxiliary output type %u.", auxiliary_type);
  }

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(output->mutex));

  output->auxiliary_properties[auxiliary_type] = properties;

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(output->mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  return LUMINARY_SUCCESS;
}

LuminaryResult output_handler_add_request(
  OutputHandler* output, uint32_t* promise_handle, Promise** promise, LuminaryOutputRequestHandle* request_handle) {
  __CHECK_NULL_ARGUMENT(output);
  __CHECK_NULL_ARGUMENT(promise_handle);
  __CHECK_NULL_ARGUMENT(promise);
  __CHECK_NULL_ARGUMENT(request_handle);

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(output->mutex));

  if (output->next_request_handle == UINT32_MAX) {
    __RETURN_ERROR_CRITICAL(LUMINARY_ERROR_API_EXCEPTION, "Output request handles are exhausted.");
  }

  uint32_t selected_handle = OUTPUT_HANDLE_INVALID;

  uint32_t num_promises;
  __FAILURE_HANDLE_CRITICAL(array_get_num_elements(output->promises, &num_promises));

  for (uint32_t promise_id = 0; promise_id < num_promises; promise_id++) {
    if (output->promises[promise_id].completion)
      continue;

    selected_handle = promise_id;
    break;
  }

  if (selected_handle == OUTPUT_HANDLE_INVALID) {
    OutputPromiseSlot new_slot = {0};

    __FAILURE_HANDLE_CRITICAL(array_push(&output->promises, &new_slot));

    selected_handle = num_promises;
  }

  OutputPromiseSlot* slot = output->promises + selected_handle;
  __FAILURE_HANDLE_CRITICAL(promise_create(&slot->completion));
  __FAILURE_HANDLE_CRITICAL(promise_retain(slot->completion));
  slot->handle         = OUTPUT_HANDLE_INVALID;
  slot->request_handle = output->next_request_handle++;

  *promise_handle = selected_handle;
  *promise        = slot->completion;
  *request_handle = slot->request_handle;

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(output->mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  return LUMINARY_SUCCESS;
}

LuminaryResult output_handler_acquire_recurring(OutputHandler* output, uint32_t* handle) {
  __CHECK_NULL_ARGUMENT(output);
  __CHECK_NULL_ARGUMENT(handle);

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(output->mutex));

  uint64_t latest_time_stamp = 0;
  uint32_t latest_handle     = OUTPUT_HANDLE_INVALID;

  uint32_t num_outputs;
  __FAILURE_HANDLE_CRITICAL(array_get_num_elements(output->objects, &num_outputs));

  for (uint32_t output_id = 0; output_id < num_outputs; output_id++) {
    OutputObject* object = output->objects + output_id;

    if (!object->populated)
      continue;

    if (object->time_stamp <= latest_time_stamp)
      continue;

    if (object->descriptor.meta_data.width != output->properties.width || object->descriptor.meta_data.height != output->properties.height)
      continue;

    // Standard acquire function cannot return auxiliary outputs or outputs generated from requests.
    if (object->descriptor.is_auxiliary_output)
      continue;

    if (object->promise_reference != OUTPUT_HANDLE_INVALID)
      continue;

    latest_handle     = output_id;
    latest_time_stamp = object->time_stamp;
  }

  if (latest_handle != OUTPUT_HANDLE_INVALID) {
    output->objects[latest_handle].reference_count++;
  }

  *handle = latest_handle;

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(output->mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  return LUMINARY_SUCCESS;
}

LuminaryResult output_handler_acquire_auxiliary_recurring(OutputHandler* output, uint32_t auxiliary_type, uint32_t* handle) {
  __CHECK_NULL_ARGUMENT(output);
  __CHECK_NULL_ARGUMENT(handle);

  if (auxiliary_type >= LUMINARY_AUXILIARY_OUTPUT_COUNT) {
    __RETURN_ERROR(LUMINARY_ERROR_INVALID_API_ARGUMENT, "Invalid auxiliary output type %u.", auxiliary_type);
  }

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(output->mutex));

  uint32_t latest_handle = OUTPUT_HANDLE_INVALID;

  if (output->auxiliary_active[auxiliary_type] && output->auxiliary_properties[auxiliary_type].enabled) {
    const uint32_t expected_width  = output->auxiliary_properties[auxiliary_type].width;
    const uint32_t expected_height = output->auxiliary_properties[auxiliary_type].height;
    uint64_t latest_time_stamp     = 0;

    uint32_t num_outputs;
    __FAILURE_HANDLE_CRITICAL(array_get_num_elements(output->objects, &num_outputs));

    for (uint32_t output_id = 0; output_id < num_outputs; output_id++) {
      OutputObject* object = output->objects + output_id;

      if (object->populated == false)
        continue;

      if (object->descriptor.is_auxiliary_output == false)
        continue;

      if (object->descriptor.auxiliary_output_type != auxiliary_type)
        continue;

      if (object->descriptor.meta_data.width != expected_width || object->descriptor.meta_data.height != expected_height)
        continue;

      if (object->time_stamp <= latest_time_stamp)
        continue;

      latest_handle     = output_id;
      latest_time_stamp = object->time_stamp;
    }

    if (latest_handle != OUTPUT_HANDLE_INVALID) {
      output->objects[latest_handle].reference_count++;
    }
  }

  *handle = latest_handle;

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(output->mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  return LUMINARY_SUCCESS;
}

LuminaryResult output_handler_set_auxiliary_active(OutputHandler* output, uint32_t auxiliary_type, bool active) {
  __CHECK_NULL_ARGUMENT(output);

  if (auxiliary_type >= LUMINARY_AUXILIARY_OUTPUT_COUNT) {
    __RETURN_ERROR(LUMINARY_ERROR_INVALID_API_ARGUMENT, "Invalid auxiliary output type %u.", auxiliary_type);
  }

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(output->mutex));

  output->auxiliary_active[auxiliary_type] = active;

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(output->mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  return LUMINARY_SUCCESS;
}

LuminaryResult output_handler_acquire(OutputHandler* output, uint32_t handle) {
  __CHECK_NULL_ARGUMENT(output);

  if (handle == OUTPUT_HANDLE_INVALID)
    return LUMINARY_SUCCESS;

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(output->mutex));

  uint32_t num_outputs;
  __FAILURE_HANDLE_CRITICAL(array_get_num_elements(output->objects, &num_outputs));

  if (handle >= num_outputs) {
    __RETURN_ERROR_CRITICAL(LUMINARY_ERROR_API_EXCEPTION, "Invalid output handle %u cannot be released.", handle);
  }

  if (output->objects[handle].reference_count == 0) {
    __RETURN_ERROR_CRITICAL(LUMINARY_ERROR_API_EXCEPTION, "Output handle %u was already completely released.", handle);
  }

  output->objects[handle].reference_count++;

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(output->mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  return LUMINARY_SUCCESS;
}

LuminaryResult output_handler_release(OutputHandler* output, uint32_t handle) {
  __CHECK_NULL_ARGUMENT(output);

  if (handle == OUTPUT_HANDLE_INVALID)
    return LUMINARY_SUCCESS;

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(output->mutex));

  uint32_t num_outputs;
  __FAILURE_HANDLE_CRITICAL(array_get_num_elements(output->objects, &num_outputs));

  if (handle >= num_outputs) {
    __RETURN_ERROR_CRITICAL(LUMINARY_ERROR_API_EXCEPTION, "Invalid output handle %u cannot be released.", handle);
  }

  if (output->objects[handle].reference_count == 0) {
    __RETURN_ERROR_CRITICAL(LUMINARY_ERROR_API_EXCEPTION, "Output handle %u was not previously acquired.", handle);
  }

  output->objects[handle].reference_count--;

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(output->mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  return LUMINARY_SUCCESS;
}

static LuminaryResult _output_handler_get_promise_slot(OutputHandler* output, uint32_t promise_handle, OutputPromiseSlot** slot) {
  uint32_t num_promises;
  __FAILURE_HANDLE(array_get_num_elements(output->promises, &num_promises));

  if (promise_handle >= num_promises) {
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Invalid output promise handle %u.", promise_handle);
  }

  *slot = output->promises + promise_handle;
  return LUMINARY_SUCCESS;
}

LuminaryResult output_handler_retrieve(OutputHandler* output, LuminaryOutputRequestHandle request_handle, uint32_t* handle) {
  __CHECK_NULL_ARGUMENT(output);
  __CHECK_NULL_ARGUMENT(handle);

  *handle = OUTPUT_HANDLE_INVALID;

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(output->mutex));

  uint32_t num_promises;
  __FAILURE_HANDLE_CRITICAL(array_get_num_elements(output->promises, &num_promises));

  OutputPromiseSlot* slot = NULL;
  for (uint32_t promise_id = 0; promise_id < num_promises; promise_id++) {
    OutputPromiseSlot* candidate = output->promises + promise_id;
    if (candidate->completion && candidate->request_handle == request_handle) {
      slot = candidate;
      break;
    }
  }

  if (slot == NULL) {
    __RETURN_ERROR_CRITICAL(LUMINARY_ERROR_INVALID_API_ARGUMENT, "Invalid or already consumed output request handle %u.", request_handle);
  }

  bool completed;
  __FAILURE_HANDLE_CRITICAL(luminary_promise_try_await(slot->completion, &completed));
  if (completed == false) {
    __RETURN_ERROR_CRITICAL(LUMINARY_ERROR_API_EXCEPTION, "Output request %u is not ready.", request_handle);
  }

  OutputObject* object = output->objects + slot->handle;
  object->reference_count++;
  object->promise_reference = OUTPUT_HANDLE_INVALID;
  *handle                   = slot->handle;
  __FAILURE_HANDLE_CRITICAL(luminary_promise_release(&slot->completion));

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(output->mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  return LUMINARY_SUCCESS;
}

static LuminaryResult _output_handler_get_handle_for_write(OutputHandler* output, OutputDescriptor descriptor, uint32_t* selected_handle) {
  __CHECK_NULL_ARGUMENT(output);

  uint32_t num_outputs;
  __FAILURE_HANDLE(array_get_num_elements(output->objects, &num_outputs));

  *selected_handle              = OUTPUT_HANDLE_INVALID;
  uint64_t earliest_time_stamp  = (uint64_t) -1;
  bool selected_handle_is_valid = true;

  uint32_t num_valid_outputs = 0;

  for (uint32_t output_id = 0; output_id < num_outputs; output_id++) {
    OutputObject* object = output->objects + output_id;

    if (object->reference_count)
      continue;

    // This output is from a request and has not been accessed yet, don't overwrite it.
    if (object->promise_reference != OUTPUT_HANDLE_INVALID)
      continue;

    // Keep auxiliary recurring outputs strictly isolated from standard outputs and from other auxiliary types.
    if (object->descriptor.is_auxiliary_output != descriptor.is_auxiliary_output)
      continue;

    if (descriptor.is_auxiliary_output && object->descriptor.auxiliary_output_type != descriptor.auxiliary_output_type)
      continue;

    // Handles that use other dimensions are always eligible for overwriting.
    const bool handle_is_still_valid = ((object->descriptor.meta_data.width == descriptor.meta_data.width)
                                        && (object->descriptor.meta_data.height == descriptor.meta_data.height))
                                       || (descriptor.is_recurring_output == false);

    if (handle_is_still_valid) {
      num_valid_outputs++;

      if (object->time_stamp >= earliest_time_stamp)
        continue;
    }

    *selected_handle    = output_id;
    earliest_time_stamp = object->time_stamp;

    // If we have found an invalid handle, we can safely just overwrite that one.
    if (!handle_is_still_valid) {
      selected_handle_is_valid = false;
      break;
    }
  }

  // Make sure we are always multi-buffered, otherwise we may overwrite the only existing valid buffer.
  if (num_valid_outputs < MIN_OUTPUT_HANDLE_COUNT && selected_handle_is_valid) {
    *selected_handle = OUTPUT_HANDLE_INVALID;
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult output_handler_acquire_new(OutputHandler* output, OutputDescriptor descriptor, uint32_t* handle) {
  __CHECK_NULL_ARGUMENT(output);
  __CHECK_NULL_ARGUMENT(handle);

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(output->mutex));

  uint32_t num_outputs;
  __FAILURE_HANDLE_CRITICAL(array_get_num_elements(output->objects, &num_outputs));

  uint32_t selected_handle;
  __FAILURE_HANDLE_CRITICAL(_output_handler_get_handle_for_write(output, descriptor, &selected_handle));

  if (selected_handle == OUTPUT_HANDLE_INVALID) {
    OutputObject new_object;
    memset(&new_object, 0, sizeof(OutputObject));

    __FAILURE_HANDLE_CRITICAL(array_push(&output->objects, &new_object));

    selected_handle = num_outputs;
  }

  OutputObject* selected_output = output->objects + selected_handle;

  const bool requires_allocation = !selected_output->allocated
                                   || (selected_output->descriptor.meta_data.width != descriptor.meta_data.width)
                                   || (selected_output->descriptor.meta_data.height != descriptor.meta_data.height);

  if (requires_allocation) {
    if (selected_output->allocated) {
      __FAILURE_HANDLE_CRITICAL(host_free(&output->objects[selected_handle].data));
    }

    __FAILURE_HANDLE_CRITICAL(
      host_malloc(&output->objects[selected_handle].data, sizeof(ARGB8) * descriptor.meta_data.width * descriptor.meta_data.height));
  }

  selected_output->populated                        = false;
  selected_output->allocated                        = true;
  selected_output->reference_count                  = 1;
  selected_output->descriptor.is_recurring_output   = descriptor.is_recurring_output;
  selected_output->descriptor.is_auxiliary_output   = descriptor.is_auxiliary_output;
  selected_output->descriptor.auxiliary_output_type = descriptor.auxiliary_output_type;
  selected_output->descriptor.meta_data             = descriptor.meta_data;
  selected_output->promise_reference                = OUTPUT_HANDLE_INVALID;

  *handle = selected_handle;

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(output->mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  return LUMINARY_SUCCESS;
}

LuminaryResult output_handler_acquire_from_request_new(OutputHandler* output, OutputDescriptor descriptor, uint32_t* handle) {
  __CHECK_NULL_ARGUMENT(output);
  __CHECK_NULL_ARGUMENT(handle);

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(output->mutex));

  const uint32_t promise_handle = descriptor.promise_handle;

  OutputPromiseSlot* slot;
  __FAILURE_HANDLE_CRITICAL(_output_handler_get_promise_slot(output, promise_handle, &slot));
  if (slot->completion == NULL || slot->handle != OUTPUT_HANDLE_INVALID) {
    __RETURN_ERROR_CRITICAL(LUMINARY_ERROR_API_EXCEPTION, "Output promise %u is not waiting for an image.", promise_handle);
  }

  uint32_t num_outputs;
  __FAILURE_HANDLE_CRITICAL(array_get_num_elements(output->objects, &num_outputs));

  uint32_t selected_handle;
  __FAILURE_HANDLE_CRITICAL(_output_handler_get_handle_for_write(output, descriptor, &selected_handle));

  if (selected_handle == OUTPUT_HANDLE_INVALID) {
    OutputObject new_object;
    memset(&new_object, 0, sizeof(OutputObject));

    __FAILURE_HANDLE_CRITICAL(array_push(&output->objects, &new_object));

    selected_handle = num_outputs;
  }

  slot->handle = selected_handle;

  OutputObject* selected_output = output->objects + selected_handle;

  const bool requires_allocation = !selected_output->allocated
                                   || (selected_output->descriptor.meta_data.width != descriptor.meta_data.width)
                                   || (selected_output->descriptor.meta_data.height != descriptor.meta_data.height);

  if (requires_allocation) {
    if (selected_output->allocated) {
      __FAILURE_HANDLE_CRITICAL(host_free(&output->objects[selected_handle].data));
    }

    __FAILURE_HANDLE_CRITICAL(
      host_malloc(&output->objects[selected_handle].data, sizeof(ARGB8) * descriptor.meta_data.width * descriptor.meta_data.height));
  }

  selected_output->populated                        = false;
  selected_output->allocated                        = true;
  selected_output->reference_count                  = 1;
  selected_output->descriptor.is_recurring_output   = descriptor.is_recurring_output;
  selected_output->descriptor.is_auxiliary_output   = descriptor.is_auxiliary_output;
  selected_output->descriptor.auxiliary_output_type = descriptor.auxiliary_output_type;
  selected_output->descriptor.meta_data             = descriptor.meta_data;
  selected_output->promise_reference                = promise_handle;

  *handle = selected_handle;

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(output->mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  return LUMINARY_SUCCESS;
}

LuminaryResult output_handler_release_new(OutputHandler* output, uint32_t handle) {
  __CHECK_NULL_ARGUMENT(output);

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(output->mutex));

  uint32_t num_outputs;
  __FAILURE_HANDLE_CRITICAL(array_get_num_elements(output->objects, &num_outputs));

  if (handle >= num_outputs) {
    __RETURN_ERROR_CRITICAL(LUMINARY_ERROR_API_EXCEPTION, "Invalid output handle %u cannot be released.", handle);
  }

  if (output->objects[handle].reference_count == 0) {
    __RETURN_ERROR_CRITICAL(LUMINARY_ERROR_API_EXCEPTION, "Output handle %u was not previously acquired.", handle);
  }

  OutputObject* object = output->objects + handle;
  object->populated    = true;
  object->reference_count--;

  __FAILURE_HANDLE_CRITICAL(_thread_status_get_timestamp(&object->time_stamp));
  if (object->promise_reference != OUTPUT_HANDLE_INVALID) {
    OutputPromiseSlot* slot = output->promises + object->promise_reference;
    __FAILURE_HANDLE_CRITICAL(promise_resolve(slot->completion, LUMINARY_SUCCESS));
  }

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(output->mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  return LUMINARY_SUCCESS;
}

LuminaryResult output_handler_get_image(OutputHandler* output, uint32_t handle, Image* image) {
  __CHECK_NULL_ARGUMENT(output);
  __CHECK_NULL_ARGUMENT(image);

  if (handle == OUTPUT_HANDLE_INVALID) {
    *image = (Image) {.buffer = (uint8_t*) 0, .width = 0, .height = 0, .ld = 0};
    return LUMINARY_SUCCESS;
  }

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock(output->mutex));

  uint32_t num_outputs;
  __FAILURE_HANDLE_CRITICAL(array_get_num_elements(output->objects, &num_outputs));

  if (handle >= num_outputs) {
    __RETURN_ERROR_CRITICAL(LUMINARY_ERROR_API_EXCEPTION, "Invalid output handle %u.", handle);
  }

  if (output->objects[handle].reference_count == 0) {
    __RETURN_ERROR_CRITICAL(LUMINARY_ERROR_API_EXCEPTION, "Output handle %u was not previously acquired.", handle);
  }

  OutputObject* object = output->objects + handle;

  *image = (Image) {
    .buffer                 = object->data,
    .width                  = object->descriptor.meta_data.width,
    .height                 = object->descriptor.meta_data.height,
    .ld                     = object->descriptor.meta_data.width,
    .meta_data.time         = object->descriptor.meta_data.time,
    .meta_data.sample_count = object->descriptor.meta_data.sample_count,
    .meta_data.progress     = object->descriptor.meta_data.progress};

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock(output->mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  return LUMINARY_SUCCESS;
}

LuminaryResult output_handler_destroy(OutputHandler** output) {
  __CHECK_NULL_ARGUMENT(output);
  __CHECK_NULL_ARGUMENT(*output);

  __FAILURE_HANDLE_LOCK_CRITICAL();
  __FAILURE_HANDLE_CRITICAL(mutex_lock((*output)->mutex));

  uint32_t num_outputs;
  __FAILURE_HANDLE_CRITICAL(array_get_num_elements((*output)->objects, &num_outputs));

  for (uint32_t output_id = 0; output_id < num_outputs; output_id++) {
    OutputObject* object = (*output)->objects + output_id;

    if (object->allocated) {
      __FAILURE_HANDLE_CRITICAL(host_free(&object->data));
    }
  }

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(mutex_unlock((*output)->mutex));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  __FAILURE_HANDLE(mutex_destroy(&(*output)->mutex));
  __FAILURE_HANDLE(array_destroy(&(*output)->objects));

  uint32_t num_promises;
  __FAILURE_HANDLE(array_get_num_elements((*output)->promises, &num_promises));
  for (uint32_t promise_id = 0; promise_id < num_promises; promise_id++) {
    __FAILURE_HANDLE(luminary_promise_release(&(*output)->promises[promise_id].completion));
  }
  __FAILURE_HANDLE(array_destroy(&(*output)->promises));

  __FAILURE_HANDLE(host_free(output));

  return LUMINARY_SUCCESS;
}
