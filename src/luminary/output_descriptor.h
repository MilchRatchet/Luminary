#ifndef LUMINARY_OUTPUT_DESCRIPTOR_H
#define LUMINARY_OUTPUT_DESCRIPTOR_H

#include "utils.h"
#include "vault_object.h"

struct OutputDescriptor {
  bool is_recurring_output;
  bool is_auxiliary_output;
  uint32_t auxiliary_output_type;
  uint32_t device_index;
  uint64_t output_request_id;
  uint32_t promise_handle;
  struct {
    uint32_t width;
    uint32_t height;
    uint32_t sample_count;
    bool is_first_output;
    float time;
    float progress;
  } meta_data;
  VaultHandle* data_handle;
} typedef OutputDescriptor;

#endif /* LUMINARY_OUTPUT_DESCRIPTOR_H */
