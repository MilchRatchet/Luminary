#ifndef LUMINARY_HOST_MATERIAL_PREVIEW_H
#define LUMINARY_HOST_MATERIAL_PREVIEW_H

#include "internal_host.h"
#include "utils.h"

LuminaryResult host_material_preview_request(
  Host* host, uint16_t material_id, uint32_t width, uint32_t height, uint32_t* pixels, LuminaryPromise** promise);

#endif /* LUMINARY_HOST_MATERIAL_PREVIEW_H */
