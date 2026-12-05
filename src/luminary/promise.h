#ifndef LUMINARY_INTERNAL_PROMISE_H
#define LUMINARY_INTERNAL_PROMISE_H

#include <luminary/promise.h>

#include "utils.h"

typedef LuminaryPromise Promise;

LuminaryResult promise_create(Promise** promise);
LuminaryResult promise_retain(Promise* promise);
LuminaryResult promise_resolve(Promise* promise, LuminaryResult result);

#endif /* LUMINARY_INTERNAL_PROMISE_H */
