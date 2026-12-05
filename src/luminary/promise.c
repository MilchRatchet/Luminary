#include "promise.h"

#include <stdatomic.h>

#include "cond_var.h"
#include "internal_error.h"

struct LuminaryPromise {
  _Atomic unsigned int references;
  Mutex* mutex;
  ConditionVariable* condition;
  bool completed;
  LuminaryResult result;
};

LuminaryResult promise_create(Promise** promise) {
  __CHECK_NULL_ARGUMENT(promise);

  Promise* object;
  __FAILURE_HANDLE(host_malloc(&object, sizeof(Promise)));

  __FAILURE_HANDLE(mutex_create(&object->mutex));
  __FAILURE_HANDLE(condition_variable_create(&object->condition));

  atomic_init(&object->references, 1);
  object->completed = false;
  *promise          = object;

  return LUMINARY_SUCCESS;
}

LuminaryResult promise_retain(Promise* promise) {
  atomic_fetch_add_explicit(&promise->references, 1, memory_order_relaxed);
  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_promise_release(LuminaryPromise** promise) {
  __CHECK_NULL_ARGUMENT(promise);

  Promise* object = *promise;
  *promise        = NULL;

  if (object && atomic_fetch_sub_explicit(&object->references, 1, memory_order_acq_rel) == 1) {
    __FAILURE_HANDLE(condition_variable_destroy(&object->condition));
    __FAILURE_HANDLE(mutex_destroy(&object->mutex));
    __FAILURE_HANDLE(host_free(&object));
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult promise_resolve(Promise* promise, LuminaryResult result) {
  __CHECK_NULL_ARGUMENT(promise);

  __FAILURE_HANDLE(mutex_lock(promise->mutex));

  const bool already_completed = promise->completed;
  LuminaryResult signal_result = LUMINARY_SUCCESS;
  if (already_completed == false) {
    promise->result    = result;
    promise->completed = true;
    signal_result      = condition_variable_broadcast(promise->condition);
  }

  __FAILURE_HANDLE(mutex_unlock(promise->mutex));
  __FAILURE_HANDLE(signal_result);

  if (already_completed) {
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Cannot resolve a completed promise.");
  }

  return LUMINARY_SUCCESS;
}

LuminaryResult luminary_promise_try_await(LuminaryPromise* promise, bool* completed) {
  __CHECK_NULL_ARGUMENT(promise);
  __CHECK_NULL_ARGUMENT(completed);

  __FAILURE_HANDLE(mutex_lock(promise->mutex));

  *completed                  = promise->completed;
  const LuminaryResult result = *completed ? promise->result : LUMINARY_SUCCESS;

  __FAILURE_HANDLE(mutex_unlock(promise->mutex));

  return result;
}

LuminaryResult luminary_promise_await(LuminaryPromise* promise) {
  __CHECK_NULL_ARGUMENT(promise);

  __FAILURE_HANDLE(mutex_lock(promise->mutex));

  LuminaryResult wait_result = LUMINARY_SUCCESS;
  while (promise->completed == false && wait_result == LUMINARY_SUCCESS) {
    wait_result = condition_variable_wait(promise->condition, promise->mutex);
  }

  const LuminaryResult result = promise->completed ? promise->result : LUMINARY_SUCCESS;

  __FAILURE_HANDLE(mutex_unlock(promise->mutex));
  __FAILURE_HANDLE(wait_result);

  return result;
}
