#include "thread.h"

#include <stdatomic.h>
#include <threads.h>

#include "host_local_memory.h"
#include "internal_error.h"

struct ThreadMainArgs;

struct Thread {
  thrd_t thread;
  struct ThreadMainArgs* main_args;
  _Atomic LuminaryResult result;
  bool is_running;
} typedef Thread;

struct ThreadMainArgs {
  ThreadMainFunc func;
  void* args;
  Thread* self;
};

LuminaryResult thread_create(Thread** _thread) {
  __CHECK_NULL_ARGUMENT(_thread);

  Thread* thread;
  __FAILURE_HANDLE(host_malloc(&thread, sizeof(Thread)));

  __FAILURE_HANDLE(host_malloc(&thread->main_args, sizeof(struct ThreadMainArgs)));

  thread->is_running = false;
  atomic_init(&thread->result, LUMINARY_SUCCESS);

  *_thread = thread;

  return LUMINARY_SUCCESS;
}

static int _thread_main(struct ThreadMainArgs* args) {
  args->self->result = _host_memory_local_init();
  if (args->self->result != LUMINARY_SUCCESS)
    return 1;

  args->self->result = args->func(args->args);
  if (args->self->result != LUMINARY_SUCCESS)
    return 1;

  args->self->result = _host_memory_local_shutdown();
  if (args->self->result != LUMINARY_SUCCESS)
    return 1;

  return 0;
}

LuminaryResult thread_start(Thread* thread, ThreadMainFunc func, void* args) {
  __CHECK_NULL_ARGUMENT(thread);

  if (thread->is_running) {
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Thread is already running.");
  }

  const thrd_start_t start_func = (thrd_start_t) _thread_main;

  thread->main_args->func = func;
  thread->main_args->args = args;
  thread->main_args->self = thread;

  const int retval = thrd_create(&thread->thread, start_func, thread->main_args);

  if (retval != thrd_success) {
    __RETURN_ERROR(LUMINARY_ERROR_C_STD, "thrd_create returned an error.");
  }

  thread->is_running = true;

  return LUMINARY_SUCCESS;
}

LuminaryResult thread_join(Thread* thread) {
  __CHECK_NULL_ARGUMENT(thread);

  if (!thread->is_running) {
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Thread is not running.");
  }

  const int retval = thrd_join(thread->thread, (int*) 0);

  if (retval != thrd_success) {
    __RETURN_ERROR(LUMINARY_ERROR_C_STD, "thrd_join returned an error.");
  }

  thread->is_running = false;

  return LUMINARY_SUCCESS;
}

LuminaryResult thread_get_last_result(const Thread* thread) {
  __CHECK_NULL_ARGUMENT(thread);

  return thread->result;
}

LuminaryResult thread_is_running(const Thread* thread, bool* is_running) {
  __CHECK_NULL_ARGUMENT(thread);
  __CHECK_NULL_ARGUMENT(is_running);

  *is_running = thread->is_running;

  return LUMINARY_SUCCESS;
}

LuminaryResult thread_destroy(Thread** thread) {
  __CHECK_NULL_ARGUMENT(thread);
  __CHECK_NULL_ARGUMENT(*thread);

  if ((*thread)->is_running) {
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Thread is still running.");
  }

  __FAILURE_HANDLE(host_free(&(*thread)->main_args));
  __FAILURE_HANDLE(host_free(thread));

  return LUMINARY_SUCCESS;
}
