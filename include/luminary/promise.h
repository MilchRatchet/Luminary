#ifndef LUMINARY_PROMISE_H
#define LUMINARY_PROMISE_H

#include <luminary/api_utils.h>
#include <luminary/error.h>

struct LuminaryPromise;
typedef struct LuminaryPromise LuminaryPromise;

/* Waits for completion and returns the operation's result without releasing the promise. */
LUMINARY_API LuminaryResult luminary_promise_await(LuminaryPromise* promise);

/* Checks for completion without waiting. Returns the operation's result when completed, or LUMINARY_SUCCESS while pending. */
LUMINARY_API LuminaryResult luminary_promise_try_await(LuminaryPromise* promise, bool* completed);

/* Releases the caller's reference and sets the pointer to NULL. Does not cancel the operation. */
LUMINARY_API LuminaryResult luminary_promise_release(LuminaryPromise** promise);

#endif /* LUMINARY_PROMISE_H */
