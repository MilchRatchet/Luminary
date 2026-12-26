# Agent Instructions

- Never introduce new LumV5 versions on your own.
- Never modify the README file.
- Always run code format.
- If you render something during feature development. Create an MD file presenting the rendered results.

# Style guide

- To negate bool types, never use `!`. Always use `== false`.

# Host Code Hints

- If errors occur as part of the LuminaryResult system, cleanup is not required. Any leaks you identify through this system are intentional and can be ignored.

# GPU Performance hints

- The code is compiled with -use-fast-math, this means fast approximate instructions are used automatically, there is no need to use intrinsics for that purpose.
- Using fma instead of writing a * b + c is usually slower because the compiler contracts this operation already if it is faster. However, in rare cases it can be faster not to contract this expression but using fma would force the compiler to contract, resulting in slower code.
- Target platforms are Nvidia SM75 and later.
- The code is extremely performance oriented, so even very small things are relevant.

# Testing

- Performance test results can be noisy so do more than 1 run.
- Prefer using device 1 or higher as device 0 is usually the display driver which will have less consistent render times.
