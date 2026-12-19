#ifndef MANDARIN_DUCK_INSTANCE_H
#define MANDARIN_DUCK_INSTANCE_H

#include "display.h"
#include "utils.h"

enum MandarinDuckMode { MANDARIN_DUCK_MODE_DEFAULT, MANDARIN_DUCK_MODE_CLI, MANDARIN_DUCK_MODE_COUNT } typedef MandarinDuckMode;

struct MandarinDuckCreateInfo {
  LuminaryHost* host;
  const char* output_directory;
  uint32_t initial_window_width;
  uint32_t initial_window_height;
  MandarinDuckMode mode;
  uint32_t num_benchmark_outputs;
  const char* benchmark_name;
  uint32_t cli_samples;
  bool cli_samples_specified;
  LuminaryImageFileFormat cli_format;
} typedef MandarinDuckCreateInfo;

struct MandarinDuckBenchmarkOutput {
  LuminaryPromise* promise;
  LuminaryOutputRequestHandle request_handle;
  uint32_t sample_count;
} typedef MandarinDuckBenchmarkOutput;

struct MandarinDuck {
  MandarinDuckMode mode;
  LuminaryHost* host;
  Display* display;
  const char* output_directory;
  MandarinDuckBenchmarkOutput* benchmark_outputs;
  const char* benchmark_name;
  uint32_t cli_samples;
  bool cli_use_final_frame;
  LuminaryImageFileFormat cli_format;
} typedef MandarinDuck;

void mandarin_duck_create(MandarinDuck** duck, MandarinDuckCreateInfo args);
void mandarin_duck_run(MandarinDuck* duck);
void mandarin_duck_destroy(MandarinDuck** duck);

#endif /* MANDARIN_DUCK_INSTANCE_H */
