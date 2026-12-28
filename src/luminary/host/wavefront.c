#include "wavefront.h"

#include <assert.h>
#include <float.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "host_local_memory.h"
#include "internal_error.h"
#include "internal_path.h"
#include "material.h"
#include "png.h"
#include "utils.h"

//
// Implementation of mtl parser based on http://paulbourke.net/dataformats/mtl/.
//

#define LINE_SIZE 256 * 1024               // 256 KB
#define READ_BUFFER_SIZE 16 * 1024 * 1024  // 16 MB
#define INVALID_VERTEX_INDEX (0x7FFFFFFF)

static WavefrontMaterial _wavefront_get_default_material() {
  WavefrontMaterial default_material;

  default_material.hash                    = 0;
  default_material.diffuse_reflectivity.r  = 0.9f;
  default_material.diffuse_reflectivity.g  = 0.9f;
  default_material.diffuse_reflectivity.b  = 0.9f;
  default_material.dissolve                = 1.0f;
  default_material.specular_reflectivity.r = 0.0f;
  default_material.specular_reflectivity.g = 0.0f;
  default_material.specular_reflectivity.b = 0.0f;
  default_material.specular_exponent       = 300.0f;
  default_material.emission.r              = 0.0f;
  default_material.emission.g              = 0.0f;
  default_material.emission.b              = 0.0f;
  default_material.refraction_index        = 1.0f;
  default_material.texture[WF_ALBEDO]      = TEXTURE_NONE;
  default_material.texture[WF_LUMINANCE]   = TEXTURE_NONE;
  default_material.texture[WF_ROUGHNESS]   = TEXTURE_NONE;
  default_material.texture[WF_METALLIC]    = TEXTURE_NONE;
  default_material.texture[WF_NORMAL]      = TEXTURE_NONE;

  return default_material;
}

static LuminaryResult _wavefront_add_object_name(WavefrontContent* content, const char* name) {
  __CHECK_NULL_ARGUMENT(content);
  __CHECK_NULL_ARGUMENT(name);

  const size_t string_len = strlen(name);

  char* object_name;
  if (content->args->name_prefix != (const char*) 0) {
    // TODO: Precompute
    const size_t prefix_length = strlen(content->args->name_prefix);

    __FAILURE_HANDLE(host_malloc(&object_name, prefix_length + string_len + 1));

    memcpy(object_name, content->args->name_prefix, prefix_length);
    memcpy(object_name + prefix_length, name, string_len);
    object_name[prefix_length + string_len] = '\0';
  }
  else {
    __FAILURE_HANDLE(host_malloc(&object_name, string_len + 1));

    memcpy(object_name, name, string_len);
    object_name[string_len] = '\0';
  }

  __FAILURE_HANDLE(array_push(&content->object_names, &object_name));

  return LUMINARY_SUCCESS;
}

LuminaryResult wavefront_create(WavefrontContent** content, const WavefrontArguments* args) {
  __CHECK_NULL_ARGUMENT(content);
  __CHECK_NULL_ARGUMENT(args);

  __FAILURE_HANDLE(host_malloc(content, sizeof(WavefrontContent)));

  (*content)->state = WAVEFRONT_CONTENT_STATE_READY_TO_READ;

  (*content)->args = args;

  __FAILURE_HANDLE(array_create(&(*content)->vertices, sizeof(WavefrontVertex), 16));
  __FAILURE_HANDLE(array_create(&(*content)->normals, sizeof(WavefrontNormal), 16));
  __FAILURE_HANDLE(array_create(&(*content)->uvs, sizeof(WavefrontUV), 16));

  __FAILURE_HANDLE(array_create(&(*content)->triangles, sizeof(WavefrontTriangle), 16));
  __FAILURE_HANDLE(array_create(&(*content)->materials, sizeof(WavefrontMaterial), 16));

  __FAILURE_HANDLE(array_create(&(*content)->textures, sizeof(Texture*), 16));
  __FAILURE_HANDLE(array_create(&(*content)->texture_instances, sizeof(WavefrontTextureInstance), 16));
  __FAILURE_HANDLE(array_create(&(*content)->texture_names, sizeof(const char*), 16));

  __FAILURE_HANDLE(array_create(&(*content)->material_names, sizeof(const char*), 16));
  __FAILURE_HANDLE(array_create(&(*content)->object_names, sizeof(const char*), 16));

  WavefrontMaterial default_material = _wavefront_get_default_material();

  __FAILURE_HANDLE(array_push(&(*content)->materials, &default_material));

  const char* default_name = "__LUMINARY_DEFAULT__";
  const size_t name_len    = strlen(default_name);

  char* default_material_name;
  if (args->name_prefix != (const char*) 0) {
    // TODO: Precompute
    const size_t prefix_length = strlen(args->name_prefix);

    __FAILURE_HANDLE(host_malloc(&default_material_name, prefix_length + name_len + 1));

    memcpy(default_material_name, args->name_prefix, prefix_length);
    memcpy(default_material_name + prefix_length, default_name, name_len);
    default_material_name[prefix_length + name_len] = '\0';
  }
  else {
    __FAILURE_HANDLE(host_malloc(&default_material_name, name_len + 1));

    memcpy(default_material_name, default_name, name_len);
    default_material_name[name_len] = '\0';
  }

  __FAILURE_HANDLE(array_push(&(*content)->material_names, &default_material_name));

  return LUMINARY_SUCCESS;
}

LuminaryResult wavefront_destroy(WavefrontContent** content) {
  __CHECK_NULL_ARGUMENT(content);

  __FAILURE_HANDLE(array_destroy(&(*content)->vertices));
  __FAILURE_HANDLE(array_destroy(&(*content)->normals));
  __FAILURE_HANDLE(array_destroy(&(*content)->uvs));
  __FAILURE_HANDLE(array_destroy(&(*content)->triangles));
  __FAILURE_HANDLE(array_destroy(&(*content)->materials));

  uint32_t num_textures;
  __FAILURE_HANDLE(array_get_num_elements((*content)->textures, &num_textures));

  for (uint32_t texture_id = 0; texture_id < num_textures; texture_id++) {
    __FAILURE_HANDLE(texture_destroy(&(*content)->textures[texture_id]));
  }

  __FAILURE_HANDLE(array_destroy(&(*content)->textures));
  __FAILURE_HANDLE(array_destroy(&(*content)->texture_instances));

  uint32_t num_texture_names;
  __FAILURE_HANDLE(array_get_num_elements((*content)->texture_names, &num_texture_names));

  for (uint32_t texture_id = 0; texture_id < num_texture_names; texture_id++) {
    __FAILURE_HANDLE(host_free(&(*content)->texture_names[texture_id]));
  }

  __FAILURE_HANDLE(array_destroy(&(*content)->texture_names));

  uint32_t num_objects;
  __FAILURE_HANDLE(array_get_num_elements((*content)->object_names, &num_objects));

  for (uint32_t object_id = 0; object_id < num_objects; object_id++) {
    __FAILURE_HANDLE(host_free(&(*content)->object_names[object_id]));
  }

  __FAILURE_HANDLE(array_destroy(&(*content)->object_names));

  uint32_t num_materials;
  __FAILURE_HANDLE(array_get_num_elements((*content)->material_names, &num_materials));

  for (uint32_t material_id = 0; material_id < num_materials; material_id++) {
    __FAILURE_HANDLE(host_free(&(*content)->material_names[material_id]));
  }

  __FAILURE_HANDLE(array_destroy(&(*content)->material_names));

  __FAILURE_HANDLE(host_free(content));

  return LUMINARY_SUCCESS;
}

static float _fast_strtof(const char* restrict str, char** restrict str_end) {
  // Skip whitespace
  while ((*str == ' ' || *str == '\t') && *str != '\0' && *str != '\n')
    str++;

  double sign = 1.0;
  if (*str == '-') {
    str++;
    sign = -1.0;
  }

  if (*str == '+')
    str++;

  const uint32_t num_check = 0b00110000;
  const uint32_t num_mask  = 0b11110000;

  // In the name of speed, we assume valid input.
  // This matches the following characters:
  // 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, :, ;, <, =, >, ?
  double res = 0.0;
  while ((*str & num_mask) == num_check) {
    res = res * 10.0 + ((double) (*(str++) - '0'));
  }

  if (*str == '.') {
    double f = 1.0;
    str++;
    while ((*str & num_mask) == num_check) {
      f *= 0.1;
      res += ((double) (*(str++) - '0')) * f;
    }
  }

  res *= sign;

  if (*str == 'e' || *str == 'E') {
    str++;

    double exponent_sign = 1.0;
    if (*str == '-') {
      str++;
      exponent_sign = -1.0;
    }

    if (*str == '+')
      str++;

    double exponent = 0.0;
    while ((*str & num_mask) == num_check) {
      exponent = exponent * 10.0 + ((double) (*(str++) - '0'));
    }

    const double log2_10 = 3.3219280948873623;

    exponent *= exponent_sign;
    res *= exp2(exponent * log2_10);
  }

  *str_end = (char*) str;

  return res;
}

/*
 * Reads a line str of n floating point numbers and writes them into dst.
 * @param str String containing the floating point numbers.
 * @param n Number of floating point numbers.
 * @param dst Array the floating point numbers are written to.
 * @result Returns the number of floating point numbers written.
 */
static uint32_t _read_float_line(const char* str, const uint32_t num_floats_to_parse, float* dst) {
  const char* rstr = str;
  for (uint32_t float_id = 0; float_id < num_floats_to_parse; float_id++) {
    char* new_rstr;
    dst[float_id] = _fast_strtof(rstr, &new_rstr);

    if (new_rstr == rstr)
      return float_id;

    rstr = (const char*) new_rstr;
  }

  return num_floats_to_parse;
}

static size_t hash_djb2(unsigned char* str) {
  size_t hash = 5381;
  size_t c;

  while ((c = *(str++))) {
    hash = ((hash << 5) + hash) + c;
  }

  return hash;
}

/*
 * @result Index of texture if texture is already present, else TEXTURE_NONE
 */
static uint16_t _wavefront_find_texture(const WavefrontContent* content, size_t hash) {
  uint32_t texture_count;
  __FAILURE_HANDLE(array_get_num_elements(content->texture_instances, &texture_count));

  for (uint32_t tex_id = 0; tex_id < texture_count; tex_id++) {
    WavefrontTextureInstance tex = content->texture_instances[tex_id];
    if (tex.hash == hash)
      return tex.texture_id;
  }

  return TEXTURE_NONE;
}

static LuminaryResult _wavefront_parse_path(const char* str, char* dst, size_t dst_size) {
  while (*str != '\0' && *str != ' ' && *str != '\t')
    str++;

  while (*str == ' ' || *str == '\t')
    str++;

  size_t path_len = strcspn(str, "\r\n");

  while (path_len != 0) {
    if (str[path_len - 1] != ' ' && str[path_len - 1] != '\t')
      break;

    path_len--;
  }

  if (path_len >= dst_size)
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Referenced path in Wavefront file is too long (%zu characters).", path_len);

  memcpy(dst, str, path_len);
  dst[path_len] = '\0';

  return LUMINARY_SUCCESS;
}

static LuminaryResult _wavefront_parse_map(
  WavefrontContent* content, Path* mtl_file_path, Queue* queue, const char* line, const size_t line_len) {
  if (line_len < 8) {
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Line is too short to be a valid map_ line.");
  }

  if (strncmp(line, "map_", 4)) {
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Line is not a map_ line.");
  }

  uint32_t path_offset = 7;

  // Determine type of map
  WavefrontTextureType type;
  if (!strncmp(line + 4, "Kd", 2)) {
    type = WF_ALBEDO;
  }
  else if (!strncmp(line + 4, "Ke", 2)) {
    type = WF_LUMINANCE;
  }
  else if (!strncmp(line + 4, "Ns", 2)) {
    type = WF_ROUGHNESS;
  }
  else if (!strncmp(line + 4, "refl", 4)) {
    type        = WF_METALLIC;
    path_offset = 9;
  }
  else if (!strncmp(line + 4, "Bump", 4)) {
    type        = WF_NORMAL;
    path_offset = 9;
  }
  else {
    // Not a supported type.
    return LUMINARY_SUCCESS;
  }

  if (path_offset >= line_len)
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Line is too short to be a valid map_ line.");

  // Find path
  const char* path = line + path_offset;

  // The next character is a valid memory address because at least a \0 must follow.
  if (path[0] == '-') {
    // We now parse all commands until we find a word that is not a command argument and does not start with a -.

    // Valid address, same argument.
    const char* command = path + 1;
    bool is_command     = true;

    while (is_command) {
      // This tells us how many arguments will follow this command, this is how often we have to skip words.
      uint32_t max_num_args = 0;
      uint32_t min_num_args = 0;

      if (command[0] == 'o' || command[0] == 's') {
        min_num_args = 1;
        max_num_args = 3;  // o or s
      }
      else if (command[0] == 't') {
        if (command[1] == ' ') {
          min_num_args = 1;
          max_num_args = 3;  // t
        }
        else {
          min_num_args = 1;
          max_num_args = 1;  // texres
        }
      }
      else if (command[0] == 'm') {
        min_num_args = 2;
        max_num_args = 2;  // mm
      }
      else if (command[0] == 'c' || command[0] == 'b') {
        min_num_args = 1;
        max_num_args = 1;  // cc or clamp or blendu or blendv or bm
      }

      is_command = false;

      for (uint32_t arg = 0; arg <= max_num_args; arg++) {
        const char* next_command = strchr(command, ' ');

        if (next_command == (char*) 0) {
          // There is no space anymore and we have received the min num arguments. This has to be the path now.
          if (arg >= min_num_args)
            break;

          __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Something went wrong parsing the following line in an *.mtl file: %s", line);
        }

        next_command++;

        command    = next_command;
        is_command = (command[0] == '-');

        if (is_command) {
          command++;

          if (arg >= min_num_args)
            break;

          __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Something went wrong parsing the following line in an *.mtl file: %s", line);
        }
      }
    }

    path = command;
  }

  const char* tex_file_path;
  __FAILURE_HANDLE(luminary_path_apply(mtl_file_path, path, &tex_file_path));

  const size_t hash   = hash_djb2((unsigned char*) tex_file_path);
  uint16_t texture_id = _wavefront_find_texture(content, hash);

  if (texture_id == TEXTURE_NONE) {
    uint32_t new_texture_id;
    __FAILURE_HANDLE(array_get_num_elements(content->textures, &new_texture_id));

    if (new_texture_id >= TEXTURE_ID_INVALID) {
      __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Exceeded limit of 65535 textures.");
    }

    texture_id = (uint16_t) new_texture_id;

    WavefrontTextureInstance texture_instance;
    texture_instance.hash       = hash;
    texture_instance.texture_id = texture_id;

    Texture* tex;
    __FAILURE_HANDLE(texture_create(&tex));

    // Scene textures require mipmapping
    tex->mipmap = TEXTURE_MIPMAP_MODE_GENERATE;

    __FAILURE_HANDLE(texture_load_async(tex, queue, tex_file_path));

    size_t path_len = strlen(tex_file_path);

    char* tex_file_name;
    __FAILURE_HANDLE(host_malloc(&tex_file_name, path_len + 1));

    memcpy(tex_file_name, tex_file_path, path_len);
    tex_file_name[path_len] = '\0';

    __FAILURE_HANDLE(array_push(&content->textures, &tex));
    __FAILURE_HANDLE(array_push(&content->texture_instances, &texture_instance));
    __FAILURE_HANDLE(array_push(&content->texture_names, &tex_file_name));
  }

  uint32_t current_material_ptr;
  __FAILURE_HANDLE(array_get_num_elements(content->materials, &current_material_ptr));
  current_material_ptr--;

  content->materials[current_material_ptr].texture[type] = texture_id;

  return LUMINARY_SUCCESS;
}

static LuminaryResult read_materials_file(
  WavefrontContent* content, Path* mtl_file_path, Queue* queue, char* path_buffer, size_t path_buffer_size) {
  __CHECK_NULL_ARGUMENT(content);
  __CHECK_NULL_ARGUMENT(mtl_file_path);

  const char* mtl_file_path_string;
  __FAILURE_HANDLE(luminary_path_apply(mtl_file_path, (const char*) 0, &mtl_file_path_string));

  log_message("Reading *.mtl file (%s)", mtl_file_path_string);
  FILE* file = fopen(mtl_file_path_string, "r");

  if (!file) {
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Failed to open file *.mtl file (%s)", mtl_file_path_string);
  }

  // Invalidate file path string.
  mtl_file_path_string = (const char*) 0;

  LOCAL char* line;
  __FAILURE_HANDLE(host_malloc_local(&line, LINE_SIZE));

  uint32_t current_material_ptr;
  __FAILURE_HANDLE(array_get_num_elements(content->materials, &current_material_ptr));

  // PTR to the last element in the array.
  current_material_ptr--;

  while (feof(file) == 0) {
    if (fgets(line, LINE_SIZE, file) == NULL)
      break;

    size_t line_len = strlen(line);

    if (line_len == 0)
      continue;

    // Get rid of the newline character. This makes things easier because any file path will be the end of the line.
    if (line[line_len - 1] == '\n')
      line[--line_len] = '\0';

    if (line_len > 0 && line[line_len - 1] == '\r')
      line[--line_len] = '\0';

    if (line[0] == 'n' && line[1] == 'e' && line[2] == 'w' && line[3] == 'm' && line[4] == 't' && line[5] == 'l') {
      __FAILURE_HANDLE(_wavefront_parse_path(line, path_buffer, path_buffer_size));

      size_t hash = hash_djb2((unsigned char*) path_buffer);

      const size_t name_len = strlen(path_buffer);

      char* material_name;
      if (content->args->name_prefix != (const char*) 0) {
        // TODO: Precompute
        const size_t prefix_length = strlen(content->args->name_prefix);

        __FAILURE_HANDLE(host_malloc(&material_name, prefix_length + name_len + 1));

        memcpy(material_name, content->args->name_prefix, prefix_length);
        memcpy(material_name + prefix_length, path_buffer, name_len);
        material_name[prefix_length + name_len] = '\0';
      }
      else {
        __FAILURE_HANDLE(host_malloc(&material_name, name_len + 1));

        memcpy(material_name, path_buffer, name_len);
        material_name[name_len] = '\0';
      }

      __FAILURE_HANDLE(array_push(&content->material_names, &material_name));

      WavefrontMaterial mat = _wavefront_get_default_material();
      mat.hash              = hash;

      __FAILURE_HANDLE(array_push(&content->materials, &mat));

      current_material_ptr++;
    }
    else if (line[0] == 'K' && line[1] == 'd') {
      char* value = line + 3;

      float diffuse_reflectivity[3];
      if (_read_float_line(value, 3, diffuse_reflectivity) == 3) {
        content->materials[current_material_ptr].diffuse_reflectivity.r = diffuse_reflectivity[0];
        content->materials[current_material_ptr].diffuse_reflectivity.g = diffuse_reflectivity[1];
        content->materials[current_material_ptr].diffuse_reflectivity.b = diffuse_reflectivity[2];
      }
      else {
        warn_message("Expected three values in diffuse reflectivity in *.mtl file but didn't find three numbers. Line: %s.", line);
      }
    }
    else if (line[0] == 'd') {
      char* value = line + 2;

      float dissolve;
      if (_read_float_line(value, 1, &dissolve)) {
        content->materials[current_material_ptr].dissolve = dissolve;
      }
      else {
        warn_message("Expected dissolve in *.mtl file but didn't find a number. Line: %s.", line);
      }
    }
    else if (line[0] == 'K' && line[1] == 's') {
      char* value = line + 3;

      float specular_reflectivity[3];
      if (_read_float_line(value, 3, specular_reflectivity) == 3) {
        content->materials[current_material_ptr].specular_reflectivity.r = specular_reflectivity[0];
        content->materials[current_material_ptr].specular_reflectivity.g = specular_reflectivity[1];
        content->materials[current_material_ptr].specular_reflectivity.b = specular_reflectivity[2];
      }
      else {
        warn_message("Expected three values in specular reflectivity in *.mtl file but didn't find three numbers. Line: %s.", line);
      }
    }
    else if (line[0] == 'N' && line[1] == 's') {
      char* value = line + 3;

      float specular_exponent;
      if (_read_float_line(value, 1, &specular_exponent)) {
        content->materials[current_material_ptr].specular_exponent = specular_exponent;
      }
      else {
        warn_message("Expected specular_exponent in *.mtl file but didn't find a number. Line: %s.", line);
      }
    }
    else if (line[0] == 'K' && line[1] == 'e') {
      char* value = line + 3;

      float emission[3];
      if (_read_float_line(value, 3, emission) == 3) {
        content->materials[current_material_ptr].emission.r = emission[0];
        content->materials[current_material_ptr].emission.g = emission[1];
        content->materials[current_material_ptr].emission.b = emission[2];
      }
      else {
        warn_message("Expected three values in emission in *.mtl file but didn't find three numbers. Line: %s.", line);
      }
    }
    else if (line[0] == 'N' && line[1] == 'i') {
      char* value = line + 3;

      float refraction_index;
      if (_read_float_line(value, 1, &refraction_index)) {
        content->materials[current_material_ptr].refraction_index = refraction_index;
      }
      else {
        warn_message("Expected refraction index in *.mtl file but didn't find a number. Line: %s.", line);
      }
    }
    else if (line[0] == 'm' && line[1] == 'a') {
      __FAILURE_HANDLE(_wavefront_parse_map(content, mtl_file_path, queue, line, line_len));
    }
  }

  __FAILURE_HANDLE(host_free_local(&line));

  fclose(file);

  return LUMINARY_SUCCESS;
}

/*
 * Reads face indices from a string. Note that quads have to be triangles fans.
 * @param str String containing the indices in Wavefront format.
 * @param face1 Pointer to Triangle which gets filled by the data.
 * @param face2 Pointer to Triangle which gets filled by the data.
 * @result Returns the number of triangles parsed.
 */
static uint32_t _read_face(const char* str, WavefrontTriangle* faces) {
  // Skip the `f`
  str++;

  // Skip whitespace
  while ((*str == ' ' || *str == '\t') && *str != '\0' && *str != '\n')
    str++;

  uint32_t ptr = 0;

  const uint32_t num_check = 0b00110000;
  const uint32_t num_mask  = 0b11110000;

  int32_t data[12];
  uint32_t data_ptr = 0;

  int32_t sign = 1;

  char c = str[ptr++];

  while (c != '\0' && c != '\n' && c != '\r') {
    if (c == '-') {
      sign = -1;
    }

    int32_t value            = 0;
    uint32_t value_start_ptr = ptr;

    while ((c & num_mask) == num_check) {
      value = value * 10 + (int32_t) (c & 0b00001111);

      c = str[ptr++];
    }

    if (c == '/' || c == ' ' || c == '\t' || c == '\0' || c == '\n' || c == '\r') {
      if (data_ptr >= 12) {
        data_ptr++;
        break;
      }

      // Only add this if we have actually encountered a number.
      if (value_start_ptr != ptr) {
        data[data_ptr++] = value * sign;
      }
      else if (c == '/') {
        // This is technically only allowed for UVs, but we catch that later.
        data[data_ptr++] = 0;
      }

      if (c == '\0' || c == '\n' || c == '\r')
        break;

      sign = 1;
    }

    c = str[ptr++];
  }

  uint32_t tris = 0;

  switch (data_ptr) {
    case 3:  // Triangle, Only v
    {
      memset(faces, 0, sizeof(WavefrontTriangle));
      faces[0].v1 = data[0];
      faces[0].v2 = data[1];
      faces[0].v3 = data[2];
      tris        = 1;
    } break;
    case 4:  // Quad, Only v
    {
      memset(faces, 0, sizeof(WavefrontTriangle) * 2);
      faces[0].v1 = data[0];
      faces[0].v2 = data[1];
      faces[0].v3 = data[2];
      faces[1].v1 = data[0];
      faces[1].v2 = data[2];
      faces[1].v3 = data[3];
      tris        = 2;
    } break;
    case 6:  // Triangle, Only v and vt
    {
      memset(faces, 0, sizeof(WavefrontTriangle));
      faces[0].v1  = data[0];
      faces[0].vt1 = data[1];
      faces[0].v2  = data[2];
      faces[0].vt2 = data[3];
      faces[0].v3  = data[4];
      faces[0].vt3 = data[5];
      tris         = 1;
    } break;
    case 8:  // Quad, Only v and vt
    {
      memset(faces, 0, sizeof(WavefrontTriangle) * 2);
      faces[0].v1  = data[0];
      faces[0].vt1 = data[1];
      faces[0].v2  = data[2];
      faces[0].vt2 = data[3];
      faces[0].v3  = data[4];
      faces[0].vt3 = data[5];
      faces[1].v1  = data[0];
      faces[1].vt1 = data[1];
      faces[1].v2  = data[4];
      faces[1].vt2 = data[5];
      faces[1].v3  = data[6];
      faces[1].vt3 = data[7];
      tris         = 2;
    } break;
    case 9:  // Triangle
    {
      faces[0].v1  = data[0];
      faces[0].vt1 = data[1];
      faces[0].vn1 = data[2];
      faces[0].v2  = data[3];
      faces[0].vt2 = data[4];
      faces[0].vn2 = data[5];
      faces[0].v3  = data[6];
      faces[0].vt3 = data[7];
      faces[0].vn3 = data[8];
      tris         = 1;
    } break;
    case 12:  // Quad
    {
      faces[0].v1  = data[0];
      faces[0].vt1 = data[1];
      faces[0].vn1 = data[2];
      faces[0].v2  = data[3];
      faces[0].vt2 = data[4];
      faces[0].vn2 = data[5];
      faces[0].v3  = data[6];
      faces[0].vt3 = data[7];
      faces[0].vn3 = data[8];
      faces[1].v1  = data[0];
      faces[1].vt1 = data[1];
      faces[1].vn1 = data[2];
      faces[1].v2  = data[6];
      faces[1].vt2 = data[7];
      faces[1].vn2 = data[8];
      faces[1].v3  = data[9];
      faces[1].vt3 = data[10];
      faces[1].vn3 = data[11];
      tris         = 2;
    } break;
    default: {
      error_message("A face is of unsupported format. %s", str);
      tris = 0;
    } break;
  }

  return tris;
}

static char* _find_end_of_line(char* string, size_t* string_len, int end_of_file) {
  if (*string_len == 0)
    return NULL;

  char* end_of_string = string + *string_len;

  while (string != end_of_string && *string != '\n' && *string != '\0')
    string++;

  if (string == end_of_string && end_of_file == 0)
    return NULL;

  if (string != end_of_string) {
    *string_len = (size_t) (end_of_string - (string + 1));
  }
  else {
    if (end_of_file == 0)
      return NULL;

    *string_len = 0;
  }

  return string;
}

LuminaryResult wavefront_read_file(WavefrontContent* content, Path* wavefront_file_path, Queue* queue) {
  __CHECK_NULL_ARGUMENT(content);
  __CHECK_NULL_ARGUMENT(wavefront_file_path);

  if (content->state != WAVEFRONT_CONTENT_STATE_READY_TO_READ) {
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Wavefront content was in an illegal state.");
  }

  content->state = WAVEFRONT_CONTENT_STATE_READY_TO_CONVERT;

  const char* file_path_string;
  __FAILURE_HANDLE(luminary_path_apply(wavefront_file_path, (const char*) 0, &file_path_string));

  log_message("Reading *.obj file (%s)", file_path_string);
  FILE* file = fopen(file_path_string, "r");

  if (!file) {
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "File %s could not be opened!", file_path_string);
  }

  // Invalidate this string as we will not need it again.
  file_path_string = (const char*) 0;

  uint32_t vertices_offset;
  __FAILURE_HANDLE(array_get_num_elements(content->vertices, &vertices_offset));

  uint32_t normals_offset;
  __FAILURE_HANDLE(array_get_num_elements(content->normals, &normals_offset));

  uint32_t uvs_offset;
  __FAILURE_HANDLE(array_get_num_elements(content->uvs, &uvs_offset));

  LOCAL ARRAY size_t* loaded_mtls;
  __FAILURE_HANDLE(array_create_local(&loaded_mtls, sizeof(size_t), 16));

  uint32_t current_material = 0;

  LOCAL char* path;
  __FAILURE_HANDLE(host_malloc_local(&path, LINE_SIZE));

  LOCAL char* read_buffer;
  __FAILURE_HANDLE(host_malloc_local(&read_buffer, READ_BUFFER_SIZE));

  LOCAL char* read_buffer_swap;
  __FAILURE_HANDLE(host_malloc_local(&read_buffer_swap, READ_BUFFER_SIZE));

  // NULL terminate the buffers.
  read_buffer[READ_BUFFER_SIZE - 1]      = '\0';
  read_buffer_swap[READ_BUFFER_SIZE - 1] = '\0';

  uint16_t current_object       = (uint16_t) -1;
  uint32_t vertex_count         = 0;
  uint32_t vertex_normal_count  = 0;
  uint32_t vertex_texture_count = 0;

  size_t offset   = 0;
  int end_of_file = 0;

  while (end_of_file == 0) {
    // We only read up to the second last byte in the dst buffer to keep the
    // buffer NULL terminated.
    size_t read_buffer_length = offset + fread(read_buffer + offset, 1, READ_BUFFER_SIZE - offset - 1, file);

    int error_code = ferror(file);

    if (error_code != 0)
      __RETURN_ERROR(LUMINARY_ERROR_C_STD, "FILE error indicator is set.");

    end_of_file = feof(file);

    read_buffer[read_buffer_length] = '\0';

    char* line = read_buffer;
    char* eol  = NULL;

    while ((eol = _find_end_of_line(line, &read_buffer_length, end_of_file))) {
      *eol = '\0';
      if (line[0] == 'v' && (line[1] == ' ' || line[1] == '\t')) {
        WavefrontVertex v;
        const uint32_t parsed_floats_count = _read_float_line(line + 2, 3, &v.x);

        if (parsed_floats_count != 3) {
          warn_message("Invalid vertex: %s", line);
          v = (WavefrontVertex) {.x = 0.0f, .y = 0.0f, .z = 0.0f};
        }

        __FAILURE_HANDLE(array_push(&content->vertices, &v));
        vertex_count++;
      }
      else if (line[0] == 'v' && line[1] == 'n') {
        WavefrontNormal n;
        const uint32_t parsed_floats_count = _read_float_line(line + 3, 3, &n.x);

        if (parsed_floats_count != 3) {
          warn_message("Invalid vertex normal: %s", line);
          n = (WavefrontNormal) {.x = 0.0f, .y = 1.0f, .z = 0.0f};
        }

        __FAILURE_HANDLE(array_push(&content->normals, &n));
        vertex_normal_count++;
      }
      else if (line[0] == 'v' && line[1] == 't') {
        WavefrontUV uv;
        const uint32_t parsed_floats_count = _read_float_line(line + 3, 2, &uv.u);

        if (parsed_floats_count != 2) {
          warn_message("Invalid vertex texture: %s", line);
          uv = (WavefrontUV) {.u = 0.0f, .v = 0.0f};
        }

        __FAILURE_HANDLE(array_push(&content->uvs, &uv));
        vertex_texture_count++;
      }
      else if (line[0] == 'f') {
        WavefrontTriangle faces[2];
        const uint32_t returned_faces = _read_face(line, faces);

        for (uint32_t face_id = 0; face_id < returned_faces; face_id++) {
          if (faces[face_id].v1 != 0) {
            faces[face_id].v1 = (faces[face_id].v1 > 0) ? faces[face_id].v1 - 1 : vertex_count + faces[face_id].v1;
            faces[face_id].v1 += vertices_offset;
          }
          else {
            faces[face_id].v1 = INVALID_VERTEX_INDEX;
          }

          if (faces[face_id].v2 != 0) {
            faces[face_id].v2 = (faces[face_id].v2 > 0) ? faces[face_id].v2 - 1 : vertex_count + faces[face_id].v2;
            faces[face_id].v2 += vertices_offset;
          }
          else {
            faces[face_id].v2 = INVALID_VERTEX_INDEX;
          }

          if (faces[face_id].v3 != 0) {
            faces[face_id].v3 = (faces[face_id].v3 > 0) ? faces[face_id].v3 - 1 : vertex_count + faces[face_id].v3;
            faces[face_id].v3 += vertices_offset;
          }
          else {
            faces[face_id].v3 = INVALID_VERTEX_INDEX;
          }

          if (faces[face_id].vn1 != 0) {
            faces[face_id].vn1 = (faces[face_id].vn1 > 0) ? faces[face_id].vn1 - 1 : vertex_normal_count + faces[face_id].vn1;
            faces[face_id].vn1 += normals_offset;
          }
          else {
            faces[face_id].vn1 = INVALID_VERTEX_INDEX;
          }

          if (faces[face_id].vn2 != 0) {
            faces[face_id].vn2 = (faces[face_id].vn2 > 0) ? faces[face_id].vn2 - 1 : vertex_normal_count + faces[face_id].vn2;
            faces[face_id].vn2 += normals_offset;
          }
          else {
            faces[face_id].vn2 = INVALID_VERTEX_INDEX;
          }

          if (faces[face_id].vn3 != 0) {
            faces[face_id].vn3 = (faces[face_id].vn3 > 0) ? faces[face_id].vn3 - 1 : vertex_normal_count + faces[face_id].vn3;
            faces[face_id].vn3 += normals_offset;
          }
          else {
            faces[face_id].vn3 = INVALID_VERTEX_INDEX;
          }

          if (faces[face_id].vt1 != 0) {
            faces[face_id].vt1 = (faces[face_id].vt1 > 0) ? faces[face_id].vt1 - 1 : vertex_texture_count + faces[face_id].vt1;
            faces[face_id].vt1 += uvs_offset;
          }
          else {
            faces[face_id].vt1 = INVALID_VERTEX_INDEX;
          }

          if (faces[face_id].vt2 != 0) {
            faces[face_id].vt2 = (faces[face_id].vt2 > 0) ? faces[face_id].vt2 - 1 : vertex_texture_count + faces[face_id].vt2;
            faces[face_id].vt2 += uvs_offset;
          }
          else {
            faces[face_id].vt2 = INVALID_VERTEX_INDEX;
          }

          if (faces[face_id].vt3 != 0) {
            faces[face_id].vt3 = (faces[face_id].vt3 > 0) ? faces[face_id].vt3 - 1 : vertex_texture_count + faces[face_id].vt3;
            faces[face_id].vt3 += uvs_offset;
          }
          else {
            faces[face_id].vt3 = INVALID_VERTEX_INDEX;
          }

          faces[face_id].material = current_material;
          faces[face_id].object   = current_object;

          __FAILURE_HANDLE(array_push(&content->triangles, &faces[face_id]));
        }
      }
      else if (line[0] == 'o') {
        __FAILURE_HANDLE(_wavefront_parse_path(line, path, LINE_SIZE));
        __FAILURE_HANDLE(_wavefront_add_object_name(content, path));

        current_object++;
      }
      else if (line[0] == 'm' && line[1] == 't' && line[2] == 'l' && line[3] == 'l' && line[4] == 'i' && line[5] == 'b') {
        __FAILURE_HANDLE(_wavefront_parse_path(line, path, LINE_SIZE));

        const size_t hash = hash_djb2((unsigned char*) path);

        bool already_loaded = false;

        uint32_t loaded_mtls_count;
        __FAILURE_HANDLE(array_get_num_elements(loaded_mtls, &loaded_mtls_count));

        for (uint32_t mtl_id = 0; mtl_id < loaded_mtls_count; mtl_id++) {
          if (loaded_mtls[mtl_id] == hash)
            already_loaded = true;
        }

        if (!already_loaded) {
          __FAILURE_HANDLE(array_push(&loaded_mtls, &hash));

          Path* mtl_file_path;
          __FAILURE_HANDLE(path_extend(&mtl_file_path, wavefront_file_path, path));

          __FAILURE_HANDLE(read_materials_file(content, mtl_file_path, queue, path, LINE_SIZE));

          __FAILURE_HANDLE(luminary_path_destroy(&mtl_file_path));
        }
      }
      else if (line[0] == 'u' && line[1] == 's' && line[2] == 'e' && line[3] == 'm' && line[4] == 't' && line[5] == 'l') {
        __FAILURE_HANDLE(_wavefront_parse_path(line, path, LINE_SIZE));

        size_t hash      = hash_djb2((unsigned char*) path);
        current_material = 0;

        uint32_t material_count;
        __FAILURE_HANDLE(array_get_num_elements(content->materials, &material_count));

        for (uint32_t material_id = 1; material_id < material_count; material_id++) {
          if (content->materials[material_id].hash == hash) {
            current_material = material_id;
            break;
          }
        }
      }

      if (read_buffer_length == 0) {
        line = eol;
        break;
      }

      line = eol + 1;
    }

    offset = strlen(line);

    if (offset == READ_BUFFER_SIZE - 1)
      __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Wavefront file contains line that exceeds internal buffer size.");

    memcpy(read_buffer_swap, line, offset);
    memcpy(read_buffer, read_buffer_swap, offset);
  }

  __FAILURE_HANDLE(array_destroy(&loaded_mtls));
  __FAILURE_HANDLE(host_free_local(&path));
  __FAILURE_HANDLE(host_free_local(&read_buffer));
  __FAILURE_HANDLE(host_free_local(&read_buffer_swap));

  if (fclose(file) != 0)
    warn_message("fclose returned non-zero code.");

  return LUMINARY_SUCCESS;
}

static_assert(sizeof(WavefrontVertex) == 3 * sizeof(float), "Wavefront Vertex must be a struct of 3 floats!.");

LuminaryResult wavefront_content_get_meshes(
  WavefrontContent* content, ARRAYPTR Mesh*** meshes, Dictionary* mesh_name_dict, uint32_t material_offset) {
  __CHECK_NULL_ARGUMENT(content);
  __CHECK_NULL_ARGUMENT(meshes);
  __CHECK_NULL_ARGUMENT(mesh_name_dict);

  if (content->state != WAVEFRONT_CONTENT_STATE_READY_TO_CONVERT) {
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Wavefront content was in an illegal state.");
  }

  uint32_t triangle_count;
  __FAILURE_HANDLE(array_get_num_elements(content->triangles, &triangle_count));

  uint32_t vertex_count;
  __FAILURE_HANDLE(array_get_num_elements(content->vertices, &vertex_count));

  uint32_t uv_count;
  __FAILURE_HANDLE(array_get_num_elements(content->uvs, &uv_count));

  uint32_t normal_count;
  __FAILURE_HANDLE(array_get_num_elements(content->normals, &normal_count));

  Mesh* mesh;
  __FAILURE_HANDLE(mesh_create(&mesh));

  // We add one float for padding because we load the vertices as unaligned 128 bit vectors in other places.
  __FAILURE_HANDLE(host_malloc(&mesh->data.vertex_buffer, sizeof(float) * (triangle_count * 9 + 1)));
  __FAILURE_HANDLE(host_malloc(&mesh->data.normal_buffer, sizeof(float) * triangle_count * 9));
  __FAILURE_HANDLE(host_malloc(&mesh->data.uv_buffer, sizeof(float) * triangle_count * 6));
  __FAILURE_HANDLE(host_malloc(&mesh->data.material_id_buffer, sizeof(uint16_t) * triangle_count));

  uint32_t tri_ptr = 0;

  // Vertex indices must be bounds checked because invalid indices are set to INVALID_VERTEX_INDEX.
  for (uint32_t tri_id = 0; tri_id < triangle_count; tri_id++) {
    WavefrontTriangle t = content->triangles[tri_id];

    if (material_offset + t.material >= MATERIAL_ID_INVALID)
      continue;

    if ((uint32_t) t.v1 >= vertex_count || (uint32_t) t.v2 >= vertex_count || (uint32_t) t.v3 >= vertex_count)
      continue;

    const WavefrontVertex v1 = content->vertices[t.v1];
    const WavefrontVertex v2 = content->vertices[t.v2];
    const WavefrontVertex v3 = content->vertices[t.v3];

    const float v1_mag = fmaxf(fabsf(v1.x), fmaxf(fabsf(v1.y), fabsf(v1.z)));
    const float v2_mag = fmaxf(fabsf(v2.x), fmaxf(fabsf(v2.y), fabsf(v2.z)));
    const float v3_mag = fmaxf(fabsf(v3.x), fmaxf(fabsf(v3.y), fabsf(v3.z)));

    const float precision_limit = 2.0f * FLT_EPSILON * fmaxf(v1_mag, fmaxf(v2_mag, v3_mag));

    WavefrontVertex edge1;
    edge1.x = v2.x - v1.x;
    edge1.y = v2.y - v1.y;
    edge1.z = v2.z - v1.z;

    if (fabsf(edge1.x) < precision_limit && fabsf(edge1.y) < precision_limit && fabsf(edge1.z) < precision_limit)
      continue;

    WavefrontVertex edge2;
    edge2.x = v3.x - v1.x;
    edge2.y = v3.y - v1.y;
    edge2.z = v3.z - v1.z;

    if (fabsf(edge2.x) < precision_limit && fabsf(edge2.y) < precision_limit && fabsf(edge2.z) < precision_limit)
      continue;

    mesh->data.vertex_buffer[tri_ptr * 9 + 0] = v1.x;
    mesh->data.vertex_buffer[tri_ptr * 9 + 1] = v1.y;
    mesh->data.vertex_buffer[tri_ptr * 9 + 2] = v1.z;
    mesh->data.vertex_buffer[tri_ptr * 9 + 3] = v2.x;
    mesh->data.vertex_buffer[tri_ptr * 9 + 4] = v2.y;
    mesh->data.vertex_buffer[tri_ptr * 9 + 5] = v2.z;
    mesh->data.vertex_buffer[tri_ptr * 9 + 6] = v3.x;
    mesh->data.vertex_buffer[tri_ptr * 9 + 7] = v3.y;
    mesh->data.vertex_buffer[tri_ptr * 9 + 8] = v3.z;

    // Some OBJs have no normals. We compute the face normal here and use that instead.
    // TODO: Implement smooth normals generation.
    vec3 face_n = (vec3) {
      .x = edge1.y * edge2.z - edge1.z * edge2.y, .y = edge1.z * edge2.x - edge1.x * edge2.z, .z = edge1.x * edge2.y - edge1.y * edge2.x};

    if (fabsf(face_n.x) == 0.0f && fabsf(face_n.y) == 0.0f && fabsf(face_n.z) == 0.0f)
      continue;

    const float face_n_rcplength = 1.0f / sqrtf(face_n.x * face_n.x + face_n.y * face_n.y + face_n.z * face_n.z);

    if (isnan(face_n_rcplength) == false && isinf(face_n_rcplength) == false) {
      face_n.x *= face_n_rcplength;
      face_n.y *= face_n_rcplength;
      face_n.z *= face_n_rcplength;
    }

    const WavefrontUV uv1 = ((uint32_t) t.vt1 < uv_count) ? content->uvs[t.vt1] : (WavefrontUV) {.u = 0.0f, .v = 0.0f};
    const WavefrontUV uv2 = ((uint32_t) t.vt2 < uv_count) ? content->uvs[t.vt2] : (WavefrontUV) {.u = 0.0f, .v = 0.0f};
    const WavefrontUV uv3 = ((uint32_t) t.vt3 < uv_count) ? content->uvs[t.vt3] : (WavefrontUV) {.u = 0.0f, .v = 0.0f};

    mesh->data.uv_buffer[tri_ptr * 6 + 0] = uv1.u;
    mesh->data.uv_buffer[tri_ptr * 6 + 1] = uv1.v;
    mesh->data.uv_buffer[tri_ptr * 6 + 2] = uv2.u;
    mesh->data.uv_buffer[tri_ptr * 6 + 3] = uv2.v;
    mesh->data.uv_buffer[tri_ptr * 6 + 4] = uv3.u;
    mesh->data.uv_buffer[tri_ptr * 6 + 5] = uv3.v;

    WavefrontNormal n1 = ((uint32_t) t.vn1 < normal_count) ? content->normals[t.vn1] : face_n;
    WavefrontNormal n2 = ((uint32_t) t.vn2 < normal_count) ? content->normals[t.vn2] : face_n;
    WavefrontNormal n3 = ((uint32_t) t.vn3 < normal_count) ? content->normals[t.vn3] : face_n;

    const float n1_rcplength = 1.0f / sqrtf(n1.x * n1.x + n1.y * n1.y + n1.z * n1.z);

    n1 = (WavefrontNormal) {.x = n1.x * n1_rcplength, .y = n1.y * n1_rcplength, .z = n1.z * n1_rcplength};
    n1 = (isnan(n1_rcplength) || isinf(n1_rcplength)) ? face_n : n1;

    const float n2_rcplength = 1.0f / sqrtf(n2.x * n2.x + n2.y * n2.y + n2.z * n2.z);

    n2 = (WavefrontNormal) {.x = n2.x * n2_rcplength, .y = n2.y * n2_rcplength, .z = n2.z * n2_rcplength};
    n2 = (isnan(n2_rcplength) || isinf(n2_rcplength)) ? face_n : n2;

    const float n3_rcplength = 1.0f / sqrtf(n3.x * n3.x + n3.y * n3.y + n3.z * n3.z);

    n3 = (WavefrontNormal) {.x = n3.x * n3_rcplength, .y = n3.y * n3_rcplength, .z = n3.z * n3_rcplength};
    n3 = (isnan(n3_rcplength) || isinf(n3_rcplength)) ? face_n : n3;

    mesh->data.normal_buffer[tri_ptr * 9 + 0] = n1.x;
    mesh->data.normal_buffer[tri_ptr * 9 + 1] = n1.y;
    mesh->data.normal_buffer[tri_ptr * 9 + 2] = n1.z;
    mesh->data.normal_buffer[tri_ptr * 9 + 3] = n2.x;
    mesh->data.normal_buffer[tri_ptr * 9 + 4] = n2.y;
    mesh->data.normal_buffer[tri_ptr * 9 + 5] = n2.z;
    mesh->data.normal_buffer[tri_ptr * 9 + 6] = n3.x;
    mesh->data.normal_buffer[tri_ptr * 9 + 7] = n3.y;
    mesh->data.normal_buffer[tri_ptr * 9 + 8] = n3.z;

    mesh->data.material_id_buffer[tri_ptr] = material_offset + t.material;

    tri_ptr++;
  }

  const uint32_t new_triangle_count = tri_ptr;

  if (new_triangle_count != triangle_count) {
    // We add one float for padding because we load the vertices as unaligned 128 bit vectors in other places.
    __FAILURE_HANDLE(host_realloc(&mesh->data.vertex_buffer, sizeof(float) * (new_triangle_count * 9 + 1)));
    __FAILURE_HANDLE(host_realloc(&mesh->data.normal_buffer, sizeof(float) * new_triangle_count * 9));
    __FAILURE_HANDLE(host_realloc(&mesh->data.uv_buffer, sizeof(float) * new_triangle_count * 6));
    __FAILURE_HANDLE(host_realloc(&mesh->data.material_id_buffer, sizeof(uint16_t) * new_triangle_count));
  }

  mesh->data.triangle_count = new_triangle_count;

  __FAILURE_HANDLE(mesh_compute_properties(mesh));

  __FAILURE_HANDLE(array_get_num_elements(*meshes, &mesh->id));

  uint32_t num_mesh_names;
  __FAILURE_HANDLE(array_get_num_elements(content->object_names, &num_mesh_names));

  if (num_mesh_names == 0) {
    __FAILURE_HANDLE(_wavefront_add_object_name(content, "__LUMINARY_DEFAULT__"));
  }

  // TODO: Consider parsing multiple objects as multiple meshes :)
  __FAILURE_HANDLE(dictionary_add_entry(mesh_name_dict, mesh->id, content->object_names[0]));

  __FAILURE_HANDLE(array_push(meshes, &mesh));

  return LUMINARY_SUCCESS;
}

LuminaryResult wavefront_content_get_textures(WavefrontContent* content, ARRAYPTR Texture*** textures, Dictionary* texture_name_dict) {
  __CHECK_NULL_ARGUMENT(content);
  __CHECK_NULL_ARGUMENT(textures);

  if (content->state != WAVEFRONT_CONTENT_STATE_READY_TO_CONVERT) {
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Wavefront content was in an illegal state.");
  }

  uint32_t texture_count;
  __FAILURE_HANDLE(array_get_num_elements(content->texture_instances, &texture_count));

  for (uint32_t tex_id = 0; tex_id < texture_count; tex_id++) {
    const WavefrontTextureInstance instance = content->texture_instances[tex_id];
    const Texture* tex                      = content->textures[instance.texture_id];

    uint32_t global_tex_id;
    __FAILURE_HANDLE(array_get_num_elements(*textures, &global_tex_id));

    __FAILURE_HANDLE(array_push(textures, &tex));
    __FAILURE_HANDLE(dictionary_add_entry(texture_name_dict, global_tex_id, content->texture_names[instance.texture_id]));
  }

  __FAILURE_HANDLE(array_resize(&content->textures, 0));
  __FAILURE_HANDLE(array_resize(&content->texture_instances, 0));

  return LUMINARY_SUCCESS;
}

LuminaryResult wavefront_content_get_materials(
  WavefrontContent* content, Scene* scene, Dictionary* material_name_dict, uint32_t texture_offset) {
  __CHECK_NULL_ARGUMENT(content);
  __CHECK_NULL_ARGUMENT(scene);
  __CHECK_NULL_ARGUMENT(material_name_dict);

  if (content->state != WAVEFRONT_CONTENT_STATE_READY_TO_CONVERT) {
    __RETURN_ERROR(LUMINARY_ERROR_API_EXCEPTION, "Wavefront content was in an illegal state.");
  }

  uint32_t material_count;
  __FAILURE_HANDLE(array_get_num_elements(content->materials, &material_count));

  __FAILURE_HANDLE(scene_lock(scene, SCENE_ENTITY_TYPE_LIST));
  __FAILURE_HANDLE_LOCK_CRITICAL();

  for (uint32_t mat_id = 0; mat_id < material_count; mat_id++) {
    const WavefrontMaterial wavefront_mat = content->materials[mat_id];

    const bool has_albedo_tex    = (wavefront_mat.texture[WF_ALBEDO] != TEXTURE_NONE);
    const bool has_luminance_tex = (wavefront_mat.texture[WF_LUMINANCE] != TEXTURE_NONE);
    const bool has_roughness_tex = (wavefront_mat.texture[WF_ROUGHNESS] != TEXTURE_NONE);
    const bool has_metallic_tex  = (wavefront_mat.texture[WF_METALLIC] != TEXTURE_NONE);
    const bool has_normal_tex    = (wavefront_mat.texture[WF_NORMAL] != TEXTURE_NONE);
    const bool has_emission = (wavefront_mat.emission.r > 0.0f) || (wavefront_mat.emission.g > 0.0f) || (wavefront_mat.emission.b > 0.0f);

    Material mat;
    __FAILURE_HANDLE_CRITICAL(material_get_default(&mat));

    mat.base_substrate           = LUMINARY_MATERIAL_BASE_SUBSTRATE_OPAQUE;
    mat.albedo.r                 = wavefront_mat.diffuse_reflectivity.r;
    mat.albedo.g                 = wavefront_mat.diffuse_reflectivity.g;
    mat.albedo.b                 = wavefront_mat.diffuse_reflectivity.b;
    mat.opacity                  = wavefront_mat.dissolve;
    mat.emission                 = wavefront_mat.emission;
    mat.emission_scale           = content->args->emission_scale;
    mat.refraction_index         = wavefront_mat.refraction_index;
    mat.roughness                = 1.0f - wavefront_mat.specular_exponent / 1000.0f;
    mat.roughness_clamp          = 0.25f;
    mat.roughness_as_smoothness  = content->args->legacy_smoothness;
    mat.emission_active          = has_luminance_tex || has_emission;
    mat.thin_walled              = false;
    mat.normal_map_is_compressed = true;
    mat.bidirectional_emission   = content->args->force_bidirectional_emission;
    mat.metallic                 = wavefront_mat.specular_reflectivity.r > 0.5f;
    mat.albedo_tex               = has_albedo_tex ? texture_offset + wavefront_mat.texture[WF_ALBEDO] : TEXTURE_NONE;
    mat.luminance_tex            = has_luminance_tex ? texture_offset + wavefront_mat.texture[WF_LUMINANCE] : TEXTURE_NONE;
    mat.roughness_tex            = has_roughness_tex ? texture_offset + wavefront_mat.texture[WF_ROUGHNESS] : TEXTURE_NONE;
    mat.metallic_tex             = has_metallic_tex ? texture_offset + wavefront_mat.texture[WF_METALLIC] : TEXTURE_NONE;
    mat.normal_tex               = has_normal_tex ? texture_offset + wavefront_mat.texture[WF_NORMAL] : TEXTURE_NONE;

    uint32_t new_id;
    __FAILURE_HANDLE_CRITICAL(scene_add_entry(scene, &mat, SCENE_ENTITY_MATERIALS, &new_id));
    __FAILURE_HANDLE_CRITICAL(dictionary_add_entry(material_name_dict, new_id, content->material_names[mat_id]));
  }

  __FAILURE_HANDLE_UNLOCK_CRITICAL();
  __FAILURE_HANDLE(scene_unlock(scene, SCENE_ENTITY_TYPE_LIST));

  __FAILURE_HANDLE_CHECK_CRITICAL();

  return LUMINARY_SUCCESS;
}

LuminaryResult wavefront_arguments_get_default(WavefrontArguments* arguments) {
  __CHECK_NULL_ARGUMENT(arguments);

  memset(arguments, 0, sizeof(WavefrontArguments));

  arguments->legacy_smoothness            = false;
  arguments->emission_scale               = 1.0f;
  arguments->force_bidirectional_emission = false;

  return LUMINARY_SUCCESS;
}

LuminaryResult wavefront_arguments_create(WavefrontArguments** arguments) {
  __CHECK_NULL_ARGUMENT(arguments);

  __FAILURE_HANDLE(host_malloc(arguments, sizeof(WavefrontArguments)));
  memset(*arguments, 0, sizeof(WavefrontArguments));

  (*arguments)->legacy_smoothness            = false;
  (*arguments)->emission_scale               = 1.0f;
  (*arguments)->force_bidirectional_emission = false;

  return LUMINARY_SUCCESS;
}

LuminaryResult wavefront_arguments_set_prefix(WavefrontArguments* arguments, const char* prefix) {
  __CHECK_NULL_ARGUMENT(arguments);

  if (arguments->name_prefix)
    __FAILURE_HANDLE(host_free(&arguments->name_prefix));

  if (prefix == (const char*) 0)
    return LUMINARY_SUCCESS;

  size_t size = strlen(prefix);

  char* allocated_prefix;
  __FAILURE_HANDLE(host_malloc(&allocated_prefix, size + 1));

  memcpy(allocated_prefix, prefix, size);
  allocated_prefix[size] = '\0';

  arguments->name_prefix = allocated_prefix;

  return LUMINARY_SUCCESS;
}

LuminaryResult wavefront_arguments_destroy(WavefrontArguments** arguments) {
  __CHECK_NULL_ARGUMENT(arguments);

  if ((*arguments)->name_prefix)
    __FAILURE_HANDLE(host_free(&(*arguments)->name_prefix));

  __FAILURE_HANDLE(host_free(arguments));

  return LUMINARY_SUCCESS;
}
