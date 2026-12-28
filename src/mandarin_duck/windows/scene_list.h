#ifndef MANDARIN_DUCK_WINDOWS_SCENE_LIST_H
#define MANDARIN_DUCK_WINDOWS_SCENE_LIST_H

#include "utils.h"
#include "window.h"

enum WindowSceneListType {
  WINDOW_SCENE_LIST_TYPE_INSTANCES,
  WINDOW_SCENE_LIST_TYPE_MESHES,
  WINDOW_SCENE_LIST_TYPE_MATERIALS,
  WINDOW_SCENE_LIST_TYPE_COUNT
} typedef WindowSceneListType;

void window_scene_list_create(Window** window, WindowSceneListType type);
void window_scene_list_release_previews(void);

#endif /* MANDARIN_DUCK_WINDOWS_SCENE_LIST_H */
