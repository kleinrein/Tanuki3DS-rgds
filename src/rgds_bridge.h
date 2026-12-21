#ifndef RGDS_BRIDGE_H
#define RGDS_BRIDGE_H

#include <stdbool.h>

#include "emulator.h"

void rgds_bridge_start();
void rgds_bridge_shutdown();
bool rgds_bridge_on();
// Between frames, on the emulation thread: commands, saves and loads. True while
// the shared menu is up: the game holds still and the frames go on.
bool rgds_bridge_tick();
// The state the launcher placed for this start, before the first frame.
void rgds_bridge_autoload();
// On the renderer thread, once per panel after the game's picture is drawn.
void rgds_bridge_panel(int panel);
// A state is being written or read on its own thread.
bool rgds_bridge_busy();
// What went wrong, in crashes.log in the game's settings folder.
void rgds_crash_note(const char* what, void* addr, void* pc, void* lr);
// The Graphics page's choices, on the renderer thread before a panel is drawn.
int rgds_bridge_filter();
bool rgds_bridge_plane_ok(void);
void rgds_bridge_layout(int panel, Rect* top, Rect* bot);
// The panels' size in pixels (640x480 on the RG DS, 1024x768 on the RG DS Plus), once the windows exist.
void rgds_bridge_set_panel(int w, int h);
// On the present thread, while the game waits for its GPU programs: a dark panel, the top one with a
// "Preparing graphics" card that `tick` animates.
void rgds_bridge_preparing(int panel, int tick);

#endif
