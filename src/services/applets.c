#include "applets.h"

#include "emulator.h"
#include "unicode.h"

void swkbd_run(E3DS* s, u32 paramsvaddr, u32 shmemvaddr) {

    linfo("running swkbd");

    s->services.apt.swkbd.paramsvaddr = paramsvaddr;
    s->services.apt.swkbd.shmemvaddr = shmemvaddr;
    ctremu.needs_swkbd = true;
}

const SwkbdState* swkbd_state(E3DS* s) {
    return PTR(s->services.apt.swkbd.paramsvaddr);
}

static void swkbd_finish(E3DS* s, int result, char* text) {
    ctremu.needs_swkbd = false;
    SwkbdState* out = (SwkbdState*) &s->services.apt.nextparam.param;
    memset(out, 0, sizeof *out);
    out->result = result;
    if (text) {
        u16* outtxt = PTR(s->services.apt.swkbd.shmemvaddr);
        out->text_length = convert_to_utf16(outtxt, 1024, text);
    }
    s->services.apt.nextparam.appid = APPID_SWKBD;
    s->services.apt.nextparam.cmd = APTCMD_WAKEUP;
    s->services.apt.nextparam.kobj = nullptr;
    s->services.apt.nextparam.paramsize = sizeof(SwkbdState);
    event_signal(s, &s->services.apt.resume_event);
}

void swkbd_resp(E3DS* s, char* text) {
    int buttons = swkbd_state(s)->num_buttons_m1;
    int result = buttons == 2 ? SWKBD_D2_CLICK2 : buttons == 1 ? SWKBD_D1_CLICK1 : SWKBD_D0_CLICK;
    swkbd_finish(s, result, text);
}

void swkbd_cancel(E3DS* s) {
    int buttons = swkbd_state(s)->num_buttons_m1;
    int result = buttons == 2 ? SWKBD_D2_CLICK0 : buttons == 1 ? SWKBD_D1_CLICK0 : SWKBD_NONE;
    swkbd_finish(s, result, nullptr);
}
