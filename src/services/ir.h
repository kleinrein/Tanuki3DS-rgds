#ifndef SRV_IR_H
#define SRV_IR_H

#include "kernel/memory.h"
#include "kernel/thread.h"

#include "srv.h"

// The second stick and ZL/ZR, two ways a game asks for them:
// - ir:USER, the Circle Pad Pro on an old 3DS: the game sends requests over the IR link and reads
//   packets from a buffer in shared memory it made itself (Resident Evil Revelations, MGS3D);
// - ir:rst, the New 3DS C-stick: a ring of pad entries in shared memory the service owns (games
//   built with a later SDK, libctru's irrst).
// The protocol follows Citra/Azahar's ir_user.cpp, extra_hid.cpp and ir_rst.cpp.
typedef struct {
    KEvent connection_status;

    // ir:USER
    KEvent recv_event;
    KEvent send_event;
    KSharedMem* shmem; // the game's, from InitializeIrNopShared
    u32 recv_size;     // the receive buffer: packet table then data, from 0x20
    u32 recv_count;
    bool connected; // the Circle Pad Pro answered RequireConnection
    u8 poll_ms;     // its polling interval, 0 = not asked to poll
    u32 poll_due;   // frames until the next poll packet

    // ir:rst
    KSharedMem rst_mem;
    KEvent rst_event;
    bool rst_on;
    u32 rst_idx;
} IRData;

DECL_PORT(ir_user);
DECL_PORT(ir_rst);

// Once per frame: ZL/ZR and the second stick (-32767..32767, up positive), and R for the Circle
// Pad Pro's own R button.
void ir_update(E3DS* s, bool zl, bool zr, bool r, s32 x, s32 y);
// A game listens to the second stick and ZL/ZR right now.
bool ir_in_use(E3DS* s);

#endif
