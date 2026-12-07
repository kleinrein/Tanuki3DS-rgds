#include "ir.h"

#include "3ds.h"

// ---- ir:USER: the Circle Pad Pro -------------------------------------------------------------

// the shared memory header's bytes
enum {
    IRSH_CONNECTION_STATUS = 8,
    IRSH_TRYING_STATUS = 9,
    IRSH_ROLE = 10,
    IRSH_CONNECTED = 12,
    IRSH_NETWORK_ID = 13,
    IRSH_INITIALIZED = 14,
    IRSH_RECV_INFO = 0x10, // begin index, end index, packet count, unknown
    IRSH_RECV = 0x20,      // recv_count {offset, size}, then the data ring
};

#define IR_DEVICE_CPP 1

static u8* irsh(E3DS* s, u32 off) {
    return PTR(s->services.ir.shmem->mapaddr + off);
}
static u32 irsh_r32(E3DS* s, u32 off) {
    u32 v = 0;
    for (int i = 0; i < 4; i++) v |= (u32) *irsh(s, off + i) << 8 * i;
    return v;
}
static void irsh_w32(E3DS* s, u32 off, u32 v) {
    for (int i = 0; i < 4; i++) *irsh(s, off + i) = v >> 8 * i;
}

static u8 crc8(const u8* p, u32 n) {
    u8 c = 0;
    for (u32 i = 0; i < n; i++) {
        c ^= p[i];
        for (int b = 0; b < 8; b++) c = c & 0x80 ? c << 1 ^ 0x07 : c << 1;
    }
    return c;
}

// One packet from the Circle Pad Pro into the receive ring, as the IR module frames it.
static void ir_put(E3DS* s, const u8* payload, u32 size) {
    auto ir = &s->services.ir;
    if (!ir->shmem || !ir->recv_count || size >= 0x4000) return;
    u8 pkt[0x80];
    u32 n = 0;
    pkt[n++] = 0xa5;
    pkt[n++] = *irsh(s, IRSH_NETWORK_ID);
    if (size < 0x40) {
        pkt[n++] = size;
    } else {
        pkt[n++] = size >> 8 | 0x40;
        pkt[n++] = size;
    }
    if (n + size + 1 > sizeof pkt) return;
    memcpy(pkt + n, payload, size);
    n += size;
    pkt[n] = crc8(pkt, n);
    n++;

    u32 begin = irsh_r32(s, IRSH_RECV_INFO);
    u32 end = irsh_r32(s, IRSH_RECV_INFO + 4);
    u32 count = irsh_r32(s, IRSH_RECV_INFO + 8);
    u32 max = ir->recv_count;
    if (count >= max || begin >= max || end >= max) return;
    u32 table = IRSH_RECV, data = IRSH_RECV + 8 * max;
    if (ir->recv_size <= 8 * max) return;
    u32 datasize = ir->recv_size - 8 * max;
    u32 at;
    if (count == 0) {
        at = 0;
        if (n > datasize) return;
    } else {
        u32 last = (end + max - 1) % max;
        u32 first_off = irsh_r32(s, table + 8 * begin);
        u32 last_off = irsh_r32(s, table + 8 * last);
        u32 last_size = irsh_r32(s, table + 8 * last + 4);
        at = (last_off + last_size) % datasize;
        u32 space = (first_off + datasize - at) % datasize;
        if (n > space) return; // the game is not reading: drop it
    }
    irsh_w32(s, table + 8 * end, at);
    irsh_w32(s, table + 8 * end + 4, n);
    for (u32 i = 0; i < n; i++) *irsh(s, data + (at + i) % datasize) = pkt[i];
    irsh_w32(s, IRSH_RECV_INFO + 4, (end + 1) % max);
    irsh_w32(s, IRSH_RECV_INFO + 8, count + 1);
    event_signal(s, &ir->recv_event);
}

// Read from a New 3DS by Citra: the Circle Pad Pro's calibration block.
static const u8 cpp_calibration[0x40] = {
    0x00, 0x00, 0x08, 0x80, 0x85, 0xeb, 0x11, 0x3f, 0x85, 0xeb, 0x11, 0x3f, 0xff, 0xff, 0xff, 0xf5,
    0xff, 0x00, 0x08, 0x80, 0x85, 0xeb, 0x11, 0x3f, 0x85, 0xeb, 0x11, 0x3f, 0xff, 0xff, 0xff, 0x65,
    0xff, 0x00, 0x08, 0x80, 0x85, 0xeb, 0x11, 0x3f, 0x85, 0xeb, 0x11, 0x3f, 0xff, 0xff, 0xff, 0x65,
    0xff, 0x00, 0x08, 0x80, 0x85, 0xeb, 0x11, 0x3f, 0x85, 0xeb, 0x11, 0x3f, 0xff, 0xff, 0xff, 0x65,
};

// A request the game sent to the Circle Pad Pro.
static void cpp_receive(E3DS* s, const u8* req, u32 size) {
    auto ir = &s->services.ir;
    if (!size) return;
    switch (req[0]) {
        case 1: // ConfigureHIDPolling: interval in ms, unknown
            if (size != 3) break;
            ir->poll_ms = req[1];
            ir->poll_due = 0;
            linfo("circle pad pro polls every %d ms", req[1]);
            break;
        case 2: { // ReadCalibrationData: expected response time, offset, size
            if (size != 6) break;
            u16 off = (req[2] | req[3] << 8) & ~15;
            u16 len = (req[4] | req[5] << 8) & ~15;
            if (off + len > sizeof cpp_calibration) break;
            u8 resp[5 + sizeof cpp_calibration];
            resp[0] = 0x11;
            memcpy(resp + 1, req + 2, 4);
            memcpy(resp + 5, cpp_calibration + off, len);
            ir_put(s, resp, 5 + len);
            break;
        }
        default:
            lwarn("circle pad pro request %02x of %d bytes", req[0], size);
            break;
    }
}

static void cpp_disconnect(E3DS* s) {
    auto ir = &s->services.ir;
    ir->connected = false;
    ir->poll_ms = 0;
}

DECL_PORT(ir_user) {
    u32* cmdbuf = PTR(cmd_addr);
    auto ir = &s->services.ir;
    switch (cmd.command) {
        case 0x0002:
            linfo("FinalizeIrNop");
            cpp_disconnect(s);
            if (ir->shmem) ir->shmem->hdr.refcount--;
            ir->shmem = nullptr;
            ir->recv_count = 0;
            cmdbuf[0] = IPCHDR(1, 0);
            cmdbuf[1] = 0;
            break;
        case 0x0006: { // RequireConnection
            u8 device = cmdbuf[1];
            linfo("RequireConnection %d", device);
            if (ir->shmem) {
                if (device == IR_DEVICE_CPP && !getenv("SPIKE_NOCPP")) {
                    *irsh(s, IRSH_CONNECTION_STATUS) = 2;
                    *irsh(s, IRSH_ROLE) = 2;
                    *irsh(s, IRSH_CONNECTED) = 1;
                    if (!ir->connected) fprintf(stderr, "spike: circle pad pro connected\n");
                    ir->connected = true;
                    event_signal(s, &ir->connection_status);
                } else {
                    *irsh(s, IRSH_CONNECTION_STATUS) = 1;
                    *irsh(s, IRSH_TRYING_STATUS) = 2;
                }
            }
            cmdbuf[0] = IPCHDR(1, 0);
            cmdbuf[1] = 0;
            break;
        }
        case 0x0009: // Disconnect
            linfo("Disconnect");
            if (ir->connected) {
                cpp_disconnect(s);
                event_signal(s, &ir->connection_status);
            }
            if (ir->shmem) {
                *irsh(s, IRSH_CONNECTION_STATUS) = 0;
                *irsh(s, IRSH_CONNECTED) = 0;
            }
            cmdbuf[0] = IPCHDR(1, 0);
            cmdbuf[1] = 0;
            break;
        case 0x000a:
        case 0x000b:
        case 0x000c: {
            KEvent* e = cmd.command == 0x000a   ? &ir->recv_event
                        : cmd.command == 0x000b ? &ir->send_event
                                                : &ir->connection_status;
            u32 h = srvobj_make_handle(s, &e->hdr);
            linfo("Get%sEvent with handle %08x",
                  cmd.command == 0x000a   ? "Receive"
                  : cmd.command == 0x000b ? "Send"
                                          : "ConnectionStatus",
                  h);
            cmdbuf[0] = IPCHDR(1, 2);
            cmdbuf[1] = 0;
            cmdbuf[2] = 0;
            cmdbuf[3] = h;
            break;
        }
        case 0x000d: { // SendIrNop: size, static buffer
            u32 size = cmdbuf[1];
            if (ir->connected) {
                u8 req[64];
                if (size > sizeof req) size = sizeof req;
                for (u32 i = 0; i < size; i++) req[i] = *(u8*) PTR(cmdbuf[3] + i);
                cpp_receive(s, req, size);
                event_signal(s, &ir->send_event);
                cmdbuf[1] = 0;
            } else {
                cmdbuf[1] = 0xc8a10c0d; // IR, 13, InvalidState, Status, as the IR module answers
            }
            cmdbuf[0] = IPCHDR(1, 0);
            break;
        }
        case 0x0013: // GetConnectionStatus
            cmdbuf[0] = IPCHDR(2, 0);
            cmdbuf[1] = 0;
            cmdbuf[2] = ir->connected ? 2 : 0;
            break;
        case 0x0018: { // InitializeIrNopShared
            KSharedMem* m = HANDLE_GET_TYPED(cmdbuf[8], KOT_SHAREDMEM);
            linfo("InitializeIrNopShared size %x recv %x/%d send %x/%d handle %x", cmdbuf[1],
                  cmdbuf[2], cmdbuf[3], cmdbuf[4], cmdbuf[5], cmdbuf[8]);
            if (ir->shmem) ir->shmem->hdr.refcount--;
            cpp_disconnect(s);
            ir->shmem = nullptr;
            ir->recv_count = 0;
            if (m && m->mapaddr && cmdbuf[1] >= IRSH_RECV + cmdbuf[2] && cmdbuf[1] <= m->size) {
                m->hdr.refcount++;
                ir->shmem = m;
                ir->recv_size = cmdbuf[2];
                ir->recv_count = cmdbuf[3];
                for (u32 i = 0; i < IRSH_RECV; i++) *irsh(s, i) = 0;
                *irsh(s, IRSH_INITIALIZED) = 1;
            }
            cmdbuf[0] = IPCHDR(1, 0);
            cmdbuf[1] = 0;
            break;
        }
        case 0x0019: { // ReleaseReceivedData
            u32 n = cmdbuf[1];
            cmdbuf[0] = IPCHDR(1, 0);
            cmdbuf[1] = 0;
            if (!ir->shmem || !ir->recv_count) break;
            u32 count = irsh_r32(s, IRSH_RECV_INFO + 8);
            if (n > count) {
                cmdbuf[1] = 0xc8810fef; // IR, NoData, NotFound, Status
                break;
            }
            u32 begin = irsh_r32(s, IRSH_RECV_INFO);
            irsh_w32(s, IRSH_RECV_INFO, (begin + n) % ir->recv_count);
            irsh_w32(s, IRSH_RECV_INFO + 8, count - n);
            break;
        }
        default:
            lwarn("unknown command 0x%04x (%x,%x,%x,%x,%x)", cmd.command,
                  cmdbuf[1], cmdbuf[2], cmdbuf[3], cmdbuf[4], cmdbuf[5]);
            cmdbuf[0] = IPCHDR(1, 0);
            cmdbuf[1] = 0;
            break;
    }
}

// ---- ir:rst: the New 3DS C-stick ---------------------------------------------------------------

typedef struct {
    u64 time;
    u64 prevtime;
    u32 idx;
    u32 _pad;
    struct {
        u32 held;
        u32 pressed;
        u32 released;
        s16 x;
        s16 y;
    } entries[8];
} RSTSharedMem;
static_assert(sizeof(RSTSharedMem) == 0x98);

#define RSTMEM ((RSTSharedMem*) PPTR(s->services.ir.rst_mem.paddr))

#define RST_ZL BIT(14)
#define RST_ZR BIT(15)
#define RST_CRIGHT BIT(24)
#define RST_CLEFT BIT(25)
#define RST_CUP BIT(26)
#define RST_CDOWN BIT(27)

DECL_PORT(ir_rst) {
    u32* cmdbuf = PTR(cmd_addr);
    auto ir = &s->services.ir;
    switch (cmd.command) {
        case 0x0001:
            cmdbuf[0] = IPCHDR(1, 3);
            cmdbuf[1] = 0;
            cmdbuf[2] = 0x04000000;
            cmdbuf[3] = srvobj_make_handle(s, &ir->rst_mem.hdr);
            cmdbuf[4] = srvobj_make_handle(s, &ir->rst_event.hdr);
            linfo("ir:rst GetHandles");
            break;
        case 0x0002:
            linfo("ir:rst Initialize period %d raw %d", cmdbuf[1], cmdbuf[2] & 0xff);
            if (!ir->rst_on) fprintf(stderr, "spike: c-stick (ir:rst) on\n");
            ir->rst_on = true;
            ir->rst_idx = 0;
            cmdbuf[0] = IPCHDR(1, 0);
            cmdbuf[1] = 0;
            break;
        case 0x0003:
            linfo("ir:rst Shutdown");
            ir->rst_on = false;
            cmdbuf[0] = IPCHDR(1, 0);
            cmdbuf[1] = 0;
            break;
        default:
            lwarn("unknown command 0x%04x (%x,%x,%x,%x,%x)", cmd.command,
                  cmdbuf[1], cmdbuf[2], cmdbuf[3], cmdbuf[4], cmdbuf[5]);
            cmdbuf[0] = IPCHDR(1, 0);
            cmdbuf[1] = 0;
            break;
    }
}

// ---- both ----------------------------------------------------------------------------------------

bool ir_in_use(E3DS* s) {
    return s->services.ir.connected || s->services.ir.rst_on;
}

void ir_update(E3DS* s, bool zl, bool zr, bool r, s32 x, s32 y) {
    auto ir = &s->services.ir;
    if (x > INT16_MAX) x = INT16_MAX;
    if (x < -INT16_MAX) x = -INT16_MAX;
    if (y > INT16_MAX) y = INT16_MAX;
    if (y < -INT16_MAX) y = -INT16_MAX;

    if (ir->rst_on && ir->rst_mem.paddr) {
        u32 held = (zl ? RST_ZL : 0) | (zr ? RST_ZR : 0);
        if (x > INT16_MAX / 2) held |= RST_CRIGHT;
        if (x < -INT16_MAX / 2) held |= RST_CLEFT;
        if (y > INT16_MAX / 2) held |= RST_CUP;
        if (y < -INT16_MAX / 2) held |= RST_CDOWN;
        auto m = RSTMEM;
        u32 last = m->idx % 8;
        u32 prev = m->entries[last].held;
        u32 cur = ir->rst_idx % 8;
        ir->rst_idx = (cur + 1) % 8;
        m->idx = cur;
        m->entries[cur].held = held;
        m->entries[cur].pressed = held & ~prev;
        m->entries[cur].released = ~held & prev;
        m->entries[cur].x = (x * 0x9c) >> 15;
        m->entries[cur].y = (y * 0x9c) >> 15;
        if (cur == 0) {
            m->prevtime = m->time;
            m->time = s->sched.now;
        }
        event_signal(s, &ir->rst_event);
    }

    if (ir->connected && ir->poll_ms && ir->shmem) {
        if (ir->poll_due) {
            ir->poll_due--;
        } else {
            // a frame is 16.7 ms: one packet a frame for a faster interval
            ir->poll_due = (ir->poll_ms * 3 + 25) / 50;
            if (ir->poll_due) ir->poll_due--;
            u32 cx = 0x800 + (x * 0x7ff) / INT16_MAX;
            u32 cy = 0x800 + (y * 0x7ff) / INT16_MAX;
            u8 resp[6];
            resp[0] = 0x10; // PollHID
            resp[1] = cx;
            resp[2] = (cx >> 8 & 0xf) | (cy & 0xf) << 4;
            resp[3] = cy >> 4;
            // battery full; ZL, ZR and R are set while not held
            resp[4] = 0x1f | (!zl) << 5 | (!zr) << 6 | (!r) << 7;
            resp[5] = 0;
            ir_put(s, resp, sizeof resp);
        }
    }
}
