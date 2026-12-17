#include <SDL3/SDL.h>
#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include "renderer_gl.h"

#include "3ds.h"
#include "emulator.h"

#include "etc1.h"
#include "gpu.h"
#include "gpu_hash.h"

#include "gpuptr.inc"

const char mainvertsource[] = {
#embed "hostshaders/main.vert"
    , '\0'};
const char mainfragsource[] = {
#embed "hostshaders/main.frag"
    , '\0'};
const char mainfragsharpsource[] = {
#embed "hostshaders/main_sharp_linear.frag"
    , '\0'};

const char gpuvertsource[] = {
#embed "hostshaders/gpu.vert"
    , '\0'};
const char gpufragsource[] = {
#embed "hostshaders/gpu.frag"
    , '\0'};

bool g_wireframe;

// spike: a ring instead of glBufferData per draw (Panfrost makes a new BO for each of those)
#define STREAM_SIZE (16u << 20)
#define VSTREAM_SIZE (32u << 20)
// g_vstream is written by the emulation thread, read by the gl thread's draws
static GLuint g_vstream;
static u8* g_vstream_ptr;
static size_t g_vstream_off;
static GLuint g_stream;
static size_t g_stream_off;
static GLint g_ubo_align = 256;
static u8* g_stream_ptr;
static GLsync g_frame_fence;
void gpu_gl_frame_fence() {
    if (g_frame_fence) glDeleteSync(g_frame_fence);
    g_frame_fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
}
static size_t stream_put(GLenum target, const void* data, size_t size, size_t align) {
    // Uniform draws bind the range by name. Only attribute pointers need
    // the generic buffer binding, since writes go through the persistent map.
    if (target == GL_ARRAY_BUFFER) glBindBuffer(target, g_stream);
    size_t off = (g_stream_off + align - 1) & ~(align - 1);
    if (off + size > STREAM_SIZE) {
        fprintf(stderr, "spike ubo ring wrap\n");
        // what is at the start of the ring belongs to old frames, not the open batch
        if (g_frame_fence) {
            glClientWaitSync(g_frame_fence, 0, 1000000000);
        } else {
            glFinish();
        }
        off = 0;
    }
    if (size) memcpy(g_stream_ptr + off, data, size);
    g_stream_off = off + size;
    return off;
}

u32 g_vstream_presents;
volatile int g_draw_dump;
static u32 g_vstream_wrap_at;
u32 gpu_gl_vstream_put(const void* data, size_t size, size_t align) {
    if (size > VSTREAM_SIZE / 2) {
        // only a broken index or a wild pointer asks for this much
        lwarnonce("vertex data of %zu bytes left out", size);
        size = 0;
    }
    size_t off = (g_vstream_off + align - 1) & ~(align - 1);
    if (off + size > VSTREAM_SIZE) {
        // the gpu is never this many frames behind, so only short rings wait
        if (g_vstream_presents - g_vstream_wrap_at < 8) gpu_worker_sync(true);
        g_vstream_wrap_at = g_vstream_presents;
        off = 0;
    }
    if (size && data) memcpy(g_vstream_ptr + off, data, size);
    g_vstream_off = off + size;
    return off;
}
u8* gpu_gl_vstream_ptr() { return g_vstream_ptr; }

// spike: light tables by content
#define LUT_CACHE 32
static struct {
    GLuint tex;
    u32 used;
    u64 hash;
} g_lut[LUT_CACHE];
static GLuint g_lut_cur;
static u32 g_lut_tick;
int g_lut_misses;

// spike: glGetUniformLocation per draw makes glthread sync, so keep the answers per program
static struct {
    GLint loc[3];
    float offset, scale;
    int wbuffer;
    bool known, sent;
} g_depth_uni[8192];

static void prog_builder_start();
static void gpu_gl_etc_start();
static void prog_unbind();

static GLuint screen_program_build(bool sharp) {
    auto mainvs = glCreateShader(GL_VERTEX_SHADER);
    auto mainfs = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(mainvs, 1, &(const char*) {mainvertsource}, nullptr);
    glShaderSource(mainfs, 1,
                   &(const char*) {sharp ? mainfragsharpsource : mainfragsource},
                   nullptr);
    glCompileShader(mainvs);
    glCompileShader(mainfs);

    GLuint program = glCreateProgram();
    glAttachShader(program, mainvs);
    glAttachShader(program, mainfs);
    glLinkProgram(program);
    glDeleteShader(mainvs);
    glDeleteShader(mainfs);
    return program;
}

// The presenter owns its sampler so live filter changes cannot race
// the worker while it exchanges texture and framebuffer handles.
static bool panel_exchange;
static GLuint panel_sampler;

// The sampler uniforms default to texture unit zero for both programs.
static void select_screen_program(GLState* state) {
    state->main_program = ctremu.outputfilter == FILTER_SHARP_LINEAR
                              ? state->sharp_program : state->linear_program;
    state->footprint_location = glGetUniformLocation(state->main_program, "footprint");
}

// how the 3DS screens are scaled onto the panels, while the game runs
void renderer_gl_set_filter(GLState* state, int filter) {
    if (filter == ctremu.outputfilter) return;
    ctremu.outputfilter = filter;
    select_screen_program(state);
    glUseProgram(state->main_program);
    if (panel_exchange) return;
    GLint f = filter == FILTER_NEAREST ? GL_NEAREST : GL_LINEAR;
    for (int i = 0; i < 2; i++) {
        glBindTexture(GL_TEXTURE_2D, state->screentex[i]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, f);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, f);
    }
}

void renderer_gl_init(GLState* state, GPU* gpu) {
    state->linear_program = screen_program_build(false);
    state->sharp_program = screen_program_build(true);
    select_screen_program(state);
    glUseProgram(state->main_program);

    glGenVertexArrays(1, &state->main_vao);
    glBindVertexArray(state->main_vao);

    glGenBuffers(1, &state->main_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, state->main_vbo);
    glBufferData(GL_ARRAY_BUFFER, 0, nullptr, GL_STATIC_DRAW);

    state->gpu_vs = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(state->gpu_vs, 1, &(const char*) {gpuvertsource}, nullptr);
    glCompileShader(state->gpu_vs);

    // the uber fragment shader is generated (shader_gen_uber_fs) and built
    // with the other programs; hostshaders/gpu.frag is the old one, unused
    state->gpu_uberfs = 0;

    LRU_init(state->progcache);
    prog_builder_start();
    gpu_gl_etc_start();

    glGenBuffers(countof(state->ubos), state->ubos);
    for (int i = 0; i < countof(state->ubos); i++) {
        glBindBufferBase(GL_UNIFORM_BUFFER, i, state->ubos[i]);
    }
    // freecam buffer contains a matrix and a bool
    glBindBuffer(GL_UNIFORM_BUFFER, state->freecam_ubo);
    glBufferData(GL_UNIFORM_BUFFER, 17 * 4, nullptr, GL_STATIC_DRAW);
    renderer_gl_update_freecam(state);

    glGenBuffers(12, state->gpu_vbos);
    glGenBuffers(1, &state->gpu_ebo);
    glGenBuffers(1, &g_stream);
    glBindBuffer(GL_ARRAY_BUFFER, g_stream);
    {
        void (*bufferStorage)(GLenum, GLsizeiptr, const void*, GLbitfield) =
            (void*) SDL_GL_GetProcAddress("glBufferStorage");
        const GLbitfield flags = GL_MAP_WRITE_BIT | 0x0040 /* PERSISTENT */ | 0x0080 /* COHERENT */;
        bufferStorage(GL_ARRAY_BUFFER, STREAM_SIZE, nullptr, flags);
        g_stream_ptr = glMapBufferRange(GL_ARRAY_BUFFER, 0, STREAM_SIZE, flags);
        glGenBuffers(1, &g_vstream);
        glBindBuffer(GL_ARRAY_BUFFER, g_vstream);
        bufferStorage(GL_ARRAY_BUFFER, VSTREAM_SIZE, nullptr, flags);
        g_vstream_ptr = glMapBufferRange(GL_ARRAY_BUFFER, 0, VSTREAM_SIZE, flags);
        // spike: the same again for vertex data the renderer thread lays out aligned
    }
    g_stream_off = 0;
    g_vstream_off = 0;
    glGetIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &g_ubo_align);

    // we have 2 vaos since with geoshaders we need to fallback to sw shaders
    glGenVertexArrays(1, &state->gpu_vao_sw);
    glBindVertexArray(state->gpu_vao_sw);
    glBindBuffer(GL_ARRAY_BUFFER, state->gpu_vbos[0]);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, state->gpu_ebo);

    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                          (void*) offsetof(Vertex, pos));
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                          (void*) offsetof(Vertex, color));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                          (void*) offsetof(Vertex, texcoord0));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(3, 2, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                          (void*) offsetof(Vertex, texcoord1));
    glEnableVertexAttribArray(3);
    glVertexAttribPointer(4, 2, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                          (void*) offsetof(Vertex, texcoord2));
    glEnableVertexAttribArray(4);
    glVertexAttribPointer(5, 1, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                          (void*) offsetof(Vertex, texcoordw));
    glEnableVertexAttribArray(5);
    glVertexAttribPointer(6, 4, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                          (void*) offsetof(Vertex, normquat));
    glEnableVertexAttribArray(6);
    glVertexAttribPointer(7, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                          (void*) offsetof(Vertex, view));
    glEnableVertexAttribArray(7);

    // for hw vshaders attributes are setup at run time
    glGenVertexArrays(1, &state->gpu_vao_hw);
    glBindVertexArray(state->gpu_vao_hw);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, state->gpu_ebo);

    // A restored game can update one screen a tick before the other.
    // Give both copy and exchange a defined opaque black initial image.
    glDisable(GL_SCISSOR_TEST);
    glColorMask(true, true, true, true);
    glGenTextures(2, state->screentex);
    glGenFramebuffers(2, state->screenfbo);
    GLint filter =
        ctremu.outputfilter == FILTER_NEAREST ? GL_NEAREST : GL_LINEAR;
    for (int i = 0; i < 2; i++) {
        glBindTexture(GL_TEXTURE_2D, state->screentex[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA,
                     SCREEN_HEIGHT * render_scale(),
                     SCREEN_WIDTH(i) * render_scale(), 0, GL_RGBA,
                     GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
        glBindFramebuffer(GL_FRAMEBUFFER, state->screenfbo[i]);
        glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                             state->screentex[i], 0);
        glClearBufferfv(GL_COLOR, 0, (GLfloat[]){0, 0, 0, 1});
    }

    glGenTextures(1, &state->swrendertex);
    glGenFramebuffers(1, &state->swrenderfbo);
    glBindTexture(GL_TEXTURE_2D, state->swrendertex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glBindFramebuffer(GL_FRAMEBUFFER, state->swrenderfbo);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                         state->swrendertex, 0);

    // create a blank texture for when games read textures
    // from invalid memory
    // the actual behavior is impossible to emulate in a hw renderer
    // usually its fine to just use a transparent texture instead
    glGenTextures(1, &state->blanktex);
    glBindTexture(GL_TEXTURE_2D, state->blanktex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE,
                 nullptr);
    // blank texture has no mipmaps
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    // make is always read 0 for all components
    glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA,
                     (GLint[4]) {GL_ZERO, GL_ZERO, GL_ZERO,
                                 GL_ZERO}); // compound literals are cursed

    GLuint fbos[FB_MAX];
    glGenFramebuffers(FB_MAX, fbos);
    GLuint colorbufs[FB_MAX];
    glGenTextures(FB_MAX, colorbufs);
    GLuint depthbufs[FB_MAX];
    glGenTextures(FB_MAX, depthbufs);

    for (int i = 0; i < FB_MAX; i++) {
        gpu->fbs.d[i].fbo = fbos[i];
        gpu->fbs.d[i].color_tex = colorbufs[i];
        gpu->fbs.d[i].depth_tex = depthbufs[i];
    }

    GLuint textures[TEX_MAX];
    glGenTextures(TEX_MAX, textures);
    for (int i = 0; i < TEX_MAX; i++) {
        gpu->textures.d[i].tex = textures[i];
    }

    glGenTextures(1, &gpu->proctex.tex);
    glBindTexture(GL_TEXTURE_1D, gpu->proctex.tex);
    glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);

    glGenTextures(1, &state->lightluttex);
    glBindTexture(GL_TEXTURE_1D_ARRAY, state->lightluttex);
    glTexParameteri(GL_TEXTURE_1D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_1D_ARRAY, GL_TEXTURE_MAX_LEVEL, 0);
    glTexParameteri(GL_TEXTURE_1D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_1D_ARRAY, 0, GL_R16, countof(gpu->lightLuts[0]),
                 countof(gpu->lightLuts), 0, GL_RED, GL_UNSIGNED_SHORT,
                 nullptr);
    glGenTextures(1, &state->fogluttex);
    glBindTexture(GL_TEXTURE_1D, state->fogluttex);
    glTexParameteri(GL_TEXTURE_1D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MAX_LEVEL, 0);
    glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexImage1D(GL_TEXTURE_1D, 0, GL_R16, countof(gpu->fogLut), 0, GL_RED,
                 GL_UNSIGNED_SHORT, nullptr);
    glGenTextures(1, &state->proctexmaptex);
    glBindTexture(GL_TEXTURE_1D, state->proctexmaptex);
    glTexParameteri(GL_TEXTURE_1D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MAX_LEVEL, 0);
    glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexImage1D(GL_TEXTURE_1D, 0, GL_RG16, countof(gpu->proctexMapLut), 0,
                 GL_RG, GL_UNSIGNED_SHORT, nullptr);
    glGenTextures(1, &state->proctexnoisetex);
    glBindTexture(GL_TEXTURE_1D, state->proctexnoisetex);
    glTexParameteri(GL_TEXTURE_1D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MAX_LEVEL, 0);
    glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_WRAP_S, GL_MIRRORED_REPEAT);
    glTexImage1D(GL_TEXTURE_1D, 0, GL_R16, countof(gpu->proctexNoiseLut), 0,
                 GL_RED, GL_UNSIGNED_SHORT, nullptr);

    glGenBuffers(1, &state->pbo);
}

static struct {
    bool tried;
    GLuint fbo, nearest, prog[2], color_only, stencil_sampler;
    GLint src[2];
} depth_pack;

void renderer_gl_destroy(GLState* state, GPU* gpu) {
    glDeleteSamplers(1, &panel_sampler);
    panel_sampler = 0;
    glDeleteFramebuffers(1, &depth_pack.color_only);
    glDeleteSamplers(1, &depth_pack.stencil_sampler);
    glDeleteFramebuffers(1, &depth_pack.fbo);
    for (int i = 0; i < 2; i++) glDeleteProgram(depth_pack.prog[i]);
    glDeleteSamplers(1, &depth_pack.nearest);
    memset(&depth_pack, 0, sizeof depth_pack);
    glDeleteProgram(state->sharp_program);
    glDeleteProgram(state->linear_program);
    glDeleteShader(state->gpu_vs);
    glDeleteShader(state->gpu_uberfs);
    for (int i = 0; i < MAX_PROGRAM; i++) {
        glDeleteProgram(state->progcache.d[i].prog);
    }
    for (int i = 0; i < VSH_MAX; i++) {
        glDeleteShader(gpu->vshaders_hw.d[i].vs);
    }
    for (int i = 0; i < FSH_MAX; i++) {
        glDeleteShader(gpu->fshaders.d[i].fs);
    }
    glDeleteVertexArrays(1, &state->main_vao);
    glDeleteVertexArrays(1, &state->gpu_vao_sw);
    glDeleteVertexArrays(1, &state->gpu_vao_hw);
    glDeleteBuffers(1, &state->main_vbo);
    glDeleteBuffers(12, state->gpu_vbos);
    glDeleteBuffers(1, &g_stream);
    glDeleteBuffers(1, &g_vstream);
    glDeleteBuffers(4, state->ubos);
    glDeleteBuffers(1, &state->gpu_ebo);
    glDeleteTextures(2, state->screentex);
    glDeleteFramebuffers(2, state->screenfbo);
    glDeleteTextures(1, &state->swrendertex);
    glDeleteFramebuffers(1, &state->swrenderfbo);
    for (int i = 0; i < FB_MAX; i++) {
        glDeleteFramebuffers(1, &gpu->fbs.d[i].fbo);
        glDeleteTextures(1, &gpu->fbs.d[i].color_tex);
        glDeleteTextures(1, &gpu->fbs.d[i].depth_tex);
    }
    for (int i = 0; i < TEX_MAX; i++) {
        glDeleteTextures(1, &gpu->textures.d[i].tex);
    }
    glDeleteTextures(1, &gpu->proctex.tex);
    glDeleteTextures(1, &state->lightluttex);
    glDeleteTextures(1, &state->fogluttex);
    glDeleteTextures(1, &state->proctexmaptex);
    glDeleteTextures(1, &state->proctexnoisetex);
    glDeleteBuffers(1, &state->pbo);
}

// call before emulating gpu drawing
// A colour-only draw can sample the same D24S8 image twice in a row.
// Reuse only the last complete GPU conversion on this framebuffer.
static TexInfo* packed_depth;
static bool sample_color;
static bool simple_state;
u32 g_tex_frame; // spike: counts frames, so a texture's whole-content check happens once a frame
static void tsq_begin(void);
static void gls_invalidate(void);
static void gls_textures_unknown(void);
void gpu_gl_start_frame(GPU* gpu) {
    packed_depth = nullptr;
    if (!g_tex_frame) {
        sample_color = getenv("SPIKE_SAMPLE_COLOR") != nullptr;
        simple_state = getenv("SPIKE_SIMPLE_STATE") != nullptr;
    }
    g_tex_frame++;
    gls_invalidate();
    tsq_begin();
    prog_unbind();
    glBindFramebuffer(GL_FRAMEBUFFER, gpu->curfb->fbo);
    if (g_wireframe) glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
}

// The screen textures lie sideways. The output footprint is constant across
// the viewport, including when the guest requests a different internal scale.
static void draw_screen(GLState* state, int screen) {
    if (state->footprint_location >= 0) {
        float w = SCREEN_HEIGHT * render_scale();
        float h = SCREEN_WIDTH(screen) * render_scale();
        float sx = ctremu.screens[screen].h / w;
        float sy = ctremu.screens[screen].w / h;
        // With no magnification on either axis the sharp filter is the identity
        // on UVs. Use the regular sampler (unit 0) for the entire draw.
        if (sx <= 1 && sy <= 1) {
            glUseProgram(state->linear_program);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glUseProgram(state->main_program);
            return;
        }
        glUniform4f(state->footprint_location, w, h, sx > 1 ? sx : 1, sy > 1 ? sy : 1);
    }
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

// call at end of frame
// leaves framebuffer 0 bound at the end because on mac
// swap buffers wont work if it is not
bool (*gpu_gl_screen_pass)(int screen);
bool (*gpu_gl_panel_ground)();

void render_gl_main(GLState* state) {
    // reset gl for drawing the main window
    gls_invalidate();
    glUseProgram(state->main_program);
    glBindVertexArray(state->main_vao);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
    glColorMask(true, true, true, true);
    glDisable(GL_BLEND);
    glDisable(GL_COLOR_LOGIC_OP);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_CULL_FACE);
    glDisable(GL_SCISSOR_TEST);

    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);

    glActiveTexture(GL_TEXTURE0);

    if (gpu_gl_panel_ground && gpu_gl_panel_ground()) glUseProgram(state->main_program);

    for (int i = 0; i < 2; i++) {
        if (!ctremu.screens[i].w || !ctremu.screens[i].h) continue;
        glViewport(ctremu.screens[i].x,
                   ctremu.windowH - ctremu.screens[i].y - ctremu.screens[i].h,
                   ctremu.screens[i].w, ctremu.screens[i].h);
        glBindTexture(GL_TEXTURE_2D, state->screentex[i]);
        if (gpu_gl_screen_pass && gpu_gl_screen_pass(i)) {
            glUseProgram(state->main_program);
            glBindVertexArray(state->main_vao);
            continue;
        }
        draw_screen(state, i);
    }
}

// spike: present sets. The renderer thread copies the two screens into a set (two small blits)
// and the present thread draws the panels from it, so the renderer never waits for a vblank.
#define PSETS 8
static GLuint g_pset_tex[PSETS][2], g_pset_fbo[PSETS][2];
static GLsync g_pset_ready[PSETS]; // the writes into the set are done (renderer thread)
static GLsync g_pset_done[PSETS];  // the panels were drawn from it (present thread)
static int g_pset_last = -1, g_pset_filter = -1;
// direct mode: the display transfers write into a set themselves, no copy; a frame hands over
// the set that holds each screen's latest image (a screen the game did not redraw keeps its set)
static bool g_pset_direct, bench_panels;
static bool exchange_screens, screen_written[2];
// A queued pair and a pair in use each pin at most two slots. The
// current screens are the most recently submitted pair, plus the
// worker needs one free slot. Copy mode keeps each pair together.
static int slot_count(void) {
    return g_pset_direct ? PSETS : exchange_screens ? 5 : 3;
}
static int (*g_pset_busy)(int* out);
static int g_pset_write = -1, g_pset_screen[2] = {-1, -1};

void gpu_gl_present_direct(bool on, int (*busy)(int* out)) {
    // Both panels flashed during Plus testing. Restrict the experimental
    // route to the SDL offscreen driver even if a stale test flag is set.
    const char* driver = SDL_GetCurrentVideoDriver();
    g_pset_direct = on && driver && !strcmp(driver, "offscreen") &&
                    getenv("SPIKE_PRESENT_DIRECT") && !getenv("SPIKE_PRESENT_COPY");
    // Transfers still target private screen FBOs. Exchange only completed
    // images at handoff. Keep the direct transfer path off physical panels.
    panel_exchange = on && driver && !strcmp(driver, "kmsdrm") &&
                     getenv("SPIKE_PANEL_EXCHANGE") && !getenv("SPIKE_PRESENT_COPY");
    if (panel_exchange) {
        exchange_screens = true;
        fprintf(stderr, "Swapping complete screen textures\n");
    }
    g_pset_busy = busy;
}

// spike: GPU time per frame from timestamp queries at frame start and hand-over
u64 g_gpu_ns;
int g_gpu_n;
static GLuint g_tsq[8][2];
static bool g_tsq_open[8], g_tsq_off;
static int g_tsq_cur = -1;
static void tsq_poll() {
    for (int i = 0; i < 8; i++) {
        if (!g_tsq_open[i] || i == g_tsq_cur) continue;
        GLuint avail = 0;
        glGetQueryObjectuiv(g_tsq[i][1], GL_QUERY_RESULT_AVAILABLE, &avail);
        if (!avail) continue;
        GLuint64 t0 = 0, t1 = 0;
        glGetQueryObjectui64v(g_tsq[i][0], GL_QUERY_RESULT, &t0);
        glGetQueryObjectui64v(g_tsq[i][1], GL_QUERY_RESULT, &t1);
        if (t1 > t0 && t1 - t0 < 1000000000ull) {
            g_gpu_ns += t1 - t0;
            g_gpu_n++;
        }
        g_tsq_open[i] = false;
    }
}
static void tsq_begin() {
    // opt-in: polling a timestamp query's result waits in the driver (12% of the renderer
    // thread in a race) and ending one starts a fresh batch
    static int on = -1;
    if (on < 0) on = getenv("SPIKE_GPUTIME") != nullptr;
    if (g_tsq_off || !on) return;
    if (!g_tsq[0][0]) {
        glGetError();
        glGenQueries(16, &g_tsq[0][0]);
        glQueryCounter(g_tsq[0][0], GL_TIMESTAMP);
        if (glGetError() != GL_NO_ERROR) {
            g_tsq_off = true;
            fprintf(stderr, "spike: no timestamp queries\n");
            return;
        }
    }
    tsq_poll();
    int i = -1;
    for (int k = 0; k < 8; k++) {
        if (!g_tsq_open[k]) {
            i = k;
            break;
        }
    }
    if (i < 0) return;
    g_tsq_cur = i;
    g_tsq_open[i] = true;
    glQueryCounter(g_tsq[i][0], GL_TIMESTAMP);
}
static void tsq_end() {
    if (g_tsq_cur < 0) return;
    glQueryCounter(g_tsq[g_tsq_cur][1], GL_TIMESTAMP);
    g_tsq_cur = -1;
}

static void pset_init(GLState* state) {
    // The offscreen replay holds the filter fixed. Set it on the producer
    // before publishing any textures, including those that will rotate.
    GLint filter = bench_panels && ctremu.outputfilter == FILTER_NEAREST ? GL_NEAREST : GL_LINEAR;
    glGenTextures(slot_count() * 2, &g_pset_tex[0][0]);
    glGenFramebuffers(slot_count() * 2, &g_pset_fbo[0][0]);
    for (int s = 0; s < slot_count(); s++) {
        for (int i = 0; i < 2; i++) {
            glBindTexture(GL_TEXTURE_2D, g_pset_tex[s][i]);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, SCREEN_HEIGHT * render_scale(),
                         SCREEN_WIDTH(i) * render_scale(), 0, GL_RGBA, GL_UNSIGNED_BYTE,
                         nullptr);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
            glBindFramebuffer(GL_FRAMEBUFFER, g_pset_fbo[s][i]);
            glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, g_pset_tex[s][i], 0);
        }
    }
}

// renderer thread: a set that no queued or drawing frame refers to and that holds no screen's
// latest image; the GPU must be done drawing from it before it is written again
static int pset_pick(GLState* state) {
    if (!g_pset_tex[0][0]) pset_init(state);
    int avoid[6], n = g_pset_busy ? g_pset_busy(avoid) : 0;
    avoid[n++] = g_pset_screen[0];
    avoid[n++] = g_pset_screen[1];
    int s = g_pset_last;
    for (int tries = 0; tries < slot_count(); tries++) {
        s = (s + 1) % slot_count();
        bool bad = false;
        for (int i = 0; i < n; i++) bad |= avoid[i] == s;
        if (!bad) break;
    }
    g_pset_last = s;
    // Writing a set the present thread drew from a few frames ago needs no wait here: Panfrost's
    // kernel driver orders the write after the earlier reads of the same buffer (implicit sync),
    // and a client wait is a glthread sync point that drains this thread's queue, so this thread
    // and the driver thread stop overlapping once a frame. Through the launcher that costs 5.5 ms
    // of every frame (2.5 on a bare test launch) and a fifth of the frames in a race (the owner's
    // runs 2026-11-04: 78% drawn with the wait, 97.5% without; blinking reported with either was
    // other launches fighting over the panels). SPIKE_PSETWAIT=1 waits anyway, for comparison.
    static int wait = -1;
    if (wait < 0) wait = getenv("SPIKE_PSETWAIT") != nullptr;
    if (g_pset_done[s]) {
        if (bench_panels || panel_exchange) glWaitSync(g_pset_done[s], 0, GL_TIMEOUT_IGNORED);
        else if (wait) glClientWaitSync(g_pset_done[s], GL_SYNC_FLUSH_COMMANDS_BIT, 100000000);
        glDeleteSync(g_pset_done[s]);
        g_pset_done[s] = nullptr;
    }
    return s;
}

// Select the offscreen replay mode independently from KMSDRM presentation.
// Preserve each screen independently until the next transfer to it.
void gpu_gl_bench_mode(bool exchange) {
    const char* driver = SDL_GetCurrentVideoDriver();
    bench_panels = driver && !strcmp(driver, "offscreen");
    exchange_screens = bench_panels && exchange;
}

static void prepare_screen_transfer(GLState* state, int i, bool full) {
    if (screen_written[i]) return;
    screen_written[i] = true;
    if (full) return;
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, state->screenfbo[i]);
    if (g_pset_screen[i] < 0) {
        glClearBufferfv(GL_COLOR, 0, (GLfloat[]){0, 0, 0, 1});
        return;
    }
    int w = SCREEN_HEIGHT * render_scale(), h = SCREEN_WIDTH(i) * render_scale();
    glBindFramebuffer(GL_READ_FRAMEBUFFER, g_pset_fbo[g_pset_screen[i]][i]);
    glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL_COLOR_BUFFER_BIT, GL_NEAREST);
}

// where a display transfer draws screen `screen` this frame
static GLuint screen_target_fbo(GPU* gpu, int screen) {
    if (!g_pset_direct) return gpu->gl.screenfbo[screen];
    if (g_pset_write < 0) g_pset_write = pset_pick(&gpu->gl);
    g_pset_screen[screen] = g_pset_write;
    return g_pset_fbo[g_pset_write][screen];
}

// renderer thread, at hand-over: the sets holding each screen's latest image (direct mode), or
// one set the screens are copied into
void gpu_gl_present_finish(GLState* state, int sets[2]) {
    tsq_end();
    int s;
    if (g_pset_direct) {
        s = g_pset_write;
        if (s < 0) s = g_pset_screen[0] >= 0 ? g_pset_screen[0] : pset_pick(state);
        g_pset_write = -1;
        // The first transfer can update only one panel. Never access set -1
        // or present uninitialized texture storage for the other panel.
        for (int i = 0; i < 2; i++) {
            if (g_pset_screen[i] >= 0) continue;
            gls_invalidate();
            glDisable(GL_SCISSOR_TEST);
            glColorMask(true, true, true, true);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, g_pset_fbo[s][i]);
            glClearBufferfv(GL_COLOR, 0, (GLfloat[]){0, 0, 0, 1});
            g_pset_screen[i] = s;
        }
        sets[0] = g_pset_screen[0];
        sets[1] = g_pset_screen[1];
    } else if (exchange_screens) {
        // Keep a slot pinned while either panel still needs its texture.
        // A partial transfer restores from that screen's last slot above.
        s = -1;
        for (int i = 0; i < 2; i++) {
            if (!screen_written[i] && g_pset_screen[i] >= 0) {
                sets[i] = g_pset_screen[i];
                continue;
            }
            // Before the first transfer the screen texture holds opaque black.
            if (s < 0) s = pset_pick(state);
            sets[i] = g_pset_screen[i] = s;
            GLuint tex = state->screentex[i], fbo = state->screenfbo[i];
            state->screentex[i] = g_pset_tex[s][i];
            state->screenfbo[i] = g_pset_fbo[s][i];
            g_pset_tex[s][i] = tex;
            g_pset_fbo[s][i] = fbo;
            screen_written[i] = false;
        }
        if (s < 0) return;
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    } else {
        s = pset_pick(state);
        gls_invalidate();
        glDisable(GL_SCISSOR_TEST);
        glColorMask(true, true, true, true);
        for (int i = 0; i < 2; i++) {
            int w = SCREEN_HEIGHT * render_scale(), h = SCREEN_WIDTH(i) * render_scale();
            glBindFramebuffer(GL_READ_FRAMEBUFFER, state->screenfbo[i]);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, g_pset_fbo[s][i]);
            glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        }
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        sets[0] = sets[1] = s;
    }
    if (g_pset_ready[s]) glDeleteSync(g_pset_ready[s]);
    g_pset_ready[s] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    glFlush();
}

// present thread, in its own context: render_gl_main from the frame's sets
void gpu_gl_present_draw(GLState* state, const int sets[2], GLuint vao, bool wait, bool cropped) {
    // One producer fence per distinct slot. Both offscreen draws share the context.
    if (wait) {
        for (int i = 0; i < 2; i++) {
            if ((bench_panels || panel_exchange) && i && sets[1] == sets[0]) break;
            if (g_pset_ready[sets[i]]) glWaitSync(g_pset_ready[sets[i]], 0, GL_TIMEOUT_IGNORED);
        }
    }
    glUseProgram(state->main_program);
    glBindVertexArray(vao);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
    glColorMask(true, true, true, true);
    glDisable(GL_BLEND);
    glDisable(GL_COLOR_LOGIC_OP);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_CULL_FACE);
    glDisable(GL_SCISSOR_TEST);
    // A KMS crop displays exactly the area that the opaque draw fills.
    // Do not store a full-panel clear outside that rectangle.
    static bool checked;
    static PFNGLINVALIDATEFRAMEBUFFERPROC discard;
    if (cropped && !checked) {
        checked = true;
        if (SDL_GL_ExtensionSupported("GL_ARB_invalidate_subdata"))
            discard = (PFNGLINVALIDATEFRAMEBUFFERPROC)SDL_GL_GetProcAddress("glInvalidateFramebuffer");
        fprintf(stderr, "Cropped discard %d\n", discard != NULL);
    }
    if (cropped && discard) {
        const GLenum color = GL_COLOR;
        discard(GL_FRAMEBUFFER, 1, &color);
    } else {
        glClearColor(0, 0, 0, 0);
        glClear(GL_COLOR_BUFFER_BIT);
    }
    glActiveTexture(GL_TEXTURE0);
    if (gpu_gl_panel_ground && gpu_gl_panel_ground()) glUseProgram(state->main_program);
    // A presenter must never walk the whole pool while the worker
    // exchanges slots. Filtering lives on this context's sampler.
    if (panel_exchange && !panel_sampler) {
        glGenSamplers(1, &panel_sampler);
        g_pset_filter = -1;
    }
    // The panel handles the resize. The GPU only rotates the image.
    int filter = cropped && panel_exchange ? FILTER_NEAREST : ctremu.outputfilter;
    if (panel_exchange && g_pset_filter != filter) {
        g_pset_filter = filter;
        GLint f = g_pset_filter == FILTER_NEAREST ? GL_NEAREST : GL_LINEAR;
        glSamplerParameteri(panel_sampler, GL_TEXTURE_MIN_FILTER, f);
        glSamplerParameteri(panel_sampler, GL_TEXTURE_MAG_FILTER, f);
    } else if (!panel_exchange && !bench_panels && g_pset_filter != ctremu.outputfilter) {
        g_pset_filter = ctremu.outputfilter;
        GLint f = g_pset_filter == FILTER_NEAREST ? GL_NEAREST : GL_LINEAR;
        for (int k = 0; k < slot_count(); k++) {
            for (int i = 0; i < 2; i++) {
                glBindTexture(GL_TEXTURE_2D, g_pset_tex[k][i]);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, f);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, f);
            }
        }
    }
    for (int i = 0; i < 2; i++) {
        if (!ctremu.screens[i].w || !ctremu.screens[i].h) continue;
        glViewport(ctremu.screens[i].x, ctremu.windowH - ctremu.screens[i].y - ctremu.screens[i].h,
                   ctremu.screens[i].w, ctremu.screens[i].h);
        glBindTexture(GL_TEXTURE_2D, g_pset_tex[sets[i]][i]);
        if (gpu_gl_screen_pass && gpu_gl_screen_pass(i)) {
            glUseProgram(state->main_program);
            glBindVertexArray(vao);
            continue;
        }
        if (panel_exchange) glBindSampler(0, panel_sampler);
        draw_screen(state, i);
        if (panel_exchange) glBindSampler(0, 0);
    }
}

void gpu_gl_present_done(const int sets[2]) {
    GLsync f = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    for (int i = 0; i < 2; i++) {
        int s = sets[i];
        if (i == 1 && sets[1] == sets[0]) break;
        if (g_pset_done[s]) glDeleteSync(g_pset_done[s]);
        // one fence object per set: a second set gets its own
        g_pset_done[s] = i == 0 ? f : glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    }
    glFlush();
}

void renderer_gl_update_freecam(GLState* state) {
    glBindBuffer(GL_UNIFORM_BUFFER, state->freecam_ubo);
    if (ctremu.freecam_enable) {
        glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof ctremu.freecam_mtx,
                        ctremu.freecam_mtx);
        glBufferSubData(GL_UNIFORM_BUFFER, 16 * 4, 4, &(int) {1});
    } else {
        glBufferSubData(GL_UNIFORM_BUFFER, 16 * 4, 4, &(int) {0});
    }
}

_Atomic u64 g_ns_compile;
static GLuint compile_shader(GLuint type, char* source) {
    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    extern GLuint compile_shader_real(GLuint type, char* source);
    GLuint r = compile_shader_real(type, source);
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    g_ns_compile += (ts1.tv_sec - ts0.tv_sec) * 1000000000ull + ts1.tv_nsec - ts0.tv_nsec;
    return r;
}
GLuint compile_shader_real(GLuint type, char* source) {
    auto sh = glCreateShader(type);
    glShaderSource(sh, 1, &(const char*) {source}, nullptr);
    glCompileShader(sh);
    int res;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &res);
    if (!res) {
        char log[512];
        glGetShaderInfoLog(sh, sizeof log, nullptr, log);
        lerror("failed to compile shader: %s", log);
        printf("%s\n", source);
    }
    return sh;
}

_Atomic int g_links;
_Atomic u64 g_ns_shaders;
u64 g_ns_textures;
static u64 diag_now() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000000000ull + ts.tv_nsec;
}
// separate programs (ARB_separate_shader_objects, on unless SPIKE_SSO=0): the entry points are past
// glad's GL 3.3, so they are loaded by hand
static void (*p_GenProgramPipelines)(GLsizei, GLuint*);
static void (*p_BindProgramPipeline)(GLuint);
static void (*p_UseProgramStages)(GLuint, GLbitfield, GLuint);
static void (*p_ProgramParameteri)(GLuint, GLenum, GLint);
static void (*p_ProgramUniform1f)(GLuint, GLint, GLfloat);
static void (*p_ProgramUniform1i)(GLuint, GLint, GLint);
static bool g_sso;

static void block_binding(GLuint prog, const char* name, GLuint binding) {
    GLuint idx = glGetUniformBlockIndex(prog, name);
    if (idx != GL_INVALID_INDEX) glUniformBlockBinding(prog, idx, binding);
}

// vs or fs may be 0 for a separate program of one stage
static GLuint link_program_ex(GLuint vs, GLuint fs, bool sw, bool uber, bool separable) {
    auto prog = glCreateProgram();
    if (separable) p_ProgramParameteri(prog, GL_PROGRAM_SEPARABLE, GL_TRUE);
    if (vs) glAttachShader(prog, vs);
    if (fs) glAttachShader(prog, fs);
    glLinkProgram(prog);
    int res;
    glGetProgramiv(prog, GL_LINK_STATUS, &res);
    if (!res) {
        char log[512];
        glGetProgramInfoLog(prog, sizeof log, nullptr, log);
        lerror("failed to link program: %s", log);
    }
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "tex0"), 0);
    glUniform1i(glGetUniformLocation(prog, "tex0shadow"), 0);
    glUniform1i(glGetUniformLocation(prog, "tex1"), 1);
    glUniform1i(glGetUniformLocation(prog, "tex2"), 2);
    glUniform1i(glGetUniformLocation(prog, "tex3"), 3);
    glUniform1i(glGetUniformLocation(prog, "lightLuts"), 4);
    glUniform1i(glGetUniformLocation(prog, "fogLut"), 5);
    glUniform1i(glGetUniformLocation(prog, "proctexMapLut"), 6);
    glUniform1i(glGetUniformLocation(prog, "proctexNoiseLut"), 7);

    if (vs && !sw) {
        block_binding(prog, "VertUniforms", 0);
        block_binding(prog, "FreecamUniforms", 3);
    }
    if (fs && uber) block_binding(prog, "FragConfig", 1);
    if (fs) block_binding(prog, "FragUniforms", 2);
    return prog;
}
static GLuint link_program(GLuint vs, GLuint fs, bool sw, bool uber) {
    return link_program_ex(vs, fs, sw, uber, false);
}

// Programs are built on a helper thread with its own shared context, and each
// game keeps a list of them so the next run has them ready before they are
// drawn. Bump PROGLIST_VERSION whenever the shader generators change: a list
// maps config hashes to generated text.
#define PROGLIST_VERSION 1
#define PROG_BUCKETS 4096

typedef struct ProgSrc {
    u64 hash;
    char* src;
    bool ondisk;
    struct ProgSrc* next;
    // the first source with this text; programs and the list only know that one
    struct ProgSrc* canon;
    u64 thash;
    struct ProgSrc* tnext;
    // separate mode: this source's own program, built once for every pair it is in
    GLuint sep;
    _Atomic int sstate; // 0 none, 1 building, 2 ready
    GLint depthloc[3];
} ProgSrc;

typedef struct ProgEnt {
    ProgSrc* v;
    ProgSrc* f;
    _Atomic int state; // 0 queued, 1 building, 2 ready
    bool inlist, hot;
    GLuint prog;
    GLint depthloc[3];
    GLuint pipe; // separate mode: the renderer context's pipeline (pipelines are not shared)
    struct ProgEnt* next;
} ProgEnt;

void (*gpu_gl_helper_bind)(void);
u64 g_ns_progwait;
// draws held for a program still being built; the present thread shows "Preparing graphics" meanwhile
_Atomic int g_prog_waiting;
_Atomic int g_prog_ready, g_prog_total;
int g_prog_cold;

static struct {
    ProgSrc* vsrc[PROG_BUCKETS];
    ProgSrc* fsrc[PROG_BUCKETS];
    ProgSrc* vtext[PROG_BUCKETS];
    ProgSrc* ftext[PROG_BUCKETS];
    ProgEnt* prog[PROG_BUCKETS];
    pthread_t thread;
    pthread_mutex_t lock;
    pthread_cond_t wake, done;
    ProgEnt** hot;
    _Atomic int nhot; // also sampled by the renderer for the fallback shader
    int caphot;
    ProgEnt** warm; // fallback programs, lower priority with separate stages
    int nwarm, capwarm;
    ProgEnt** cold;
    int ncold, coldpos;
    bool on;
    FILE* list;
    ProgSrc* sw_vs;
    ProgSrc* uber_fs;
    ProgSrc* cur_hw_vs;
    ProgEnt* cur;
    bool bound;
} g_pb = {.lock = PTHREAD_MUTEX_INITIALIZER,
          .wake = PTHREAD_COND_INITIALIZER,
          .done = PTHREAD_COND_INITIALIZER};

// Many configurations generate the same text: Mario Kart 7's 617 fragment
// configurations are 255 texts and its 49 vertex shaders 15, so 911 pairs are
// 269 programs. Sources with the same text share the first one's programs;
// both functions return that first one. SPIKE_NOTEXTSHARE=1 turns it off.
int g_src_shared;

static ProgSrc* src_find(ProgSrc** tab, u64 hash) {
    for (ProgSrc* p = tab[hash % PROG_BUCKETS]; p; p = p->next) {
        if (p->hash == hash) return p->canon;
    }
    return nullptr;
}

static ProgSrc* src_add(ProgSrc** tab, u64 hash, char* src, bool ondisk) {
    static int share = -1;
    if (share < 0) share = !getenv("SPIKE_NOTEXTSHARE");
    ProgSrc* p = calloc(1, sizeof *p);
    p->hash = hash;
    p->src = src;
    p->ondisk = ondisk;
    p->canon = p;
    p->next = tab[hash % PROG_BUCKETS];
    tab[hash % PROG_BUCKETS] = p;
    if (!share) return p;

    u64 th = 0xcbf29ce484222325ull;
    for (const u8* c = (const u8*) src; *c; c++) th = (th ^ *c) * 0x100000001b3ull;
    p->thash = th;
    ProgSrc** ttab = tab == g_pb.vsrc ? g_pb.vtext : g_pb.ftext;
    for (ProgSrc* t = ttab[th % PROG_BUCKETS]; t; t = t->tnext) {
        if (t->thash == th && !strcmp(t->src, src)) {
            p->canon = t;
            p->src = t->src;
            free(src);
            g_src_shared++;
            return t;
        }
    }
    p->tnext = ttab[th % PROG_BUCKETS];
    ttab[th % PROG_BUCKETS] = p;
    return p;
}

static ProgEnt* prog_find(ProgSrc* v, ProgSrc* f) {
    u64 h = (v->hash ^ (f->hash * 31)) % PROG_BUCKETS;
    for (ProgEnt* e = g_pb.prog[h]; e; e = e->next) {
        if (e->v == v && e->f == f) return e;
    }
    return nullptr;
}

static ProgEnt* prog_add(ProgSrc* v, ProgSrc* f, bool inlist) {
    u64 h = (v->hash ^ (f->hash * 31)) % PROG_BUCKETS;
    ProgEnt* e = calloc(1, sizeof *e);
    e->v = v;
    e->f = f;
    e->inlist = inlist;
    e->next = g_pb.prog[h];
    g_pb.prog[h] = e;
    g_prog_total++;
    return e;
}

static void list_put_src(char type, ProgSrc* p) {
    if (p->ondisk) return;
    p->ondisk = true;
    u32 len = strlen(p->src);
    fputc(type, g_pb.list);
    fwrite(&p->hash, sizeof p->hash, 1, g_pb.list);
    fwrite(&len, sizeof len, 1, g_pb.list);
    fwrite(p->src, 1, len, g_pb.list);
}

// Builds one stage's separate program, or waits while another thread builds it.
// Mario Kart 7 on the Mali-G52 with the cache off: a vertex program about 280 ms,
// a fragment program about 11 ms, against about 245 ms for every pair linked
// together, where the vertex shader is compiled again for each new material.
static void sep_build(ProgSrc* p, bool vertex, bool helper) {
    pthread_mutex_lock(&g_pb.lock);
    while (atomic_load(&p->sstate) == 1) pthread_cond_wait(&g_pb.done, &g_pb.lock);
    if (atomic_load(&p->sstate) == 2) {
        pthread_mutex_unlock(&g_pb.lock);
        return;
    }
    atomic_store(&p->sstate, 1);
    pthread_mutex_unlock(&g_pb.lock);

    GLuint sh = compile_shader(vertex ? GL_VERTEX_SHADER : GL_FRAGMENT_SHADER, p->src);
    GLuint prog = vertex ? link_program_ex(sh, 0, p == g_pb.sw_vs, false, true)
                         : link_program_ex(0, sh, false, p == g_pb.uber_fs, true);
    glDetachShader(prog, sh);
    glDeleteShader(sh);
    if (vertex) {
        p->depthloc[0] = glGetUniformLocation(prog, "depthOffset");
        p->depthloc[1] = glGetUniformLocation(prog, "depthScale");
        p->depthloc[2] = glGetUniformLocation(prog, "depthWBuffer");
    }
    if (helper) {
        glUseProgram(0);
        glFinish();
    } else {
        g_pb.bound = false;
    }
    p->sep = prog;
    pthread_mutex_lock(&g_pb.lock);
    atomic_store(&p->sstate, 2);
    pthread_cond_broadcast(&g_pb.done);
    pthread_mutex_unlock(&g_pb.lock);
}

static void prog_build(ProgEnt* e, bool helper) {
    atomic_store(&e->state, 1);
    u64 t0 = diag_now();
    if (g_sso) {
        sep_build(e->v, true, helper);
        sep_build(e->f, false, helper);
        memcpy(e->depthloc, e->v->depthloc, sizeof e->depthloc);
        e->prog = e->v->sep; // keys the depth uniform cache
        goto built;
    }
    GLuint vs = compile_shader(GL_VERTEX_SHADER, e->v->src);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, e->f->src);
    GLuint prog = link_program(vs, fs, e->v == g_pb.sw_vs, e->f == g_pb.uber_fs);
    {
        // test hook: SPIKE_SLOWLINK=ms makes every exact program take that long, as a new
        // one does on the handheld without the Mesa disk cache
        static int slow = -1;
        if (slow < 0) slow = getenv("SPIKE_SLOWLINK") ? atoi(getenv("SPIKE_SLOWLINK")) : 0;
        if (slow && e->f != g_pb.uber_fs) usleep(slow * 1000);
    }
    glDetachShader(prog, vs);
    glDetachShader(prog, fs);
    glDeleteShader(vs);
    glDeleteShader(fs);
    e->depthloc[0] = glGetUniformLocation(prog, "depthOffset");
    e->depthloc[1] = glGetUniformLocation(prog, "depthScale");
    e->depthloc[2] = glGetUniformLocation(prog, "depthWBuffer");
    if (helper) {
        glUseProgram(0);
        // the other context may use it as soon as it is published
        glFinish();
    } else {
        g_pb.bound = false;
    }
    e->prog = prog;
built:;
    // warm threads build side by side: the counters and the list file are shared
    static pthread_mutex_t listlock = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&listlock);
    g_links++;
    g_ns_shaders += diag_now() - t0;

    if (g_pb.list && !e->inlist) {
        list_put_src('V', e->v);
        list_put_src('F', e->f);
        fputc('P', g_pb.list);
        fwrite(&e->v->hash, sizeof(u64), 1, g_pb.list);
        fwrite(&e->f->hash, sizeof(u64), 1, g_pb.list);
        fflush(g_pb.list);
    }
    pthread_mutex_unlock(&listlock);

    pthread_mutex_lock(&g_pb.lock);
    atomic_store(&e->state, 2);
    g_prog_ready++;
    pthread_cond_broadcast(&g_pb.done);
    pthread_mutex_unlock(&g_pb.lock);
}

// Warm step. Mesa's disk cache is keyed by the driver build, so after a Mesa
// update every program of a game links from scratch (about 270 ms each on the
// Mali-G52): 3D Land froze 25 s in its first level, Mario Kart 7 showed 27 s of
// black. When the driver differs from the one the game's list was last built
// with, rebuild on the helper and up to two extra contexts. Separate stages
// let boot and compilation overlap. A draw can always promote its own program.
// The older linked path still needs the full warm-up before starting the game.
// Stamp only after all builders have finished the list.
// SPIKE_NOWARM=1 skips it, SPIKE_WARMALWAYS=1 forces it (for timing).
bool (*gpu_gl_warm_bind)(int i);
int gpu_gl_warm_contexts;
static _Atomic bool g_warming;
static bool g_background_warm;
static int g_pb_building;
static u64 g_warm_t0;
static char* g_warm_path;
static char g_warm_stamp[160];

#define WARM_MAX_NS (90ull * 1000000000ull)

// driver_stamp.c: the loaded gallium library's build id (kept apart: <link.h> clashes with loader.h)
void gpu_gl_driver_stamp(char* out, int size);

static bool warm_cache_empty() {
    const char* dir = getenv("MESA_SHADER_CACHE_DIR");
    if (!dir) return false;
    DIR* d = opendir(dir);
    if (!d) return true;
    int n = 0;
    for (struct dirent* e; (e = readdir(d));) n += e->d_name[0] != '.';
    closedir(d);
    return n == 0;
}

// with g_pb.lock held
static void warm_check_done() {
    if (!atomic_load(&g_warming) || g_pb_building || g_pb.coldpos < g_pb.ncold) return;
    if (!atomic_exchange(&g_warming, false)) return;
    if (!g_background_warm) atomic_fetch_sub(&g_prog_waiting, 1);
    pthread_cond_broadcast(&g_pb.wake); // the warm contexts' threads end
    FILE* f = fopen(g_warm_path, "w");
    if (f) {
        fprintf(f, "%s\n", g_warm_stamp);
        fclose(f);
    }
    fprintf(stderr, "spike warm step: %d programs in %.1f s\n", g_pb.ncold,
            (diag_now() - g_warm_t0) / 1e9);
}

// the main loop holds the game's frames while this is true
bool gpu_gl_warming() {
    if (!atomic_load(&g_warming) || g_background_warm) return false;
    if (diag_now() - g_warm_t0 > WARM_MAX_NS) {
        // never hold a game for good: the rest builds as the game asks for it
        pthread_mutex_lock(&g_pb.lock);
        if (atomic_exchange(&g_warming, false)) {
            fprintf(stderr, "spike warm step: gave up after %d of %d programs\n",
                    g_pb.coldpos, g_pb.ncold);
            atomic_fetch_sub(&g_prog_waiting, 1);
            pthread_cond_broadcast(&g_pb.wake);
        }
        pthread_mutex_unlock(&g_pb.lock);
        return false;
    }
    return true;
}

static void* prog_helper(void* arg) {
    int idx = (int) (intptr_t) arg; // 0 = the helper context, 1.. = warm contexts
    if (getenv("SPIKE_PIN") && idx == 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(1, &set);
        pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    }
    if (idx == 0 || g_background_warm) setpriority(PRIO_PROCESS, syscall(SYS_gettid), 5);
    char name[16];
    snprintf(name, sizeof name, idx ? "ctremu:warm%d" : "ctremu:prog", idx);
    pthread_setname_np(pthread_self(), name);
    if (idx == 0) gpu_gl_helper_bind();
    else if (!gpu_gl_warm_bind(idx - 1)) return nullptr;
    while (true) {
        pthread_mutex_lock(&g_pb.lock);
        ProgEnt* e = nullptr;
        while (!e) {
            bool warm = atomic_load(&g_warming);
            if (idx && !warm) {
                pthread_mutex_unlock(&g_pb.lock);
                return nullptr;
            }
            bool listed = g_pb.coldpos < g_pb.ncold;
            // With SSO an exact fragment is cheap. Promote actual draws,
            // then follow the game's recorded order before compiling the
            // expensive fallback. Linked programs still need fallback first.
            if (g_pb.nhot && (g_sso || (!warm && !g_pb.nwarm))) {
                e = g_pb.hot[0];
                memmove(g_pb.hot, g_pb.hot + 1, --g_pb.nhot * sizeof g_pb.hot[0]);
            } else if (listed && (warm || g_sso || !g_pb.nwarm)) {
                e = g_pb.cold[g_pb.coldpos++];
            } else if (!idx && g_pb.nwarm) {
                e = g_pb.warm[0];
                memmove(g_pb.warm, g_pb.warm + 1, --g_pb.nwarm * sizeof g_pb.warm[0]);
            } else {
                pthread_cond_wait(&g_pb.wake, &g_pb.lock);
                continue;
            }
            if (atomic_load(&e->state) != 0) {
                e = nullptr;
                warm_check_done();
            }
        }
        atomic_store(&e->state, 1);
        g_pb_building++;
        pthread_mutex_unlock(&g_pb.lock);
        prog_build(e, true);
        pthread_mutex_lock(&g_pb.lock);
        g_pb_building--;
        warm_check_done();
        pthread_mutex_unlock(&g_pb.lock);
    }
    return nullptr;
}

// asks for a program, moving it ahead of the list when it is not built yet
static ProgEnt* prog_request(ProgSrc* v, ProgSrc* f) {
    ProgEnt* e = prog_find(v, f);
    if (!e) e = prog_add(v, f, false);
    if (atomic_load_explicit(&e->state, memory_order_acquire) == 2) return e;
    if (!g_pb.on) {
        prog_build(e, false);
        return e;
    }
    pthread_mutex_lock(&g_pb.lock);
    if (!e->hot && atomic_load(&e->state) == 0) {
        e->hot = true;
        if (g_pb.nhot == g_pb.caphot) {
            g_pb.caphot = g_pb.caphot ? g_pb.caphot * 2 : 64;
            g_pb.hot = realloc(g_pb.hot, g_pb.caphot * sizeof g_pb.hot[0]);
        }
        g_pb.hot[g_pb.nhot++] = e;
        pthread_cond_signal(&g_pb.wake);
    }
    pthread_mutex_unlock(&g_pb.lock);
    return e;
}

// While a program is being built its draws use the uber program of the same
// vertex shader: one fragment shader that reads the configuration from a
// uniform block (slow, but only for the quarter second the exact one takes).
// Before this a new program in a race was a 250 ms freeze. Each vertex shader's
// uber program is asked for as soon as the vertex shader is known.
// SPIKE_NOUBER=1 waits as before, SPIKE_UBERONLY=1 draws everything with it.
int g_uber_draws;
static int g_uber_on = -1;

static void prog_want_uber(ProgSrc* v) {
    if (!g_pb.on || g_uber_on <= 0) return;
    // Without a list the first few draws arrive back to back. Building
    // the shared fallback between them would stall the only helper for
    // about a second. Learn the exact programs on that first run.
    if (g_sso && !g_pb.ncold) return;
    ProgEnt* e = prog_find(v, g_pb.uber_fs);
    if (!e) e = prog_add(v, g_pb.uber_fs, false);
    if (atomic_load_explicit(&e->state, memory_order_acquire) != 0) return;
    pthread_mutex_lock(&g_pb.lock);
    if (!e->hot && atomic_load(&e->state) == 0) {
        e->hot = true;
        if (g_pb.nwarm == g_pb.capwarm) {
            g_pb.capwarm = g_pb.capwarm ? g_pb.capwarm * 2 : 64;
            g_pb.warm = realloc(g_pb.warm, g_pb.capwarm * sizeof g_pb.warm[0]);
        }
        g_pb.warm[g_pb.nwarm++] = e;
        pthread_cond_signal(&g_pb.wake);
    }
    pthread_mutex_unlock(&g_pb.lock);
}

static void prog_wait(ProgEnt* e) {
    u64 t0 = diag_now();
    atomic_fetch_add(&g_prog_waiting, 1);
    pthread_mutex_lock(&g_pb.lock);
    while (atomic_load(&e->state) != 2) {
        pthread_cond_wait(&g_pb.done, &g_pb.lock);
    }
    pthread_mutex_unlock(&g_pb.lock);
    atomic_fetch_sub(&g_prog_waiting, 1);
    g_ns_progwait += diag_now() - t0;
}

static void prog_list_load(const char* path) {
    FILE* fp = fopen(path, "rb");
    long good = 0;
    bool valid = false;
    if (fp) {
        u32 head[2];
        if (fread(head, sizeof head, 1, fp) == 1 && head[0] == 0x314c5054 &&
            head[1] == PROGLIST_VERSION) {
            valid = true;
            good = ftell(fp);
            while (true) {
                int type = fgetc(fp);
                if (type == 'V' || type == 'F') {
                    u64 hash;
                    u32 len;
                    if (fread(&hash, sizeof hash, 1, fp) != 1 ||
                        fread(&len, sizeof len, 1, fp) != 1 || len > 1 << 22) {
                        break;
                    }
                    char* src = malloc(len + 1);
                    if (fread(src, 1, len, fp) != len) {
                        free(src);
                        break;
                    }
                    src[len] = 0;
                    ProgSrc** tab = type == 'V' ? g_pb.vsrc : g_pb.fsrc;
                    if (src_find(tab, hash)) free(src);
                    else src_add(tab, hash, src, true);
                } else if (type == 'P') {
                    u64 h[2];
                    if (fread(h, sizeof h, 1, fp) != 1) break;
                    ProgSrc* v = src_find(g_pb.vsrc, h[0]);
                    ProgSrc* f = src_find(g_pb.fsrc, h[1]);
                    if (v && f && !prog_find(v, f)) {
                        ProgEnt* e = prog_add(v, f, true);
                        g_pb.cold = realloc(g_pb.cold, (g_pb.ncold + 1) *
                                                           sizeof g_pb.cold[0]);
                        g_pb.cold[g_pb.ncold++] = e;
                    }
                } else {
                    break;
                }
                good = ftell(fp);
            }
        }
        fclose(fp);
    }
    if (valid) {
        // a power cut can leave half a record behind
        truncate(path, good);
        g_pb.list = fopen(path, "ab");
    } else {
        g_pb.list = fopen(path, "wb");
        if (g_pb.list) {
            u32 head[2] = {0x314c5054, PROGLIST_VERSION};
            fwrite(head, sizeof head, 1, g_pb.list);
            fflush(g_pb.list);
        }
    }
    g_prog_cold = g_pb.ncold;
    fprintf(stderr, "spike program list %s: %d programs, %d sources shared by text\n", path,
            g_pb.ncold, g_src_shared);
}

static void prog_builder_start() {
    static bool started;
    if (started) return;
    started = true;
    g_pb.sw_vs = src_add(g_pb.vsrc, 1, (char*) gpuvertsource, true);
    g_pb.uber_fs = src_add(g_pb.fsrc, 1, shader_gen_uber_fs(), true);
    g_uber_on = !getenv("SPIKE_NOUBER");
    const char* sso = getenv("SPIKE_SSO");
    if (!sso || strcmp(sso, "0")) {
        p_GenProgramPipelines = (void*) SDL_GL_GetProcAddress("glGenProgramPipelines");
        p_BindProgramPipeline = (void*) SDL_GL_GetProcAddress("glBindProgramPipeline");
        p_UseProgramStages = (void*) SDL_GL_GetProcAddress("glUseProgramStages");
        p_ProgramParameteri = (void*) SDL_GL_GetProcAddress("glProgramParameteri");
        p_ProgramUniform1f = (void*) SDL_GL_GetProcAddress("glProgramUniform1f");
        p_ProgramUniform1i = (void*) SDL_GL_GetProcAddress("glProgramUniform1i");
        g_sso = SDL_GL_ExtensionSupported("GL_ARB_separate_shader_objects") &&
                p_GenProgramPipelines && p_BindProgramPipeline && p_UseProgramStages &&
                p_ProgramParameteri && p_ProgramUniform1f && p_ProgramUniform1i;
        fprintf(stderr, "spike separate programs: %s\n", g_sso ? "on" : "not available");
    }
    if (getenv("SPIKE_UBERONLY")) ctremu.ubershader = true;
    if (ctremu.romfilenoext && !getenv("SPIKE_NOPROGLIST")) {
        mkdir("shaders", 0777);
        char* path;
        asprintf(&path, "shaders/%s.list", ctremu.romfilenoext);
        prog_list_load(path);
        free(path);
        gpu_gl_driver_stamp(g_warm_stamp, sizeof g_warm_stamp);
        // the cache holds separate and linked-together programs under different keys:
        // switching modes is as cold as a new driver
        if (g_sso)
            strncat(g_warm_stamp, " separate", sizeof g_warm_stamp - strlen(g_warm_stamp) - 1);
        const char* db = getenv("MESA_DISK_CACHE_DATABASE");
        if (db && (!strcmp(db, "1") || !strcasecmp(db, "true")))
            strncat(g_warm_stamp, " db", sizeof g_warm_stamp - strlen(g_warm_stamp) - 1);
        asprintf(&g_warm_path, "shaders/%s.warm", ctremu.romfilenoext);
    }
    if (gpu_gl_helper_bind && !getenv("SPIKE_NOASYNC")) {
        g_pb.on = true;
        if (!g_sso) {
            for (int b = 0; b < PROG_BUCKETS; b++) {
                for (ProgSrc* v = g_pb.vsrc[b]; v; v = v->next) {
                    if (v->canon == v) prog_want_uber(v);
                }
            }
        }
        if (g_warm_path && !getenv("SPIKE_NOWARM")) {
            char old[160] = "";
            FILE* f = fopen(g_warm_path, "r");
            if (f) {
                if (!fgets(old, sizeof old, f)) old[0] = 0;
                old[strcspn(old, "\n")] = 0;
                fclose(f);
            }
            bool cold = strcmp(old, g_warm_stamp) || warm_cache_empty() ||
                        getenv("SPIKE_WARMALWAYS");
            fprintf(stderr, "spike warm step: driver %s, list built with %s%s\n", g_warm_stamp,
                    old[0] ? old : "(none)", cold && g_pb.ncold ? ", warming" : "");
            if (cold && g_pb.ncold) {
                g_warm_t0 = diag_now();
                g_background_warm = g_sso && !getenv("SPIKE_BLOCKWARM");
                if (!g_background_warm) atomic_fetch_add(&g_prog_waiting, 1);
                atomic_store(&g_warming, true);
            } else if (cold && (f = fopen(g_warm_path, "w"))) {
                fprintf(f, "%s\n", g_warm_stamp);
                fclose(f);
            }
        }
        pthread_create(&g_pb.thread, nullptr, prog_helper, (void*) (intptr_t) 0);
        if (atomic_load(&g_warming)) {
            for (int i = 0; i < gpu_gl_warm_contexts; i++) {
                pthread_t t;
                if (!pthread_create(&t, nullptr, prog_helper, (void*) (intptr_t) (i + 1)))
                    pthread_detach(t);
            }
        }
    }
}

static void prog_unbind() { g_pb.bound = false; }

static void update_cur_fb(GPU* gpu) {
    u32 w = gpu->regs.fb.dim.width;
    u32 h = gpu->regs.fb.dim.height + 1;
    // using the same fb (height does not matter if its big enough)
    if (gpu->curfb->color_paddr == (gpu->regs.fb.colorbuf_loc << 3) &&
        gpu->curfb->width == w && h <= gpu->curfb->height)
        return;

    packed_depth = nullptr;
    if (gpu->regs.fb.colorbuf_loc == 0) {
        // uhh (if we ignored this it would corrupt the cache)
        lwarn("null framebuffer");
        return;
    }

    // little hack to make arisoturas sm64 port work
    // it clears the depthbuffer by binding it as the colorbuffer
    // and drawing on it
    for (int i = 0; i < FB_MAX; i++) {
        if (gpu->fbs.d[i].depth_paddr == gpu->regs.fb.colorbuf_loc << 3) {
            LRU_use(gpu->fbs, &gpu->fbs.d[i]);
            glBindFramebuffer(GL_FRAMEBUFFER, gpu->fbs.d[i].fbo);
            glClearDepth(0);
            glDepthMask(true);
            glClear(GL_DEPTH_BUFFER_BIT);
            linfo("lmao");
        }
    }

    auto curfb = LRU_load(gpu->fbs, gpu->regs.fb.colorbuf_loc << 3);

    curfb->color_paddr = gpu->regs.fb.colorbuf_loc << 3;
    curfb->depth_paddr = gpu->regs.fb.depthbuf_loc << 3;
    curfb->color_fmt = gpu->regs.fb.colorbuf_fmt.fmt;
    curfb->color_Bpp = gpu->regs.fb.colorbuf_fmt.size + 2;
    curfb->depth_fmt = gpu->regs.fb.depthbuf_fmt & 3;

    linfo("drawing on fb %d at %x with depth buffer at %x", curfb - gpu->fbs.d,
          curfb->color_paddr, curfb->depth_paddr);

    glBindFramebuffer(GL_FRAMEBUFFER, curfb->fbo);

    if (w != curfb->width || h > curfb->height) {
        curfb->width = w;
        curfb->height = h;

        linfo("creating new fb at %08x with w=%d, h=%d", curfb->color_paddr,
              curfb->width, curfb->height);

        glBindTexture(GL_TEXTURE_2D, curfb->color_tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA,
                     curfb->width * render_scale(),
                     curfb->height * render_scale(), 0, GL_RGBA,
                     GL_UNSIGNED_BYTE, nullptr);
        // framebuffers have no mipmaps
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);

        glBindTexture(GL_TEXTURE_2D, curfb->depth_tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH24_STENCIL8,
                     curfb->width * render_scale(),
                     curfb->height * render_scale(), 0, GL_DEPTH_STENCIL,
                     GL_UNSIGNED_INT_24_8, nullptr);
        // needed for the texture viewer
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);

        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                               GL_TEXTURE_2D, curfb->color_tex, 0);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT,
                               GL_TEXTURE_2D, curfb->depth_tex, 0);
    }

    gpu->curfb = curfb;
}

// Build the replacement set before committing any handles. A failed
// allocation leaves the old framebuffers usable at the previous scale.
typedef struct {
    GLuint *fbo, *color, *depth;
    GLuint new_fbo, new_color, new_depth;
    int w, h;
    bool scratch;
} ResizeTarget;

bool gpu_gl_resize(GPU* gpu, int quarters) {
    packed_depth = nullptr;
    GLState* gl = &gpu->gl;
    float old = render_scale(), scale = quarters * 0.25f;
    ResizeTarget targets[FB_MAX + 2 + PSETS * 2] = {};
    int count = 0;
    for (int i = 0; i < FB_MAX; ++i) {
        FBInfo* fb = &gpu->fbs.d[i];
        if (fb->width && fb->height)
            targets[count++] = (ResizeTarget){.fbo=&fb->fbo, .color=&fb->color_tex, .depth=&fb->depth_tex,
                                               .w=fb->width, .h=fb->height};
    }
    for (int i = 0; i < 2; ++i) {
        targets[count++] = (ResizeTarget){.fbo=&gl->screenfbo[i], .color=&gl->screentex[i],
                                           .w=SCREEN_HEIGHT, .h=SCREEN_WIDTH(i)};
        for (int k = 0; k < slot_count() && g_pset_tex[k][i]; ++k)
            targets[count++] = (ResizeTarget){.fbo=&g_pset_fbo[k][i], .color=&g_pset_tex[k][i],
                                               .w=SCREEN_HEIGHT, .h=SCREEN_WIDTH(i),
                                               .scratch=!g_pset_direct && g_pset_screen[i] != k};
    }
    for (int k = 0; k < slot_count(); ++k)
        if (g_pset_done[k]) glWaitSync(g_pset_done[k], 0, GL_TIMEOUT_IGNORED);
    gls_invalidate();
    glDisable(GL_SCISSOR_TEST);
    glColorMask(true, true, true, true);
    glActiveTexture(GL_TEXTURE0);
    bool ok = glGetError() == GL_NO_ERROR;
    for (int n = 0; n < count && ok; ++n) {
        ResizeTarget* t = targets + n;
        int w = t->w * scale, h = t->h * scale;
        glGenFramebuffers(1, &t->new_fbo);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, t->new_fbo);
        glGenTextures(1, &t->new_color);
        glBindTexture(GL_TEXTURE_2D, t->new_color);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
        if (!t->depth) {
            GLint filter = ctremu.outputfilter == FILTER_NEAREST ? GL_NEAREST : GL_LINEAR;
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
        }
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t->new_color, 0);
        GLbitfield mask = GL_COLOR_BUFFER_BIT;
        if (t->depth) {
            glGenTextures(1, &t->new_depth);
            glBindTexture(GL_TEXTURE_2D, t->new_depth);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH24_STENCIL8, w, h, 0, GL_DEPTH_STENCIL,
                         GL_UNSIGNED_INT_24_8, nullptr);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
            glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, t->new_depth, 0);
            mask |= GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT;
        }
        if (glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
            ok = false;
            break;
        }
        // The queue is drained. Slots outside the latest pair are always
        // completely overwritten, or restored from that pair before partial use.
        if (t->scratch) continue;
        glBindFramebuffer(GL_READ_FRAMEBUFFER, *t->fbo);
        glBlitFramebuffer(0, 0, t->w * old, t->h * old, 0, 0, w, h, mask, GL_NEAREST);
        ok = glGetError() == GL_NO_ERROR;
    }
    glFinish();
    if (glGetError() != GL_NO_ERROR) ok = false;
    for (int n = 0; n < count; ++n) {
        ResizeTarget* t = targets + n;
        glDeleteFramebuffers(1, ok ? t->fbo : &t->new_fbo);
        glDeleteTextures(1, ok ? t->color : &t->new_color);
        if (t->depth) glDeleteTextures(1, ok ? t->depth : &t->new_depth);
        if (ok) {
            *t->fbo = t->new_fbo;
            *t->color = t->new_color;
            if (t->depth) *t->depth = t->new_depth;
        }
    }
    if (ok) {
        rgds_quarters = quarters;
        g_pset_filter = -1;
        for (int i = 0; i < FB_MAX; i++) gpu->fbs.d[i].dirty = true;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, gpu->curfb ? gpu->curfb->fbo : 0);
    gls_invalidate();
    return ok;
}

// the framebuffers' colours in a save state; depth starts over
void savestate_put(void* ss, const void* p, size_t n);
bool savestate_get(void* ss, void* p, size_t n);

// with the renderer stopped; the rest of a state is then written on its own thread
// The pictures for a save state: fields one by one, as the rest of the state.
#define FB_FIELDS 42 // bytes each framebuffer's fields take
#define BLOB_PUT(v)                                                            \
    ({                                                                         \
        auto v_ = (v);                                                         \
        memcpy(p, &v_, sizeof v_);                                             \
        p += sizeof v_;                                                        \
    })
#define BLOB_GET(T)                                                            \
    ({                                                                         \
        T v_;                                                                  \
        memcpy(&v_, blob, sizeof v_);                                          \
        blob += sizeof v_;                                                     \
        v_;                                                                    \
    })

static u64 picture_bytes(u32 w, u32 h, float scale) {
    // Match the independent integer conversions at glTexImage2D/glReadPixels.
    return (u64)(u32)(w * scale) * (u32)(h * scale) * 4;
}

bool gpu_gl_validate_pictures(u8* data, u64 len, u32 version) {
    if (len < 16) return false;
    const u8* blob = data;
    u32 count = BLOB_GET(u32);
    blob += sizeof(u64);
    u32 q = BLOB_GET(u32);
    if (version == 2) {
        if (!q || q > 16) return false;
        q *= 4;
    } else if (q < 5 || q > 11 || q == 8) return false;
    if (count > FB_MAX) return false;
    memcpy(data + 12, &q, sizeof q);
    u64 pos = 16;
    for (u32 i = 0; i < count; ++i) {
        if (pos + FB_FIELDS > len) return false;
        blob = data + pos + sizeof(u64) + sizeof(u32);
        u32 w = BLOB_GET(u32);
        u32 h = BLOB_GET(u32);
        if (!w || !h || w > 16384 || h > 16384) return false;
        pos += FB_FIELDS + picture_bytes(w, h, q * 0.25f);
    }
    return pos == len;
}

void* gpu_gl_fbs_capture(GPU* gpu, u64* size) {
    u32 count = 0;
    u64 total = sizeof count + sizeof(u64) + sizeof(u32);
    for (int i = 0; i < FB_MAX; i++) {
        FBInfo* fb = &gpu->fbs.d[i];
        if (!fb->color_paddr || !fb->width) continue;
        count++;
        total += FB_FIELDS + picture_bytes(fb->width, fb->height, render_scale());
    }
    u8* blob = calloc(1, total); // the unused bytes after a framebuffer's fields stay zero
    u8* p = blob;
    BLOB_PUT(count);
    BLOB_PUT((u64) (gpu->curfb ? gpu->curfb->color_paddr : 0));
    // Version 2 uses integral multipliers. Only fractional saves need v3.
    u32 q = render_scale() * 4;
    BLOB_PUT(q % 4 ? q : q / 4);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    for (int i = 0; i < FB_MAX; i++) {
        FBInfo* fb = &gpu->fbs.d[i];
        if (!fb->color_paddr || !fb->width) continue;
        u8* fields = p;
        BLOB_PUT((u64) fb->color_paddr);
        BLOB_PUT((u32) fb->depth_paddr);
        BLOB_PUT((u32) fb->width);
        BLOB_PUT((u32) fb->height);
        BLOB_PUT((u32) fb->color_fmt);
        BLOB_PUT((u32) fb->color_Bpp);
        BLOB_PUT((u32) fb->depth_fmt);
        BLOB_PUT((u8) fb->shadowMap);
        BLOB_PUT((u8) fb->dirty);
        p = fields + FB_FIELDS;
        u32 w = fb->width * render_scale(), h = fb->height * render_scale();
        glBindFramebuffer(GL_FRAMEBUFFER, fb->fbo);
        glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, p);
        p += w * h * 4;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, gpu->curfb && gpu->curfb->fbo ? gpu->curfb->fbo : 0);
    *size = total;
    return blob;
}

// gpu is the running renderer, from the guest state as it was saved
void gpu_gl_state_loaded(GPU* gpu, GPU* from, const u8* blob) {
    packed_depth = nullptr;
    gpu->gsh = from->gsh;
    gpu->vsh = from->vsh;
    gpu->gsh.code_dirty = gpu->vsh.code_dirty = true;
    gpu->hw_vs_dirty = true;
    gpu->vsh_uniform_dirty = true;
    memcpy(gpu->fixattrs, from->fixattrs, sizeof gpu->fixattrs);
    gpu->curfixattr = from->curfixattr;
    gpu->curfixi = from->curfixi;
    gpu->immattrs.size = 0;
    memcpy(gpu->lightLuts, from->lightLuts, sizeof gpu->lightLuts);
    memcpy(gpu->fogLut, from->fogLut, sizeof gpu->fogLut);
    memcpy(gpu->proctexMapLut, from->proctexMapLut, sizeof gpu->proctexMapLut);
    memcpy(gpu->proctexNoiseLut, from->proctexNoiseLut, sizeof gpu->proctexNoiseLut);
    memcpy(gpu->proctexLut, from->proctexLut, sizeof gpu->proctexLut);
    gpu->lightLutDirty = gpu->fogLutDirty = gpu->proctexMapLutDirty = true;
    gpu->proctexNoiseLutDirty = gpu->proctexLutDirty = true;
    gpu->proctex.width = 0;
    gpu->proctex.offset = 0;
    gpu->lastFragUboHash = 0;
    gpu->regs = from->regs;
    g_pb.cur_hw_vs = nullptr;
    g_pb.cur = nullptr;
    g_pb.bound = false;

    // every texture comes from guest memory again
    gpu_gl_shadows_drop(gpu);
    for (int i = 0; i < TEX_MAX; i++) {
        TexInfo* t = &gpu->textures.d[i];
        t->width = t->height = 0;
        t->hash = 0;
        t->sampler_valid = false;
        t->etcnative = false;
    }
    for (int i = 0; i < TEX_MAX; i++) {
        TexInfo* t = &gpu->textures.d[i];
        if (t->next) LRU_remove(gpu->textures, t);
        t->paddr = 0;
    }
    for (int i = 0; i < FB_MAX; i++) {
        FBInfo* fb = &gpu->fbs.d[i];
        if (fb->next) LRU_remove(gpu->fbs, fb);
        fb->color_paddr = 0;
        fb->depth_paddr = 0;
        fb->width = fb->height = 0;
    }
    gpu->curfb = &gpu->fbs.root;

    u32 count = BLOB_GET(u32);
    u64 cur = BLOB_GET(u64);
    u32 scale = BLOB_GET(u32);
    // The reader normalized the validated scale field to quarters.
    float saved_scale = scale * 0.25f;
    gls_invalidate();
    glDisable(GL_SCISSOR_TEST);
    glColorMask(true, true, true, true);
    for (u32 n = 0; n < count && n < FB_MAX; n++) {
        const u8* fields = blob;
        u64 color_paddr = BLOB_GET(u64);
        FBInfo* fb = LRU_load(gpu->fbs, color_paddr);
        fb->color_paddr = color_paddr;
        fb->depth_paddr = BLOB_GET(u32);
        fb->width = BLOB_GET(u32);
        fb->height = BLOB_GET(u32);
        fb->color_fmt = BLOB_GET(u32);
        fb->color_Bpp = BLOB_GET(u32);
        fb->depth_fmt = BLOB_GET(u32);
        fb->shadowMap = BLOB_GET(u8);
        // the saved dirty flag is not used: every texture comes from guest memory again, so every
        // render-to-texture copy has to run again
        BLOB_GET(u8);
        fb->dirty = true;
        blob = fields + FB_FIELDS;
        u32 w = fb->width * render_scale(), h = fb->height * render_scale();
        bool same = saved_scale == render_scale();
        const u8* pixels = blob;
        glBindFramebuffer(GL_FRAMEBUFFER, fb->fbo);
        glBindTexture(GL_TEXTURE_2D, fb->color_tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, same ? blob : nullptr);
        blob += picture_bytes(fb->width, fb->height, saved_scale);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
        glBindTexture(GL_TEXTURE_2D, fb->depth_tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH24_STENCIL8, w, h, 0, GL_DEPTH_STENCIL,
                     GL_UNSIGNED_INT_24_8, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, fb->color_tex, 0);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, fb->depth_tex, 0);
        // Preserve render-to-texture images even when the guest only draws
        // them once. The saved framebuffer dimensions can be odd.
        if (!same) {
            GLuint source, tex;
            glGenFramebuffers(1, &source);
            glGenTextures(1, &tex);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, source);
            glBindTexture(GL_TEXTURE_2D, tex);
            int sw = fb->width * saved_scale, sh = fb->height * saved_scale;
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, sw, sh, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
            glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
            glBlitFramebuffer(0, 0, sw, sh, 0, 0, w, h, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            glDeleteFramebuffers(1, &source);
            glDeleteTextures(1, &tex);
        }
    }
    for (int i = 0; i < FB_MAX; i++) {
        if (cur && gpu->fbs.d[i].color_paddr == cur) gpu->curfb = &gpu->fbs.d[i];
    }
    if (gpu->curfb->fbo) glBindFramebuffer(GL_FRAMEBUFFER, gpu->curfb->fbo);
}

#define COPYRGBA(dst, src)                                                     \
    ({                                                                         \
        dst[0] = (float) src.r / 255;                                          \
        dst[1] = (float) src.g / 255;                                          \
        dst[2] = (float) src.b / 255;                                          \
        dst[3] = (float) src.a / 255;                                          \
    })

#define COPYRGB(dst, src)                                                      \
    ({                                                                         \
        dst[0] = (float) src.r / 255;                                          \
        dst[1] = (float) src.g / 255;                                          \
        dst[2] = (float) src.b / 255;                                          \
    })

void gpu_gl_display_transfer(GPU* gpu, u32 paddr, int yoffdst, bool scalex,
                             bool scaley, bool vflip, int screenid) {

    FBInfo* fb = gpu_fbcache_find_within(gpu, paddr);
    if (!fb) {
        lwarnonce("could not find source fb at %08x", paddr);
        return;
    }
    int yoffsrc = (paddr - fb->color_paddr) / (fb->color_Bpp * fb->width);

    linfo("display transfer fb at %x to %s", paddr,
          screenid == SCREEN_TOP ? "top" : "bot");

    // scissor test and color mask affects blit framebuffer
    gls_invalidate();
    glDisable(GL_SCISSOR_TEST);
    glColorMask(true, true, true, true);

    if (exchange_screens) {
        int offset = yoffsrc + yoffdst;
        bool full = offset >= 0 && offset + (SCREEN_WIDTH(screenid) << scaley) <= fb->height &&
                    (SCREEN_HEIGHT << scalex) <= fb->width;
        prepare_screen_transfer(&gpu->gl, screenid, full);
    }
    // Allocating the first set also changes the read framebuffer.
    GLuint target = screen_target_fbo(gpu, screenid);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fb->fbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, target);

    int yoff = yoffsrc + yoffdst;

    int srcX0 = 0;
    int srcY0 = (fb->height - (SCREEN_WIDTH(screenid) << scaley) - yoff) *
                render_scale();
    int srcX1 = (SCREEN_HEIGHT << scalex) * render_scale();
    int srcY1 = (fb->height - yoff) * render_scale();
    int dstX0 = 0;
    int dstY0 = vflip ? SCREEN_WIDTH(screenid) * render_scale() : 0;
    int dstX1 = SCREEN_HEIGHT * render_scale();
    int dstY1 = vflip ? 0 : SCREEN_WIDTH(screenid) * render_scale();

    // The screen target is private. A complete replacement needs none of
    // the preceding contents. Preserve partial transfers and scaled filtering.
    bool exact = srcX1 == dstX1 && srcY1 - srcY0 == abs(dstY1 - dstY0);
    if (panel_exchange && exact && srcY0 >= 0 && srcY1 <= fb->height * render_scale() &&
        srcX1 <= fb->width * render_scale() && target && fb->fbo != target) {
        static bool checked;
        static PFNGLINVALIDATEFRAMEBUFFERPROC invalidate;
        if (!checked) {
            checked = true;
            if (SDL_GL_ExtensionSupported("GL_ARB_invalidate_subdata"))
                invalidate = (PFNGLINVALIDATEFRAMEBUFFERPROC)SDL_GL_GetProcAddress("glInvalidateFramebuffer");
            fprintf(stderr, "Screen transfer discard %d\n", invalidate != NULL);
        }
        if (invalidate) {
            const GLenum attachment = GL_COLOR_ATTACHMENT0;
            invalidate(GL_DRAW_FRAMEBUFFER, 1, &attachment);
        }
    }
    glBlitFramebuffer(srcX0, srcY0, srcX1, srcY1, dstX0, dstY0, dstX1, dstY1,
                      GL_COLOR_BUFFER_BIT, exact ? GL_NEAREST : GL_LINEAR);

    // make sure this gets rebound before next draw
    glBindFramebuffer(GL_FRAMEBUFFER, gpu->curfb->fbo);
}

// A display transfer from a framebuffer into memory that is not a screen: done on the GPU into a
// framebuffer at the destination, so a texture there (render to texture in load_texture) or a later
// transfer from there finds the picture. Guest memory is not written.
void gpu_gl_display_transfer_fb(GPU* gpu, u32 srcpaddr, u32 dstpaddr, u32 win, u32 hin, u32 wout,
                                u32 hout, u32 fmtout, u32 flags) {
    packed_depth = nullptr;
    static const u32 bpp[8] = {4, 3, 2, 2, 2, 4, 4, 4};
    FBInfo* src = gpu_fbcache_find_within(gpu, srcpaddr);
    if (!src || !wout || !hout || dstpaddr == srcpaddr) {
        if (!src) lwarnonce("display transfer from %08x: no framebuffer there", srcpaddr);
        return;
    }
    bool scalex = flags & 1, scaley = flags & 2, vflip = flags & 4;
    int yoffsrc = (srcpaddr - src->color_paddr) / (src->color_Bpp * src->width);
    (void) win;
    (void) hin;

    FBInfo* dst = LRU_load(gpu->fbs, dstpaddr);
    if (dst == src) return;
    if (dst->color_paddr != dstpaddr) {
        dst->depth_paddr = 0;
        dst->depth_fmt = 0;
        dst->shadowMap = false;
        dst->width = dst->height = 0;
    }
    dst->color_paddr = dstpaddr;
    dst->color_fmt = fmtout & 7;
    dst->color_Bpp = bpp[fmtout & 7];
    glBindFramebuffer(GL_FRAMEBUFFER, dst->fbo);
    if (dst->width != wout || dst->height < hout) {
        dst->width = wout;
        dst->height = hout;
        glBindTexture(GL_TEXTURE_2D, dst->color_tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, wout * render_scale(), hout * render_scale(), 0, GL_RGBA,
                     GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
        glBindTexture(GL_TEXTURE_2D, dst->depth_tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH24_STENCIL8, wout * render_scale(), hout * render_scale(), 0,
                     GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dst->color_tex, 0);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, dst->depth_tex, 0);
        gls_textures_unknown();
    }

    // scissor test and color mask affect blit framebuffer; framebuffers are upside down in GL
    gls_invalidate();
    glDisable(GL_SCISSOR_TEST);
    glColorMask(true, true, true, true);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, src->fbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, dst->fbo);

    float sc = render_scale();
    int sw = wout << scalex, sh = hout << scaley;
    int sy0 = (int) src->height - yoffsrc - sh;
    if (sy0 < 0) sy0 = 0;
    int sy1 = (int) src->height - yoffsrc;
    int dy0 = (int) (dst->height - hout), dy1 = (int) dst->height;
    glBlitFramebuffer(0, sy0 * sc, sw * sc, sy1 * sc, 0, (vflip ? dy1 : dy0) * sc, wout * sc,
                      (vflip ? dy0 : dy1) * sc, GL_COLOR_BUFFER_BIT, scalex || scaley ? GL_LINEAR : GL_NEAREST);
    // a format without alpha reads back as opaque
    if (fmtout == 1 || fmtout == 2) {
        glColorMask(false, false, false, true);
        glClearColor(0, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glColorMask(true, true, true, true);
        gls_invalidate();
    }
    dst->dirty = true;

    glBindFramebuffer(GL_FRAMEBUFFER, gpu->curfb->fbo);
}

void gpu_gl_render_lcd_fb(GPU* gpu, u32 paddr, u32 fmt, int screenid) {
    linfo("directly rendering lcd fb at %08x to screen %d", paddr, screenid);

    // ngl this whole function is extremely hacky and ignores many things

    void* data = PTR(paddr);

    int colorfmt = fmt & 7;
    GLuint glfmt = (GLuint[8]) {
        GL_RGBA, GL_BGR, GL_RGB, GL_RGBA, GL_RGBA, GL_RGBA, GL_RGBA, GL_RGBA,
    }[colorfmt];
    GLuint gltype = (GLuint[8]) {
        GL_UNSIGNED_INT_8_8_8_8,   GL_UNSIGNED_BYTE,
        GL_UNSIGNED_SHORT_5_6_5,   GL_UNSIGNED_SHORT_5_5_5_1,
        GL_UNSIGNED_SHORT_4_4_4_4, GL_UNSIGNED_INT_8_8_8_8,
        GL_UNSIGNED_INT_8_8_8_8,   GL_UNSIGNED_INT_8_8_8_8,
    }[colorfmt];

    glBindTexture(GL_TEXTURE_2D, gpu->gl.swrendertex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, SCREEN_HEIGHT,
                 SCREEN_WIDTH(screenid), 0, glfmt, gltype, data);

    // scissor test and color mask affects blit framebuffer
    gls_invalidate();
    glDisable(GL_SCISSOR_TEST);
    glColorMask(true, true, true, true);

    // Allocating the first set also changes the read framebuffer.
    GLuint target = screen_target_fbo(gpu, screenid);
    if (exchange_screens) screen_written[screenid] = true;
    glBindFramebuffer(GL_READ_FRAMEBUFFER, gpu->gl.swrenderfbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, target);

    glBlitFramebuffer(0, 0, SCREEN_HEIGHT, SCREEN_WIDTH(screenid), 0,
                      SCREEN_WIDTH(screenid) * render_scale(),
                      SCREEN_HEIGHT * render_scale(), 0, GL_COLOR_BUFFER_BIT,
                      GL_NEAREST);

    glBindFramebuffer(GL_FRAMEBUFFER, gpu->curfb->fbo);
}

// spike: games animate a few tiles of a large ETC1 atlas with texture copies.
// Dropping the texture for that decodes the whole atlas again on the next draw,
// so decode just the copied rectangle. Only for copies that are whole tiles, row
// by row of the atlas.
static bool g_native_etc, g_etc_this_tex;
int g_etc_clamped, g_etc_blocks, g_etc_refused;

static void gpu_gl_etc_start() { g_native_etc = !getenv("SPIKE_NOETC"); }

// spike: shadow copies. Only ETC textures (the ones decoded on the CPU) get one, within a budget.
static u64 g_shadow_bytes;
#define SHADOW_MAX_ONE (8u << 20)
#define SHADOW_MAX_ALL (96ull << 20)
int g_tex_diffs, g_tex_difftiles, g_tex_new, g_tex_stalefull, g_tex_rehashfull, g_partial_fail[4],
    g_tex_difffull;
u64 g_ns_texdiff;
static int g_tex_diffs_all, g_tex_difftiles_all; // whole run, for the exit summary
static u64 g_ns_texdiff_all;
static int g_create_reason; // 0 new or changed attributes, 1 stale bytes, 2 hash changed, 3 diff gave up

static void tex_shadow_drop(TexInfo* tex) {
    if (!tex->shadow) return;
    g_shadow_bytes -= tex->shadow_size;
    free(tex->shadow);
    tex->shadow = nullptr;
    tex->shadow_size = 0;
}

void gpu_gl_shadows_drop(GPU* gpu) {
    for (int i = 0; i < TEX_MAX; i++) tex_shadow_drop(&gpu->textures.d[i]);
}

static void tex_shadow_refresh(GPU* gpu, TexInfo* tex) {
    if ((tex->fmt != 12 && tex->fmt != 13) || getenv("SPIKE_NOSHADOW")) {
        tex_shadow_drop(tex);
        return;
    }
    if (tex->shadow && tex->shadow_size != tex->size) tex_shadow_drop(tex);
    if (!tex->shadow) {
        if (tex->size > SHADOW_MAX_ONE || g_shadow_bytes + tex->size > SHADOW_MAX_ALL) return;
        tex->shadow = malloc(tex->size);
        if (!tex->shadow) return;
        tex->shadow_size = tex->size;
        g_shadow_bytes += tex->size;
    }
    memcpy(tex->shadow, PTR(tex->paddr), tex->size);
    tex->dirty_lo = tex->dirty_hi = 0;
}

// Decodes th rows of tw tiles (8x8 pixels each) of level l, read from `row` with `pitch` bytes
// per row of tiles and `rowbytes` between rows, and uploads them at tile (tx, ty). The texture
// is bound. False when an ETC-native texture meets a block it cannot flip exactly.
static bool tex_upload_tiles(TexInfo* tex, int l, u32 lh, u32 tx, u32 ty, u32 tw, u32 th,
                             const u8* row, u32 pitch, u32 rowbytes) {
    if (packed_depth == tex) packed_depth = nullptr;
    u32 w = tw * 8, h = th * 8;
    u8* raw = malloc(pitch * th);
    u8* dec = malloc(w * h * 4);
    for (u32 i = 0; i < th; i++) {
        memcpy(raw + i * pitch, row + i * rowbytes, pitch);
    }
    bool ok = true;
    if (tex->etcnative) {
        int clamped = 0;
        if (etc1_to_gpu(w, h, (void*) raw, 1, (void*) dec, &clamped)) {
            g_etc_clamped += clamped;
            glCompressedTexSubImage2D(GL_TEXTURE_2D, l, tx * 8, lh - (ty * 8 + h), w, h,
                                      GL_COMPRESSED_RGB8_ETC2, w * h / 2, dec);
        } else {
            ok = false;
        }
    } else if (tex->fmt == 12) {
        etc1_decompress_texture(w, h, (void*) raw, (void*) dec);
        glTexSubImage2D(GL_TEXTURE_2D, l, tx * 8, lh - (ty * 8 + h), w, h, GL_RGB,
                        GL_UNSIGNED_BYTE, dec);
    } else {
        etc1a4_decompress_texture(w, h, (void*) raw, (void*) dec);
        glTexSubImage2D(GL_TEXTURE_2D, l, tx * 8, lh - (ty * 8 + h), w, h, GL_RGBA,
                        GL_UNSIGNED_BYTE, dec);
    }
    free(raw);
    free(dec);
    return ok;
}

// Uploads the tiles whose bytes differ from the shadow copy within lo..hi. Returns the
// number of tiles, 0 when nothing changed, -1 when the texture has to be rebuilt whole
// (no shadow, a mip level too small for tiles, or a block the native path cannot flip).
static int tex_diff_update(GPU* gpu, TexInfo* tex, u32 lo, u32 hi) {
    if (!tex->shadow || tex->shadow_size != tex->size) return -1;
    if (hi > tex->size) hi = tex->size;
    if (lo >= hi) return 0;
    u64 t0 = diag_now();
    u32 tilebytes = tex->fmt == 12 ? 32 : 64;
    const u8* guest = PTR(tex->paddr);
    u32 off = 0;
    int tiles = 0;
    gls_textures_unknown(); // the uploads bind on the active unit
    for (int l = tex->minlod; l <= tex->maxlod; l++) {
        u32 lw = tex->width >> l, lh = tex->height >> l;
        u32 levelsize = lw * lh * (tex->fmt == 12 ? 4 : 8) / 8;
        if (off < hi && lo < off + levelsize) {
            if (lw < 8 || lh < 8) return -1;
            u32 rowbytes = lw / 8 * tilebytes, ntx = lw / 8;
            u32 ty0 = (lo > off ? lo - off : 0) / rowbytes;
            u32 end = hi < off + levelsize ? hi : off + levelsize;
            u32 ty1 = (end - off + rowbytes - 1) / rowbytes;
            if (ty1 > lh / 8) ty1 = lh / 8;
            // the changed tiles' bounding box, uploaded once: each glTexSubImage costs about
            // 0.13 ms here (Panfrost flushes the batch that reads the texture), the decode of a
            // few extra tiles does not
            u32 bx0 = ntx, bx1 = 0, by0 = lh / 8, by1 = 0;
            for (u32 ty = ty0; ty < ty1; ty++) {
                u32 rowoff = off + ty * rowbytes;
                const u8* g = guest + rowoff;
                const u8* s = tex->shadow + rowoff;
                if (!memcmp(g, s, rowbytes)) continue;
                for (u32 tx = 0; tx < ntx; tx++) {
                    if (memcmp(g + tx * tilebytes, s + tx * tilebytes, tilebytes)) {
                        if (tx < bx0) bx0 = tx;
                        if (tx + 1 > bx1) bx1 = tx + 1;
                        if (ty < by0) by0 = ty;
                        if (ty + 1 > by1) by1 = ty + 1;
                    }
                }
            }
            if (bx1 > bx0) {
                u32 tw = bx1 - bx0, th = by1 - by0;
                const u8* g = guest + off + by0 * rowbytes + bx0 * tilebytes;
                if (!tex_upload_tiles(tex, l, lh, bx0, by0, tw, th, g, tw * tilebytes, rowbytes)) {
                    g_ns_texdiff += diag_now() - t0;
                    return -1;
                }
                for (u32 ty = by0; ty < by1; ty++) {
                    u32 o = off + ty * rowbytes + bx0 * tilebytes;
                    memcpy(tex->shadow + o, guest + o, tw * tilebytes);
                }
                tiles += tw * th;
            }
        }
        off += levelsize;
    }
    u64 dt = diag_now() - t0;
    g_ns_texdiff += dt;
    g_ns_texdiff_all += dt;
    g_tex_diffs_all++;
    g_tex_difftiles_all += tiles;
    static int check = -1;
    if (check < 0) check = getenv("SPIKE_DIFFCHECK") != nullptr;
    if (check && memcmp(tex->shadow, guest, tex->size)) {
        u32 first = 0;
        while (first < tex->size && tex->shadow[first] == guest[first]) first++;
        spike_logf("diffcheck: texture %08x fmt %d %dx%d still differs at byte %u after a diff "
                   "of %u..%u (%d tiles)\n",
                   tex->paddr, tex->fmt, tex->width, tex->height, first, lo, hi, tiles);
        memcpy(tex->shadow, guest, tex->size);
        return -1;
    }
    return tiles;
}

static bool tex_partial_update(GPU* gpu, TexInfo* tex, u32 dstpaddr, u32 size,
                               u32 pitch, u32 gap) {
    if ((tex->fmt != 12 && tex->fmt != 13) || !pitch || size % pitch) {
        g_partial_fail[1]++;
        return false;
    }
    u32 tilebytes = tex->fmt == 12 ? 32 : 64;
    if (pitch % tilebytes || dstpaddr < tex->paddr) {
        g_partial_fail[2]++;
        return false;
    }
    u32 off = dstpaddr - tex->paddr;
    u32 th = size / pitch;
    for (int l = tex->minlod; l <= tex->maxlod; l++) {
        u32 lw = tex->width >> l, lh = tex->height >> l;
        u32 levelsize = lw * lh * (tex->fmt == 12 ? 4 : 8) / 8;
        if (off >= levelsize) {
            off -= levelsize;
            continue;
        }
        u32 rowbytes = lw / 8 * tilebytes;
        if (pitch + gap != rowbytes || off % tilebytes) {
            g_partial_fail[2]++;
            return false;
        }
        u32 tx = (off % rowbytes) / tilebytes, ty = off / rowbytes;
        u32 tw = pitch / tilebytes;
        if (tx + tw > lw / 8 || (ty + th) * 8 > lh) {
            g_partial_fail[2]++;
            return false;
        }
        u8* row = PTR(dstpaddr);
        glBindTexture(GL_TEXTURE_2D, tex->tex);
        gls_textures_unknown();
        if (!tex_upload_tiles(tex, l, lh, tx, ty, tw, th, row, pitch, rowbytes)) {
            g_partial_fail[2]++;
            return false;
        }
        if (tex->shadow && tex->shadow_size == tex->size) {
            u32 soff = dstpaddr - tex->paddr;
            for (u32 i = 0; i < th; i++) {
                memcpy(tex->shadow + soff + i * rowbytes, row + i * rowbytes, pitch);
            }
        }
        tex->hash = gpu_hash_texture(PTR(tex->paddr), tex->size);
        tex->needs_rehash = false;
        tex->content = XXH3_64bits(PTR(tex->paddr), tex->size);
        tex->stale = false;
        g_tex_partial++;
        return true;
    }
    return false;
}

void gpu_gl_texture_copy(GPU* gpu, u32 srcpaddr, u32 dstpaddr, u32 size,
                         u32 srcpitch, u32 srcgap, u32 dstpitch, u32 dstgap) {
    packed_depth = nullptr;

    if (!srcpitch || !dstpitch) return; // why

    auto srcfb = gpu_fbcache_find_within(gpu, srcpaddr);
    auto dsttex = gpu_texcache_find_within(gpu, dstpaddr);

    linfo("texture copy from %x to %x size=%d sp=%d sg=%d dp=%d dg=%d",
          srcpaddr, dstpaddr, size, srcpitch, srcgap, dstpitch, dstgap);

    {
        static int logged;
        if (logged < 40) {
            logged++;
            fprintf(stderr, "texcopy %x->%x size %u pitch %u/%u gap %u/%u srcfb %d dsttex %d\n",
                    srcpaddr, dstpaddr, size, srcpitch, dstpitch, srcgap, dstgap, srcfb != nullptr,
                    dsttex != nullptr);
        }
    }
    if (srcfb && dsttex) {
        // do a hardware copy

        linfo("copying from fb at %x to texture at %x", srcfb->color_paddr,
              dsttex->paddr);

        // need to handle more general cases at some point

        if (srcgap == 0 || srcgap == dstgap || srcpitch == dstpitch) {
            int yoff = srcpaddr - srcfb->color_paddr + dsttex->paddr - dstpaddr;
            yoff /= (int) (srcfb->width * srcfb->color_Bpp);

            linfo("hardware texture copy sh=%d sw=%d yof=%d dh=%d dw=%d",
                  srcfb->height, srcfb->width, yoff, dsttex->height,
                  dsttex->width);

            glBindFramebuffer(GL_READ_FRAMEBUFFER, srcfb->fbo);
            glBindTexture(GL_TEXTURE_2D, dsttex->tex);
            gls_textures_unknown();
            dsttex->etcnative = false;
            tex_shadow_drop(dsttex);
            glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 0,
                             (srcfb->height - dsttex->height - yoff) *
                                 render_scale(),
                             dsttex->width * render_scale(),
                             dsttex->height * render_scale(), 0);
        } else {
            lwarnonce("unhandled texture copy case sp=%d sg=%d dp=%d dg=%d",
                      srcpitch, srcgap, dstpitch, dstgap);
        }

        return;
    }

    if (srcfb) {
        lwarnonce("reading back fb into memory");
        // this case requires us to read the framebuffer back to ram
        // it is very slow
        return;
    }

    u8* src = PTR(srcpaddr);
    u8* dst = PTR(dstpaddr);
    u8* dst0 = dst;

    int cnt = 0;
    int curline = 0;
    if (srcpitch <= dstpitch) {
        while (cnt < size) {
            memcpy(dst, src, srcpitch);
            cnt += srcpitch;
            curline += srcpitch;
            src += srcpitch + srcgap;
            dst += srcpitch;
            if (curline >= dstpitch) {
                dst += dstgap;
                curline = 0;
            }
        }
    } else {
        while (cnt < size) {
            memcpy(dst, src, dstpitch);
            cnt += dstpitch;
            curline += dstpitch;
            dst += dstpitch + dstgap;
            src += dstpitch;
            if (curline >= srcpitch) {
                src += srcgap;
                curline = 0;
            }
        }
    }

    if (dsttex && !getenv("SPIKE_NOPARTIAL") && srcpitch == dstpitch &&
        tex_partial_update(gpu, dsttex, dstpaddr, size, dstpitch, dstgap)) {
        return;
    }
    if (!dsttex) g_partial_fail[3]++;
    else if (srcpitch != dstpitch) g_partial_fail[0]++;

    // the written span is longer than size when the destination has gaps; the tile diff
    // compares only what is marked, so mark all of it (coins from blocks drew wrong without)
    u32 written = dst - dst0;
    gpu_invalidate_range(gpu, dstpaddr, written > size ? written : size);
}

void gpu_gl_clear_fb(GPU* gpu, u32 paddr, u32 endPaddr, u32 value, u32 datasz) {
    packed_depth = nullptr;
    // some of the current gl state can affect gl clear
    // so we need to reset it
    gls_invalidate();
    glDisable(GL_SCISSOR_TEST);
    glColorMask(true, true, true, true);
    glDepthMask(true);
    glStencilMask(0xff);
    // The fill repeats its pattern through memory: a 16-bit fill of 0xffff over a D24S8 buffer is
    // depth 1.0 and stencil 0xff, not depth 0xffff (Scribblenauts Unlimited clears its depth that way,
    // and read as 0.004 nothing behind it passed the depth test: no level, no characters).
    u32 word = datasz == 2 ? (value & 0xffff) | (value & 0xffff) << 16 : datasz == 3 ? value & MASK(24) : value;
    bool foundDb = false;
    for (int i = 0; i < FB_MAX; i++) {
        if (gpu->fbs.d[i].color_paddr == paddr) {
            LRU_use(gpu->fbs, &gpu->fbs.d[i]);
            gpu->curfb = &gpu->fbs.d[i];
            gpu->curfb->dirty = true;

            float r = 0, g = 0, b = 0, a = 1;
            switch (gpu->curfb->color_fmt) {
                case 0:
                    a = (value & 0xff) / 255.f;
                    b = (value >> 8 & 0xff) / 255.f;
                    g = (value >> 16 & 0xff) / 255.f;
                    r = (value >> 24 & 0xff) / 255.f;
                    break;
                case 1:
                    b = (value & 0xff) / 255.f;
                    g = (value >> 8 & 0xff) / 255.f;
                    r = (value >> 16 & 0xff) / 255.f;
                    break;
                case 2:
                    b = (value & 0x1f) / 31.f;
                    g = (value >> 5 & 0x3f) / 63.f;
                    r = (value >> 11 & 0x1f) / 31.f;
                    break;
                case 3:
                    a = value & 1;
                    b = (value >> 1 & 0x1f) / 31.f;
                    g = (value >> 6 & 0x1f) / 31.f;
                    r = (value >> 15 & 0x1f) / 31.f;
                    break;
                case 4:
                    a = (value & 0xf) / 15.f;
                    b = (value >> 4 & 0xf) / 15.f;
                    g = (value >> 8 & 0xf) / 15.f;
                    r = (value >> 12 & 0xf) / 15.f;
                    break;
            }

            glBindFramebuffer(GL_FRAMEBUFFER, gpu->fbs.d[i].fbo);
            glClearColor(r, g, b, a);
            glClear(GL_COLOR_BUFFER_BIT);
            if (gpu->curfb->shadowMap) {
                glClearDepth(r);
                glClear(GL_DEPTH_BUFFER_BIT);
            }
            linfo("cleared color buffer at %x of fb %d with value %x", paddr, i,
                  value);
            return;
        }
        if (gpu->fbs.d[i].depth_paddr == paddr) {
            LRU_use(gpu->fbs, &gpu->fbs.d[i]);
            gpu->curfb = &gpu->fbs.d[i];
            glBindFramebuffer(GL_FRAMEBUFFER, gpu->fbs.d[i].fbo);
            switch (gpu->fbs.d[i].depth_fmt) {
                case 0: // D16
                    glClearDepth((word & 0xffff) / (double) 0xffff);
                    glClearStencil(0);
                    break;
                case 3: // D24S8
                    glClearDepth((word & MASK(24)) / (double) MASK(24));
                    glClearStencil(word >> 24);
                    break;
                default: // D24
                    glClearDepth((word & MASK(24)) / (double) MASK(24));
                    glClearStencil(0);
                    break;
            }
            glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
            linfo("cleared depth buffer at %x of fb %d with value %x", paddr, i,
                  value);
            // dont return size multiple fbs can have the same db
            foundDb = true;
        }
    }

    if (foundDb) return;

    // fallback to sw memfill if no fbs were filled

    linfo("sw memfill at %x to %x value %x datasz %d", paddr, endPaddr, value,
          datasz);

    void* cur = PTR(paddr);
    void* end = PTR(paddr) + endPaddr - paddr;
    switch (datasz) {
        case 2:
            while (cur < end) {
                *(u16*) cur = value;
                cur += 2;
            }
            break;
        case 3:
            while (cur < end) {
                *(u16*) cur = value;
                *(u8*) (cur + 2) = value >> 16;
                cur += 3;
            }
            break;
        case 4:
            while (cur < end) {
                *(u32*) cur = value;
                cur += 4;
            }
            break;
    }

    gpu_invalidate_range(gpu, paddr, endPaddr - paddr);
}

// where each pixel of an 8x8 tile sits, by row and column
static const u8 tile_order[8][8] = {
    {0, 1, 4, 5, 16, 17, 20, 21},     {2, 3, 6, 7, 18, 19, 22, 23},
    {8, 9, 12, 13, 24, 25, 28, 29},   {10, 11, 14, 15, 26, 27, 30, 31},
    {32, 33, 36, 37, 48, 49, 52, 53}, {34, 35, 38, 39, 50, 51, 54, 55},
    {40, 41, 44, 45, 56, 57, 60, 61}, {42, 43, 46, 47, 58, 59, 62, 63},
};

#define LOAD_TEX(t, glfmt, gltype)                                             \
    ({                                                                         \
        t* data = rawdata;                                                     \
                                                                               \
        t pixels[w * h];                                                       \
                                                                               \
        for (int ty = 0; ty < h / 8; ty++) {                                   \
            for (int tx = 0; tx < w / 8; tx++) {                               \
                t* tile = data + (ty * (w / 8) + tx) * 64;                     \
                for (int py = 0; py < 8; py++) {                               \
                    t* row = pixels + (h - 1 - (ty * 8 + py)) * w + tx * 8;    \
                    const u8* order = tile_order[py];                          \
                    for (int px = 0; px < 8; px++) row[px] = tile[order[px]];  \
                }                                                              \
            }                                                                  \
        }                                                                      \
                                                                               \
        glTexImage2D(GL_TEXTURE_2D, level, glfmt, w, h, 0, glfmt, gltype,      \
                     pixels);                                                  \
    })

static void* expand_nibbles(u8* src, u32 count, u8* dst) {
    for (int i = 0; i < count; i++) {
        u8 b = src[i / 2];
        if (i & 1) b >>= 4;
        else b &= 0xf;
        b *= 0x11;
        dst[i] = b;
    }
    return dst;
}

typedef struct {
    u8 d[3];
} u24;

static const GLint texswizzle_default[4] = {GL_RED, GL_GREEN, GL_BLUE,
                                            GL_ALPHA};
static const GLint texswizzle_bgr[4] = {GL_BLUE, GL_GREEN, GL_RED, GL_ALPHA};
static const GLint texswizzle_lum_alpha[4] = {GL_GREEN, GL_GREEN, GL_GREEN,
                                              GL_RED};
static const GLint texswizzle_luminance[4] = {GL_RED, GL_RED, GL_RED, GL_ONE};
static const GLint texswizzle_alpha[4] = {GL_ZERO, GL_ZERO, GL_ZERO, GL_RED};
static const GLint texswizzle_d24s8[4] = {GL_RED, GL_ALPHA, GL_BLUE, GL_GREEN};

[[maybe_unused]] static const GLint texswizzle_dbg_red[4] = {GL_ONE, GL_ZERO,
                                                             GL_ZERO, GL_ALPHA};
[[maybe_unused]] static const GLint texswizzle_dbg_green[4] = {
    GL_ZERO, GL_ONE, GL_ZERO, GL_ALPHA};
[[maybe_unused]] static const GLint texswizzle_dbg_blue[4] = {GL_ZERO, GL_ZERO,
                                                              GL_ONE, GL_ALPHA};
[[maybe_unused]] static const GLint texswizzle_zero[4] = {GL_ZERO, GL_ZERO,
                                                          GL_ZERO, GL_ZERO};

static const int texfmtbpp[16] = {
    32, 24, 16, 16, 16, 16, 16, 8, 8, 8, 4, 4, 4, 8, 0, 0,
};
static const GLint* texfmtswizzle[16] = {
    texswizzle_default,   texswizzle_bgr,       texswizzle_default,
    texswizzle_default,   texswizzle_default,   texswizzle_lum_alpha,
    texswizzle_default,   texswizzle_luminance, texswizzle_alpha,
    texswizzle_lum_alpha, texswizzle_luminance, texswizzle_alpha,
    texswizzle_default,   texswizzle_default,   texswizzle_default,
    texswizzle_default,
};
static const GLenum texminfilter[4] = {
    GL_NEAREST_MIPMAP_NEAREST, GL_LINEAR_MIPMAP_NEAREST,
    GL_NEAREST_MIPMAP_LINEAR, GL_LINEAR_MIPMAP_LINEAR};
static const GLenum texmagfilter[2] = {GL_NEAREST, GL_LINEAR};

static const GLenum proctexfilter[8] = {
    GL_NEAREST,
    GL_LINEAR,
    GL_NEAREST_MIPMAP_NEAREST,
    GL_LINEAR_MIPMAP_NEAREST,
    GL_NEAREST_MIPMAP_LINEAR,
    GL_LINEAR_MIPMAP_LINEAR,
    GL_NEAREST,
    GL_NEAREST,
};

static const GLenum texwrap[4] = {
    GL_CLAMP_TO_EDGE,
    GL_CLAMP_TO_BORDER,
    GL_REPEAT,
    GL_MIRRORED_REPEAT,
};

static const GLenum blend_eq[8] = {
    GL_FUNC_ADD, GL_FUNC_SUBTRACT, GL_FUNC_REVERSE_SUBTRACT,
    GL_MIN,      GL_MAX,           GL_FUNC_ADD,
    GL_FUNC_ADD, GL_FUNC_ADD,
};
static const GLenum blend_func[16] = {
    GL_ZERO,
    GL_ONE,
    GL_SRC_COLOR,
    GL_ONE_MINUS_SRC_COLOR,
    GL_DST_COLOR,
    GL_ONE_MINUS_DST_COLOR,
    GL_SRC_ALPHA,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_DST_ALPHA,
    GL_ONE_MINUS_DST_ALPHA,
    GL_CONSTANT_COLOR,
    GL_ONE_MINUS_CONSTANT_COLOR,
    GL_CONSTANT_ALPHA,
    GL_ONE_MINUS_CONSTANT_ALPHA,
    GL_SRC_ALPHA_SATURATE,
    GL_ZERO,
};
static const GLenum logic_ops[16] = {
    GL_CLEAR,         GL_AND,  GL_AND_REVERSE, GL_COPY,         GL_SET,
    GL_COPY_INVERTED, GL_NOOP, GL_INVERT,      GL_NAND,         GL_OR,
    GL_NOR,           GL_XOR,  GL_EQUIV,       GL_AND_INVERTED, GL_OR_REVERSE,
    GL_OR_INVERTED,
};
static const GLenum compare_func[8] = {
    GL_NEVER, GL_ALWAYS, GL_EQUAL,   GL_NOTEQUAL,
    GL_LESS,  GL_LEQUAL, GL_GREATER, GL_GEQUAL,
};
static const GLenum stencil_op[8] = {
    GL_KEEP, GL_ZERO,   GL_REPLACE,   GL_INCR,
    GL_DECR, GL_INVERT, GL_INCR_WRAP, GL_DECR_WRAP,
};

#define TEXSIZE(w, h, fmt, level)                                              \
    (((w) >> (level)) * ((h) >> (level)) * texfmtbpp[fmt] / 8)

// including all mip levels
static inline u32 texsize_total(TexUnitRegs* regs, u32 fmt) {
    u32 size = 0;
    for (int i = regs->lod.min; i <= regs->lod.max; i++) {
        size += TEXSIZE(regs->width, regs->height, fmt, i);
    }
    return size;
}


void load_tex_image(void* rawdata, int w, int h, int level, int fmt) {
    w >>= level;
    h >>= level;
    switch (fmt) {
        case 0: // rgba8888
            LOAD_TEX(u32, GL_RGBA, GL_UNSIGNED_INT_8_8_8_8);
            break;
        case 1: // rgb888
            LOAD_TEX(u24, GL_RGB, GL_UNSIGNED_BYTE);
            break;
        case 2: // rgba5551
            LOAD_TEX(u16, GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1);
            break;
        case 3: // rgb565
            LOAD_TEX(u16, GL_RGB, GL_UNSIGNED_SHORT_5_6_5);
            break;
        case 4: // rgba4444
            LOAD_TEX(u16, GL_RGBA, GL_UNSIGNED_SHORT_4_4_4_4);
            break;
        case 5: // ia88
            LOAD_TEX(u16, GL_RG, GL_UNSIGNED_BYTE);
            break;
        case 6: // hilo8 (rg88)
            LOAD_TEX(u16, GL_RG, GL_UNSIGNED_BYTE);
            break;
        case 7: // i8
            LOAD_TEX(u8, GL_RED, GL_UNSIGNED_BYTE);
            break;
        case 8: // a8
            LOAD_TEX(u8, GL_RED, GL_UNSIGNED_BYTE);
            break;
        case 9: { // ia44
            u8 dec[2 * w * h];
            rawdata = expand_nibbles(rawdata, 2 * w * h, dec);
            LOAD_TEX(u16, GL_RG, GL_UNSIGNED_BYTE);
            break;
        }
        case 10: { // i4
            u8 dec[w * h];
            rawdata = expand_nibbles(rawdata, w * h, dec);
            LOAD_TEX(u8, GL_RED, GL_UNSIGNED_BYTE);
            break;
        }
        case 11: { // a4
            u8 dec[w * h];
            rawdata = expand_nibbles(rawdata, w * h, dec);
            LOAD_TEX(u8, GL_RED, GL_UNSIGNED_BYTE);
            break;
        }
        case 12: { // etc1
            if (g_etc_this_tex) {
                u64* blocks = malloc(w * h / 2);
                int clamped = 0;
                etc1_to_gpu(w, h, rawdata, 1, blocks, &clamped);
                g_etc_clamped += clamped;
                g_etc_blocks += w * h / 16;
                glCompressedTexImage2D(GL_TEXTURE_2D, level, GL_COMPRESSED_RGB8_ETC2, w, h, 0,
                                       w * h / 2, blocks);
                free(blocks);
                break;
            }
            u8 dec[h * w * 3];
            etc1_decompress_texture(w, h, rawdata, (void*) dec);
            glTexImage2D(GL_TEXTURE_2D, level, GL_RGBA, w, h, 0, GL_RGB,
                         GL_UNSIGNED_BYTE, dec);
            break;
        }
        case 13: { // etc1a4
            u8 dec[h * w * 4];
            etc1a4_decompress_texture(w, h, rawdata, (void*) dec);
            glTexImage2D(GL_TEXTURE_2D, level, GL_RGBA, w, h, 0, GL_RGBA,
                         GL_UNSIGNED_BYTE, dec);
            break;
        }
        default:
            lerror("unknown texture format %d", fmt);
    }
}

int g_tex_creates, g_tex_partial, g_draws, g_tex_same, g_tex_changed, g_tex_again, g_draws_lit;
// spike: where texture time goes, printed at exit
struct { int n; u64 pixels, ns, ns_sync, ns_max; } g_texstat[16];
void gpu_gl_print_texstat() {
    extern int g_etc_clamped, g_etc_blocks, g_etc_refused;
    fprintf(stderr, "spike etc blocks %d clamped %d refused %d\n", g_etc_blocks, g_etc_clamped,
            g_etc_refused);
    spike_logf("spike stale textures: same %d changed %d of which seen before %d\n", g_tex_same,
               g_tex_changed, g_tex_again);
    spike_logf("spike tex diffs %d tiles %d ms %.0f gave up %d; copies not partial: pitch %d "
               "format %d geometry %d no texture %d; shadows %.1f MB\n",
               g_tex_diffs_all, g_tex_difftiles_all, g_ns_texdiff_all / 1e6, g_tex_difffull,
               g_partial_fail[0], g_partial_fail[1], g_partial_fail[2], g_partial_fail[3],
               g_shadow_bytes / 1048576.0);
    for (int i = 0; i < 16; i++) {
        if (!g_texstat[i].n) continue;
        spike_logf("spike tex fmt %d: n %d pixels %llu ms %.0f sync %.0f max %.1f\n", i,
                g_texstat[i].n, (unsigned long long) g_texstat[i].pixels, g_texstat[i].ns / 1e6,
                g_texstat[i].ns_sync / 1e6, g_texstat[i].ns_max / 1e6);
    }
}

static void create_texture_real(GPU* gpu, TexInfo* tex, TexUnitRegs* regs);
static void create_texture(GPU* gpu, TexInfo* tex, TexUnitRegs* regs) {
    g_tex_creates++;
    static int syncstat = -1;
    if (syncstat < 0) syncstat = getenv("SPIKE_TEXSYNC") != nullptr;
    u64 t0 = diag_now();
    if (syncstat) {
        glGetError();
        g_texstat[tex->fmt & 15].ns_sync += diag_now() - t0;
    }
    create_texture_real(gpu, tex, regs);
    tex_shadow_refresh(gpu, tex);
    u64 dt = diag_now() - t0;
    g_ns_textures += dt;
    static int texlog = -1;
    if (texlog < 0) texlog = getenv("SPIKE_TEXLOG") != nullptr;
    if (texlog) {
        static const char* why[] = {"new", "stale", "rehash", "diff-gave-up"};
        spike_logf("tex create %08x fmt %d %dx%d lod %d-%d %s %.1f ms\n", tex->paddr, tex->fmt,
                   tex->width, tex->height, tex->minlod, tex->maxlod, why[g_create_reason & 3],
                   dt / 1e6);
    }
    g_create_reason = 0;
    typeof(&g_texstat[0]) st = &g_texstat[tex->fmt & 15];
    st->n++;
    st->pixels += tex->width * tex->height;
    st->ns += dt;
    if (dt > st->ns_max) st->ns_max = dt;
}
static void create_texture_real(GPU* gpu, TexInfo* tex, TexUnitRegs* regs) {
    linfo("creating texture from %x with dims %dx%d and fmt=%d", tex->paddr,
          tex->width, tex->height, tex->fmt);

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, regs->lod.max);

    glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA,
                     texfmtswizzle[tex->fmt]);

    // mipmap images are stored adjacent in memory and each image is
    // half the width and height of the previous one
    void* rawdata = PTR(tex->paddr);

    // all levels one way or the other
    g_etc_this_tex = false;
    if (tex->fmt == 12 && g_native_etc) {
        g_etc_this_tex = true;
        void* p = rawdata;
        for (int l = regs->lod.min; l <= regs->lod.max && g_etc_this_tex; l++) {
            u32 blocks = (tex->width >> l) * (tex->height >> l) / 16;
            u64* b = p;
            for (u32 i = 0; i < blocks; i++) {
                if (!etc1_block_is_plain(b[i])) {
                    g_etc_this_tex = false;
                    g_etc_refused++;
                    break;
                }
            }
            p += TEXSIZE(tex->width, tex->height, tex->fmt, l);
        }
    }
    tex->etcnative = g_etc_this_tex;

    for (int l = regs->lod.min; l <= regs->lod.max; l++) {
        load_tex_image(rawdata, tex->width, tex->height, l, tex->fmt);
        rawdata += TEXSIZE(tex->width, tex->height, tex->fmt, l);
    }

    // the driver is asked once whether it takes these at all
    static bool etc_checked;
    if (tex->etcnative && !etc_checked) {
        etc_checked = true;
        GLenum err = glGetError();
        if (err != GL_NO_ERROR) {
            fprintf(stderr, "spike native etc refused: %x\n", err);
            g_native_etc = false;
            tex->etcnative = false;
            g_etc_this_tex = false;
            rawdata = PTR(tex->paddr);
            for (int l = regs->lod.min; l <= regs->lod.max; l++) {
                load_tex_image(rawdata, tex->width, tex->height, l, tex->fmt);
                rawdata += TEXSIZE(tex->width, tex->height, tex->fmt, l);
            }
        }
    }
}


// ---- spike: GL state cache for the draw path ----
// Every GL call is marshalled to Mesa's driver thread and unmarshalled there, about 40 a
// draw, most of them setting what is already set. The draw path goes through these setters,
// which skip a call when the value is the one last sent. Anything else that touches the same
// state on this context invalidates the cache (frame start, transfers, clears, uploads).
#define GLS_CAPS 8
static const GLenum gls_capv[GLS_CAPS] = {GL_CULL_FACE,    GL_SCISSOR_TEST, GL_DEPTH_TEST,
                                          GL_BLEND,        GL_COLOR_LOGIC_OP, GL_STENCIL_TEST,
                                          GL_POLYGON_OFFSET_FILL, GL_DITHER};
static struct {
    u8 cap[GLS_CAPS]; // 0 off, 1 on, 2 unknown
    bool cull_k, vp_k, sc_k, cmask_k, dmask_k, dfunc_k, blendf_k, blende_k, blendc_k, logic_k,
        sfunc_k, sop_k, smask_k, vao_k, abuf_k, ebuf_k, active_k;
    GLenum cull, dfunc, logic, bsrc_rgb, bdst_rgb, bsrc_a, bdst_a, beq_rgb, beq_a, sfunc, sop[3];
    GLint vp[4], sc[4], sref;
    GLuint smaskv, swmask, vao, abuf, ebuf;
    GLboolean cmask[4], dmask;
    float bcol[4];
    int active;
    struct { GLenum target; GLuint name; bool k; } unit[8];
    struct { GLint size; GLenum type; GLsizei stride; const void* ptr; GLuint buf; bool k; u8 en; } attr[16];
    struct { GLuint buf; GLintptr off; GLsizeiptr size; bool k; } ubo[4];
    bool on;
} g_gls;
int g_gls_skipped, g_gls_calls;

static void vab_invalidate(void);
static void gls_invalidate(void) {
    memset(&g_gls, 0, sizeof g_gls);
    vab_invalidate();
    for (int i = 0; i < GLS_CAPS; i++) g_gls.cap[i] = 2;
    for (int i = 0; i < 16; i++) g_gls.attr[i].en = 2;
    static int on = -1;
    if (on < 0) on = !getenv("SPIKE_NOGLCACHE");
    g_gls.on = on;
}
static void gls_textures_unknown(void) {
    for (int i = 0; i < 8; i++) g_gls.unit[i].k = false;
    g_gls.active_k = false;
}
static inline int gls_capi(GLenum cap) {
    for (int i = 0; i < GLS_CAPS; i++) if (gls_capv[i] == cap) return i;
    return -1;
}
static inline void gls_Enable(GLenum cap) {
    int i = gls_capi(cap);
    g_gls_calls++;
    if (g_gls.on && i >= 0 && g_gls.cap[i] == 1) { g_gls_skipped++; return; }
    glEnable(cap);
    if (i >= 0) g_gls.cap[i] = 1;
}
static inline void gls_Disable(GLenum cap) {
    int i = gls_capi(cap);
    g_gls_calls++;
    if (g_gls.on && i >= 0 && g_gls.cap[i] == 0) { g_gls_skipped++; return; }
    glDisable(cap);
    if (i >= 0) g_gls.cap[i] = 0;
}
#define GLS_SET1(name, field, kfield, call)                                            \
    g_gls_calls++;                                                                      \
    if (g_gls.on && g_gls.kfield && g_gls.field == (name)) { g_gls_skipped++; return; } \
    call;                                                                               \
    g_gls.field = (name);                                                               \
    g_gls.kfield = true;
static inline void gls_CullFace(GLenum m) { GLS_SET1(m, cull, cull_k, glCullFace(m)) }
static inline void gls_DepthFunc(GLenum f) { GLS_SET1(f, dfunc, dfunc_k, glDepthFunc(f)) }
static inline void gls_LogicOp(GLenum f) { GLS_SET1(f, logic, logic_k, glLogicOp(f)) }
static inline void gls_DepthMask(GLboolean b) { GLS_SET1(b, dmask, dmask_k, glDepthMask(b)) }
static inline void gls_StencilMask(GLuint m) { GLS_SET1(m, swmask, smask_k, glStencilMask(m)) }
static inline void gls_BindVertexArray(GLuint v) {
    g_gls_calls++;
    if (g_gls.on && g_gls.vao_k && g_gls.vao == v) { g_gls_skipped++; return; }
    glBindVertexArray(v);
    g_gls.vao = v;
    g_gls.vao_k = true;
    // the element buffer binding and the attribute arrays belong to the vertex array object
    g_gls.ebuf_k = false;
    for (int i = 0; i < 16; i++) { g_gls.attr[i].k = false; g_gls.attr[i].en = 2; }
    vab_invalidate();
}
static inline void gls_Viewport(GLint x, GLint y, GLint w, GLint h) {
    GLint v[4] = {x, y, w, h};
    g_gls_calls++;
    if (g_gls.on && g_gls.vp_k && !memcmp(v, g_gls.vp, sizeof v)) { g_gls_skipped++; return; }
    glViewport(x, y, w, h);
    memcpy(g_gls.vp, v, sizeof v);
    g_gls.vp_k = true;
}
static inline void gls_Scissor(GLint x, GLint y, GLint w, GLint h) {
    GLint v[4] = {x, y, w, h};
    g_gls_calls++;
    if (g_gls.on && g_gls.sc_k && !memcmp(v, g_gls.sc, sizeof v)) { g_gls_skipped++; return; }
    glScissor(x, y, w, h);
    memcpy(g_gls.sc, v, sizeof v);
    g_gls.sc_k = true;
}
static inline void gls_ColorMask(GLboolean r, GLboolean g, GLboolean b, GLboolean a) {
    GLboolean v[4] = {r, g, b, a};
    g_gls_calls++;
    if (g_gls.on && g_gls.cmask_k && !memcmp(v, g_gls.cmask, sizeof v)) { g_gls_skipped++; return; }
    glColorMask(r, g, b, a);
    memcpy(g_gls.cmask, v, sizeof v);
    g_gls.cmask_k = true;
}
static inline void gls_BlendFuncSeparate(GLenum a, GLenum b, GLenum c, GLenum d) {
    g_gls_calls++;
    if (g_gls.on && g_gls.blendf_k && g_gls.bsrc_rgb == a && g_gls.bdst_rgb == b && g_gls.bsrc_a == c &&
        g_gls.bdst_a == d) { g_gls_skipped++; return; }
    glBlendFuncSeparate(a, b, c, d);
    g_gls.bsrc_rgb = a; g_gls.bdst_rgb = b; g_gls.bsrc_a = c; g_gls.bdst_a = d;
    g_gls.blendf_k = true;
}
static inline void gls_BlendEquationSeparate(GLenum a, GLenum b) {
    g_gls_calls++;
    if (g_gls.on && g_gls.blende_k && g_gls.beq_rgb == a && g_gls.beq_a == b) { g_gls_skipped++; return; }
    glBlendEquationSeparate(a, b);
    g_gls.beq_rgb = a; g_gls.beq_a = b;
    g_gls.blende_k = true;
}
static inline void gls_BlendColor(float r, float g, float b, float a) {
    float v[4] = {r, g, b, a};
    g_gls_calls++;
    if (g_gls.on && g_gls.blendc_k && !memcmp(v, g_gls.bcol, sizeof v)) { g_gls_skipped++; return; }
    glBlendColor(r, g, b, a);
    memcpy(g_gls.bcol, v, sizeof v);
    g_gls.blendc_k = true;
}
static inline void gls_StencilFunc(GLenum f, GLint ref, GLuint mask) {
    g_gls_calls++;
    if (g_gls.on && g_gls.sfunc_k && g_gls.sfunc == f && g_gls.sref == ref && g_gls.smaskv == mask) { g_gls_skipped++; return; }
    glStencilFunc(f, ref, mask);
    g_gls.sfunc = f; g_gls.sref = ref; g_gls.smaskv = mask;
    g_gls.sfunc_k = true;
}
static inline void gls_StencilOp(GLenum a, GLenum b, GLenum c) {
    g_gls_calls++;
    if (g_gls.on && g_gls.sop_k && g_gls.sop[0] == a && g_gls.sop[1] == b && g_gls.sop[2] == c) { g_gls_skipped++; return; }
    glStencilOp(a, b, c);
    g_gls.sop[0] = a; g_gls.sop[1] = b; g_gls.sop[2] = c;
    g_gls.sop_k = true;
}
static inline void gls_ActiveTexture(GLenum u) {
    int i = u - GL_TEXTURE0;
    g_gls_calls++;
    if (g_gls.on && g_gls.active_k && g_gls.active == i) { g_gls_skipped++; return; }
    glActiveTexture(u);
    g_gls.active = i;
    g_gls.active_k = true;
}
static inline void gls_BindTexture(GLenum target, GLuint name) {
    int i = g_gls.active_k ? g_gls.active : -1;
    g_gls_calls++;
    if (g_gls.on && i >= 0 && i < 8 && g_gls.unit[i].k && g_gls.unit[i].target == target &&
        g_gls.unit[i].name == name) { g_gls_skipped++; return; }
    glBindTexture(target, name);
    if (i >= 0 && i < 8) {
        g_gls.unit[i].target = target;
        g_gls.unit[i].name = name;
        g_gls.unit[i].k = true;
    }
}
static inline void gls_BindBuffer(GLenum target, GLuint b) {
    if (target == GL_ARRAY_BUFFER) { GLS_SET1(b, abuf, abuf_k, glBindBuffer(target, b)) }
    else if (target == GL_ELEMENT_ARRAY_BUFFER) { GLS_SET1(b, ebuf, ebuf_k, glBindBuffer(target, b)) }
    else glBindBuffer(target, b);
}
static inline void gls_BindBufferRange(GLenum target, GLuint idx, GLuint b, GLintptr off, GLsizeiptr size) {
    g_gls_calls++;
    if (target == GL_UNIFORM_BUFFER && idx < 4) {
        if (g_gls.on && g_gls.ubo[idx].k && g_gls.ubo[idx].buf == b && g_gls.ubo[idx].off == off &&
            g_gls.ubo[idx].size == size) { g_gls_skipped++; return; }
        g_gls.ubo[idx].buf = b; g_gls.ubo[idx].off = off; g_gls.ubo[idx].size = size;
        g_gls.ubo[idx].k = true;
    }
    glBindBufferRange(target, idx, b, off, size);
}
static inline void gls_EnableVertexAttribArray(GLuint a) {
    g_gls_calls++;
    if (g_gls.on && a < 16 && g_gls.attr[a].en == 1) { g_gls_skipped++; return; }
    glEnableVertexAttribArray(a);
    if (a < 16) g_gls.attr[a].en = 1;
}
static inline void gls_DisableVertexAttribArray(GLuint a) {
    g_gls_calls++;
    if (g_gls.on && a < 16 && g_gls.attr[a].en == 0) { g_gls_skipped++; return; }
    glDisableVertexAttribArray(a);
    if (a < 16) g_gls.attr[a].en = 0;
}
static inline void gls_VertexAttribPointer(GLuint a, GLint size, GLenum type, GLboolean norm, GLsizei stride, const void* ptr) {
    g_gls_calls++;
    GLuint buf = g_gls.abuf_k ? g_gls.abuf : 0xffffffffu;
    if (g_gls.on && a < 16 && g_gls.attr[a].k && g_gls.attr[a].size == size && g_gls.attr[a].type == type &&
        g_gls.attr[a].stride == stride && g_gls.attr[a].ptr == ptr && g_gls.attr[a].buf == buf) { g_gls_skipped++; return; }
    glVertexAttribPointer(a, size, type, norm, stride, ptr);
    if (a < 16) {
        g_gls.attr[a].size = size; g_gls.attr[a].type = type; g_gls.attr[a].stride = stride;
        g_gls.attr[a].ptr = ptr; g_gls.attr[a].buf = buf; g_gls.attr[a].k = true;
    }
}
// ---- end of the state cache ----

// A D24S8 reinterpretation places stencil in red. Only use the compact
// pass if every texture operand (including aliases) selects red.
static bool stencil_inputs_only(GPU* gpu) {
    if (!gpu->regs.lighting.disable) return false;
    auto t = &gpu->regs.tex;
    TexEnvRegs* stages[] = {&t->tev0, &t->tev1, &t->tev2, &t->tev3, &t->tev4, &t->tev5};
    for (int i = 0; i < 6; i++) {
        auto e = stages[i];
        int src[] = {e->source.rgb0, e->source.rgb1, e->source.rgb2,
                     e->source.a0, e->source.a1, e->source.a2};
        int op[] = {e->operand.rgb0, e->operand.rgb1, e->operand.rgb2,
                    e->operand.a0, e->operand.a1, e->operand.a2};
        for (int j = 0; j < 6; j++)
            if (src[j] >= TEVSRC_TEX0 && src[j] <= TEVSRC_TEX2 &&
                (op[j] & ~1) != (j < 3 ? 4 : 2)) return false;
    }
    return true;
}

// D24S8 read as RGBA8. Avoid a synchronous depth download and re-upload.
// Keep these GL objects outside the serialized GPU state.
static bool pack_depth(GPU* gpu, FBInfo* fb, TexInfo* tex, int id, bool compact) {
    // Only handle a full surface. Leave partial and differently sized reads on
    // the PBO path.
    if (!g_gls.vp_k || fb->width != tex->width || fb->height != tex->height)
        return false;
    if (!depth_pack.tried) {
        depth_pack.tried = true;
        if (getenv("SPIKE_PBO_DEPTH") ||
            !SDL_GL_ExtensionSupported("GL_ARB_stencil_texturing"))
            return false;
        char* vs = "#version 330 core\n"
                   "void main(){gl_Position=vec4((gl_VertexID==1)?3.0:-1.0,"
                   "(gl_VertexID==2)?3.0:-1.0,0,1);}";
        // Mirror the PBO's little-endian byte order [stencil, low, mid, high].
        // Sample the two aspects separately, then apply the same texture
        // swizzle.
        char* fs[] = {
            "#version 330 core\nuniform sampler2D src; out vec4 c;"
            "void main(){float z=texelFetch(src,ivec2(gl_FragCoord.xy),0).r;"
            "uint d=uint(roundEven(z*16777215.0));"
            "c=vec4(0u,d&255u,(d>>8u)&255u,d>>16u)/255.0;}",
            "#version 330 core\nuniform usampler2D src; out vec4 c;"
            "void "
            "main(){c=vec4(float(texelFetch(src,ivec2(gl_FragCoord.xy),0).r)/"
            "255.0);}"};
        for (int i = 0; i < 2; i++) {
            GLuint p = depth_pack.prog[i] = glCreateProgram();
            GLuint v = compile_shader(GL_VERTEX_SHADER, vs),
                   f = compile_shader(GL_FRAGMENT_SHADER, fs[i]);
            glAttachShader(p, v);
            glAttachShader(p, f);
            glLinkProgram(p);
            glDeleteShader(v);
            glDeleteShader(f);
            GLint linked;
            glGetProgramiv(p, GL_LINK_STATUS, &linked);
            if (!linked) return false;
            depth_pack.src[i] = glGetUniformLocation(p, "src");
        }
        glGenSamplers(1, &depth_pack.nearest);
        glSamplerParameteri(depth_pack.nearest, GL_TEXTURE_MIN_FILTER,
                            GL_NEAREST);
        glSamplerParameteri(depth_pack.nearest, GL_TEXTURE_MAG_FILTER,
                            GL_NEAREST);
        glGenFramebuffers(1, &depth_pack.fbo);
        fprintf(stderr, "D24GPU enabled\n");
    }
    if (!depth_pack.fbo) return false;
    int w = fb->width * render_scale(), h = fb->height * render_scale();
    glTexImage2D(GL_TEXTURE_2D, 0, compact ? GL_R8 : GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE,
                 nullptr);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, depth_pack.fbo);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, tex->tex, 0);
    if (glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) !=
        GL_FRAMEBUFFER_COMPLETE) {
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, gpu->curfb->fbo);
        return false;
    }
    GLint vp[4];
    memcpy(vp, g_gls.vp, sizeof vp);
    bool cull = g_gls.cap[gls_capi(GL_CULL_FACE)] == 1,
         scissor = g_gls.cap[gls_capi(GL_SCISSOR_TEST)] == 1;
    gls_Disable(GL_CULL_FACE);
    gls_Disable(GL_SCISSOR_TEST);
    gls_Disable(GL_DEPTH_TEST);
    gls_Disable(GL_STENCIL_TEST);
    gls_Disable(GL_BLEND);
    gls_Disable(GL_COLOR_LOGIC_OP);
    gls_Viewport(0, 0, w, h);
    gls_BindVertexArray(gpu->gl.main_vao);
    gls_BindTexture(GL_TEXTURE_2D, fb->depth_tex);
    glBindSampler(id, depth_pack.nearest);
    for (int i = compact ? 1 : 0; i < 2; i++) {
        if (i)
            glTexParameteri(GL_TEXTURE_2D, GL_DEPTH_STENCIL_TEXTURE_MODE,
                            GL_STENCIL_INDEX);
        // Fill every channel in the first pass. The stencil pass replaces red.
        gls_ColorMask(true, compact || !i, compact || !i, compact || !i);
        glUseProgram(depth_pack.prog[i]);
        glUniform1i(depth_pack.src[i], id);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
    glTexParameteri(GL_TEXTURE_2D, GL_DEPTH_STENCIL_TEXTURE_MODE,
                    GL_DEPTH_COMPONENT);
    glBindSampler(id, 0);
    gls_BindTexture(GL_TEXTURE_2D, tex->tex);
    glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA, texswizzle_d24s8);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, gpu->curfb->fbo);
    gls_Viewport(vp[0], vp[1], vp[2], vp[3]);
    if (cull) gls_Enable(GL_CULL_FACE);
    if (scissor) gls_Enable(GL_SCISSOR_TEST);
    // The rest of the draw state is set after load_texture.
    prog_unbind();
    return true;
}

static void load_texture(GPU* gpu, FragConfig* fcfg, int id, TexUnitRegs* regs,
                         u32 fmt) {
    // make sure we are binding to the correct texture
    gls_ActiveTexture(GL_TEXTURE0 + id);

    // since null is empty for the caches we need to handle
    // null address before searching any cache
    if (regs->addr == 0) {
        lwarnonce("null texture");
        gls_BindTexture(GL_TEXTURE_2D, gpu->gl.blanktex);
        return;
    }

    u32 texsize = texsize_total(regs, fmt);
    // a texture rebuilt from guest memory below has lost what a framebuffer drew into it
    int creates_before = g_tex_creates;

    // spike: the cache is a list searched from the front, 256 entries long, and every draw looks
    // its textures up (a twelfth of this thread in Mario Kart 7): a hint by address first
    static u16 hint[4096];
    u64 key = regs->addr << 3;
    u32 h = (u32) (key >> 3) * 2654435761u >> 20;
    TexInfo* tex;
    if (hint[h] && gpu->textures.d[hint[h] - 1].key == key) {
        tex = &gpu->textures.d[hint[h] - 1];
        LRU_use(gpu->textures, tex);
    } else {
        tex = LRU_load(gpu->textures, key);
        hint[h] = tex - gpu->textures.d + 1;
    }
    gls_BindTexture(GL_TEXTURE_2D, tex->tex);

    // textures that are partially out of bounds can still be used with rtt ..?
    if (is_valid_physmem(regs->addr << 3) &&
        is_valid_physmem((regs->addr << 3) + texsize - 1)) {
        // if the attributes are different we obviously need to recreate the
        // texture
        // if they are the same we check if the hash needs to be updated
        // and if it does we get the hash and check if that is equal and
        // recreate when it is not
        // Fewer mip levels than are built is no new texture, only a narrower sampler range below:
        // 3D Land binds the same textures both ways, many times a frame.
        if (tex->paddr != (regs->addr << 3) || tex->width != regs->width ||
            tex->height != regs->height || tex->fmt != fmt ||
            tex->minlod != regs->lod.min || tex->maxlod < regs->lod.max) {
            tex->paddr = regs->addr << 3;
            tex->width = regs->width;
            tex->height = regs->height;
            tex->fmt = fmt;
            tex->minlod = regs->lod.min;
            tex->maxlod = regs->lod.max;
            tex->size = texsize;
            tex->sampler_valid = false;

            void* data = PTR(tex->paddr);
            tex->hash = gpu_hash_texture(data, tex->size);
            tex->needs_rehash = false;
            tex->stale = false;
            tex->content = XXH3_64bits(data, tex->size);

            g_tex_new++;
            g_create_reason = 0;
            create_texture(gpu, tex, regs);
        } else if (tex->stale) {
            tex->stale = false;
            u32 lo = tex->dirty_lo, hi = tex->dirty_hi;
            tex->dirty_lo = tex->dirty_hi = 0;
            // the game also writes textures with no flush at all (coins from blocks in NSMB2), and
            // HashTextures is off, so once a frame the whole texture is compared, not just the range
            if (tex->shadow && tex->checked_frame != g_tex_frame) {
                tex->checked_frame = g_tex_frame;
                lo = 0;
                hi = tex->size;
            }
            int r = tex_diff_update(gpu, tex, lo, hi);
            if (r > 0) {
                g_tex_diffs++;
                g_tex_difftiles += r;
                g_tex_changed++;
                tex->content = XXH3_64bits(PTR(tex->paddr), tex->size);
                tex->hash = gpu_hash_texture(PTR(tex->paddr), tex->size);
                tex->needs_rehash = false;
            } else if (r == 0) {
                g_tex_same++;
            } else {
                u64 content = XXH3_64bits(PTR(tex->paddr), tex->size);
                if (content == tex->content) {
                    g_tex_same++;
                } else {
                    tex->content = content;
                    tex->hash = gpu_hash_texture(PTR(tex->paddr), tex->size);
                    tex->needs_rehash = false;
                    g_tex_changed++;
                    // has this picture been here before?
                    static u64 seen[1 << 14];
                    u32 at = content % (1 << 14);
                    if (seen[at] == content) g_tex_again++;
                    seen[at] = content;
                    if (tex->shadow) g_tex_difffull++;
                    g_tex_stalefull++;
                    g_create_reason = tex->shadow ? 3 : 1;
                    create_texture(gpu, tex, regs);
                }
            }
        } else if (tex->needs_rehash) {
            void* data = PTR(tex->paddr);
            u64 hash = gpu_hash_texture(data, tex->size);
            tex->needs_rehash = false;
            if (hash != tex->hash) {
                tex->hash = hash;
                int r = tex_diff_update(gpu, tex, 0, tex->size);
                if (r >= 0) {
                    if (r > 0) {
                        g_tex_diffs++;
                        g_tex_difftiles += r;
                        tex->content = XXH3_64bits(data, tex->size);
                    }
                } else {
                    g_tex_rehashfull++;
                    g_create_reason = 2;
                    create_texture(gpu, tex, regs);
                }
            }
        }
    } else {
        // just add this to the cache but dont actually send it image data ig
        // we only care because you can still rtt to this .......
        lwarnonce("out of bounds texture");
        tex->paddr = regs->addr << 3;
        tex->width = regs->width;
        tex->height = regs->height;
        tex->fmt = fmt;
        tex->minlod = regs->lod.min;
        tex->maxlod = regs->lod.max;
        tex->size = texsize;
    }

    // handle simple render to texture cases, but better ...?
    FBInfo* fb = LRU_find(gpu->fbs, tex->paddr);
    // look for cases of reading a depth buffer as a texture
    bool copyDepth = false;
    bool copyDepthStencil = false;
    if (!fb) {
        for (int i = 0; i < FB_MAX; i++) {
            auto t = &gpu->fbs.d[i];
            if (t->depth_paddr == tex->paddr) {
                // reinterpret d24s8 to rgba8888 or d24 as rgb888
                if (tex->fmt == 1 && t->depth_fmt == 2) {
                    fb = t;
                    copyDepth = true;
                    break;
                } else if (tex->fmt == 0 && t->depth_fmt == 3) {
                    // reading back both depth and stencil is a bit more work
                    fb = t;
                    copyDepthStencil = true;
                    break;
                } else {
                    lwarnonce("unknown reinterpret depth %d to color %d",
                              t->depth_fmt, tex->fmt);
                }
            }
        }
    }
    // Only read from a framebuffer if it has been modified since the last time, or if the texture
    // was just rebuilt from guest memory, which never holds what the GPU drew (Mario Kart 7 draws
    // its place sign once per place change: after a state load it stayed garbage until then).
    if (packed_depth == tex && (!copyDepthStencil || g_tex_creates != creates_before))
        packed_depth = nullptr;
    static bool packed_compact;
    bool compact = copyDepthStencil && fb == gpu->curfb &&
                   getenv("SPIKE_STENCIL_ONLY") && stencil_inputs_only(gpu);
    bool reuse_depth = copyDepthStencil && fb == gpu->curfb && packed_depth == tex &&
                       (!packed_compact || compact);
    // A full, unmodified color surface can be sampled in place while a
    // different framebuffer is bound for drawing. Keep the source dirty:
    // the guest texture still needs a snapshot if the next draw aliases it.
    bool borrow = sample_color && fb && fb->dirty && fb != gpu->curfb &&
                  fb->color_tex && fb->color_tex != gpu->curfb->color_tex &&
                  !copyDepth && !copyDepthStencil && !fb->shadowMap &&
                  !regs->param.shadow && fb->color_paddr == tex->paddr &&
                  fb->width == tex->width && fb->height == tex->height;
    if (borrow) {
        gls_BindTexture(GL_TEXTURE_2D, fb->color_tex);
        tex->sampler_valid = false;
        static unsigned samples;
        if (!(samples++ % 4096)) fprintf(stderr, "Borrowed color %ux%u count %u\n", fb->width, fb->height, samples);
    } else if (fb && !reuse_depth && (fb->dirty || g_tex_creates != creates_before)) {
        fb->dirty = false;
        linfo("rtt at %08x", fb->color_paddr);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fb->fbo);
        gls_BindTexture(GL_TEXTURE_2D, tex->tex);
        // no swizzling or mipmaps for rtt textures
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
        glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA,
                         texswizzle_default);
        if (fb->shadowMap && regs->param.shadow) {
            // the real data we need from a shadow map is the depth, we dont
            // care about color
            // so we copy the depth buffer into the texture so we can then
            // bind it to a sampler2DShadow to sample from
            // notably we need the full 24 bits of depth information
            // so we need to use the depth format
            // previously we copied the depth into the red color in the fs
            // but that drops precision from 24 to 8 bit
            glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, 0,
                             (fb->height - tex->height) * render_scale(),
                             tex->width * render_scale(),
                             tex->height * render_scale(), 0);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE,
                            GL_COMPARE_REF_TO_TEXTURE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_FUNC, GL_GREATER);
        } else if (copyDepth) {
            // the below only works for d24 -> rgb8
            // reading a depth texture puts depth in r component
            // games also seems to only read r component when reading back from
            // depth texture, since r gives the top 8 bits of the 24bit depth
            // so this can be emulated by just providing the original depth
            // buffer
            glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, 0,
                             (fb->height - tex->height) * render_scale(),
                             tex->width * render_scale(),
                             tex->height * render_scale(), 0);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_NONE);
        } else if (copyDepthStencil) {
            // on macos at least there is no way to read the stencil
            // part of a texture except for reading back the raw data
            // this is pretty slow so its a setting
            if (ctremu.reinterpretTexture && pack_depth(gpu, fb, tex, id, compact)) {
                packed_compact = compact;
                if (compact) {
                    fb->dirty = true;
                    static int count;
                    if (!(count++ % 500)) fprintf(stderr,"Stencil-only pass %d\n", count);
                }
                packed_depth = fb == gpu->curfb ? tex : nullptr;
            } else if (ctremu.reinterpretTexture) {
                gls_BindBuffer(GL_PIXEL_PACK_BUFFER, gpu->gl.pbo);
                // Only the fallback needs CPU readback storage. Grow it on
                // demand instead of allocating another 9 MiB at each 3x switch.
                GLsizeiptr src_bytes = picture_bytes(fb->width, fb->height, render_scale());
                GLsizeiptr dst_bytes = picture_bytes(tex->width, tex->height, render_scale());
                GLsizeiptr required = src_bytes > dst_bytes ? src_bytes : dst_bytes;
                GLint64 capacity;
                glGetBufferParameteri64v(GL_PIXEL_PACK_BUFFER, GL_BUFFER_SIZE, &capacity);
                if (capacity < required)
                    glBufferData(GL_PIXEL_PACK_BUFFER, required, nullptr, GL_STREAM_COPY);
                gls_BindBuffer(GL_PIXEL_UNPACK_BUFFER, gpu->gl.pbo);

                gls_BindTexture(GL_TEXTURE_2D, fb->depth_tex);
                glGetTexImage(GL_TEXTURE_2D, 0, GL_DEPTH_STENCIL,
                              GL_UNSIGNED_INT_24_8, nullptr);
                gls_BindTexture(GL_TEXTURE_2D, tex->tex);
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA,
                             tex->width * render_scale(),
                             tex->height * render_scale(), 0, GL_RGBA,
                             GL_UNSIGNED_INT_8_8_8_8_REV, nullptr);

                gls_BindBuffer(GL_PIXEL_PACK_BUFFER, 0);
                gls_BindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
                glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA,
                                 texswizzle_d24s8);
            }
        } else {
            glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 0,
                             (fb->height - tex->height) * render_scale(),
                             tex->width * render_scale(),
                             tex->height * render_scale(), 0);
        }
    }

    // spike: every one of these dirties the sampler state, per draw and per unit
    u32 sampler_border, sampler_param, sampler_lod;
    memcpy(&sampler_border, &regs->border, sizeof sampler_border);
    memcpy(&sampler_param, &regs->param, sizeof sampler_param);
    memcpy(&sampler_lod, &regs->lod, sizeof sampler_lod);
    if (tex->sampler_valid && tex->sampler_param == sampler_param &&
        tex->sampler_border == sampler_border) {
        if (tex->sampler_lod == sampler_lod) return;
        tex->sampler_lod = sampler_lod;
        glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_LOD_BIAS,
                        (float) ((int) (regs->lod.bias << 19) >> 19) / 256);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_LOD, regs->lod.min);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LOD, regs->lod.max);
        return;
    }
    // Parameters below belong to the borrowed color attachment in this case.
    tex->sampler_valid = !borrow;
    tex->sampler_param = sampler_param;
    tex->sampler_border = sampler_border;
    tex->sampler_lod = sampler_lod;

    glTexParameteri(
        GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER,
        texminfilter[regs->param.min_filter | regs->param.mipmapfilter << 1]);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER,
                    texmagfilter[regs->param.mag_filter]);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S,
                    texwrap[regs->param.wrap_s]);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T,
                    texwrap[regs->param.wrap_t]);
    float bordercolor[4];
    COPYRGBA(bordercolor, regs->border);
    glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, bordercolor);
    glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_LOD_BIAS,
                    (float) ((int) (regs->lod.bias << 19) >> 19) / 256);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_LOD, regs->lod.min);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LOD, regs->lod.max);
}

static void load_texenv(FragConfig* fcfg, FragUniforms* fbuf, int i,
                        TexEnvRegs* regs) {
    fcfg->tev[i].rgb.src0 = regs->source.rgb0;
    fcfg->tev[i].rgb.src1 = regs->source.rgb1;
    fcfg->tev[i].rgb.src2 = regs->source.rgb2;
    fcfg->tev[i].a.src0 = regs->source.a0;
    fcfg->tev[i].a.src1 = regs->source.a1;
    fcfg->tev[i].a.src2 = regs->source.a2;
    fcfg->tev[i].rgb.op0 = regs->operand.rgb0;
    fcfg->tev[i].rgb.op1 = regs->operand.rgb1;
    fcfg->tev[i].rgb.op2 = regs->operand.rgb2;
    fcfg->tev[i].a.op0 = regs->operand.a0;
    fcfg->tev[i].a.op1 = regs->operand.a1;
    fcfg->tev[i].a.op2 = regs->operand.a2;
    fcfg->tev[i].rgb.combiner = regs->combiner.rgb;
    fcfg->tev[i].a.combiner = regs->combiner.a;
    COPYRGBA(fbuf->tev_color[i], regs->color);
    fcfg->tev[i].rgb.scale = 1 << (regs->scale.rgb);
    fcfg->tev[i].a.scale = 1 << (regs->scale.a);
}

static const GLuint attrtypes[] = {
    GL_BYTE,
    GL_UNSIGNED_BYTE,
    GL_SHORT,
    GL_FLOAT,
};

static void setup_fixattrs_hw(GPU* gpu) {
    for (int i = 0; i < 12; i++) {
        if (gpu->regs.geom.fixed_attr_mask & BIT(i)) {
            int attr = (gpu->regs.vsh.permutation >> 4 * i) & 0xf;
            // spike: each of these flushes Mesa's immediate-mode vertex state
            static float current[16][4];
            if (memcmp(current[attr], gpu->fixattrs[i], sizeof current[0])) {
                memcpy(current[attr], gpu->fixattrs[i], sizeof current[0]);
                glVertexAttrib4fv(attr, gpu->fixattrs[i]);
            }
            gls_DisableVertexAttribArray(attr);
        }
    }
}

// spike: with ARB_vertex_attrib_binding the vertex data's place in the ring is one
// glBindVertexBuffer per buffer a draw, and the attribute formats (set per attribute, and the
// same from draw to draw) are sent only when they change. Measured 2026-11-03 with the
// extension forced on (MESA_EXTENSION_OVERRIDE=+GL_ARB_vertex_attrib_binding): fewer calls
// (7.3 against 7.8 a draw) but the driver thread busier (60% against 45%) and more frames
// lost, so it is opt-in: SPIKE_ATTRIBBINDING=1. Without it, glVertexAttribPointer per attribute.
static int g_vab = -1;
static struct { GLint size; GLenum type; GLuint reloff, binding; bool k; } g_vab_fmt[16];
static struct { GLintptr off; GLsizei stride; GLuint buf; bool k; } g_vab_buf[12];
static void vab_invalidate(void) {
    memset(g_vab_fmt, 0, sizeof g_vab_fmt);
    memset(g_vab_buf, 0, sizeof g_vab_buf);
}
// draws whose vertex buffers the main thread laid out for the driver (VboLayout in
// renderer_gl.h): `relaid` in the stats line
int g_draws_relaid;

static void setup_hw_vao(GPU* gpu, DrawSnap* snap, int nbufverts) {
    setup_fixattrs_hw(gpu);
    if (g_vab < 0) {
        // the loader only knows it as part of GL 4.3, which the 3.3 override hides: ask by name
        GLint n = 0;
        glGetIntegerv(GL_NUM_EXTENSIONS, &n);
        bool ext = false;
        for (GLint i = 0; i < n && !ext; i++) {
            const char* e = (const char*) glGetStringi(GL_EXTENSIONS, i);
            ext = e && !strcmp(e, "GL_ARB_vertex_attrib_binding");
        }
        g_vab = ext && glad_glBindVertexBuffer && glad_glVertexAttribFormat &&
                glad_glVertexAttribBinding && getenv("SPIKE_ATTRIBBINDING");
        fprintf(stderr, "spike vertex attrib binding: %s\n", g_vab ? "on" : "off");
    }
    if (g_vab) {
        for (int vbo = 0; vbo < 12; vbo++) {
            if (gpu->regs.geom.attrbuf[vbo].count == 0) continue;
            VboLayout lay;
            gpu_vbo_layout(&gpu->regs, vbo, &lay);
            for (int i = 0; i < lay.n; i++) {
                int permattr = (gpu->regs.vsh.permutation >> 4 * lay.a[i].attr) & 0xf;
                typeof(&g_vab_fmt[0]) f = &g_vab_fmt[permattr];
                g_gls_calls += 2;
                if (!f->k || f->size != lay.a[i].size || f->type != attrtypes[lay.a[i].type] ||
                    f->reloff != lay.a[i].off || f->binding != (GLuint) vbo) {
                    glVertexAttribFormat(permattr, lay.a[i].size, attrtypes[lay.a[i].type], GL_FALSE,
                                         lay.a[i].off);
                    glVertexAttribBinding(permattr, vbo);
                    f->size = lay.a[i].size;
                    f->type = attrtypes[lay.a[i].type];
                    f->reloff = lay.a[i].off;
                    f->binding = vbo;
                    f->k = true;
                } else {
                    g_gls_skipped += 2;
                }
                gls_EnableVertexAttribArray(permattr);
            }
            typeof(&g_vab_buf[0]) b = &g_vab_buf[vbo];
            g_gls_calls++;
            if (!b->k || b->off != (GLintptr) snap->vbo[vbo] || b->stride != (GLsizei) lay.stride ||
                b->buf != g_vstream) {
                glBindVertexBuffer(vbo, g_vstream, snap->vbo[vbo], lay.stride);
                b->off = snap->vbo[vbo];
                b->stride = lay.stride;
                b->buf = g_vstream;
                b->k = true;
            } else {
                g_gls_skipped++;
            }
        }
        return;
    }
    gls_BindBuffer(GL_ARRAY_BUFFER, g_vstream);

    for (int vbo = 0; vbo < 12; vbo++) {
        // skip unused vbos
        if (gpu->regs.geom.attrbuf[vbo].count == 0) continue;
        // the layout the main thread copied this buffer in (VboLayout)
        VboLayout lay;
        gpu_vbo_layout(&gpu->regs, vbo, &lay);
        for (int i = 0; i < lay.n; i++) {
            int permattr = (gpu->regs.vsh.permutation >> 4 * lay.a[i].attr) & 0xf;
            gls_VertexAttribPointer(permattr, lay.a[i].size, attrtypes[lay.a[i].type], GL_FALSE,
                                  lay.stride, (void*) (size_t) (snap->vbo[vbo] + lay.a[i].off));
            gls_EnableVertexAttribArray(permattr);
        }
    }
}

static void setup_hw_vao_imm(GPU* gpu) {
    setup_fixattrs_hw(gpu);

    int nattrs = gpu->regs.geom.vsh_num_attr + 1;
    // only need to use one vbo
    size_t base = stream_put(GL_ARRAY_BUFFER, gpu->immattrs.d,
                             gpu->immattrs.size * sizeof(fvec4), 16);
    for (int i = 0; i < nattrs; i++) {
        int attr = (gpu->regs.vsh.permutation >> 4 * i) & 0xf;
        gls_VertexAttribPointer(attr, 4, GL_FLOAT, GL_FALSE,
                              nattrs * sizeof(fvec4),
                              (void*) (base + i * sizeof(fvec4)));
        gls_EnableVertexAttribArray(attr);
    }
}

static const GLenum prim_mode[4] = {
    GL_TRIANGLES,
    GL_TRIANGLE_STRIP,
    GL_TRIANGLE_FAN,
    GL_TRIANGLES,
};

static const GLuint indextypes[2] = {GL_UNSIGNED_BYTE, GL_UNSIGNED_SHORT};

// Draw to color alone so sampling the current stencil cannot feed back
// into an attached depth buffer. Only red is consumed, with nearest taps.
static bool stencil_draw(GPU* gpu, int nverts) {
    auto t = &gpu->regs.tex;
    auto r = &gpu->regs.fb;
    FBInfo* fb = gpu->curfb;
    if (nverts != 6 || !getenv("SPIKE_STENCIL_ONLY") || getenv("SPIKE_PBO_DEPTH") ||
        !ctremu.reinterpretTexture || ctremu.ubershader ||
        !t->config.tex0enable || !t->config.tex1enable || !t->config.tex2enable ||
        t->config.tex3enable || t->tex0.param.type || !fb->depth_paddr ||
        t->tex0.addr << 3 != fb->depth_paddr || fb->depth_fmt != 3 ||
        !fb->dirty || fb->shadowMap || !fb->depth_tex || !fb->color_tex ||
        t->tex0_fmt || t->tex1_fmt || t->tex2_fmt || r->color_op.frag_mode == 3 ||
        r->stencil_test.enable || (r->perms.depthbuf.write && r->color_mask.depth) ||
        (r->color_mask.depthtest && compare_func[r->color_mask.depthfunc] != GL_ALWAYS) ||
        !stencil_inputs_only(gpu)) return false;
    TexUnitRegs* units[] = {&t->tex0, &t->tex1, &t->tex2};
    for (int i = 0; i < 3; i++) {
        auto u = units[i];
        if (u->addr != t->tex0.addr || u->width != fb->width || u->height != fb->height ||
            u->param.min_filter || u->param.mag_filter || u->lod.min || u->lod.max ||
            u->param.wrap_s != 2 || u->param.wrap_t != 2) return false;
    }
    // Keep ambiguous guest framebuffer aliases on the ordinary cache path.
    if (LRU_find(gpu->fbs, fb->depth_paddr)) return false;
    for (int i = 0; i < FB_MAX; i++) {
        FBInfo* other = &gpu->fbs.d[i];
        if (other == fb) break;
        if (other->depth_paddr == fb->depth_paddr && other->depth_fmt == 3) return false;
    }
    if (!depth_pack.stencil_sampler) {
        if (!SDL_GL_ExtensionSupported("GL_ARB_stencil_texturing")) return false;
        glGenSamplers(1, &depth_pack.stencil_sampler);
        glSamplerParameteri(depth_pack.stencil_sampler, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glSamplerParameteri(depth_pack.stencil_sampler, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glGenFramebuffers(1, &depth_pack.color_only);
    }
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, depth_pack.color_only);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, fb->color_tex, 0);
    if (glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fb->fbo);
        return false;
    }
    gls_ActiveTexture(GL_TEXTURE0);
    gls_BindTexture(GL_TEXTURE_2D, fb->depth_tex);
    glTexParameteri(GL_TEXTURE_2D, GL_DEPTH_STENCIL_TEXTURE_MODE, GL_STENCIL_INDEX);
    glBindSampler(0, depth_pack.stencil_sampler);
    static bool logged;
    if (!logged) {
        fprintf(stderr, "Stencil taps active\n");
        logged = true;
    }
    return true;
}

void gpu_gl_draw(GPU* gpu, bool elements, bool immediate, DrawSnap* snap) {
    g_draws++;
    int nattrs = gpu->regs.geom.vsh_num_attr + 1;
    int nverts =
        immediate ? gpu->immattrs.size / nattrs : gpu->regs.geom.nverts;
    int primMode = gpu->regs.geom.prim_config.mode;

    linfo("drawing %s %s nverts=%d, prim mode=%d",
          elements ? "elements" : "arrays", immediate ? "immediate mode" : "",
          nverts, primMode);

    update_cur_fb(gpu);

    // ensure unused entries are 0 so the hashing is consistent
    FragConfig fcfg = {};
    FragUniforms fbuf = {}; // unused fields and padding participate in the hash

    // cull mode
    switch (gpu->regs.raster.cullmode) {
        case 0:
            gls_Disable(GL_CULL_FACE);
            break;
        case 1:
            gls_Enable(GL_CULL_FACE);
            gls_CullFace(GL_FRONT);
            break;
        case 2:
            gls_Enable(GL_CULL_FACE);
            gls_CullFace(GL_BACK);
            break;
        case 3:
            gls_Enable(GL_CULL_FACE);
            gls_CullFace(GL_FRONT_AND_BACK);
            break;
    }

    // viewport and scissor
    // since the framebuffer texture may be taller than the current framebuffer,
    // we need to offset the Y value
    int vyoff = gpu->curfb->height - (gpu->regs.fb.dim.height + 1);
    gls_Viewport(gpu->regs.raster.view_x * render_scale(),
               (gpu->regs.raster.view_y + vyoff) * render_scale(),
               2 * cvtf24(gpu->regs.raster.view_w) * render_scale(),
               2 * cvtf24(gpu->regs.raster.view_h) * render_scale());
    if (gpu->regs.raster.scissortest.enable) {
        gls_Enable(GL_SCISSOR_TEST);
        gls_Scissor(gpu->regs.raster.scissortest.x1 * render_scale(),
                  (gpu->regs.raster.scissortest.y1 + vyoff) * render_scale(),
                  (gpu->regs.raster.scissortest.x2 + 1 -
                   gpu->regs.raster.scissortest.x1) *
                      render_scale(),
                  (gpu->regs.raster.scissortest.y2 + 1 -
                   gpu->regs.raster.scissortest.y1) *
                      render_scale());
    } else {
        gls_Disable(GL_SCISSOR_TEST);
    }

    // depth map
    float dmOffset = cvtf24(gpu->regs.raster.depthmap_offset);
    float dmScale = cvtf24(gpu->regs.raster.depthmap_scale);
    bool wbuffer = !gpu->regs.raster.depthmap_enable;
    // previously we used glDepthRange here, but this cannot properly
    // emulate negative depth offset (probably glPolygonOffset)
    // so we do in vertex shader instead

    // textures
    fcfg.texconfig.w = gpu->regs.tex.config.raw;
    bool stencil = stencil_draw(gpu, nverts);
    if (!stencil) {
        if (gpu->regs.tex.config.tex0enable) {
            load_texture(gpu, &fcfg, 0, &gpu->regs.tex.tex0,
                         gpu->regs.tex.tex0_fmt);
            fcfg.tex0type = gpu->regs.tex.tex0.param.type;
            fcfg.shadowPerspective = !gpu->regs.tex.tex0_shadow.perspective;
            fbuf.shadowBias = (float) gpu->regs.tex.tex0_shadow.bias / BIT(23);
            fbuf.shadowMax = cvtf16(gpu->regs.fb.shadow.max);
            fbuf.shadowRamp = cvtf16(gpu->regs.fb.shadow.ramp);
        }
        if (gpu->regs.tex.config.tex1enable) {
            load_texture(gpu, &fcfg, 1, &gpu->regs.tex.tex1,
                         gpu->regs.tex.tex1_fmt);
        }
        if (gpu->regs.tex.config.tex2enable) {
            load_texture(gpu, &fcfg, 2, &gpu->regs.tex.tex2,
                         gpu->regs.tex.tex2_fmt);
        }
    }

    if (gpu->regs.tex.config.tex3enable) {
        gls_ActiveTexture(GL_TEXTURE3);
        gls_BindTexture(GL_TEXTURE_1D, gpu->proctex.tex);
        if (gpu->proctexLutDirty ||
            gpu->proctex.width != gpu->regs.tex.tex3.paramH.width ||
            gpu->proctex.offset != gpu->regs.tex.tex3.offset[0]) {
            gpu->proctexLutDirty = false;
            gpu->proctex.width = gpu->regs.tex.tex3.paramH.width;
            gpu->proctex.offset = gpu->regs.tex.tex3.offset[0];
            glTexImage1D(GL_TEXTURE_1D, 0, GL_RGBA, gpu->proctex.width, 0,
                         GL_RGBA, GL_UNSIGNED_BYTE,
                         &gpu->proctexLut[gpu->proctex.offset]);
        }
        // todo proctex mipmaps
        glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MAX_LEVEL, 0);
        glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MIN_FILTER,
                        proctexfilter[gpu->regs.tex.tex3.paramH.minFilter]);
        fcfg.proctex.w = gpu->regs.tex.tex3.paramL.w;

        gls_ActiveTexture(GL_TEXTURE6);
        gls_BindTexture(GL_TEXTURE_1D, gpu->gl.proctexmaptex);
        if (gpu->proctexMapLutDirty) {
            gpu->proctexMapLutDirty = false;
            glTexSubImage1D(GL_TEXTURE_1D, 0, 0, countof(gpu->proctexMapLut),
                            GL_RG, GL_UNSIGNED_SHORT, gpu->proctexMapLut);
        }
        gls_ActiveTexture(GL_TEXTURE7);
        gls_BindTexture(GL_TEXTURE_1D, gpu->gl.proctexnoisetex);
        if (gpu->proctexNoiseLutDirty) {
            gpu->proctexNoiseLutDirty = false;
            glTexSubImage1D(GL_TEXTURE_1D, 0, 0, countof(gpu->proctexNoiseLut),
                            GL_RED, GL_UNSIGNED_SHORT, gpu->proctexNoiseLut);
        }
        fbuf.ptNoiseU.ampl =
            (float) (s16) gpu->regs.tex.tex3.noise.ampU / BIT(12);
        fbuf.ptNoiseU.phase = cvtf16(gpu->regs.tex.tex3.noise.phaseU);
        fbuf.ptNoiseU.freq = cvtf16(gpu->regs.tex.tex3.noise.freqU);
        fbuf.ptNoiseV.ampl =
            (float) (s16) gpu->regs.tex.tex3.noise.ampV / BIT(12);
        fbuf.ptNoiseV.phase = cvtf16(gpu->regs.tex.tex3.noise.phaseV);
        fbuf.ptNoiseV.freq = cvtf16(gpu->regs.tex.tex3.noise.freqV);
    }

    // texenvs
    load_texenv(&fcfg, &fbuf, 0, &gpu->regs.tex.tev0);
    load_texenv(&fcfg, &fbuf, 1, &gpu->regs.tex.tev1);
    load_texenv(&fcfg, &fbuf, 2, &gpu->regs.tex.tev2);
    load_texenv(&fcfg, &fbuf, 3, &gpu->regs.tex.tev3);
    load_texenv(&fcfg, &fbuf, 4, &gpu->regs.tex.tev4);
    load_texenv(&fcfg, &fbuf, 5, &gpu->regs.tex.tev5);
    fcfg.tev_buffer.w = gpu->regs.tex.tev_buffer;
    COPYRGBA(fbuf.tev_buffer_color, gpu->regs.tex.tev5.buffer_color);
    COPYRGB(fbuf.fog_color, gpu->regs.tex.fogColor);

    // blending/logic ops
    fcfg.fragOp = gpu->regs.fb.color_op.frag_mode;
    if (gpu->regs.fb.color_op.blend_mode) {
        gls_Disable(GL_COLOR_LOGIC_OP);
        gls_Enable(GL_BLEND);
        gls_BlendEquationSeparate(blend_eq[gpu->regs.fb.blend_func.rgb_eq],
                                blend_eq[gpu->regs.fb.blend_func.a_eq]);
        gls_BlendFuncSeparate(blend_func[gpu->regs.fb.blend_func.rgb_src],
                            blend_func[gpu->regs.fb.blend_func.rgb_dst],
                            blend_func[gpu->regs.fb.blend_func.a_src],
                            blend_func[gpu->regs.fb.blend_func.a_dst]);
        gls_BlendColor(gpu->regs.fb.blend_color.r / 255.f,
                     gpu->regs.fb.blend_color.g / 255.f,
                     gpu->regs.fb.blend_color.b / 255.f,
                     gpu->regs.fb.blend_color.a / 255.f);
    } else {
        gls_Disable(GL_BLEND);
        gls_Enable(GL_COLOR_LOGIC_OP);
        gls_LogicOp(logic_ops[gpu->regs.fb.logic_op]);
    }

    // Bypass fixed-function operations that only copy the fragment.
    if (simple_state) {
        auto bf = gpu->regs.fb.blend_func;
        if (gpu->regs.fb.color_op.blend_mode) {
            if (blend_eq[bf.rgb_eq] == GL_FUNC_ADD && blend_eq[bf.a_eq] == GL_FUNC_ADD &&
                blend_func[bf.rgb_src] == GL_ONE && blend_func[bf.rgb_dst] == GL_ZERO &&
                blend_func[bf.a_src] == GL_ONE && blend_func[bf.a_dst] == GL_ZERO)
                gls_Disable(GL_BLEND);
        } else if (logic_ops[gpu->regs.fb.logic_op] == GL_COPY) {
            gls_Disable(GL_COLOR_LOGIC_OP);
        }
    }

    // alpha test
    fcfg.alphatest = gpu->regs.fb.alpha_test.enable;
    if (gpu->regs.fb.alpha_test.enable) {
        fcfg.alphafunc = gpu->regs.fb.alpha_test.func;
        fbuf.alpharef = (float) gpu->regs.fb.alpha_test.ref / 255;
    }

    // stencil test
    if (gpu->regs.fb.stencil_test.enable) {
        gls_Enable(GL_STENCIL_TEST);
        if (gpu->regs.fb.perms.depthbuf.write) {
            gls_StencilMask(gpu->regs.fb.stencil_test.bufmask);
        } else {
            gls_StencilMask(0);
        }
        gls_StencilFunc(compare_func[gpu->regs.fb.stencil_test.func],
                      gpu->regs.fb.stencil_test.ref,
                      gpu->regs.fb.stencil_test.mask);
        gls_StencilOp(stencil_op[gpu->regs.fb.stencil_op.fail],
                    stencil_op[gpu->regs.fb.stencil_op.zfail],
                    stencil_op[gpu->regs.fb.stencil_op.zpass]);
    } else {
        gls_Disable(GL_STENCIL_TEST);
    }

    // color mask and depth mask
    if (gpu->regs.fb.perms.colorbuf.write) {
        gls_ColorMask(gpu->regs.fb.color_mask.red, gpu->regs.fb.color_mask.green,
                    gpu->regs.fb.color_mask.blue,
                    gpu->regs.fb.color_mask.alpha);
    } else {
        gls_ColorMask(false, false, false, false);
    }
    // you can disable writing to the depth buffer with this register
    // instead of using the depth mask
    if (gpu->regs.fb.perms.depthbuf.write) {
        gls_DepthMask(gpu->regs.fb.color_mask.depth);
    } else {
        gls_DepthMask(false);
    }

    // depth test
    // we need to always enable the depth test, since the pica can still
    // write the depth buffer even if depth testing is disabled
    gls_Enable(GL_DEPTH_TEST);
    if (gpu->regs.fb.color_mask.depthtest) {
        gls_DepthFunc(compare_func[gpu->regs.fb.color_mask.depthfunc]);
    } else {
        gls_DepthFunc(GL_ALWAYS);
    }

    // shadow map generation mode
    // in this mode, the red component of color is set to depth
    // and depth test is performed on the color buffer
    // to make this easier for a modern shader
    // we use our own depth buffer to do depth comparisons
    // thus we must enable depth mask here and when this
    // framebuffer is cleared the depth is cleared as well
    if (gpu->regs.fb.color_op.frag_mode == 3) {
        gpu->curfb->shadowMap = true;
        gls_DepthMask(true);
    } else {
        gpu->curfb->shadowMap = false;
    }

    // A fullscreen pass that always passes depth and cannot write it
    // does not need to read the depth attachment.
    if (simple_state && !gpu->curfb->shadowMap &&
        !gpu->regs.fb.stencil_test.enable &&
        (!gpu->regs.fb.perms.depthbuf.write || !gpu->regs.fb.color_mask.depth) &&
        (!gpu->regs.fb.color_mask.depthtest ||
         compare_func[gpu->regs.fb.color_mask.depthfunc] == GL_ALWAYS)) {
        gls_Disable(GL_DEPTH_TEST);
    }

    // lighting params
    fcfg.lightDisable = gpu->regs.lighting.disable;
    if (!fcfg.lightDisable) {
        fcfg.numlights = gpu->regs.lighting.numlights + 1;
        for (int i = 0; i < 8; i++) {
            COPYRGB(fbuf.light[i].specular0,
                    gpu->regs.lighting.light[i].specular0);
            COPYRGB(fbuf.light[i].specular1,
                    gpu->regs.lighting.light[i].specular1);
            COPYRGB(fbuf.light[i].diffuse, gpu->regs.lighting.light[i].diffuse);
            COPYRGB(fbuf.light[i].ambient, gpu->regs.lighting.light[i].ambient);
            fbuf.light[i].vec[0] = cvtf16(gpu->regs.lighting.light[i].vec.x);
            fbuf.light[i].vec[1] = cvtf16(gpu->regs.lighting.light[i].vec.y);
            fbuf.light[i].vec[2] = cvtf16(gpu->regs.lighting.light[i].vec.z);
            fcfg.light[i].config.w = gpu->regs.lighting.light[i].config;
            fbuf.light[i].spotdir[0] =
                (float) gpu->regs.lighting.light[i].spotdir.x / BIT(11);
            fbuf.light[i].spotdir[1] =
                (float) gpu->regs.lighting.light[i].spotdir.y / BIT(11);
            fbuf.light[i].spotdir[2] =
                (float) gpu->regs.lighting.light[i].spotdir.z / BIT(11);
            fbuf.light[i].attn_bias =
                cvtf20(gpu->regs.lighting.light[i].attn_bias);
            fbuf.light[i].attn_scale =
                cvtf20(gpu->regs.lighting.light[i].attn_scale);
        }
        COPYRGB(fbuf.ambient_color, gpu->regs.lighting.ambient);
        fcfg.lconfig0.w = gpu->regs.lighting.config0;
        fcfg.lconfig1.w = gpu->regs.lighting.config1;
        fcfg.llutAbs = gpu->regs.lighting.lutinputAbs;
        fcfg.llutSel = gpu->regs.lighting.lutinputSel;
        fcfg.llutScale = gpu->regs.lighting.lutinputScale;
        fcfg.lightPerm = gpu->regs.lighting.permutation;

        // light luts, use slot 4
        gls_ActiveTexture(GL_TEXTURE4);
        if (gpu->lightLutDirty) {
            gpu->lightLutDirty = false;
            // spike: writing a texture the current batch uses makes Panfrost copy or
            // flush, and games go back and forth between a few sets of tables
            g_lut_tick++;
            u64 hash = XXH3_64bits(gpu->lightLuts, sizeof gpu->lightLuts);
            int hit = -1, old = 0;
            for (int i = 0; i < LUT_CACHE; i++) {
                if (g_lut[i].tex && g_lut[i].hash == hash) hit = i;
                if (g_lut[i].used < g_lut[old].used) old = i;
            }
            if (hit < 0) {
                hit = old;
                g_lut_misses++;
                if (!g_lut[hit].tex) {
                    glGenTextures(1, &g_lut[hit].tex);
                    gls_BindTexture(GL_TEXTURE_1D_ARRAY, g_lut[hit].tex);
                    glTexParameteri(GL_TEXTURE_1D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
                    glTexParameteri(GL_TEXTURE_1D_ARRAY, GL_TEXTURE_MAX_LEVEL, 0);
                    glTexParameteri(GL_TEXTURE_1D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                    glTexImage2D(GL_TEXTURE_1D_ARRAY, 0, GL_R16, countof(gpu->lightLuts[0]),
                                 countof(gpu->lightLuts), 0, GL_RED, GL_UNSIGNED_SHORT,
                                 gpu->lightLuts);
                } else {
                    gls_BindTexture(GL_TEXTURE_1D_ARRAY, g_lut[hit].tex);
                    glTexSubImage2D(GL_TEXTURE_1D_ARRAY, 0, 0, 0,
                                    countof(gpu->lightLuts[0]), countof(gpu->lightLuts),
                                    GL_RED, GL_UNSIGNED_SHORT, gpu->lightLuts);
                }
                g_lut[hit].hash = hash;
            }
            g_lut[hit].used = g_lut_tick;
            g_lut_cur = g_lut[hit].tex;
        }
        gls_BindTexture(GL_TEXTURE_1D_ARRAY, g_lut_cur ? g_lut_cur : gpu->gl.lightluttex);
    }

    // fog lut, use slot 5
    gls_ActiveTexture(GL_TEXTURE5);
    gls_BindTexture(GL_TEXTURE_1D, gpu->gl.fogluttex);
    if (gpu->fogLutDirty) {
        gpu->fogLutDirty = false;
        glTexSubImage1D(GL_TEXTURE_1D, 0, 0, countof(gpu->fogLut), GL_RED,
                        GL_UNSIGNED_SHORT, gpu->fogLut);
    }

    // vertex shaders
    bool swshaders = !ctremu.hwvshaders || gpu->regs.geom.config.use_gsh;
    ProgSrc* vsrc;
    if (swshaders) {
        vsrc = g_pb.sw_vs;
        gls_BindVertexArray(gpu->gl.gpu_vao_sw);
        gls_BindBuffer(GL_ARRAY_BUFFER, gpu->gl.gpu_vbos[0]);
    } else {
        if (gpu->vsh_uniform_dirty) {
            gpu->vsh_uniform_dirty = false;
            VertUniforms vubuf;
            memcpy(vubuf.c, gpu->vsh.floatuniform, sizeof vubuf.c);
            // expand intuniform from bytes to ints
            for (int i = 0; i < 4; i++) {
                for (int j = 0; j < 4; j++) {
                    vubuf.i[i][j] = gpu->regs.vsh.intuniform[i][j];
                }
            }
            vubuf.b_raw = gpu->regs.vsh.booluniform;
            size_t uoff = stream_put(GL_UNIFORM_BUFFER, &vubuf, sizeof vubuf, g_ubo_align);
            gls_BindBufferRange(GL_UNIFORM_BUFFER, 0, g_stream, uoff, sizeof vubuf);
        }
        if (gpu->hw_vs_dirty || !g_pb.cur_hw_vs) {
            gpu->hw_vs_dirty = false;
            u64 hash = gpu_hash_hw_shader(gpu);
            ProgSrc* p = src_find(g_pb.vsrc, hash);
            if (!p) p = src_add(g_pb.vsrc, hash, shader_dec_vs(gpu), false);
            g_pb.cur_hw_vs = p;
        }
        vsrc = g_pb.cur_hw_vs;
        gls_BindVertexArray(gpu->gl.gpu_vao_hw);
    }

    // fragment shaders
    u64 fbufHash = gpu_hash_fs_data(&fbuf);
    if (fbufHash != gpu->lastFragUboHash) {
        gpu->lastFragUboHash = fbufHash;
        size_t uoff = stream_put(GL_UNIFORM_BUFFER, &fbuf, sizeof fbuf, g_ubo_align);
        gls_BindBufferRange(GL_UNIFORM_BUFFER, 2, g_stream, uoff, sizeof fbuf);
    }

    ProgSrc* fsrc;
    if (ctremu.ubershader) {
        fsrc = g_pb.uber_fs;
    } else {
        u64 hash = stencil ? XXH3_64bits_withSeed(&fcfg, sizeof fcfg, 0x53544e43)
                           : gpu_hash_fs(&fcfg);
        fsrc = src_find(g_pb.fsrc, hash);
        if (!fsrc) fsrc = src_add(g_pb.fsrc, hash, shader_gen_fs(&fcfg, stencil), false);
    }

    // finally get the program. One that is still building is waited for: a draw
    // left out could be one the game makes once and then keeps using. The game
    // itself runs on meanwhile, and the list makes this rare on later runs.
    ProgEnt* pe = g_pb.cur;
    if (!pe || pe->v != vsrc || pe->f != fsrc) {
        pe = prog_request(vsrc, fsrc);
        g_pb.cur = pe;
        g_pb.bound = false;
        prog_want_uber(vsrc);
    }
    // separate programs: a pair whose two stages are both built only needs its pipeline, so
    // it is made here rather than waiting for its turn on the helper
    if (g_sso && atomic_load_explicit(&pe->state, memory_order_acquire) == 0 &&
        atomic_load(&pe->v->sstate) == 2 && atomic_load(&pe->f->sstate) == 2) {
        int zero = 0;
        pthread_mutex_lock(&g_pb.lock);
        bool mine = atomic_compare_exchange_strong(&pe->state, &zero, 1);
        pthread_mutex_unlock(&g_pb.lock);
        if (mine) prog_build(pe, false);
    }
    // the program this draw uses: the exact one, or the uber one of the same
    // vertex shader while the exact one is still building
    ProgEnt* use = pe;
    if (atomic_load_explicit(&pe->state, memory_order_acquire) != 2) {
        ProgEnt* ue = nullptr;
        // a shadow map needs the shadow sampler on unit 0, which the uber
        // program cannot have beside the plain one
        // One screen-sized layer costs the Mali 24 ms with the uber shader (0.3 ms with an
        // exact one), and a frame drawn wholly with it does not finish before the kernel's
        // 500 ms job timeout. So it stands in for a new material or two in the middle of
        // play; a burst of them (a track loading) waits for the exact programs as before.
        if (!stencil && g_uber_on > 0 && fsrc != g_pb.uber_fs && g_pb.nhot <= 2 &&
            !(fcfg.texconfig.tex0enable && fcfg.tex0type == 2)) {
            ue = prog_find(vsrc, g_pb.uber_fs);
            if (ue && atomic_load_explicit(&ue->state, memory_order_acquire) != 2) ue = nullptr;
        }
        if (ue) {
            use = ue;
            g_uber_draws++;
        } else {
            prog_wait(pe);
        }
    }
    if (use->f == g_pb.uber_fs) {
        static_assert(sizeof fcfg <= FRAGCONFIG_BLOCK_SIZE);
        u8 cbuf[FRAGCONFIG_BLOCK_SIZE] = {};
        memcpy(cbuf, &fcfg, sizeof fcfg);
        size_t uoff = stream_put(GL_UNIFORM_BUFFER, cbuf, sizeof cbuf, g_ubo_align);
        gls_BindBufferRange(GL_UNIFORM_BUFFER, 1, g_stream, uoff, sizeof cbuf);
    }
    GLuint prog = use->prog;
    if (use != pe || !g_pb.bound) {
        if (g_sso) {
            if (!use->pipe) {
                p_GenProgramPipelines(1, &use->pipe);
                p_UseProgramStages(use->pipe, GL_VERTEX_SHADER_BIT, use->v->sep);
                p_UseProgramStages(use->pipe, GL_FRAGMENT_SHADER_BIT, use->f->sep);
            }
            glUseProgram(0); // a bound program would override the pipeline
            p_BindProgramPipeline(use->pipe);
        } else {
            glUseProgram(prog);
        }
        // with the uber stand-in the next draw looks again: the exact program may be ready by then
        g_pb.bound = use == pe;
    }
    {
        typeof(&g_depth_uni[0]) u = &g_depth_uni[prog & 8191];
        if (!u->known) {
            memcpy(u->loc, use->depthloc, sizeof u->loc);
            u->known = true;
            u->sent = false;
        }
        if (!u->sent || u->offset != dmOffset || u->scale != dmScale ||
            u->wbuffer != wbuffer) {
            if (g_sso) {
                // the depth uniforms are the vertex program's (prog is that program here)
                p_ProgramUniform1f(prog, u->loc[0], dmOffset);
                p_ProgramUniform1f(prog, u->loc[1], dmScale);
                p_ProgramUniform1i(prog, u->loc[2], wbuffer);
            } else {
                glUniform1f(u->loc[0], dmOffset);
                glUniform1f(u->loc[1], dmScale);
                glUniform1i(u->loc[2], wbuffer);
            }
            u->offset = dmOffset;
            u->scale = dmScale;
            u->wbuffer = wbuffer;
            u->sent = true;
        }
    }

    // starting  index
    int basevert = immediate ? 0 : gpu->regs.geom.vtx_off;
    // how many verts are sent to the VS (can be more than nverts for
    // drawelements)
    int nbufverts = nverts;
    u32 rangemin = 0, rangemax = 0;
    size_t indexoff = 0;

    // setup index buffer and find min/max index
    void* indexbuf = nullptr;
    bool indexsize = gpu->regs.geom.indexfmt;
    if (elements) {
        u32 minind = snap->minind, maxind = snap->maxind;
        indexbuf =
            PTR(gpu->regs.geom.attr_base * 8 + gpu->regs.geom.indexbufoff);
        gls_BindBuffer(GL_ELEMENT_ARRAY_BUFFER, g_vstream);
        indexoff = snap->index;
        rangemin = minind;
        rangemax = maxind;
        // update these since we are drawing elements
        basevert = minind;
        nbufverts = maxind + 1 - minind;
    }

    if (swshaders) {
        fvec4 vshout[nbufverts][16];
        // run the vertex shader
        gpu_run_vsh(gpu, immediate, basevert, nbufverts, vshout);

        // fshin is either vshout or gshout
        fvec4(*fshin)[16] = vshout;

        // run the geometry shader if enabled
        ShaderUnit gsh;
        gpu_init_gsh(gpu, &gsh);
        if (gpu->regs.geom.config.use_gsh) {
            gpu_run_gsh(gpu, &gsh, elements, basevert, nverts, vshout,
                        indexsize, indexbuf);

            // since we are drawing geometry shader output, these are changed
            // appriopriately
            fshin = gsh.gsh.outvtx.d;
            basevert = 0;
            nverts = gsh.gsh.outvtx.size;
            nbufverts = nverts;
            elements = false;
        }

        // use the outmap config to setup the final vertex buffer sent to gpu
        // for the fragment shader
        Vertex vbuf[nbufverts];
        for (int i = 0; i < nbufverts; i++) {
            gpu_write_outmap_vtx(gpu, &vbuf[i], fshin[i]);
        }
        Vec_free(gsh.gsh.outvtx);

        glBufferData(GL_ARRAY_BUFFER, sizeof vbuf, vbuf, GL_STREAM_DRAW);
    } else {
        if (immediate) {
            setup_hw_vao_imm(gpu);
        } else {
            setup_hw_vao(gpu, snap, nbufverts);
        }
    }
    Vec_free(gpu->immattrs);

    if (g_draw_dump) {
        static int dump_n;
        fprintf(stderr,
                "D %d el %d imm %d n %d min %u max %u sw %d gsh %d fb %x w %d h %d v %08x i %08x u %08x "
                "base %x vtxoff %d attrs %x tex %x %x %x prim %d prog %u\n",
                dump_n++, elements, immediate, nverts, rangemin, rangemax, swshaders,
                gpu->regs.geom.config.use_gsh, gpu->curfb->color_paddr, gpu->curfb->width,
                gpu->curfb->height, snap->vhash, snap->ihash,
                (u32) XXH3_64bits(gpu->vsh.floatuniform, sizeof gpu->vsh.floatuniform),
                gpu->regs.geom.attr_base, gpu->regs.geom.vtx_off, (u32) gpu->regs.geom.attr_format,
                gpu->regs.tex.tex0.addr << 3, gpu->regs.tex.tex1.addr << 3, gpu->regs.tex.tex2.addr << 3,
                primMode, prog);
    }

    // spike: SPIKE_SKIPDRAW bit 0 leaves every draw out, bit 1 the lit ones, bit 2 the unlit
    // ones; to see what the GPU spends its time on. The stats line counts lit draws.
    // SPIKE_TINYSCISSOR=1 keeps every draw but clips it to one pixel: the CPU and vertex work
    // stay, the fragment work goes, so the difference is what fragments cost.
    static int skipdraw = -1, tiny = -1;
    if (skipdraw < 0) skipdraw = getenv("SPIKE_SKIPDRAW") ? atoi(getenv("SPIKE_SKIPDRAW")) : 0;
    if (tiny < 0) tiny = getenv("SPIKE_TINYSCISSOR") != nullptr;
    if (tiny) {
        gls_Enable(GL_SCISSOR_TEST);
        gls_Scissor(0, 0, 1, 1);
    }
    if (!fcfg.lightDisable) g_draws_lit++;
    bool skip = (skipdraw & 1) || ((skipdraw & 2) && !fcfg.lightDisable) ||
                ((skipdraw & 4) && fcfg.lightDisable);

    // finally do the draw call
    if (skip) {
    } else if (elements) {
        glDrawRangeElementsBaseVertex(prim_mode[primMode], rangemin, rangemax, nverts,
                                      indextypes[indexsize], (void*) indexoff, -basevert);
    } else {
        glDrawArrays(prim_mode[primMode], 0, nverts);
    }

    if (stencil) {
        gls_ActiveTexture(GL_TEXTURE0);
        glTexParameteri(GL_TEXTURE_2D, GL_DEPTH_STENCIL_TEXTURE_MODE, GL_DEPTH_COMPONENT);
        glBindSampler(0, 0);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, gpu->curfb->fbo);
    }
    if (gpu->curfb->shadowMap || (gpu->regs.fb.perms.depthbuf.write &&
        (gpu->regs.fb.color_mask.depth || (gpu->regs.fb.stencil_test.enable &&
         gpu->regs.fb.stencil_test.bufmask &&
         (gpu->regs.fb.stencil_op.fail || gpu->regs.fb.stencil_op.zfail ||
          gpu->regs.fb.stencil_op.zpass))))) packed_depth = nullptr;
    gpu->curfb->dirty = true;
}
