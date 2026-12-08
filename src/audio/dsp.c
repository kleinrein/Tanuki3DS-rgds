int g_clipped;
#include "dsp.h"

#include "emulator.h"

#include "aac.h"
#include "dspstructs.h"

#include "dspptr.inc"

DSPSampHist g_dsp_chn_hist[24][2];
DSPSampHist g_dsp_hist[2];
u32 g_dsp_chn_disable;

// there are other bits too but we don't care about them
enum {
    DIRTY_PARTIAL_RESET = BIT(4),
    DIRTY_RESET = BIT(29),
    DIRTY_EMBEDDED_BUFFER = BIT(30),
};

#define DSPMEM(b)                                                              \
    ((DSPMemory*) PTR(DSPRAM_PBASE + DSPRAM_DATA_OFF + b * DSPRAM_BANK_OFF))

// all the offsets are in 16 bit words
const u16 audio_pipe[16] = {
    15,
#define PUTADDR(name) offsetof(DSPMemory, name) >> 1
    PUTADDR(frame_count),
    PUTADDR(input_cfg),
    PUTADDR(input_status),
    PUTADDR(input_adpcm_coeffs),
    PUTADDR(master_cfg),
    PUTADDR(master_status),
    PUTADDR(output_samples),
    PUTADDR(intermediate_samples),
    PUTADDR(unk9),
    PUTADDR(unk10),
    PUTADDR(unk11),
    PUTADDR(unk12),
    PUTADDR(unk13),
    PUTADDR(unk14),
    PUTADDR(unk15),
#undef PUTADDR
};

void dsp_write_audio_pipe(DSP* dsp, void* buf, u32 len) {
    // writing resets the read position
    dsp->audio_pipe_pos = 0;
}

void dsp_read_audio_pipe(DSP* dsp, void* buf, u32 len) {
    if (dsp->audio_pipe_pos + len > sizeof audio_pipe) {
        lwarn("cannot read from audio pipe");
    }
    memcpy(buf, (void*) audio_pipe + dsp->audio_pipe_pos, len);
    dsp->audio_pipe_pos += len;
}

// the binary pipes are used for aac decoding
void dsp_write_binary_pipe(DSP* dsp, void* buf, u32 len) {
    if (len != 32) {
        lerror("unknown binary pipe write length %d", len);
        return;
    }
    aac_handle_request(dsp, buf, (void*) dsp->binary_pipe);
}

void dsp_read_binary_pipe(DSP* dsp, void* buf, u32 len) {
    if (len != 32) {
        lerror("unknown binary pipe read length %d", len);
        return;
    }
    memcpy(buf, dsp->binary_pipe, sizeof dsp->binary_pipe);
}

DSPMemory* get_curr_bank(DSP* dsp) {
    // the bank with higher frame count is the input buffer
    // and lower is output buffer
    // these are swapped every frame
    auto b0 = DSPMEM(0);
    auto b1 = DSPMEM(1);
    u32 fc0 = b0->frame_count;
    u32 fc1 = b1->frame_count;
    // handle frame count overflow
    if (fc1 == 0xffff && fc0 != 0xfffe) fc0 += 0x10000;
    if (fc0 == 0xffff && fc1 != 0xfffe) fc1 += 0x10000;
    if (fc0 > fc1) {
        memcpy(b1, b0, sizeof *b1);
        return b1;
    } else {
        memcpy(b0, b1, sizeof *b0);
        return b0;
    }
}

void reset_chn(DSP* dsp, int ch, DSPInputStatus* stat) {
    stat->active = 0;
    SETDSPU32(stat->pos, 0);
    stat->cur_buf = 0;
    FIFO_clear(dsp->bufQueues[ch]);
}

// buf id of out is set to 0 when no such buffer was found
// otherwise it will be the bufid parameter
void get_buf(DSPInputConfig* cfg, int bufid, BufInfo* out) {
    out->id = 0;
    if (bufid == cfg->buf_id) {
        if (!(cfg->dirty_flags & DIRTY_EMBEDDED_BUFFER)) return;
        cfg->dirty_flags &= ~DIRTY_EMBEDDED_BUFFER;
        out->paddr = GETDSPU32(cfg->buf_addr);
        out->len = GETDSPU32(cfg->buf_len);
        // embedded buffer start position is specified
        out->pos = GETDSPU32(cfg->play_pos);
        out->adpcm = cfg->buf_adpcm;
        out->looping = cfg->flags.looping;
        out->adpcm_dirty = cfg->flags.adpcm_dirty;
        out->id = cfg->buf_id;
    } else {
        for (int i = 0; i < 4; i++) {
            if (cfg->bufs[i].id != bufid) continue;
            // do not queue up buffers that were not marked as dirty
            // as these could contain old irrelevant data
            if (!(cfg->bufs_dirty & BIT(i))) continue;
            cfg->bufs_dirty &= ~BIT(i);
            out->paddr = GETDSPU32(cfg->bufs[i].addr);
            out->len = GETDSPU32(cfg->bufs[i].len);
            out->pos = 0;
            out->adpcm = cfg->bufs[i].adpcm;
            out->looping = cfg->bufs[i].looping;
            out->adpcm_dirty = cfg->bufs[i].adpcm_dirty;
            out->id = cfg->bufs[i].id;
            return;
        }
    }
}

// update any internally stored buffers that were modified
// externally
void update_bufs(DSP* dsp, int ch, DSPInputConfig* cfg) {
    FIFO_foreach(it, dsp->bufQueues[ch]) {
        auto old = it.p;
        BufInfo new = {};
        get_buf(cfg, old->id, &new);
        // check if the buffer was found
        if (new.id != old->id) continue;
        old->paddr = new.paddr;
        old->len = new.len;
        old->looping = new.looping;
    }
}

// queue new buffers that have been added
void refill_bufs(DSP* dsp, int ch, DSPInputConfig* cfg) {
    int curBufid;
    if (dsp->bufQueues[ch].size) {
        curBufid = FIFO_back(dsp->bufQueues[ch]).id + 1;
    } else {
        // the embedded buffer id might not always be 1
        if (cfg->buf_id) curBufid = cfg->buf_id;
        else curBufid = 1;
    }
    while (dsp->bufQueues[ch].size < FIFO_MAX(dsp->bufQueues[ch])) {
        BufInfo b;
        get_buf(cfg, curBufid++, &b);
        // the buffer was not found (end of queued data)
        if (b.id == 0) break;
        FIFO_push(dsp->bufQueues[ch], b);
    }
}

// spike: what the DSP keeps per channel between frames, after Citra/Azahar's HLE (source.cpp,
// interpolate.cpp, filter.cpp). Not in save states: a load starts these from silence.
//  - the resampler's two last input samples and its position between them (24 fractional bits), so a
//    rate other than 1 steps on smoothly from frame to frame. Before, every 160-sample frame was
//    stretched on its own with the rate's fraction thrown away: a seam each 4.9 ms (a 205 Hz buzz) and
//    the sound played slightly off speed;
//  - the gains of the last frame, ramped to new ones across a frame instead of stepping (zipper clicks);
//  - the simple and biquad filter histories.
#define DSP_FONE (1ull << 24)
typedef struct {
    s16 prev[2], cur[2];
    u64 fpos;
    float gain[3][4];
    bool gain_set;
    s16 sy1[2];
    s16 bx1[2], bx2[2], by1[2], by2[2];
} DSPChnState;
static DSPChnState g_chn[DSP_CHANNELS];
static bool g_dsp_gui_hist = true;

static void chn_state_reset(int ch) {
    g_chn[ch] = (DSPChnState) {};
    // two samples are pulled before the first output, so it starts on the first input sample
    g_chn[ch].fpos = 2 * DSP_FONE;
}

static inline s16 clamp16i(s32 v) {
    return v > INT16_MAX ? INT16_MAX : v < INT16_MIN ? INT16_MIN : v;
}

// the history the buffer was queued with, for the restart of a looping ADPCM buffer
static bool cfg_adpcm_of(DSPInputConfig* cfg, u16 id, ADPCMData* out) {
    if (id == cfg->buf_id) {
        if (!cfg->flags.adpcm_dirty) return false;
        *out = cfg->buf_adpcm;
        return true;
    }
    for (int i = 0; i < 4; i++) {
        if (cfg->bufs[i].id != id) continue;
        if (!cfg->bufs[i].adpcm_dirty) return false;
        *out = cfg->bufs[i].adpcm;
        return true;
    }
    return false;
}

void dsp_process_chn(DSP* dsp, DSPMemory* m, int ch, s32 (*bus)[FRAME_SAMPLES][4]) {
    auto cfg = &m->input_cfg[ch];
    auto stat = &m->input_status[ch];
    DSPChnState* st = &g_chn[ch];

    stat->sync_count = cfg->sync_count;

    u16 og_cur_buf = stat->cur_buf;

    // clear all the bits we dont care about
    cfg->dirty_flags &=
        (DIRTY_RESET | DIRTY_PARTIAL_RESET | DIRTY_EMBEDDED_BUFFER);

    // these are supposedly reset and "partial reset" flags
    // i dont know what the difference is
    if (cfg->dirty_flags & (DIRTY_RESET | DIRTY_PARTIAL_RESET)) {
        cfg->dirty_flags &= ~(DIRTY_RESET | DIRTY_PARTIAL_RESET);
        linfo("ch%d reset", ch);
        reset_chn(dsp, ch, stat);
        chn_state_reset(ch);
    }

    stat->active = cfg->active;

    s16 frame[FRAME_SAMPLES][2] = {};
    bool playing = false;

    // spike: the rate comes from game memory; MK7 hands over 0 now and then (a
    // segfault once), so clamp it and play nothing for such a frame
    float rate = cfg->rate;
    if (!(rate >= 0)) rate = 0; // NaN and negatives
    if (rate > 64) rate = 64;
    u64 step = (u64) (rate * DSP_FONE);

    if (!stat->active) {
        if (st->fpos != 2 * DSP_FONE || st->gain_set) chn_state_reset(ch);
        goto dsp_ch_end;
    }
    if (!step) goto dsp_ch_end;

    update_bufs(dsp, ch, cfg);
    refill_bufs(dsp, ch, cfg);

    if (!dsp->bufQueues[ch].size) goto dsp_ch_end;
    playing = true;
    { // the sample arrays below are sized at run time, so no goto may jump past them

    // input samples the frame pulls: one each time the position passes a whole sample, up to the last
    // output; what the last step carries over is pulled next frame
    u32 nSamples = (st->fpos + (FRAME_SAMPLES - 1) * step) >> 24;

    s16 lsamples[nSamples ? nSamples : 1];
    s16 rsamples[nSamples ? nSamples : 1];
    u32 curSample = 0;

    u32 rem = nSamples;
    while (rem > 0) {
        // no more data right now
        if (!dsp->bufQueues[ch].size) break;

        BufInfo* buf = &FIFO_peek(dsp->bufQueues[ch]);

        u32 bufRem = buf->len - buf->pos;
        if (bufRem > rem) bufRem = rem;

        linfo("ch%d playing buf %d at pos %d for %d samples", ch, buf->id,
              buf->pos, bufRem);

        if (!buf->paddr) {
            lwarn("null audio buffer");
            memset(&lsamples[curSample], 0, bufRem * sizeof(s16));
            memset(&rsamples[curSample], 0, bufRem * sizeof(s16));
            curSample += bufRem;
            buf->pos += bufRem;
        } else if (cfg->format.num_chan == 2) {
            switch (cfg->format.codec) {
                case DSPFMT_PCM16: {
                    s16(*src)[2] = PTR(buf->paddr);
                    for (int s = 0; s < bufRem; s++) {
                        lsamples[curSample] = src[buf->pos][0];
                        rsamples[curSample] = src[buf->pos][1];
                        curSample++;
                        buf->pos++;
                    }
                    break;
                }
                case DSPFMT_PCM8: {
                    // spike: 8-bit samples are the top byte of a 16-bit one (were played 256x too quiet)
                    s8(*src)[2] = PTR(buf->paddr);
                    for (int s = 0; s < bufRem; s++) {
                        lsamples[curSample] = src[buf->pos][0] * 256;
                        rsamples[curSample] = src[buf->pos][1] * 256;
                        curSample++;
                        buf->pos++;
                    }
                    break;
                }
                default:
                    lwarn("stereo adpcm?");
                    memset(&lsamples[curSample], 0, bufRem * sizeof(s16));
                    memset(&rsamples[curSample], 0, bufRem * sizeof(s16));
                    curSample += bufRem;
                    buf->pos += bufRem;
            }
        } else {
            switch (cfg->format.codec) {
                case DSPFMT_PCM16: {
                    // easy
                    s16* src = PTR(buf->paddr);
                    memcpy(&lsamples[curSample], &src[buf->pos],
                           bufRem * sizeof(s16));
                    memcpy(&rsamples[curSample], &src[buf->pos],
                           bufRem * sizeof(s16));
                    curSample += bufRem;
                    buf->pos += bufRem;
                    break;
                }
                case DSPFMT_PCM8: {
                    s8* src = PTR(buf->paddr);
                    for (int s = 0; s < bufRem; s++) {
                        lsamples[curSample] = src[buf->pos] * 256;
                        rsamples[curSample] = src[buf->pos] * 256;
                        curSample++;
                        buf->pos++;
                    }
                    break;
                }
                case DSPFMT_ADPCM: {
                    // https://github.com/Thealexbarney/DspTool/blob/master/dsptool/decode.c

                    // spike: an odd address starts inside an 8 byte block,
                    // after its index byte (a loop start: Donkey Kong Country
                    // Returns 3D). Taking that byte for an index turned the
                    // music into noise
                    u32 skip = buf->paddr & 1 ? buf->paddr & 7 : 0;
                    u8* src = PTR(buf->paddr - skip);
                    u32 blockPos = skip ? (skip - 1) * 2 : 0;
                    if (skip && buf->pos == 0) buf->adpcm.indexScale = *src;
                    // get back to where we were in the buffer
                    // i am assuming play pos does not count the index bytes
                    // as samples
                    blockPos += buf->pos;
                    src += (blockPos / 14) * 8;
                    if (blockPos % 14 > 0 || (skip && buf->pos == 0)) {
                        src += 1 + (blockPos % 14) / 2;
                    }

                    auto coeffs = m->input_adpcm_coeffs[ch];

                    for (int s = 0; s < bufRem; s++) {
                        // every 14 samples there is a new index
                        if (blockPos++ % 14 == 0 && !(skip && buf->pos == 0)) {
                            buf->adpcm.indexScale = *src++;
                        }

                        int diff =
                            (sbit(4))((buf->pos++ & 1) ? *src++ : *src >> 4);
                        diff <<= buf->adpcm.scale;
                        // adpcm coeffs are fixed s5.11
                        // samples are fixed s1.15

                        int sample =
                            coeffs[buf->adpcm.index][0] *
                                buf->adpcm.history[0] +
                            coeffs[buf->adpcm.index][1] * buf->adpcm.history[1];
                        // sample is now fixed s6.26
                        sample += BIT(10); // round instead of floor
                        sample >>= 11;     // make it s6.15
                        sample += diff;
                        // clamp sample back to -1,1
                        if (sample > INT16_MAX) sample = INT16_MAX;
                        if (sample < INT16_MIN) sample = INT16_MIN;

                        // update history
                        buf->adpcm.history[1] = buf->adpcm.history[0];
                        buf->adpcm.history[0] = sample;

                        lsamples[curSample] = sample;
                        rsamples[curSample] = sample;
                        curSample++;
                    }
                    break;
                }
                default:
                    memset(&lsamples[curSample], 0, bufRem * sizeof(s16));
                    memset(&rsamples[curSample], 0, bufRem * sizeof(s16));
                    curSample += bufRem;
                    buf->pos += bufRem;
            }
        }

        rem -= bufRem;

        if (buf->pos >= buf->len) {
            stat->prev_buf = buf->id;
            if (buf->looping) {
                buf->pos = 0;
                // spike: a loop starts again from the history it was queued with (Citra's
                // DequeueBuffer), not from where the decoder ended
                ADPCMData a;
                if (cfg->format.codec == DSPFMT_ADPCM && cfg_adpcm_of(cfg, buf->id, &a)) {
                    buf->adpcm.history[0] = a.history[0];
                    buf->adpcm.history[1] = a.history[1];
                }
            } else {
                BufInfo b;
                FIFO_pop(dsp->bufQueues[ch], b);
                // spike: the next buffer goes on from this one's decoder state only when it brings
                // none of its own
                if (dsp->bufQueues[ch].size &&
                    !FIFO_peek(dsp->bufQueues[ch]).adpcm_dirty)
                    FIFO_peek(dsp->bufQueues[ch]).adpcm = b.adpcm;
            }
        }
    }
    // the data ran out inside the frame: the rest is silence
    for (; curSample < nSamples; curSample++) {
        lsamples[curSample] = 0;
        rsamples[curSample] = 0;
    }

    if (dsp->bufQueues[ch].size) {
        stat->cur_buf = FIFO_peek(dsp->bufQueues[ch]).id;
        SETDSPU32(stat->pos, FIFO_peek(dsp->bufQueues[ch]).pos);
    } else {
        linfo("ch%d ending at %d", ch, stat->prev_buf);
        reset_chn(dsp, ch, stat);
    }

    // resample: linear between the last two input samples (polyphase is played as linear, as in
    // Citra), nearest takes the earlier one
    {
        u32 in = 0;
        u64 fpos = st->fpos;
        bool nearest = cfg->interp_mode == DSPINTRP_NEAREST;
        for (int s = 0; s < FRAME_SAMPLES; s++) {
            while (fpos >= DSP_FONE) {
                st->prev[0] = st->cur[0];
                st->prev[1] = st->cur[1];
                st->cur[0] = lsamples[in];
                st->cur[1] = rsamples[in];
                in++;
                fpos -= DSP_FONE;
            }
            if (nearest) {
                frame[s][0] = st->prev[0];
                frame[s][1] = st->prev[1];
            } else {
                s64 frac = fpos;
                s32 d0 = clamp16i(st->cur[0] - st->prev[0]);
                s32 d1 = clamp16i(st->cur[1] - st->prev[1]);
                frame[s][0] = st->prev[0] + (s16) ((frac * d0) >> 24);
                frame[s][1] = st->prev[1] + (s16) ((frac * d1) >> 24);
            }
            fpos += step;
        }
        st->fpos = fpos;
    }

    // per-source filters, simple then biquad (filter.cpp)
    if (cfg->filter & 1) {
        s32 b0 = cfg->simple_filter[0], a1 = cfg->simple_filter[1];
        for (int s = 0; s < FRAME_SAMPLES; s++) {
            for (int i = 0; i < 2; i++) {
                s16 y = clamp16i((b0 * frame[s][i] + a1 * st->sy1[i]) >> 15);
                st->sy1[i] = y;
                frame[s][i] = y;
            }
        }
    } else {
        st->sy1[0] = st->sy1[1] = 0;
    }
    if (cfg->filter & 2) {
        s32 a2 = cfg->biquad_filter[0], a1 = cfg->biquad_filter[1], b2 = cfg->biquad_filter[2],
            b1 = cfg->biquad_filter[3], b0 = cfg->biquad_filter[4];
        for (int s = 0; s < FRAME_SAMPLES; s++) {
            for (int i = 0; i < 2; i++) {
                s16 x = frame[s][i];
                s16 y = clamp16i((b0 * x + b1 * st->bx1[i] + b2 * st->bx2[i] + a1 * st->by1[i] +
                                  a2 * st->by2[i]) >>
                                 14);
                st->bx2[i] = st->bx1[i];
                st->bx1[i] = x;
                st->by2[i] = st->by1[i];
                st->by1[i] = y;
                frame[s][i] = y;
            }
        }
    } else {
        memset(st->bx1, 0, sizeof st->bx1 * 4);
    }

    // into the three intermediate mixes, four channels each (front L/R, rear L/R), gains ramped
    // across the frame when they changed (source.cpp MixInto)
    if (!(g_dsp_chn_disable & BIT(ch))) {
        for (int b = 0; b < 3; b++) {
            float g1[4], g0[4];
            bool any = false, ramp = false;
            for (int c = 0; c < 4; c++) {
                g1[c] = cfg->mix[b][c];
                if (!(g1[c] == g1[c]) || g1[c] > 64 || g1[c] < -64) g1[c] = 0;
                g0[c] = st->gain_set ? st->gain[b][c] : g1[c];
                if (g0[c] != g1[c]) ramp = true;
                if (g0[c] != 0 || g1[c] != 0) any = true;
                st->gain[b][c] = g1[c];
            }
            if (!any) continue;
            // one pass per channel with a gain, stepping the ramp instead of working it out per sample
            for (int c = 0; c < 4; c++) {
                if (g0[c] == 0 && g1[c] == 0) continue;
                int side = c & 1;
                if (!ramp) {
                    float g = g1[c];
                    for (int s = 0; s < FRAME_SAMPLES; s++) bus[b][s][c] += (s32) (g * frame[s][side]);
                } else {
                    float g = g0[c], dg = (g1[c] - g0[c]) * (1.f / (FRAME_SAMPLES - 1));
                    for (int s = 0; s < FRAME_SAMPLES; s++, g += dg)
                        bus[b][s][c] += (s32) (g * frame[s][side]);
                }
            }
        }
        st->gain_set = true;
    }
    }

dsp_ch_end:
    if (g_dsp_gui_hist) {
        for (int s = 0; s < FRAME_SAMPLES; s++) {
            FIFO_push(g_dsp_chn_hist[ch][0], playing ? frame[s][0] : 0);
            FIFO_push(g_dsp_chn_hist[ch][1], playing ? frame[s][1] : 0);
        }
    }

    // this bit is extremely important
    stat->cur_buf_dirty = stat->cur_buf != og_cur_buf;
}

// spike: a limiter instead of a hard clamp: peaks above the knee bend, so a raised volume does not crackle
static s16 soft_limit(float in) {
    const float knee = 24000.f, room = 32767.f - knee;
    float mag = in < 0 ? -in : in;
    if (mag <= knee) return in;
    g_clipped++;
    float over = (mag - knee) / room;
    mag = knee + room * (over / (1.f + over));
    return in < 0 ? -mag : mag;
}

s16 clamp16(s32 in) {
    if (in > INT16_MAX) return INT16_MAX;
    if (in < INT16_MIN) return INT16_MIN;
    return in;
}

void dsp_process_frame(DSP* dsp) {
    static bool init;
    if (!init) {
        init = true;
        // the per-channel sample history is only for the debugger's plots
        g_dsp_gui_hist = !getenv("SPIKE_NOGUI");
        for (int i = 0; i < DSP_CHANNELS; i++) chn_state_reset(i);
    }

    auto m = get_curr_bank(dsp);

    linfo("frame count=%d", m->frame_count);

    // the three intermediate mixes: 0 is the main one, 1 and 2 the aux buses (mixers.cpp)
    static s32 bus[3][FRAME_SAMPLES][4];
    memset(bus, 0, sizeof bus);

    for (int i = 0; i < 24; i++) {
        dsp_process_chn(dsp, m, i, bus);
    }

    // an aux bus the game takes for its own effects is handed over in the intermediate samples
    // (s32 pcm32[4][160] for each bus), and what the game put back there is mixed in instead; an
    // aux bus not taken goes straight to the output at its return volume. Before, both aux buses
    // and the rear channels were dropped, so sound routed there was missing
    s32(*inter)[4][FRAME_SAMPLES] = (void*) &m->intermediate_samples;
    for (int a = 0; a < 2; a++) {
        if (!m->master_cfg.aux_bus_enable[a]) continue;
        static s32 ret[FRAME_SAMPLES][4];
        for (int s = 0; s < FRAME_SAMPLES; s++)
            for (int c = 0; c < 4; c++) ret[s][c] = inter[a][c][s];
        for (int s = 0; s < FRAME_SAMPLES; s++)
            for (int c = 0; c < 4; c++) inter[a][c][s] = bus[a + 1][s][c];
        memcpy(bus[a + 1], ret, sizeof ret);
    }

    float vol[3] = {m->master_cfg.master_vol, m->master_cfg.aux_vol[0], m->master_cfg.aux_vol[1]};
    for (int b = 0; b < 3; b++)
        if (!(vol[b] == vol[b]) || vol[b] > 64 || vol[b] < 0) vol[b] = 0;
    // the output format counts only once the game has set it (its dirty bit): stereo until then
    static bool mono;
    if (m->master_cfg.flags & BIT(26)) mono = m->master_cfg.output_mode == 0;

    float mixer[FRAME_SAMPLES][2] = {};
    for (int b = 0; b < 3; b++) {
        if (vol[b] == 0) continue;
        for (int s = 0; s < FRAME_SAMPLES; s++) {
            float l = vol[b] * (float) (bus[b][s][0] + bus[b][s][2]);
            float r = vol[b] * (float) (bus[b][s][1] + bus[b][s][3]);
            if (mono) l = r = (l + r) * 0.5f;
            mixer[s][0] += l;
            mixer[s][1] += r;
        }
    }

    if (g_dsp_gui_hist) {
        for (int s = 0; s < FRAME_SAMPLES; s++) {
            FIFO_push(g_dsp_hist[0], mixer[s][0]);
            FIFO_push(g_dsp_hist[1], mixer[s][1]);
        }
    }

    s16 final[FRAME_SAMPLES][2];
    float uv = ctremu.volume / 100.f;
    for (int s = 0; s < FRAME_SAMPLES; s++) {
        final[s][0] = soft_limit(mixer[s][0] * uv);
        final[s][1] = soft_limit(mixer[s][1] * uv);
    }

    if (ctremu.audio_cb) ctremu.audio_cb(final, FRAME_SAMPLES);
}

void dsp_reset(DSP* dsp) {
    dsp->audio_pipe_pos = 0;
    for (int i = 0; i < DSP_CHANNELS; i++) {
        FIFO_clear(dsp->bufQueues[i]);
        chn_state_reset(i);
    }
}
