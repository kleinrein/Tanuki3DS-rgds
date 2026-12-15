# RG DS performance checks

## Mario Kart 7 on 15 December 2026

Both builds use the same ARM64 release flags, bundled SDL and Mesa 25.2.8, Performance power mode and 1× internal resolution. The baseline is `5283ecb`. These are individual runs. Each handheld has a different race checkpoint and shader list, so compare builds within a row.

| Device | Programs | Cold start to frame 360, baseline → new | Race main thread, baseline → installed | Installed race FPS |
| --- | ---: | ---: | ---: | ---: |
| RG DS | 437 | 15.85 → 8.24 s | 12.17 → 11.11 ms | 59.99 |
| RG DS Plus | 196 | 13.13 → 9.12 s | 9.96 → 9.40 ms | 59.99 |

The launch measurement includes the first six seconds of emulated play. It exercises rebuilding a known shader list after a driver change. The race numbers average the last 20 half-second log windows. The installed builds presented 613 and 612 images during those windows with zero drops. The original RG DS fell to about 46 FPS in the heavier scene at 2×, so keep resolution selectable.

## Repeating the checks

Use the RG DS launch environment with a separate copy of the game home, its shader and JIT lists, and a fresh control file. Keep autosave off and use a copy of a current format-2 checkpoint. The OS wrapper sets its own Mesa cache location, so point a private copy of the wrapper at a fresh cache for each cold test.

1. Start from boot with `SPIKE_WARMALWAYS=1 SPIKE_QUIT_AT=360`. Measure process elapsed time. Repeat with the same cache and without forcing a rebuild. Check the driver stamp and the program count. The background pass writes its stamp only after the full list is built, which can take longer than this short test.
2. Load the same in-race state with `RGDS_NATIVE_AUTOLOAD=1` and `RGDS_AUTOSTATE_FILE` set to the copy. Replay the same `SPIKE_INPUT` file for at least 1,200 frames. Check FPS, main thread time, worker busy time, `pt` presented/dropped/held, and audio queue empties. Inspect captures from both panels separately.
3. Use `RGDS_STATE_AGAIN` to write a second file immediately after loading. Compare the decompressed chunks with the RG DS tool `tools/tanuki3ds/state-diff.py`. Repeat with the previous engine reading the new file. On both devices all 13 non-picture chunks matched. Five bytes in PICS changed on the first round trip. The reverse pass was byte-identical.

## Controls

- Separate shader programs compile in the background. `SPIKE_BLOCKWARM=1` restores the startup wait during a rebuild. The linked program path keeps the wait.
- The handheld defaults to Mesa's database cache. It lives beside the old multi-file cache and does not remove it. Set `MESA_DISK_CACHE_DATABASE=false` to return to the old cache. Switching formats may require a rebuild.
- The sharp linear filter uses the actual output pixel footprint. Integer fit and the linear filter remain available. Test both the 640×480 and 1024×768 displays when changing the filter.
