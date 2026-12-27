# PIPELINE_NOTES — pitfalls, diagnostics, and the reasoning behind each choice

Everything here was learned the hard way on a DGX Spark (GB10, arm64, Blackwell-class
GPU, Ubuntu, no sudo). Each note is a failure mode that is *silent* or *misleading* unless
you know to look for it.

## 0. Why torch-free (the whole reason this repo exists)

3DGS is normally trained with PyTorch + CUDA. On GB10 that is **impossible**: the PyTorch
aarch64 CUDA wheel index stops at **cu126** (pre-Blackwell, max sm_90); the cu128/cu130
indexes carry only torch 2.0.1 for aarch64. There is no Blackwell-capable aarch64 torch.
So original-3DGS / gsplat / nerfstudio are all out.

**Brush** (ArthurBrussee/brush) is a Rust + wgpu/Vulkan 3DGS trainer. It compiles natively
on arm64 and drives the GPU through Vulkan compute — the same API the renderer uses — so
it sidesteps CUDA/torch entirely. `cargo build --release -p brush-cli` (~6 min, 20 cores;
`cubecl` is the long pole). No prebuilt aarch64-linux binary exists; you build from source.

## 1. The decoy-`ilst` trap (wrong intrinsics → wrecked SfM)

COLMAP's default focal guess (1.2 × max_dim) can be ~2× off and *silently* ruins the
reconstruction. Phone videos carry the true lens in a QuickTime `meta/ilst` atom — but an
iPhone MOV can contain a **second `ilst`-like byte run inside `mdat`** with *different,
wrong-lens* metadata. `data.find(b'ilst')` grabs the decoy.

- Observed: decoy said main **25 mm f/1.48**; the real `moov/meta/ilst` said **ultra-wide
  14 mm f/2.2**. Using the decoy → wrong focal → bad reconstruction.
- **Rule:** walk the atom tree from offset 0 (ftyp/mdat/moov) and read the `ilst` inside
  `moov/meta`. Never trust the first `b'ilst'` hit.
- Cross-check the decoded lens against (a) what the user says they shot and (b) the frame's
  apparent FOV. If metadata and reality disagree, investigate *before* rerunning SfM.
- `fx_px = (W/2)·f_eq/18`; COLMAP factor `= f_eq/36` (25 mm → 0.6944 → fx ≈ 1333 @1920 w).

## 2. Pin-vs-refine focal: two opposite failure modes

Decided by **trajectory health + rigid-object geometry**, NOT by metadata agreement alone.

- **(a) Drift** — on crowd/blur/pan-heavy scenes, bundle adjustment walks focal to a
  nonexistent lens. Observed: init 1280 → 915 px (~17 mm-equiv), squashing depth ~31 %,
  visibly distorted cloud. Guard: `--Mapper.ba_refine_focal_length 0` (pin).
- **(b) Forced tear** — if the *pinned* metadata focal is wrong, BA has nowhere to put the
  residual and **tears the trajectory** at weakly-constrained rigid regions: a jump that
  mimics matcher aliasing. Observed: pinning an ultra-wide estimate at 746.7 px tore a
  closed loop 2.6 u = **34.5× the median step** right at a train float.
- **Diagnostic — rigid object as calibration probe:** a rigid object of *known shape*
  (train wheels = true circles on a fixed axle, straight trim lines, flat panels) that
  renders warped/elliptical/doubled/ghosted is a **calibration** signal. Matcher aliasing
  bends soft/repetitive texture; it does *not* systematically misshape a rigid known-shape
  object. On that signal, suspect the pinned intrinsics.
- **Fix without re-extracting** (mapper on a DB *copy*):
  `cp db.db db8.db && $C mapper --database_path db8.db ... --Mapper.ba_refine_focal_length 1 --Mapper.ba_refine_principal_point 1`.
- **Gate it:** `scripts/validate_traj.py`. A refined focal >10 % off metadata is a
  **correction, not drift**, when jump ratio ≤ 5× and the loop closes. Observed: 746.7 →
  833 px, k1 → ~0, max step 34.5× → 1.5× median, loop (11↔358) still 0.034 u. A refined
  model that ALSO fails the gate is drift — restore the pinned value.
- Dense must be re-run from new poses either way (depth maps are pose-bound).

## 3. COLMAP version + directory traps

- **3.11, never 4.x, for mapping.** The 4.2.1 conda build's incremental pipeline collapses
  after ~10 registered frames ("structure-less fallback"); the final global BA wrecks the
  model — saved with ~6 points, 0.0 px error, **EXIT 0**. 3.11 + corrected intrinsics +
  exhaustive matching registered 104/104 (0.95 px reproj).
- **4.x renamed option namespaces:** `--SiftExtraction.use_gpu` → `--FeatureExtraction.use_gpu`,
  matching under `--FeatureMatching.*`. Algorithm-specific options kept their names. Check
  `--help` before assuming 3.x syntax.
- **4.x `mapper` SIGABRTs** (exit 134) with "`output_path` is not a directory" unless the
  dir exists — `mkdir -p sparse/0` first. Same trap in 3.11 `model_converter
  --output_type TXT`: `mkdir -p <out_dir>` before converting, or it aborts *after* all the
  heavy work finished (check artifacts before re-running anything).
- **`patch_match_stereo` does NOT create `stereo/depth_maps/`.** If missing, every depth
  write fails (`Check failed ... is_open()`, but exit 0) and fusion emits a **229-byte empty
  PLY**. `mkdir -p stereo/depth_maps stereo/consistency_graphs` first. Never move/delete the
  `stereo/` dir — `patch-match.cfg` lives there (written by image_undistorter); a missing
  cfg aborts patch_match immediately.
- **LightGlue matcher in conda builds crashes** (missing
  `libonnxruntime_providers_shared.so`) — use SIFT brute force.

## 4. The C = −Rᵀt convention (bit twice)

COLMAP world→cam is `x_cam = R·X + t`, so camera **centers** MUST be `C = −Rᵀ·t`. A
transposed implementation (`−(R·t)`) yields a plausible-looking but wrong trajectory (12 u
off in a walking scene), and the bbox-containment sanity check **cannot** catch it (both
conventions land inside the huge cloud bbox). Verify numerically against `−Rᵀt` and
cross-check loop closure / path shape against the actual video. `make_cameras.py` asserts
`C = −Rᵀt` per frame against the trajectory's stored `C`.

## 5. The viewer's camera convention (derived, not guessed)

The antimatter15 viewer's `getViewMatrix(camera)` looks like it returns a "camToWorld"
matrix, and the obvious guess (`rotation = R_w2c`, `position = t`) is **wrong** — it renders
a black screen with a few stray splats (the camera points at empty space). Derivation:

- The vertex shader does `cam = view * worldPos` → `u_view` must be **world→cam**.
- `getViewMatrix` writes a flat row-major array that the GPU reads **column-major**, so the
  effective rotation is `camera.rotationᵀ` and the translation is `−camera.rotationᵀ·position`.
- For that to be a valid world→cam matrix: `camera.rotationᵀ = R_w2c` → **`camera.rotation =
  R_c2w`** (the camera axes as *columns*: `rotation[j] = [right[j], down[j], fwd[j]]`), and
  **`camera.position = C`** (the camera *center*, not `t`).
- Check: a point at C maps to `R_w2c(C−C) = 0` (camera origin); forward geometry → +z. ✓
- Confirmed against the stock demo camera[0]: its `down` axis ≈ +Y and its `position` is a
  small camera-center-like vector — exactly this convention.

`make_cameras.py` emits this and asserts the axes equal the rows of `qvec_to_R(q)` and that
`C = −R_w2cᵀ t`. Getting this backwards is the single most confusing failure in the whole
chain (black screen, no error), so it's documented here.

## 6. The download-progress bug (why "phone stuck on the loading cube" was a FEEDBACK bug)

The stock viewer's `#progress` bar is driven by **splat count** (`vertexCount`), which stays
**0 for the entire PLY download** — the page shows the loading cube with zero feedback, so a
70 MB file looks hung. This read as "the phone can't handle it" until the user clarified the
real need was a **progress bar**. Fixed by tracking **bytes**:
- capture `totalBytes` from `content-length`; `showDownload(got)` sets bar width =
  `got/totalBytes` and a label `Downloading scene… N% (X.X MB / Y.Y MB)`;
- call it inside the reader loop after each chunk;
- after the loop: bar → 100 %, label → `Download complete — processing splats…` (the
  worker's `processPlyBuffer` + sort is a *second* visible stall);
- in the render loop: when `vertexCount > 0`, hide bar + label;
- in `main().catch`: hide them so errors are readable.

**Verify under a simulated slow network** (CDP `Network.emulateNetworkConditions`,
`downloadThroughput=2000000`): the label must climb monotonically with correct MB counts,
then flip to "processing", then render. A local-network download is too fast to observe.

## 7. The loading cube is a client-side state, not a server fault

A **blue cube** in the viewer = the loading spinner (`vertexCount === 0`). With the progress
patch in: cube + *moving* bar = still downloading (normal for a large file); cube +
*static/missing* bar = a real stall. An HTTP 200 on the PLY proves nothing about the client
either way. Diagnose before shrinking anything.

The render loop drives the worker depth-sort via `requestAnimationFrame`. A
**hidden/background tab freezes rAF** → the worker never receives a `view` message after the
buffer is set → stuck on the cube with **no error**. To verify: `Page.bringToFront`, then
stamp `document.title` inside `worker.onmessage` on depthIndex arrival (the `camid` element
is cleared every frame; the title persists).

## 8. The harness-browser software-WebGL melt

Headless/software-WebGL browsers (the managed automation browser, headless chromium) render
**~1 M splats at a few fps** and can spike the GPU process to **400–600 % CPU** and wedge CDP
for *every* session (all `Runtime.evaluate` calls time out). A real phone/desktop GPU is
completely unaffected — this is a harness artifact, **not** evidence about the asset.

- **Recovery:** `ps --sort=-pcpu` to find the spinning chrome child, kill its **ROOT** browser
  process (children die with it; the daemon respawns a fresh browser on the next call),
  confirm CPU returns to baseline. Never leave a wedged harness browser running beside an
  inference server.
- Daemon IPC timeouts on `js()` right after opening a heavy splat tab are **expected** while
  the worker sorts — wait ~60–90 s before declaring anything broken.
- **Headless chromium does not complete the worker sort** (fetch + million-vertex
  `processPlyBuffer` + sort don't finish under virtual time). Verify in a REAL browser session.
- **Offline fallback** when live render verification is blocked: scan the PLY (vertex count,
  row bytes = 56 stripped, sampled bbox, opacity/scale/f_dc means+maxes — healthy: opacity
  mean ~0.15–0.25, scale mean ~0.01, no NaN/degenerate rows) and lean on a previously
  render-verified version of the same pipeline. Label the verification level honestly.

## 9. Splat density ↔ coverage (why the demo ships the full 4.78 M master via LFS)

Splat scale in this scene is ~0.01 world units, so **surface coverage scales with splat
count**: 250 k ≈ 12 % coverage (mostly holes → reads as noise/black), 500 k ≈ 25 % (soft),
~1.25 M ≈ 62 % (crisp), and the full **4.78 M ≈ 100 %** (no holes). The blend is
premultiplied-alpha accumulation (`ONE_MINUS_DST_ALPHA, ONE`), so density directly drives how
solid the scene reads. The stripped DC-only **4.78 M / 268 MB** master (`scene_v1_30000_web.ply`) is
therefore the demo default — tracked with **Git LFS** so git history stays a ~130-byte pointer (GitHub Pages
serves LFS pointers, not content, so `.github/workflows/pages.yml` materializes the binary
for the deploy). `scene_web_v3.ply` (70 MB) and `scene_demo.splat` (16 MB) remain faithful
even-subsample fallbacks.

**The 4096 texture-cap fix — what makes 4.78 M splats render on phones.** The viewer packs
splat attributes into one GPU texture at a fixed splats-per-row, read back in the vertex
shader with bit-masks (`index & mask` → x, `index >> shift` → y). The stock layout used 1024
splats/row (texture width 2048); at 4.78 M splats that forces a **2048×4673** texture — over
the **4096 `MAX_TEXTURE_SIZE`** cap on many mobile GPUs, so `texImage2D` fails and the scene
renders black with *no error*. Fix: pack **2048 splats/row** (texture width 4096, shader masks
`0x7ff` / `>>11`), halving the height to **4096×2337** — under the cap. Splat *i* still maps
to linear texel `2i` (the worker writes `texdata_f[8i]`), so the layout stays consistent; the
scene was verified to render coherently after the change. This is why the default can be the
full-density model instead of a downsample.

## 10. GPU co-tenancy & job discipline

- Before a long GPU job (PatchMatch, Brush), check `nvidia-smi` for other consumers. On
  unified-memory GB10, COLMAP+Brush fit alongside big inference (~48 GB headroom), but **ask
  the user** whether to run alongside / wait / stop — never silently contend with or kill
  their work. If a question times out unanswered, proceed ALONGSIDE (the non-destructive
  option) and state that choice.
- **Run heavy one-shot COLMAP/Brush steps in a FOREGROUND terminal**, not `background=true`.
  Background workers run in a memory-capped cgroup; fusion/mapper get SIGKILLed (exit 137,
  `dmesg` shows `CONSTRAINT_MEMCG`) even with tens of GB free — and can die *during the final
  PLY write* after compute completed. Foreground is also faster under co-tenancy (no swap
  thrash: one fusion measured 2.8 min foreground vs 5.8 min background).
- **Quote ETAs from steady-state rate**, not the first items (cold-start makes the first few
  ~20× slower; extrapolating overestimated a ~6-min job as an hour).

## 11. Privacy & versioning (user rules, Dec 2026)

- **Source footage never goes in git** — identifiable people + embedded GPS metadata.
  `.gitignore` blocks `*.mov`/`*.mp4`. Teaser GIFs cut from source footage need a strict
  frame-strip privacy verification (contact-sheet scan → candidate window → verify the FINAL
  gif's frames, not spot-checks; people move between samples).
- **Never overwrite previous artifacts** — increment version names (v1, v2, v3…), keep old
  versions available, maintain `VERSIONS.md` lineage, and state the version on delivery.
- **Verify documentary claims** (durations, frame counts, sizes) with `ffprobe`/`ls` before
  writing them into README/VERSIONS — never from memory. Cross-check: frames × extraction fps
  must equal the stated duration.
- **Deliver links as BARE urls** with the page's own defaults pointing at the current best
  asset; multi-param `?a=1&b=2` urls get mangled in chat→browser transit and surface as a
  JSON-parse error that looks like a data bug but isn't.