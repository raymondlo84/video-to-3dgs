# REPLICATE — phone video → interactive 3D Gaussian Splatting

A complete, no-skipped-steps guide to reproducing this pipeline on an arm64 Linux box
with an NVIDIA GPU (validated on a DGX Spark / GB10, Ubuntu, no sudo). Every step has a
**✓ Verify** gate — do not skip them; each one catches a failure that would otherwise
silently poison everything downstream.

**What you need**
- A handheld video of a static-ish scene (~1–3 min, walk-through). *Avoid crowds if you
  can; they ghost.*
- `ffmpeg`, `git`, `cargo` (Rust ≥ 1.88), a Vulkan ICD (`/usr/share/vulkan/icd.d/nvidia_icd.json`).
- ~40 GB disk for one scene, ~3 h of GPU (co-tenanted with other work is fine).
- No PyTorch, no cloud services. (See *Why torch-free* in PIPELINE_NOTES.)

> **Privacy first:** the source video of a public place contains identifiable people and
> may embed GPS. It never goes in git (`.gitignore` blocks `*.mov`/`*.mp4`). Keep it local.

---

## 0. Install COLMAP 3.11 (conda-forge, no sudo)

```bash
curl -Ls https://micro.mamba.pm/api/micromamba/linux-aarch64/latest -o /tmp/mm.tar.bz2
tar -xjf /tmp/mm.tar.bz2 -C /tmp bin/micromamba
export MAMBA_ROOT_PREFIX=$HOME/.mamba
/tmp/bin/micromamba create -y -p $HOME/colmap-env -c conda-forge "colmap=3.11"
C=$HOME/colmap-env/bin/colmap; $C -h | head -1
```
**✓ Verify:** prints `COLMAP 3.11`. **Use 3.11, never 4.x** — the 4.2.1 incremental
mapper collapses on crowd/repetitive-texture scenes ("structure-less fallback", exits 0
with ~6 points). The LightGlue matcher in conda builds is broken (missing onnxruntime
shared lib) — use SIFT brute force.

## 1. Sample frames

```bash
mkdir -p work/frames
ffmpeg -i video.mov -vf "fps=4,scale=1920:-2" -q:v 2 work/frames/%05d.jpg
```
**✓ Verify:** `ls work/frames | wc -l` ≈ (video seconds × 4). For the demo scene: a
132 s 4K walk → 396 frames at 1920×1080. Downscaling to ≤1920 px keeps GPU SIFT fast.
Use `fps=8` if you need more density on distant/sparse regions (2× frames → ~2–4× the
mapping time).

## 2. Get the TRUE lens intrinsics from the phone metadata (critical)

COLMAP's default focal guess (1.2 × max_dim) can be ~2× off and silently wrecks the
reconstruction. iPhone/Android videos carry the real lens in a QuickTime `meta/ilst`
atom. Parse it (walk the atom tree from offset 0 — **never** `data.find(b'ilst')`, which
grabs a decoy inside `mdat` with different, wrong-lens values):

```bash
python3 scripts/get_camera_metadata.py video.mov   # from video-to-3d-slam, or inline:
```
Read `com.apple.quicktime.camera.focal_length.35mm_equivalent` (e.g. "25") and the
f-number. Then `fx_px = (W/2)·f_eq/18`, and the COLMAP factor `= f_eq/36` (25 mm →
0.6944 → fx ≈ 1333 px @1920 w). Cross-check against what the user says they shot and
the frame's apparent FOV.

**✓ Verify:** the decoded focal is physically sane (phone main ≈ 24–28 mm equiv;
ultra-wide ≈ 13–16 mm). If metadata and reality disagree, stop and investigate before
mapping.

## 3. Sparse SfM

```bash
C=$HOME/colmap-env/bin/colmap; cd work
FACTOR=0.694   # from step 2 (f_eq/36)
$C feature_extractor --image_path frames --database_path db.db \
  --ImageReader.single_camera 1 --ImageReader.camera_model SIMPLE_RADIAL \
  --ImageReader.default_focal_length_factor $FACTOR \
  --SiftExtraction.use_gpu 1 --SiftExtraction.max_image_size 1920
$C exhaustive_matcher --database_path db.db --SiftMatching.use_gpu 1
mkdir -p sparse/0
$C mapper --database_path db.db --image_path frames --output_path sparse \
  --Mapper.multiple_models 0 --Mapper.init_num_trials 500 --Mapper.min_num_matches 10 \
  --Mapper.ba_refine_focal_length 0
```
- Exhaustive matching up to ~400 frames is fast and far more robust than sequential on
  these scenes (observed: sequential+good-K → 5 images; exhaustive+good-K → 104/104).
- If the GPU is held by another consumer, `exhaustive_matcher` can OOM ("Not enough GPU
  memory") **but still exit 0** — always check `sqlite3 db.db "SELECT COUNT(*) FROM
  matches"`. Fall back to `--SiftMatching.use_gpu 0` (CPU exhaustive at ~400 frames is
  ~18 min) and re-extract with `--SiftExtraction.max_num_features 8192` for longer tracks.

**✓ Verify (trajectory gate — run BEFORE dense):**
```bash
python3 scripts/validate_traj.py sparse/0 images/   # C = −Rᵀt, name order, jump ratio, loop gap
```
Expect ~100 % registration, mean reproj 1–1.5 px, focal ≈ the metadata value, max/median
step ratio ≤ 5, loop closes. **Pin-vs-refine decision:** if a *rigid known-shape object*
(train wheels = true circles, straight trim) renders warped/elliptical/doubled, that is a
**calibration** signal, not matcher noise — re-map on a DB *copy* with
`--Mapper.ba_refine_focal_length 1 --Mapper.ba_refine_principal_point 1`. A refined focal
>10 % off metadata is a **correction** (not drift) when the jump ratio ≤ 5× and the loop
closes. Pin (`ba_refine_focal_length 0`) only when the metadata focal is trusted *and* the
trajectory is already clean. (Demo scene: pinned ultra-wide 746.7 px **tore** a closed loop
2.6 u = 34× median step; refining → 833 px, k1≈0 dropped it to 1.5× median, loop closed.)

## 4. Dense reconstruction

```bash
$C image_undistorter --image_path frames --input_path sparse/0 --output_path dense/undist
mkdir -p dense/undist/stereo/depth_maps dense/undist/stereo/consistency_graphs   # MANDATORY
$C patch_match_stereo --workspace_path dense/undist \
  --PatchMatchStereo.max_image_size 1920 --PatchMatchStereo.gpu_index 0 \
  --PatchMatchStereo.window_radius 4 --PatchMatchStereo.num_samples 12 \
  --PatchMatchStereo.num_iterations 5
$C stereo_fusion --workspace_path dense/undist --output_path dense/fused.ply \
  --StereoFusion.min_num_pixels 6 --StereoFusion.max_reproj_error 2.0
```
- **The `mkdir` is not optional.** COLMAP 3.x never creates `stereo/depth_maps/`; without
  it every depth write fails (logged, but exit 0) and fusion emits a ~229-byte empty PLY.
  Never move/delete `dense/undist/stereo/` — `patch-match.cfg` lives there.
- Quality/speed per image: fast 3/8/4 ≈ 12 min/100 frames; balanced 4/12/5 (above) ≈ 2–3×
  that; COLMAP defaults 5/15/5 ≈ 4×.
- **Run heavy one-shot steps (patch_match, stereo_fusion, mapper) in a FOREGROUND
  terminal**, not a background job. Hermes/background workers run in a memory-capped
  cgroup; fusion/mapper get SIGKILLed (exit 137, `dmesg` shows CONSTRAINT_MEMCG) even with
  tens of GB free — sometimes *after* the compute finished, during the final PLY write.
  If that happens the depth maps are cached: re-run only `stereo_fusion` (minutes).

**✓ Verify:** `fused.ply` is tens of MB, not ~229 bytes.

## 5. Outlier filter → init.ply

```bash
python3 scripts/radius_filter.py dense/fused.ply dense/fused_clean.ply 5 12   # adaptive ROR
# optional second stage for clustered crowd ghosts:
python3 scripts/cc_filter.py dense/fused_clean.ply dense/fused_cc.ply 0.1 100
```
`radius_filter.py` self-calibrates the neighbor radius (no per-scene constants), removes
isolated specks, keeps >99 % of real geometry. On a *validated clean* trajectory the fused
cloud is already nearly ghost-free (measured: ROR removed 0.4 %, CC 0.05 %) — if filtering
removes a lot, **fix the trajectory**, don't filter harder.

Copy the result to where Brush will find it, named exactly `init.ply`:
```bash
cp dense/fused_clean.ply  scene/init.ply
```
**✓ Verify:** point count is sensible (demo: 6,494,091 after radius filter, from a
6.5 M→ filtered cloud). `init.ply` **must be in the same world frame as `sparse/0`** —
it is (both come from the same COLMAP run).

## 6. Build Brush (Rust/wgpu-Vulkan 3DGS trainer)

```bash
git clone https://github.com/ArthurBrussee/brush && cd brush
cargo build --release -p brush-cli        # ~6 min on 20 cores; cubecl is the long pole
```
- No prebuilt aarch64-linux binary exists — you must build from source.
- `brush-cli` = headless trainer (what you want). `brush-app` = GUI viewer (needs a display).
- Requires Rust ≥ 1.88 and a working Vulkan ICD.

**✓ Verify:** `./target/release/brush-cli --help` runs. **Smoke-test the whole chain on a
tiny run first** (validates Vulkan init, COLMAP load, init.ply seeding, export in minutes):
```bash
brush-cli scene --max-frames 32 --total-train-iters 300 --export-path /tmp/smoke/ --export-name s_{iter}.ply
```

## 7. Lay out the dataset and train

Brush expects:
```
scene/
  images/*.jpg                     # the frames from step 1
  sparse/0/{cameras,images,points3D}.bin
  init.ply                         # the dense cloud from step 5
```
```bash
# (assemble scene/ by copying images/, sparse/0/, init.ply — see scripts/ in video-to-3d-slam)
brush-cli scene \
  --subsample-points 2 \
  --total-train-iters 30000 \
  --export-every 2500 \
  --export-path exports/ \
  --export-name "scene_v1_{iter}.ply" \
  --seed 42
```
- `--subsample-points 2` halves the init cloud for speed; drop to `1` for max quality.
- SIMPLE_RADIAL cameras map natively (Brush converts to RadialTangential8).
- Rate reference: ~15 min / 2500 iters on 396 frames @1920 **while co-tenanted** with a
  ~80 GB inference server at 95 % GPU util. ~3 h for 30 k. Checkpoint exports land every
  `--export-every` iters, so you can pull an intermediate model at any point.
- **Quote ETAs from the steady-state rate, not the first items** (cold-start page-cache /
  grid-allocation makes the first few ~20× slower).
- **GPU co-tenancy:** before a long run, `nvidia-smi` for other consumers. On unified-memory
  GB10 COLMAP+Brush fit alongside big inference (~48 GB headroom), but ask the user whether
  to run alongside / wait / stop — never silently contend. If a question times out, proceed
  ALONGSIDE (non-destructive) and say so.

**✓ Verify:** `exports/scene_v1_30000.ply` exists and is ~1 GB (demo: 1.13 GB, 4,784,816
splats, 59 properties / 236 B per splat, SH degree 3). The PLY header carries `comment`
lines (Exported from Brush / Vertical axis / SH degree / SplatRenderMode) that web viewers
ignore.

## 8. Ship to the web

The viewer renders **DC colour only** (`f_dc`), so the 45 higher-order SH coefficients are
dead weight. Strip to the 4.78 M / 268 MB master (the demo default — no subsampling needed); lighter fallbacks are optional:

```bash
# 8a. strip higher-order SH: 59 props / 236 B → 14 props / 56 B per splat (~4.2× smaller).
#     The stripped 4.78 M-splat / 268 MB master IS the demo default:
python3 scripts/strip_frest.py exports/scene_v1_30000.ply scene_v1_30000_web.ply
# 8b. (optional) lighter fallbacks — same model, fewer splats:
python3 scripts/subsample_ply.py scene_v1_30000_web.ply scene_web_v3.ply T:1250000   # 70 MB
python3 scripts/subsample_ply.py scene_v1_30000_web.ply web/scene_500k.ply T:500000
python3 scripts/ply2splat.py web/scene_500k.ply scene_demo.splat                        # 16 MB
```
**✓ Verify the strip before shipping** — `strip_frest.py` had two row-offset bugs caught
only by a read-back check. Confirm first/mid/last vertex field-match against the original
for x,y,z,scale,opacity,rot,f_dc:
```bash
python3 scripts/scan_ply.py web/scene.ply   # vc, row bytes (56), bbox, opacity/scale/f_dc stats
```
Healthy ranges: opacity mean ~0.15–0.25, scale mean ~0.01, no NaN/degenerate rows.

**Sizing for the web.** Splat scale ~0.01 u ⇒ coverage scales ~linearly with count:
250 k ≈ 12 % (holes), 500 k ≈ 25 % (soft), ~1.25 M ≈ 62 % (crisp), the full 4.78 M ≈ 100 % (the default). Keep HQ files alongside
under distinct names; **never overwrite a previous version** (see VERSIONS.md).

## 9. View it

The viewer (repo root — `index.html` + `main.js` + `cameras.js` + `scene_v1_30000_web.ply`) is the
patched [antimatter15/splat](https://github.com/antimatter15/splat) viewer. Serve over HTTP
(`file://` blocks `fetch`):
```bash
python3 -m http.server 8791 --bind 0.0.0.0   # from the repo root
# open http://<host>:8791/  — loads scene_v1_30000_web.ply (268 MB) + cameras.js by default
```
Or point at any asset: `?url=scene_web_v3.ply` (70 MB) / `?url=scene_demo.splat` (16 MB) fallbacks, or `?url=<other>`. Patches applied here (see PIPELINE_NOTES):
1. **Byte-based download progress** — the stock bar tracks *splat count*, which reads 0 %
   for the entire PLY download, so a large file looks hung. Replaced with a byte-accurate
   bar + "Downloading scene… N% (X.X MB / Y.Y MB)" label + a "processing splats…" phase.
2. **Scene-matched cameras** — `cameras.js` (from `make_cameras.py`) feeds the real COLMAP
   trajectory so the idle carousel and number-key navigation fly the actual walk-through.
3. **Viewport-correct intrinsics** — the stock `resize()` passes native `camera.fx` against
   `innerWidth`, so FOV/splat size are only right at the native width; rescaled by
   (viewport/native) so it's correct on a phone.

**✓ Verify in a REAL browser session** (not headless): the render loop drives the worker
depth-sort via `requestAnimationFrame`; a hidden/background tab freezes rAF and the scene
stalls on the loading cube with no error. Use `Page.bringToFront`, and confirm splats
loaded (spinner gone, fps counting). A **blue cube = loading spinner** (client-side state),
not a server fault — an HTTP 200 on the PLY proves nothing about the client either way.

## 10. Publish (GitHub Pages + Git LFS)

The 268 MB `scene_v1_30000_web.ply` is tracked with **Git LFS** so git history stays a ~130-byte
pointer. **GitHub Pages does not serve LFS content** — it serves the pointer file — so the
site is deployed by a GitHub Actions workflow that materializes the binary first:

```bash
git lfs install --local
git lfs track "scene_v1_30000_web.ply"    # writes .gitattributes
git add -A && git commit -m "video-to-3dgs: phone video → 3DGS web demo"
gh repo create <owner>/video-to-3dgs --public --source=. --push
# Point Pages at GitHub Actions (not a branch) so the legacy builder never overwrites the
# Actions deploy with the LFS pointer:
gh api -X PUT repos/<owner>/video-to-3dgs/pages -f build_type=workflow
gh workflow run pages.yml --ref main       # materialize LFS + deploy
```
`.github/workflows/pages.yml` checks out with `lfs: true`, copies the demo files into
`_site/`, and runs `deploy-pages`. **Verify before claiming it's live:** the asset must serve
its real byte length, not the 133-byte pointer —
`curl -sI https://<owner>.github.io/<repo>/scene_v1_30000_web.ply | grep -i content-length` should
read `267950202` — then load the page in a browser and assert it renders. The Pages CDN can
serve a *truncated* or *stale* copy for a short window right after a build; for binary assets,
check `content-length` (or `cmp` against the local file), not just the status code.

---

### Regenerating the full-quality master
`scene_v1_30000_web.ply` (4.78 M / 268 MB, stripped DC-only) is the committed demo default
(via Git LFS). To regenerate it from a fresh training run:
```bash
python3 scripts/strip_frest.py exports/scene_v1_30000.ply scene_v1_30000_web.ply   # 268 MB .ply
```
Then `git add scene_v1_30000_web.ply && git commit && git push` — LFS stores the binary and the
Actions workflow redeploys it. Multi-GB SH-3 exports stay out of git; the 268 MB web master is
the one large asset, kept in LFS so clones stay light.