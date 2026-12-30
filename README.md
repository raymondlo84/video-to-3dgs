# video-to-3dgs — phone video → interactive 3D Gaussian Splatting

Turn a handheld phone video of a real place into a **live, fly-through 3D Gaussian
Splatting (3DGS) scene** you can orbit in a browser — on a laptop or a phone — with
nothing but an open-source toolchain on an arm64 Linux box (NVIDIA GB10 "DGX Spark").
No cloud reconstruction service, no NeRF-style neural network, no PyTorch.

This is the Gaussian-splatting companion to
[`video-to-3d-slam`](https://github.com/raymondlo84/video-to-3d-slam) (which produces
the COLMAP trajectory + point cloud). This repo takes that reconstruction one step
further: it trains a real **3D Gaussian Splat** model with
[Brush](https://github.com/ArthurBrussee/brush) and ships it to a **web viewer** with a
byte-accurate download progress bar, so a 268 MB scene is navigable on a phone.

> **Live demo:** https://raymondlo84.github.io/video-to-3dgs/
> (the full 4.78 M-splat / 268 MB scene at native density, served from Git LFS through a
> GitHub Actions deploy; faster fallbacks: `?url=scene_web_v3.ply` (70 MB) or
> `?url=scene_demo.splat` (16 MB).)
>
> **4K re-run demo:** https://raymondlo84.github.io/video-to-3dgs/4k/ — the same arcade
> re-trained on **native 3840×2160 frames** (5.4 M splats / 302 MB master). That master is
> served from [HuggingFace](https://huggingface.co/datasets/raymondlo84/xmas-4k-3dgs) so the
> repo stays binary-free; lineage in [VERSIONS.md](VERSIONS.md) §8.

---

## What is 3D Gaussian Splatting?

3DGS (Kerbl et al., *SIGGRAPH 2023*) represents a scene as **millions of tiny 3D
Gaussian "splats"** — each an ellipsoid with a position, anisotropic scale, an
orientation (quaternion), an opacity, and a colour (spherical-harmonic coefficients).
Rendering is *not* ray-marching: every splat is projected to a 2D covariance, sorted
back-to-front, and alpha-composited. That explicit, point-based representation is what
makes **real-time** (100+ fps) photo-quality navigation possible on a GPU — and, unlike
an implicit NeRF, the splats are editable, compressible, and streamable as a single
binary file.

The trade-off is that 3DGS is usually trained with PyTorch + CUDA. **On this GB10
(arm64, Blackwell-class GPU) that is impossible** — the PyTorch aarch64 CUDA index
stops at cu126 (pre-Blackwell). The whole point of this repo is a torch-free route:
**Brush**, a Rust/wgpu-Vulkan trainer that compiles natively on arm64 and uses the
same Vulkan compute path as the renderer.

## The pipeline, end to end

```
  phone video (.mov, 4K)
        │  ffmpeg: sample frames @1920px
        ▼
  396 JPEG frames ──────────────┐
        │                       │  QuickTime meta/ilst → true lens intrinsics
        ▼                       │  (the "decoy ilst" trap is real — see notes)
  COLMAP 3.11 (conda-forge)     │
    feature_extractor → exhaustive_matcher → mapper
        │                       │
        ▼                       │
  sparse8/  (SfM: 396/396 registered, refined focal 833 px, k1≈0)
        │                       │
        ▼                       │
  dense: image_undistorter → patch_match_stereo → stereo_fusion
        │                       │
        ▼                       │
  fused_v8_radius.ply  (6.49 M-point dense cloud, outlier-filtered)
        │                       │
        │   named init.ply  �────┘   (seeds Brush far better than points3D alone)
        ▼
  Brush 3DGS  (cargo build --release -p brush-cli; ~3 h @30k iters, co-tenanted)
        │
        ▼
  scene_v1_30000.ply  (4.78 M splats, SH degree 3, 1.13 GB)
        │
        ├─ strip_frest.py   drop 45 higher-order SH coeffs → 56 B/splat (268 MB)
        ├─ subsample_ply.py even-resample to a target splat count
        └─ ply2splat.py     → .splat (32 B/splat) for the web viewer
        ▼
  antimatter15 splat viewer (+ byte-based download-progress patch,
        + scene-matched camera poses, + viewport-correct intrinsics, + mobile flythrough)
        ▼
  GitHub Pages live demo  /  phone
```

Every stage has a verification gate in [`docs/REPLICATE.md`](docs/REPLICATE.md); the
hard-won pitfalls (focal-length pin-vs-refine, the `stereo/depth_maps` mkdir trap,
COLMAP 4.x mapper SIGABRT, the harness-browser software-WebGL melt, the viewer's
camera convention) are written up in [`docs/PIPELINE_NOTES.md`](docs/PIPELINE_NOTES.md).

## Results

| Asset | Splats | Size | Where |
|---|---|---|---|
| **Web demo — default (committed, LFS)** | 4.78 M | 268 MB `.ply` | `scene_v1_30000_web.ply` (Git LFS) → [live demo](https://raymondlo84.github.io/video-to-3dgs/) |
| Fallback (committed, LFS) | 1.25 M | 70 MB `.ply` | `scene_web_v3.ply` (`?url=scene_web_v3.ply`) |
| Lightweight fallback (committed) | 500 k | 16 MB `.splat` | `scene_demo.splat` (`?url=scene_demo.splat`) |
| Full SH-3 export | 4.78 M | 1.13 GB `.ply` | `exports/` (git-ignored; regenerate — for SuperSplat) |
| Dense init cloud | 6.49 M pts | 97 MB `.ply` | `dense8/fused_v8_radius.ply` (git-ignored) |

**Why the demo ships the full-density 4.78 M-splat / 268 MB master.** Splat scale in this
scene is ~0.01 world units, so surface coverage scales with splat count: 250 k ≈ 12 %
coverage (mostly holes), 500 k ≈ 25 % (fills the frame, slightly soft), ~1.25 M ≈ 62 %
(crisp), and the full **4.78 M ≈ 100 %** (no holes). The stripped DC-only master is the demo
default — but a 268 MB binary would bloat git history, so it is tracked with **Git LFS** (the
repo stores a ~130-byte pointer; the bytes live in LFS storage). GitHub Pages serves LFS
*pointers*, not content, so `.github/workflows/pages.yml` checks the repo out with `lfs: true`
(materializing the real binary) and deploys that. Lighter fallbacks stay committed —
`scene_web_v3.ply` (70 MB) and `scene_demo.splat` (16 MB) — faithful even-subsamples of the
same model, **nothing lost**. (Rendering the full 4.78 M on phones required widening the
viewer's splat texture to 4096 px — see PIPELINE_NOTES §9.)

![pipeline](results/gifs/pipeline.gif)
*The full video → splats pipeline — a data packet flows through the six stages (each lights
up as it arrives); every stage has a verification gate.*

![training](results/gifs/training.gif)
*Training progression — one fixed viewpoint at 5 000 → 12 500 → 30 000 iterations: the
Gaussians sharpen and the architecture resolves as training converges (rendered at a 200 k
downsample for capture speed; the live demo loads the full model).*

![flythrough](results/gifs/flythrough.gif)
*Flythrough preview of the reconstruction in the web viewer (8 viewpoints, 250 k splats).
The [live demo](https://raymondlo84.github.io/video-to-3dgs/) is smooth and fully
interactive — orbit and fly the scene right in your browser, on a phone or desktop.*

**The download-progress bar** (the fix that made the 268 MB scene navigable on a phone) is
verified working: under a throttled network the byte-accurate label climbs monotonically
(9 % → 68 % observed), flips to "processing splats…", then the scene renders. The stock
viewer's splat-count bar reads 0 % for the entire download — which is exactly why a large
file looked hung. Details in [`docs/PIPELINE_NOTES.md`](docs/PIPELINE_NOTES.md) §6.

*A full-length, full-density flythrough GIF wants a real-GPU machine — the headless
harness renders WebGL in **software** and cannot sustain million-splat capture (its GPU
process wedges; PIPELINE_NOTES §8). The live demo above is the interactive substitute.*

## Replicate it

Everything you need is in this repo. The short version (full detail + verification
checkpoints in [`docs/REPLICATE.md`](docs/REPLICATE.md)):

```bash
# 0. prerequisites: conda-forge COLMAP 3.11, Rust 1.88+, ffmpeg, a Vulkan ICD
# 1. sample frames from your video
ffmpeg -i video.mov -vf "fps=4,scale=1920:-2" -q:v 2 frames/%05d.jpg
# 2. COLMAP SfM  (get true intrinsics from the phone's QuickTime metadata first!)
# 3. COLMAP dense  → fused.ply  → radius-filter  → init.ply
# 4. build Brush
git clone https://github.com/ArthurBrussee/brush && cd brush
cargo build --release -p brush-cli
# 5. lay out the dataset (images/ sparse/0/ init.ply) and train
brush-cli scene --subsample-points 2 --total-train-iters 30000 \
  --export-every 2500 --export-path exports/ --export-name "scene_v1_{iter}.ply" --seed 42
# 6. ship to the web: strip the 45 higher-order SH coeffs (DC-only). The stripped
#    4.78 M-splat / 268 MB master IS the demo default — no subsampling needed:
python3 scripts/strip_frest.py   exports/scene_v1_30000.ply scene_v1_30000_web.ply
#    optional lighter fallbacks (same model, fewer splats):
python3 scripts/subsample_ply.py scene_v1_30000_web.ply scene_web_v3.ply T:1250000   # 70 MB
# 7. scene_v1_30000_web.ply is tracked with Git LFS; GitHub Pages serves LFS pointers, so
#    .github/workflows/pages.yml materializes it (checkout lfs:true) and deploys to Pages
```

## Repo layout

```
(repo root)       index.html · main.js · cameras.js · scene_v1_30000_web.ply (LFS, default)
                  · scene_web_v3.ply (LFS) · scene_demo.splat — the web demo: patched
                  antimatter15 splat viewer + scene-matched cameras + the 268 MB / 4.78 M
                  master (default) with 70 MB and 500 k lighter fallbacks
4k/                the 4K re-run demo viewer (index.html + main.js + cameras.js); its
                  302 MB master PLY is served from HuggingFace (datasets/raymondlo84/
                  xmas-4k-3dgs), not committed — keeps the repo cloneable
.github/workflows/pages.yml
                  materializes the LFS binary + deploys to Pages (Pages serves LFS pointers)
scripts/           strip_frest · subsample_ply · ply2splat · scan_ply · make_cameras · validate_traj
docs/REPLICATE.md       step-by-step replication with verification checkpoints
docs/PIPELINE_NOTES.md  pitfalls, diagnostics, and the reasoning behind each choice
results/gifs/           the animations above
VERSIONS.md              version lineage (never overwrite; every artifact is versioned)
.gitignore               keeps source footage + large binaries out of git
```

## Design notes & honest limitations

- **Torch-free by necessity.** Brush (Rust/wgpu) is the only viable 3DGS trainer on
  this arm64/Blackwell host. If you have an x86+CUDA box, the original 3DGS/gsplat
  toolchains will also work — the dataset layout and export format are standard.
- **Monocular scale is arbitrary.** COLMAP recovers structure up to an unknown scale;
  the splats and the camera poses share one world frame, so the viewer is consistent,
  but "1 unit" is not a metre.
- **Dynamic crowds ghost.** The source walk had people; moving subjects become faint
  streaks in the dense cloud and soft blobs in the splats. Static architecture is clean.
- **The harness-browser caveat.** Headless/software-WebGL browsers render ~1 M splats
  at a few fps and can spike (or wedge) a GPU process; a real phone/desktop GPU is
  unaffected. The viewer, the download-progress bar, and the 8-view flythrough preview
  were each verified in a real browser session; *sustained* million-splat capture exceeds
  the headless harness, so a full-length flythrough / training-progression GIF wants a
  real-GPU machine (PIPELINE_NOTES §8). The live demo above is the interactive substitute.

## Credits & references

- [Brush](https://github.com/ArthurBrussee/brush) — Rust/wgpu 3DGS trainer (Arthur Brussee).
- [antimatter15/splat](https://github.com/antimatter15/splat) — the WebGL Gaussian-splat viewer (Kevin Kwok), patched here for download progress, scene cameras, viewport-correct intrinsics, and mobile flythrough controls.
- [COLMAP](https://github.com/colmap/colmap) — Structure-from-Motion / Multi-View Stereo.
- [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) — Kerbl et al., SIGGRAPH 2023.
- Sibling repo: [video-to-3d-slam](https://github.com/raymondlo84/video-to-3d-slam) — the COLMAP trajectory + point-cloud pipeline this builds on.