# VERSIONS — artifact lineage

Policy (user rule, Dec 2026): **never overwrite a previous artifact.** New renders/files
get incrementing version names, old versions stay available, and the version is stated on
delivery. This file is the lineage: family → versions → what changed → where it lives.

Nothing here is committed to git except the small web preview — large binaries are
git-ignored and live on the reconstruction host / (future) HuggingFace. Regenerate any of
them with `docs/REPLICATE.md`.

---

## 1. Source scene — `dec24`

| Field | Value |
|---|---|
| Source video | `video.MOV`, 3840×2160 (4K), 23.976 fps, 3168 frames ≈ **132 s** handheld walk-through |
| Setting | glass-domed European arcade/conservatory decorated for Christmas (train float, plants, arches, fairy lights) |
| Frames used | **396** JPEG @ 1920×1080 (sampled from the clip) |
| Privacy | source footage + any footage-derived media **never** enter git (people + GPS) |

## 2. COLMAP runs (SfM + dense)

Each run refined the intrinsics/trajectory; later runs superseded earlier ones (kept, not
deleted). `sparse8` + `dense8` are the winning pair.

| Run | What changed | Outcome |
|---|---|---|
| `sparse` … `sparse7` (+ `db*.db`) | intrinsics probing, matcher/feature tweaks | superseded |
| **`sparse8`** | refined focal **+ principal point** (pinned ultra-wide 746.7 px had *torn* the loop 34× median step; refining → **833 px, k1≈0**, max step → 1.5× median, loop closed) | **396/396 registered**, used downstream |
| `dense` / `dense8` | PatchMatch stereo + fusion on the sparse8 poses | `fused_v8.ply` (176 MB) → `fused_v8_cc.ply` (CC filter, 97 MB) → **`fused_v8_radius.ply`** (radius outlier filter, 97 MB, **6,494,091 pts**) = `init.ply` |

## 3. Trajectory exports (`dec24/web/trajectory*.json`)

`trajectory.json` (v1) → `trajectory_v2` … `trajectory_v8`. **`trajectory_v8.json`** is the
one consumed by `make_cameras.py` (396 images, `focal_px = 833.015`, `k1 ≈ 0`, C = −Rᵀt
asserted per frame). Each version tracks the improving sparse model.

## 4. Brush 3DGS model — family `scene_v1`

Trained on the dec24 scene (sparse8 + `init.ply`), `--subsample-points 2 --seed 42`,
30 000 iterations, checkpoints exported every 2 500:

`scene_v1_{02500, 05000, 07500, 10000, 12500, 15000, 17500, 20000, 22500, 25000, 27500, 30000}.ply`

| Checkpoint | Splats | Export size (SH-3) | Note |
|---|---|---|---|
| 02500 … 27500 | growing | ~0.9–1.13 GB | intermediate checkpoints (kept) |
| **30000** | **4,784,816** | **1.13 GB** | **final / master** — `scene_v1_30000.ply` |

Stripped-for-web copy: `scene_v1_30000_web.ply` (268 MB, 14 props / 56 B per splat, SH
degree-3 → DC only) — **now the live demo default**. A 300-iteration smoke test
(`scene_v1_300`) validated the chain first.

## 5. Web delivery assets (`results/gsplat/`)

Derived from the Brush model by `strip_frest.py` → `subsample_ply.py` (→ `ply2splat.py`).
Each is a distinct version; none overwritten.

| Asset | Splats | Size | Source checkpoint | Role |
|---|---|---|---|---|
| `scene_web_v1_hq.ply` | 1,413,983 | 79 MB | 5000 | early "high-density" attempt — too heavy for phone before the progress bar existed |
| `scene_web_v1.ply` | 312,021 | 17 MB | 7500 | phone-safe preview |
| `scene_web_v2.ply` | 1,250,000 | 70 MB | 12500 | first version shipped **with the byte-based download bar** |
| **`scene_v1_30000_web.ply`** | 4,784,816 | **268 MB** | **30000** | **live demo default — committed via Git LFS** (stripped DC-only full model) |
| `scene_web_v3.ply` | 1,250,000 | 70 MB | 30000 | committed fallback via Git LFS (1.25 M subsample of the final model) |
| **`scene_demo.splat`** | 500,000 | **16 MB** | 30000 | committed instant-load fallback (`.splat`, 32 B/splat; `?url=scene_demo.splat`) |

> The live demo now defaults to `scene_v1_30000_web` (4.78 M / 268 MB, the stripped DC-only
> full model), committed via **Git LFS** and deployed by `.github/workflows/pages.yml` (Pages
> serves LFS pointers, not content, so the workflow materializes the binary). `scene_web_v3`
> (70 MB) and the 500 k `scene_demo.splat` are faithful even-subsamples of the same model —
> lighter fallbacks. See PIPELINE_NOTES §9 for the density↔coverage reasoning + the
> texture-cap fix that lets 4.78 M splats render on phones.

## 6. Viewer (repo root — `index.html` + `main.js` + `cameras.js`)

Base: [antimatter15/splat](https://github.com/antimatter15/splat) (WebGL Gaussian-splat
viewer), patched in this repo (no version bump upstream — patches are local):
1. **byte-based download progress** (`#dl-label` + `showDownload`, replaces the splat-count bar);
2. **scene-matched cameras** (`cameras.js` ← `make_cameras.py` ← `trajectory_v8.json`);
3. **viewport-correct intrinsics** (rescale `camera.fx/fy` by viewport/native in `resize()`);
4. **mobile flythrough** (Play/Reset buttons + `lerpCamera`): Play animates the camera along
   the 396 recorded trajectory views as a ~44 s loop (position lerp + re-orthonormalized
   rotation axes → `getViewMatrix`); Reset snaps back to the default view; any pointer/wheel/key
   input pauses it. Verified: the interpolation yields valid rigid transforms (orthonormal,
   det +1) across all 396 views. Served cache-busted as `main.js?v=2`.

## 7. Tooling (`scripts/`)

`strip_frest.py` (SH strip, 236→56 B/splat; row-offset bugs fixed + read-back verified) ·
`subsample_ply.py` (every-Nth or `T:<count>`) · `ply2splat.py` (→ `.splat`, importance-sorted) ·
`scan_ply.py` (integrity/sanity scan) · `make_cameras.py` (trajectory → viewer cameras, with
C = −Rᵀt + axis assertions) · `validate_traj.py` (trajectory gate, from video-to-3d-slam).

## 8. 4K re-run — `xmas-4k` (native-resolution successor to `dec24`)

Same source video, re-run end-to-end in a fresh job folder with frames sampled at
**native 3840×2160** (not downscaled to 1920). A pure-4K COLMAP pass collapsed — the
mapper registered 2/396 at *both* 3840 and 1920, so the fragility is scene-specific
(this fairy-light arcade breeds false-consensus matcher decoys), not resolution-specific;
`dec24` itself needed 8 DB iterations to land `sparse8`. The 4K run is therefore a
**hybrid** built on proven ground:

| Stage | Source | Detail |
|---|---|---|
| Frames | fresh | **396** JPEG @ **3840×2160**, `fps=3` |
| Poses | `dec24/sparse8` rescaled ×2 | `sparse_4k/0`: focal 833.0 → **1666.0 px**, cx/cy scaled, k1 kept, qvec/tvec untouched (round-trip verified through `model_converter`) |
| Dense seed | `dec24/dense8/fused_v8_radius.ply` | reused as `init.ply` (6.49 M pts); the 4K PatchMatch pass was skipped |
| Brush | native 4K frames | `--subsample-points 2 --total-train-iters 30000 --seed 42` |

| Artifact | Splats | Size | Note |
|---|---|---|---|
| **`scene_v1_30000.ply`** | **5,403,075** | 1.27 GB | SH-3 master (vs `dec24`'s 4,784,816 / 1.13 GB — 4K imagery densifies + sharpens) |
| `scene_web.ply` | **5,403,075** | **302 MB** | strip_frest DC-only (56 B/splat) — the hosted 4K demo default |

> **Delivery split (keeps the repo cloneable):** the 302 MB master is too large for git,
> so it lives on **HuggingFace** — `datasets/raymondlo84/xmas-4k-3dgs` (Git-LFS-tracked) —
> and the `4k/` viewer fetches it cross-origin. HF `resolve` URLs send CORS headers (GitHub
> release assets do *not*), so the browser fetch succeeds. The repo carries only the `4k/`
> viewer (index.html + main.js + cameras.js), **no binary**. The `4k/` page defaults to the
> HF master; the root page stays the `dec24` 1920 demo (untouched). The 4K viewer reuses the
> texture-cap fix (texwidth 4096 → 5.4 M splats fit under MAX_TEXTURE_SIZE) and the
> gzip-safe byte-based download bar (buffer grows past `content-length` on demand).