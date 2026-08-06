# DigiTac per-pin Z-force model

Estimate **normal (Z) force on each DigiTac / TacTip pin** from a pair of camera
frames: an unloaded *starting image* and an *image with pressure*.

DigiTac ([lepora.com/digitac](https://lepora.com/digitac/), Lepora et al., RA-L
2022) is a DIGIT base with a TacTip-style soft skin. An internal camera tracks
white markers on the tips of biomimetic pins. The sensor does **not** output
Newtons directly — Z indentation levers the pins and appears as **2D marker
motion** in the image.

```text
start image ──► detect pins (x,y)
                      │
pressed image ──► detect pins (x,y) ──► match ──► Δp_i
                                                  │
                         optional Fz_total ───────┼──► Fz_i per pin
```

## What you can get

| Output | Needs measured Fz? | Meaning |
|--------|--------------------|---------|
| Relative `Fz_i` | No | Contact intensity map from displacement / Voronoi area change |
| Absolute `Fz_i` (N) | Yes (total Z from load cell / F/T) | Same weights scaled so `sum(Fz_i) = Fz_total` |

If you only have a single Z force channel (common), you **cannot** uniquely
recover true independent Newtons per pin without assumptions. This package uses
the standard practical assumption: distribute `Fz_total` proportional to local
marker deformation (displacement and/or Voronoi compression).

## Your DigiTac frames

This repo includes:

- `data/init_0.png` — unloaded reference
- `data/frame_4998_0.png` — pressed frame

Run:

```bash
python3 -m digitac_force \
  --reference data/init_0.png \
  --pressed data/frame_4998_0.png \
  --digitac-binary \
  --method hybrid \
  --out-fig artifacts/real_fz_hybrid.png \
  --out-csv artifacts/pin_fz.csv \
  --out-json artifacts/real_fz.json
```

On these frames the pipeline matches ~115 pins and writes a relative per-pin `Fz`
map (not Newtons until you pass `--total-fz`).

## Quick start

```bash
pip install -r requirements.txt

# Synthetic demo (no DigiTac images required)
python -m digitac_force.cli --demo --total-fz 5 --out-fig artifacts/demo_fz.png --out-json artifacts/demo_fz.json

# Your images
python -m digitac_force.cli \
  --reference path/to/start.png \
  --pressed path/to/pressed.png \
  --total-fz 3.2 \
  --method hybrid \
  --out-fig artifacts/fz_map.png
```

Python API:

```python
from digitac_force import estimate_pin_forces
import cv2

ref = cv2.imread("start.png", cv2.IMREAD_GRAYSCALE)
pressed = cv2.imread("pressed.png", cv2.IMREAD_GRAYSCALE)

result = estimate_pin_forces(ref, pressed, total_fz=3.2, method="hybrid")
print(result.force.fz)          # Newtons per matched pin
print(result.match.magnitudes)  # pixel displacements
```

## Methods

- **`displacement`** — weight pins by `||Δp||` (marker shift from the start image).
- **`voronoi`** — weight by local Voronoi cell area decrease under contact
  (Ward-Cherrier et al., [arXiv:1805.07868](https://arxiv.org/abs/1805.07868)).
- **`hybrid`** (default) — combine both signals.

Optional: `digitac_force.calibrate.fit_total_fz_gain` learns a linear map from
displacement summaries → total Fz when you collect several labelled indents.

## Lab recipe (recommended for thesis-quality Newtons)

1. Put a flat plate on a force/torque sensor (or at least a Z load cell).
2. Capture many `(start_or_prev_frame, pressed_frame, Fz_total)` samples while
   varying indent depth and contact location.
3. Run `estimate_pin_forces(..., total_fz=Fz_total)` for a physics-inspired
   distribution, **or** train a CNN/MLP from pin-displacement vectors / raw
   images to Fz (DigiTac pose work often uses end-to-end CNNs; see
   [nlepora/pbts-2d](https://github.com/nlepora/pbts-2d)).
4. Validate: `sum(Fz_i)` should track the load cell; contact peaks should sit
   under the indentor.

## Package layout

```text
digitac_force/
  detect.py      # threshold + contour pin centroids
  match.py       # reference ↔ pressed nearest-neighbour matching
  force.py       # relative Fz + distribute total Fz
  pipeline.py    # end-to-end API
  calibrate.py   # optional gain model from labelled totals
  synthetic.py   # DigiTac-like demo images
  viz.py         # force-map plots
  cli.py         # command line
```

## References

- Lepora et al., *DigiTac*, IEEE RA-L 2022 — https://lepora.com/digitac/
- Design files — https://github.com/nlepora/digitac-design
- Voronoi pressure features — https://arxiv.org/abs/1805.07868
- TacTip review — https://arxiv.org/abs/2105.14455
