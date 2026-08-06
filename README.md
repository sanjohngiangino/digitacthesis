# DigiTac thesis — per-pin Z-force from images

This repository turns DigiTac tactile camera frames into **estimated normal
force on each pin** (`Fz`).

You start from two images:

1. `data/init_0.png` — sensor at rest (no load)
2. `data/frame_4998_0.png` — same sensor with pressure applied

and you get:

- a force map drawn **on top of the pressed frame**
- a CSV with every pin’s position, displacement, and force

---

## What DigiTac is

[DigiTac](https://lepora.com/digitac/) (Lepora et al., IEEE RA-L 2022) is a hybrid
tactile sensor:

- electronics / camera from Facebook’s **DIGIT**
- soft sensing skin from the Bristol **TacTip** family

Inside the tip there is a soft membrane with an array of **pins** (papillae).
Each pin has a bright marker. A camera looking from behind records those markers
as white blobs.

Important: DigiTac does **not** output Newtons by itself. The camera only sees
2D marker positions. When something presses the tip in Z, the skin compresses
and the pins tilt/move. That Z contact becomes **lateral motion of the markers**
in the image. This repo recovers per-pin `Fz` from that motion.

---

## The idea in one diagram

```text
init_0.png (no load)          frame_4998_0.png (pressed)
        │                              │
        ▼                              ▼
  detect pin centres (x,y)      detect pin centres (x,y)
        │                              │
        └────────── match pins ────────┘
                       │
                       ▼
              displacement Δp_i = p_pressed − p_init
                       │
                       ▼
         relative Fz_i from displacement (+ Voronoi)
                       │
         optional measured total Fz (load cell)
                       │
                       ▼
              absolute Fz_i in Newtons
              (sum_i Fz_i = Fz_total)
```

---

## What is already computed for your frames

| Item | Path | Meaning |
|------|------|---------|
| Init image | `data/init_0.png` | Unloaded DigiTac pin mask |
| Pressed frame | `data/frame_4998_0.png` | DigiTac pin mask under contact |
| Force overlay | `artifacts/forces_on_frame.png` | Relative `Fz` coloured on the pressed frame + cyan displacement arrows |
| Per-pin table | `artifacts/pin_fz.csv` | One row per matched pin |
| Detection check | `artifacts/det_final_init.png`, `artifacts/det_final_pressed.png` | Green circles on detected pins |
| 3-panel debug view | `artifacts/real_fz_hybrid.png` | Reference / arrows / force map |

### Numbers from `init_0` → `frame_4998_0`

- pins detected: about **126** (init) / **129** (pressed)
- pins matched between frames: **115**
- mean marker displacement: ~**11 px**
- max marker displacement: ~**36 px**
- forces are currently **relative** (no load-cell `Fz_total` was provided)

### How to read `artifacts/forces_on_frame.png`

- white blobs = DigiTac pins in the camera image
- coloured dots = estimated relative `Fz` (yellow/white = stronger contact)
- cyan arrows = pin displacement from init to pressed (after removing global drift)
- colour bar = relative force scale (not Newtons yet)

### How to read `artifacts/pin_fz.csv`

| Column | Meaning |
|--------|---------|
| `pin_id` | Matched pin index |
| `x_ref`, `y_ref` | Pin centre in `init_0.png` (pixels) |
| `x_cur`, `y_cur` | Pin centre in `frame_4998_0.png` (pixels) |
| `dx`, `dy` | Local displacement after removing median global drift |
| `disp_px` | `sqrt(dx² + dy²)` |
| `fz` | Relative normal-force estimate for that pin |
| `weight` | Share of total force (`weight` sums to 1). If you know total Newtons `F`, use `Fz_newton = weight * F` |

---

## Pipeline step by step

### 1. Detect pins (`digitac_force/detect.py`)

Your frames are already binary (only black/white). The code:

1. thresholds the image
2. finds white blob contours
3. keeps blobs with sensible area / circularity
4. rejects blobs touching the image border (noise)
5. returns each pin centroid `(x, y)`

Preset used for your data: `digitac_binary_config()`.

### 2. Match pins (`digitac_force/match.py`)

Each init pin is paired to the nearest pressed pin (within a max pixel distance).

Then the **median displacement of all pins is subtracted**. That removes a small
whole-image shift (mount flex / tiny pose error) so only local contact motion
remains.

### 3. Estimate force (`digitac_force/force.py`)

Three weighting methods:

| Method | What it uses |
|--------|----------------|
| `displacement` | Larger marker move ⇒ larger local `Fz` |
| `voronoi` | Pins that get crowded (smaller Voronoi cell) ⇒ larger local compression |
| `hybrid` (default) | Combines both signals |

Without a measured total force, `fz` is a **relative intensity**.

With a measured total force `Fz_total` (load cell / F/T sensor Z channel):

```text
Fz_i = weight_i * Fz_total
```

so all pin forces sum exactly to the measured Z force.

### 4. End-to-end API (`digitac_force/pipeline.py`)

`estimate_pin_forces(init_image, pressed_image, ...)` runs detect → match → force.

### 5. Optional calibration (`digitac_force/calibrate.py`)

If you collect several presses with known `Fz_total`, you can fit a simple linear
model from displacement summaries → total force, then distribute that total
across pins.

---

## Install and run

```bash
pip install -r requirements.txt
```

### Your real DigiTac pair (already in the repo)

```bash
python3 -m digitac_force \
  --reference data/init_0.png \
  --pressed data/frame_4998_0.png \
  --digitac-binary \
  --method hybrid \
  --out-fig artifacts/forces_on_frame.png \
  --out-csv artifacts/pin_fz.csv \
  --out-json artifacts/real_fz.json
```

### If you know the total Z force in Newtons

```bash
python3 -m digitac_force \
  --reference data/init_0.png \
  --pressed data/frame_4998_0.png \
  --digitac-binary \
  --total-fz 3.2 \
  --out-fig artifacts/forces_on_frame.png \
  --out-csv artifacts/pin_fz.csv
```

Then `fz` in the CSV is in Newtons and sums to `3.2`.

### Synthetic demo (no DigiTac hardware needed)

```bash
python3 -m digitac_force --demo --total-fz 5 --out-fig artifacts/demo_fz.png
```

### Python API

```python
import cv2
from digitac_force import estimate_pin_forces, digitac_binary_config

ref = cv2.imread("data/init_0.png", cv2.IMREAD_GRAYSCALE)
pressed = cv2.imread("data/frame_4998_0.png", cv2.IMREAD_GRAYSCALE)

result = estimate_pin_forces(
    ref,
    pressed,
    detection=digitac_binary_config(),
    method="hybrid",
    # total_fz=3.2,  # uncomment when you have a load-cell reading
)

print(result.force.fz)            # per-pin forces
print(result.match.magnitudes)    # per-pin displacements (px)
print(result.force.weights)       # fractions of total force
```

### Useful CLI flags

| Flag | Meaning |
|------|---------|
| `--digitac-binary` | Defaults for already-thresholded DigiTac pin images |
| `--method hybrid\|displacement\|voronoi` | Force weighting |
| `--total-fz F` | Calibrate so pin forces sum to `F` Newtons |
| `--max-match-distance 40` | Max pixels allowed when matching init↔pressed pins |
| `--keep-global-drift` | Do **not** subtract median displacement |
| `--out-fig`, `--out-csv`, `--out-json` | Output paths |

---

## Repo layout

```text
data/
  init_0.png                 # your unloaded DigiTac frame
  frame_4998_0.png           # your pressed DigiTac frame

artifacts/
  forces_on_frame.png        # main result: Fz overlay on the pressed frame
  pin_fz.csv                 # per-pin numbers
  real_fz_hybrid.png         # debug 3-panel figure
  det_final_*.png            # pin detection overlays
  demo_fz.png                # synthetic demo output

digitac_force/
  detect.py                  # find pin centres
  match.py                   # match init ↔ pressed + drift removal
  force.py                   # relative / calibrated Fz
  pipeline.py                # full pipeline
  calibrate.py               # optional gain model from labelled totals
  synthetic.py               # fake DigiTac images for tests/demo
  viz.py                     # plotting helpers
  cli.py                     # command line entry point

tests/                       # unit tests (pytest)
requirements.txt
```

Run tests:

```bash
python3 -m pytest -q
```

---

## Limits (read this)

1. **Images alone ≠ absolute Newtons.** Marker motion is a proxy for contact.
   Absolute Newtons need a measured total `Fz` (or a trained model with force
   labels).
2. With **only one Z channel**, per-pin Newtons are underdetermined. This code
   uses the common assumption: distribute total force proportional to local
   deformation.
3. Your uploaded frames are **already binarized** pin masks, not raw colour
   DigiTac camera frames. Detection is tuned for that.
4. Matching can miss a few pins when deformation is large; unmatched pins are
   dropped from the force table.

---

## How to get thesis-quality Newtons

1. Mount DigiTac above a plate on a **Z load cell** (or 6-axis F/T sensor).
2. Record many triples: `(init_or_prev_frame, pressed_frame, Fz_total)`.
3. Either:
   - run this pipeline with `--total-fz` each time, or
   - train a regressor / CNN from pin displacements (or images) to force
     ([pbts-2d](https://github.com/nlepora/pbts-2d) is the Lepora lab servo stack).
4. Check that contact hotspots sit under the indentor and `sum(Fz_i)` tracks the
   load cell.

---

## References

- DigiTac project page: https://lepora.com/digitac/
- DigiTac paper (RA-L 2022): https://arxiv.org/abs/2206.13657
- DigiTac design files: https://github.com/nlepora/digitac-design
- Voronoi pressure / force features: https://arxiv.org/abs/1805.07868
- TacTip review: https://arxiv.org/abs/2105.14455
