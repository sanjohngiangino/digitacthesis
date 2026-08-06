#!/usr/bin/env python3
"""CLI: DigiTac reference + pressed images → per-pin Z forces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from digitac_force.detect import PinDetectionConfig, digitac_binary_config
from digitac_force.pipeline import estimate_pin_forces, result_summary
from digitac_force.synthetic import make_pair
from digitac_force.viz import plot_force_result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Estimate per-pin DigiTac/TacTip Z forces from a no-load reference "
            "image and a pressed image."
        )
    )
    p.add_argument("--reference", type=Path, help="Path to starting / no-load image")
    p.add_argument("--pressed", type=Path, help="Path to image with pressure")
    p.add_argument(
        "--demo",
        action="store_true",
        help="Run on a synthetic DigiTac-like pin pair (no files needed)",
    )
    p.add_argument(
        "--total-fz",
        type=float,
        default=None,
        help="Measured total normal force in Newtons (optional calibration)",
    )
    p.add_argument(
        "--method",
        choices=["displacement", "voronoi", "hybrid"],
        default="hybrid",
        help="Relative force weighting method",
    )
    p.add_argument("--threshold", type=int, default=127, help="Binary threshold")
    p.add_argument(
        "--digitac-binary",
        action="store_true",
        help="Use defaults tuned for already-binarized DigiTac pin frames",
    )
    p.add_argument(
        "--dark-on-light",
        action="store_true",
        help="Pins are dark blobs on a light background",
    )
    p.add_argument("--max-match-distance", type=float, default=40.0)
    p.add_argument(
        "--keep-global-drift",
        action="store_true",
        help="Do not subtract median displacement before force weighting",
    )
    p.add_argument("--out-json", type=Path, default=None, help="Write full result JSON")
    p.add_argument("--out-csv", type=Path, default=None, help="Write per-pin CSV")
    p.add_argument("--out-fig", type=Path, default=None, help="Save visualization PNG")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.demo:
        data = make_pair(total_fz=args.total_fz or 5.0)
        reference = data["reference_image"]
        pressed = data["pressed_image"]
        total_fz = args.total_fz if args.total_fz is not None else data["total_fz"]
        title = "Synthetic DigiTac demo"
        detection = PinDetectionConfig(binary_threshold=50, min_area=2, max_area=200)
    else:
        if not args.reference or not args.pressed:
            build_parser().error("Provide --reference and --pressed, or use --demo")
        reference = cv2.imread(str(args.reference), cv2.IMREAD_UNCHANGED)
        pressed = cv2.imread(str(args.pressed), cv2.IMREAD_UNCHANGED)
        if reference is None or pressed is None:
            raise SystemExit("Failed to load one or both images")
        total_fz = args.total_fz
        title = f"{args.reference.name} → {args.pressed.name}"
        if args.digitac_binary:
            detection = digitac_binary_config()
            detection.binary_threshold = args.threshold
            detection.dark_on_light = args.dark_on_light
        else:
            detection = PinDetectionConfig(
                binary_threshold=args.threshold,
                dark_on_light=args.dark_on_light,
            )

    result = estimate_pin_forces(
        reference,
        pressed,
        total_fz=total_fz,
        method=args.method,
        detection=detection,
        max_match_distance=args.max_match_distance,
        remove_global_drift=not args.keep_global_drift,
    )

    summary = result_summary(result)
    print(json.dumps(summary, indent=2))

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = result.to_dict()
        payload["summary"] = summary
        args.out_json.write_text(json.dumps(payload, indent=2))
        print(f"Wrote {args.out_json}")

    if args.out_csv:
        import csv

        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "pin_id",
                    "x_ref",
                    "y_ref",
                    "x_cur",
                    "y_cur",
                    "dx",
                    "dy",
                    "disp_px",
                    "fz",
                    "weight",
                ]
            )
            m = result.match
            for i in range(len(m.reference)):
                writer.writerow(
                    [
                        i,
                        m.reference[i, 0],
                        m.reference[i, 1],
                        m.current[i, 0],
                        m.current[i, 1],
                        m.displacement[i, 0],
                        m.displacement[i, 1],
                        m.magnitudes[i],
                        result.force.fz[i],
                        result.force.weights[i],
                    ]
                )
        print(f"Wrote {args.out_csv}")

    if args.out_fig:
        plot_force_result(result, title=title, save_path=args.out_fig)
        print(f"Wrote {args.out_fig}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
