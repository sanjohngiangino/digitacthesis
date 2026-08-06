#!/usr/bin/env python3
"""CLI: DigiTac reference + pressed images → per-pin Z forces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from digitac_force.detect import PinDetectionConfig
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
        "--dark-on-light",
        action="store_true",
        help="Pins are dark blobs on a light background",
    )
    p.add_argument("--max-match-distance", type=float, default=40.0)
    p.add_argument("--out-json", type=Path, default=None, help="Write full result JSON")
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
    else:
        if not args.reference or not args.pressed:
            build_parser().error("Provide --reference and --pressed, or use --demo")
        reference = cv2.imread(str(args.reference), cv2.IMREAD_UNCHANGED)
        pressed = cv2.imread(str(args.pressed), cv2.IMREAD_UNCHANGED)
        if reference is None or pressed is None:
            raise SystemExit("Failed to load one or both images")
        total_fz = args.total_fz
        title = f"{args.reference.name} → {args.pressed.name}"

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
    )

    summary = result_summary(result)
    print(json.dumps(summary, indent=2))

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result.to_dict(), indent=2))
        print(f"Wrote {args.out_json}")

    if args.out_fig:
        plot_force_result(result, title=title, save_path=args.out_fig)
        print(f"Wrote {args.out_fig}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
