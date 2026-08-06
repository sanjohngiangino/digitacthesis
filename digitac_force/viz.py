"""Visualization helpers for DigiTac pin force maps."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np

from .pipeline import PinForceResult


def plot_force_result(
    result: PinForceResult,
    *,
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot reference pins, pressed pins with displacement arrows, and Fz map."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(result.binary_reference, cmap="gray")
    if len(result.reference_pins):
        axes[0].scatter(
            result.reference_pins[:, 0],
            result.reference_pins[:, 1],
            s=12,
            c="cyan",
            marker="o",
        )
    axes[0].set_title("Reference (no load)")
    axes[0].axis("off")

    axes[1].imshow(result.binary_current, cmap="gray")
    m = result.match
    if len(m.reference):
        axes[1].quiver(
            m.reference[:, 0],
            m.reference[:, 1],
            m.displacement[:, 0],
            m.displacement[:, 1],
            angles="xy",
            scale_units="xy",
            scale=1,
            color="lime",
            width=0.003,
        )
        axes[1].scatter(m.current[:, 0], m.current[:, 1], s=10, c="red")
    axes[1].set_title("Pressed + displacement")
    axes[1].axis("off")

    axes[2].imshow(result.binary_current, cmap="gray")
    if len(result.force.fz):
        sc = axes[2].scatter(
            m.current[:, 0],
            m.current[:, 1],
            c=result.force.fz,
            s=40,
            cmap="inferno",
            edgecolors="white",
            linewidths=0.3,
        )
        cbar = fig.colorbar(sc, ax=axes[2], fraction=0.046, pad=0.04)
        unit = "N" if result.force.calibrated else "rel."
        cbar.set_label(f"Fz ({unit})")
    axes[2].set_title("Per-pin Fz")
    axes[2].axis("off")

    if title:
        fig.suptitle(title)
    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
