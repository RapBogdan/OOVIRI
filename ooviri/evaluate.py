"""Occlusion evaluation against a reference depth: how good is each model and each voting route?

Method, per image that has a reference depth map (the Kinect depth on NYU Depth V2):
  1. Virtual objects are placed at reproducible random positions. Only placements that the
     reference hides partly (10-90% of the object by default) are kept: an object fully in
     front or fully behind is trivial and says nothing about the occlusion edge.
  2. The reference mask is the per-pixel depth test done with the reference depth.
  3. Every depth model and every voting route produces its own mask for the same placement.
  4. Each mask is scored against the reference with IoU, F1 and the IoU in a band along the
     reference occlusion edge (`metrics.boundary_iou`), only on pixels where the reference
     depth exists.
The summary gives the mean scores over all cases and, for every method, the paired
difference to route A (the baseline): mean, standard error, and in how many cases it is
better, equal or worse. "cel_mai_bun_model" is the best single model chosen per case with
the reference in hand: an upper bound for "pick one model", not a usable method.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable

import numpy as np

from .camera import Camera
from .measure import fit_calibration
from .occlusion import occlusion_mask, valid_depth
from .learned import LearnedVote
from .pipeline import ModelPrior, run
from .placement import Placement, place, random_placements
from .sprite import PRIMITIVES, Sprite

SCORES = ("iou", "f1", "iou_margine")
BASELINE = "ruta_A"
ORACLE = "cel_mai_bun_model"


def pick_placements(gt: np.ndarray, camera: Camera, n: int, seed: int,
                    hidden: tuple[float, float] = (0.1, 0.9), min_pixels: int = 200) -> list[tuple[str, Sprite, Placement]]:
    """Up to n reproducible placements that the reference depth hides partly; the three primitives take turns."""
    kinds = list(PRIMITIVES)
    out: list[tuple[str, Sprite, Placement]] = []
    for j in range(n):
        kind = kinds[j % len(kinds)]
        sprite = PRIMITIVES[kind]()
        for cand in random_placements(gt, sprite, camera, 25, seed=seed * 101 + j):
            placed = place(sprite, cand, camera)
            scored = placed.footprint & valid_depth(gt)
            if scored.sum() < min_pixels:
                continue
            share = occlusion_mask(gt, placed).sum() / scored.sum()
            if hidden[0] <= share <= hidden[1]:
                out.append((kind, sprite, cand))
                break
    return out


def calibrate_on_reference(depths: dict[str, np.ndarray], gt: np.ndarray, k: int, seed: int) -> dict[str, np.ndarray]:
    """Correct every model with k points "measured" in the reference depth, each model with its own fit.

    This repeats on NYU what the tape measure does on our own photos: a handful of points
    with a known distance fix the scale (and, when they are spread in depth, the offset)
    of each depth map. The points are drawn at random, reproducibly, and are the same for
    all models. A large k is the limit case "scale known perfectly".
    """
    rng = np.random.default_rng(seed + 7919)
    rows, cols = np.nonzero(valid_depth(gt))
    if rows.size == 0 or k <= 0:
        return depths
    pick = rng.choice(rows.size, size=min(k, rows.size), replace=False)
    r, c = rows[pick], cols[pick]
    return {name: fit_calibration(d[r, c], gt[r, c]).apply(np.asarray(d, np.float32)).astype(np.float32)
            for name, d in depths.items()}


def evaluate_image(image_id: str, rgb: np.ndarray, gt: np.ndarray, depths: dict[str, np.ndarray], camera: Camera,
                   priors: dict[str, ModelPrior] | None = None, n: int = 3, seed: int = 0,
                   hidden: tuple[float, float] = (0.1, 0.9), learned: LearnedVote | None = None) -> list[dict]:
    """One row per (placement, method) with the scores against the reference."""
    rows: list[dict] = []
    for j, (kind, sprite, placement) in enumerate(pick_placements(gt, camera, n, seed, hidden)):
        res = run(rgb, depths, sprite, placement, camera=camera, priors=priors, gt_depth=gt, learned=learned)
        scored = res.placed.footprint & valid_depth(gt)
        base = {"imagine": image_id, "caz": j, "obiect": kind, "z_m": round(placement.z, 3),
                "pixeli_obiect": int(scored.sum()),
                "ascuns_referinta": round(float(res.gt_mask.sum() / max(scored.sum(), 1)), 4)}
        best = max(res.model_masks, key=lambda m: res.scores[m]["iou"])
        scores = {**res.scores, ORACLE: res.scores[best]}
        for method, s in scores.items():
            rows.append({**base, "metoda": method, **{k: s[k] for k in SCORES}})
    return rows


def _mean(values: Iterable[float]) -> float:
    v = [x for x in values if not math.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


def summarize(rows: list[dict]) -> list[dict]:
    """Mean scores per method and the paired comparison with route A, in the order the methods first appear."""
    methods = list(dict.fromkeys(r["metoda"] for r in rows))
    by_case: dict[tuple, dict[str, dict]] = {}
    for r in rows:
        by_case.setdefault((r["imagine"], r["caz"]), {})[r["metoda"]] = r
    out = []
    for m in methods:
        mine = [c[m] for c in by_case.values() if m in c]
        row = {"metoda": m, "cazuri": len(mine), **{k: round(_mean(r[k] for r in mine), 4) for k in SCORES}}
        for k in ("iou", "iou_margine"):
            diffs = [c[m][k] - c[BASELINE][k] for c in by_case.values()
                     if m in c and BASELINE in c and not math.isnan(c[m][k]) and not math.isnan(c[BASELINE][k])]
            d = np.asarray(diffs, np.float64)
            row[f"{k}_fata_de_A"] = round(float(d.mean()), 4) if d.size else float("nan")
            row[f"{k}_eroare_std"] = round(float(d.std(ddof=1) / math.sqrt(d.size)), 4) if d.size > 1 else float("nan")
            if k == "iou":
                row["mai_bun_ca_A"] = int((d > 1e-9).sum())
                row["egal_cu_A"] = int((np.abs(d) <= 1e-9).sum())
                row["mai_slab_ca_A"] = int((d < -1e-9).sum())
        out.append(row)
    return out


def write_csv(path: str | Path, rows: list[dict]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return p


def format_summary(summary: list[dict]) -> str:
    """The summary as a fixed-width table for the terminal."""
    head = f"{'metoda':<20}{'cazuri':>7}{'IoU':>8}{'F1':>8}{'IoU margine':>13}{'IoU - A':>10}{'± er.std':>10}{'margine - A':>13}{'+ / = / -':>16}"
    lines = [head, "-" * len(head)]
    for r in summary:
        wins = f"{r['mai_bun_ca_A']} / {r['egal_cu_A']} / {r['mai_slab_ca_A']}"
        lines.append(f"{r['metoda']:<20}{r['cazuri']:>7}{r['iou']:>8.3f}{r['f1']:>8.3f}{r['iou_margine']:>13.3f}"
                     f"{r['iou_fata_de_A']:>+10.3f}{r['iou_eroare_std']:>10.3f}{r['iou_margine_fata_de_A']:>+13.3f}{wins:>16}")
    return "\n".join(lines)
