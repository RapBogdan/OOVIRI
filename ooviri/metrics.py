"""Mask agreement scores, used here as a self-check. The full evaluation belongs to P1."""
from __future__ import annotations

import numpy as np


def _prep(pred: np.ndarray, ref: np.ndarray, region: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    p, r = np.asarray(pred, bool), np.asarray(ref, bool)
    if region is not None:
        keep = np.asarray(region, bool)
        p, r = p[keep], r[keep]
    return p, r


def _dilate(mask: np.ndarray, times: int) -> np.ndarray:
    """Grow a mask by one pixel in all 8 directions, `times` times."""
    m = np.asarray(mask, bool)
    for _ in range(max(0, times)):
        p = np.pad(m, 1)
        m = (p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:] | p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
             | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:])
    return m


def boundary_band(ref: np.ndarray, region: np.ndarray, width: int = 3) -> np.ndarray:
    """Pixels of `region` within `width` pixels of the line where `ref` changes inside the region.

    For occlusion, region is the object's footprint and ref the reference mask: the band is
    the strip along the real occlusion edge, where the hidden part meets the visible part.
    The outline of the object itself does not count as an edge.
    """
    r, reg = np.asarray(ref, bool), np.asarray(region, bool)
    edge = np.zeros(r.shape, bool)
    down = (r[:-1] != r[1:]) & reg[:-1] & reg[1:]
    edge[:-1] |= down
    edge[1:] |= down
    right = (r[:, :-1] != r[:, 1:]) & reg[:, :-1] & reg[:, 1:]
    edge[:, :-1] |= right
    edge[:, 1:] |= right
    return _dilate(edge, max(1, int(width)) - 1) & reg


def boundary_iou(pred: np.ndarray, ref: np.ndarray, region: np.ndarray, width: int = 3) -> float:
    """IoU counted only in the band along the reference occlusion edge; NaN when there is no edge.

    The plain IoU is dominated by the easy interior of the hidden part. Depth models go
    wrong at edges, and that is where a wrong mask is seen, so this score looks only there.
    """
    band = boundary_band(ref, region, width)
    return float("nan") if not band.any() else iou(pred, ref, band)


def iou(pred: np.ndarray, ref: np.ndarray, region: np.ndarray | None = None) -> float:
    """Intersection over union of two masks; 1.0 when both are empty."""
    p, r = _prep(pred, ref, region)
    union = np.logical_or(p, r).sum()
    return 1.0 if union == 0 else float(np.logical_and(p, r).sum() / union)


def f1(pred: np.ndarray, ref: np.ndarray, region: np.ndarray | None = None) -> float:
    """F1 score of the "occluded" class; 1.0 when both masks are empty."""
    p, r = _prep(pred, ref, region)
    tp = np.logical_and(p, r).sum()
    total = p.sum() + r.sum()
    return 1.0 if total == 0 else float(2.0 * tp / total)
