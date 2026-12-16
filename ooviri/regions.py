"""Route E: the occlusion vote taken per image region instead of per pixel.

Depth models blur the edges of objects, so their masks are wrong mostly in a thin band
along the real occlusion boundary. The photo itself has sharp edges there. Route E cuts
the area around the virtual object into small regions of similar colour (superpixels,
the SLIC method) and lets every region decide as a whole: it is hidden when more than
half of the votes cast inside it (all models, all of its pixels) say "hidden". The mask
edge then follows the edges seen in the photo. Limits: it can only undo an error narrower
than about half a region, and a region that straddles the real boundary (no visible edge
there) is decided wrongly in one piece.
"""
from __future__ import annotations

import numpy as np

from .placement import PlacedSprite


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB uint8 -> CIE Lab (D65), where equal distances look about equally different."""
    c = np.asarray(rgb, np.float32) / 255.0
    lin = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], np.float32)
    xyz = lin @ m.T / np.array([0.9505, 1.0, 1.089], np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.dstack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])])


def superpixels(rgb: np.ndarray, step: int = 8, compactness: float = 10.0, iters: int = 5) -> np.ndarray:
    """SLIC superpixels: (H, W) int labels of regions about `step` pixels wide with similar colour.

    compactness trades colour for shape: higher gives squarer regions, lower lets them
    follow the edges in the picture more closely.
    """
    lab = _rgb_to_lab(rgb)
    H, W = lab.shape[:2]
    step = max(2, int(step))
    ys = np.arange(step // 2, H, step) if H > step else np.array([H // 2])
    xs = np.arange(step // 2, W, step) if W > step else np.array([W // 2])
    cy, cx = [a.ravel().astype(np.float32) for a in np.meshgrid(ys, xs, indexing="ij")]
    col = lab[cy.astype(int), cx.astype(int)].copy()
    K = len(cy)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ratio = (compactness / step) ** 2
    labels = np.zeros((H, W), np.int64)
    for _ in range(max(1, iters)):
        best = np.full((H, W), np.inf, np.float32)
        for k in range(K):
            y0, y1 = max(0, int(cy[k]) - step), min(H, int(cy[k]) + step + 1)
            x0, x1 = max(0, int(cx[k]) - step), min(W, int(cx[k]) + step + 1)
            win = (slice(y0, y1), slice(x0, x1))
            d = ((lab[win] - col[k]) ** 2).sum(axis=-1) + ratio * ((yy[win] - cy[k]) ** 2 + (xx[win] - cx[k]) ** 2)
            closer = d < best[win]
            best[win][closer] = d[closer]
            labels[win][closer] = k
        flat = labels.ravel()
        n = np.maximum(np.bincount(flat, minlength=K), 1)
        cy = (np.bincount(flat, weights=yy.ravel(), minlength=K) / n).astype(np.float32)
        cx = (np.bincount(flat, weights=xx.ravel(), minlength=K) / n).astype(np.float32)
        col = np.stack([np.bincount(flat, weights=lab[..., c].ravel(), minlength=K) / n for c in range(3)],
                       axis=1).astype(np.float32)
    return labels


def default_step(placed: PlacedSprite) -> int:
    """Region width that scales with the object: about 1/24 of its larger side, at least 4 pixels."""
    x0, y0, x1, y1 = placed.bbox
    return max(4, int(round(max(x1 - x0, y1 - y0) / 24.0)))


def region_vote(rgb: np.ndarray, vote_fraction: np.ndarray, placed: PlacedSprite, step: int | None = None,
                compactness: float = 10.0) -> np.ndarray:
    """Route E. vote_fraction is, per pixel, the share of models voting "hidden" (0..1).

    Only the neighbourhood of the object is segmented. A region is hidden when the mean of
    vote_fraction over its object pixels is above one half.
    """
    out = np.zeros(placed.footprint.shape, bool)
    x0, y0, x1, y1 = placed.bbox
    if x1 <= x0 or y1 <= y0 or not placed.footprint.any():
        return out
    step = default_step(placed) if step is None else max(2, int(step))
    H, W = out.shape
    pad = 2 * step
    win = (slice(max(0, y0 - pad), min(H, y1 + pad)), slice(max(0, x0 - pad), min(W, x1 + pad)))
    labels = superpixels(rgb[win], step, compactness)
    inside = placed.footprint[win]
    K = int(labels.max()) + 1
    n = np.bincount(labels[inside], minlength=K)
    hidden = np.bincount(labels[inside], weights=np.asarray(vote_fraction, np.float64)[win][inside], minlength=K)
    out[win] = inside & (hidden > 0.5 * n)[labels]
    return out
