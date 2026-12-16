"""Route D: a small learned vote. Instead of fixed weights, a tiny network decides per pixel.

For every pixel of the virtual object the network sees how far in front of (or behind) the
object each of the three models puts the real surface, and how much the models disagree.
It answers with the probability that the pixel is hidden. It is trained on NYU images where
the reference depth gives the right answer (`scripts/antreneaza_ruta_D.py`) and stored as
plain numbers in a JSON file, so using it needs only numpy.

To score it honestly the images are split in two folds, in alternating blocks of
consecutive images (consecutive NYU images often show the same room). The network used on
an image of one fold was trained only on the other fold. A third network, trained on all
images, is for pictures outside the dataset (our own photos).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .occlusion import valid_depth
from .placement import PlacedSprite

VOTERS = ("depth_anything_v2", "midas", "zoedepth")   # the order the network was trained with
FEATURES = ("gap_da", "gap_midas", "gap_zoe", "gap_min", "gap_median", "gap_max", "spread", "object_depth")
BLOCK = 109                                           # 654 test images = 6 blocks; even blocks fold 0, odd blocks fold 1


def fold_of(image_id: str, block: int = BLOCK) -> int | None:
    """Fold of an NYU test image (its id is a number); None for any other picture."""
    return (int(image_id) // block) % 2 if image_id.isdigit() else None


def pixel_features(depths: dict[str, np.ndarray], placed: PlacedSprite) -> np.ndarray:
    """One row per pixel of the object (in the order of placed.footprint): what the network sees.

    gap = (object depth - scene depth) / object depth, per model: positive when the model
    puts the real surface in front of the object. A model with no usable depth there gives 0.
    """
    inside = placed.footprint
    z = placed.depth[inside].astype(np.float32)
    d = np.stack([np.asarray(depths[name], np.float32)[inside] for name in VOTERS])
    ok = valid_depth(d)
    gap = np.where(ok, np.clip((z[None] - d) / z[None], -1.0, 1.0), 0.0)
    ordered = np.sort(gap, axis=0)
    safe = np.where(ok, d, np.nan)
    with np.errstate(all="ignore"):
        spread = (np.nanmax(safe, axis=0) - np.nanmin(safe, axis=0)) / np.nanmedian(safe, axis=0)
    spread = np.clip(np.nan_to_num(spread, nan=0.0), 0.0, 2.0)
    return np.column_stack([gap[0], gap[1], gap[2], ordered[0], ordered[1], ordered[2], spread, z / 5.0]).astype(np.float32)


class LearnedVote:
    """A small fully connected network (ReLU between layers, sigmoid at the end), evaluated with numpy."""

    def __init__(self, layers: list[tuple[np.ndarray, np.ndarray]]):
        self.layers = [(np.asarray(w, np.float32), np.asarray(b, np.float32)) for w, b in layers]

    def probability(self, x: np.ndarray) -> np.ndarray:
        h = np.asarray(x, np.float32)
        for i, (w, b) in enumerate(self.layers):
            h = h @ w.T + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return 1.0 / (1.0 + np.exp(-np.clip(h[:, 0], -60.0, 60.0)))

    def mask(self, depths: dict[str, np.ndarray], placed: PlacedSprite) -> np.ndarray:
        """True where the object is hidden, according to the network."""
        out = np.zeros(placed.footprint.shape, bool)
        if placed.footprint.any():
            out[placed.footprint] = self.probability(pixel_features(depths, placed)) > 0.5
        return out

    def to_json(self) -> list[dict]:
        return [{"w": np.round(w, 5).tolist(), "b": np.round(b, 5).tolist()} for w, b in self.layers]

    @classmethod
    def from_json(cls, layers: list[dict]) -> "LearnedVote":
        return cls([(layer["w"], layer["b"]) for layer in layers])


class RouteD:
    """The three stored networks: one per fold and one trained on everything."""

    def __init__(self, folds: dict[int, LearnedVote], everything: LearnedVote, info: dict | None = None):
        self.folds, self.everything, self.info = folds, everything, info or {}

    def for_image(self, image_id: str) -> LearnedVote:
        """The network that never saw this image in training; for pictures outside NYU, the one trained on all."""
        fold = fold_of(image_id, int(self.info.get("bloc", BLOCK)))
        return self.folds[fold] if fold in self.folds else self.everything

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {**self.info, "modele": list(VOTERS), "trasaturi": list(FEATURES),
                "pliuri": {str(k): v.to_json() for k, v in self.folds.items()}, "toate": self.everything.to_json()}
        p.write_text(json.dumps(data), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "RouteD":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if tuple(data["modele"]) != VOTERS or tuple(data["trasaturi"]) != FEATURES:
            raise ValueError(f"{path} was trained with other models or features than this code uses")
        info = {k: v for k, v in data.items() if k not in {"pliuri", "toate", "modele", "trasaturi"}}
        return cls({int(k): LearnedVote.from_json(v) for k, v in data["pliuri"].items()},
                   LearnedVote.from_json(data["toate"]), info)
