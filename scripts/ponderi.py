"""Ponderile modelelor (delta1 și AbsRel), măsurate pe hărțile salvate ale setului NYU test.

Rulare, din rădăcina proiectului, după scripts/harti_poze.py:
    python scripts/ponderi.py data/nyu_depth config/priors.json
    python scripts/ponderi.py data/nyu_depth_gt config/priors_aliniere_gt.json

Scrie valorile pe toate cele 654 de imagini (pentru fotografiile proprii) și, la cheia "pliuri", pe jumătăți:
pliuri[k] e pentru imaginile din jumătatea k și e măsurat doar pe cealaltă, ca nicio imagine să nu fie evaluată
cu ponderi calculate din ea. Jumătățile sunt cele de la ruta D (ooviri/learned.py).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth.models import MODELS  # noqa: E402
from depth.run import images_in, load_gt  # noqa: E402
from evaluation.metrics import depth_metrics  # noqa: E402
from ooviri.learned import fold_of  # noqa: E402


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    maps, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows = []  # (jumătatea, {model: metrici})
    for path in images_in(Path("data/nyu_test")):
        gt = load_gt(path)
        rows.append((fold_of(path.stem), {m: depth_metrics(np.load(maps / f"{path.stem}_{m}.npy"), gt) for m in MODELS}))

    def weights(folds) -> dict:
        used = [scores for fold, scores in rows if fold in folds]
        return {m: {"weight": round(float(np.mean([s[m]["delta1"] for s in used])), 3),
                    "abs_rel": round(float(np.mean([s[m]["AbsRel"] for s in used])), 3)} for m in MODELS}

    source = (f"python scripts/ponderi.py {maps.as_posix()} {out.as_posix()}: NYU Depth V2 test, {len(rows)} de imagini, "
              "crop Eigen. weight = delta1. pliuri[k]: pentru imaginile din jumatatea k, masurat pe cealalta.")
    result = {"_sursa": source, **weights((0, 1)), "pliuri": [weights((1,)), weights((0,))]}
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
