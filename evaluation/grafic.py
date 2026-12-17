"""Acuratețe față de viteză: cât costă fiecare model și fiecare rută și ce IoU de ocluzie dă.

Rulare: python -m evaluation.grafic [--n 50]

Timpul se măsoară aici, pe n imagini NYU: modelele, alinierea la metri și votul pentru un obiect virtual.
IoU vine din rezultate/ocluzie_nyu/ (python -m ooviri eval, 1962 de cazuri).
Ieșire: rezultate/viteza_nyu.csv și figures/iou_viteza.png.
"""
import argparse
import csv
import time

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator
from PIL import Image

from depth.align import align_scale
from depth.models import MODELS, predict_raw
from depth.run import images_in, load_gt
from fusion import fuse_depth_median, majority_vote, soft_weighted_vote
from ooviri.camera import NYU
from ooviri.evaluate import pick_placements
from ooviri.learned import RouteD
from ooviri.occlusion import margin, occlusion_mask
from ooviri.pipeline import load_priors
from ooviri.placement import place
from ooviri.regions import region_vote
from ooviri.voting import mean_depth, vote_count

from .run import DATA, ROOT

# cele două variante de scară: fără adâncime reală (ca pe fotografii) și cu ea (limită superioară)
VARIANTE = {"1_aliniere_pe_zoedepth": "Scara de la ZoeDepth (fără adâncime reală)",
            "5_aliniere_p1_pe_adevar": "Scara de la adâncimea reală (limită superioară)"}
NUME = {"depth_anything_v2": "Depth Anything V2", "midas": "MiDaS", "zoedepth": "ZoeDepth", "ruta_A": "A = B = C",
        "ruta_B_soft": "B-soft", "ruta_C_medie": "C-medie", "ruta_C_pond": "C-pond", "ruta_D": "D", "ruta_E": "E"}
CULORI = {"model": "#2a78d6", "ruta": "#eb6834"}


def masoara(n: int) -> dict[str, float]:
    """Milisecunde pe imagine (mediana): fiecare model, alinierea unei hărți și votul fiecărei rute."""
    priors = load_priors(ROOT / "config" / "priors.json")
    w = [priors[m].weight for m in MODELS]
    err = [priors[m].abs_rel for m in MODELS]
    ruta_d = RouteD.load(ROOT / "config" / "ruta_D.json")
    timpi: dict[str, list[float]] = {}

    def cronometru(nume, f):
        t = time.perf_counter()
        rezultat = f()
        timpi.setdefault(nume, []).append(1000 * (time.perf_counter() - t))
        return rezultat

    paths = images_in(DATA)
    for m in MODELS:  # încălzire: încărcarea modelelor nu intră în timp
        predict_raw(np.array(Image.open(paths[0]).convert("RGB")), m)
    for path in paths[:: max(1, len(paths) // n)][:n]:
        rgb, gt = np.array(Image.open(path).convert("RGB")), load_gt(path)
        raw = {m: cronometru(m, lambda: predict_raw(rgb, m)) for m in MODELS}
        d = {m: raw[m] if m == "zoedepth" else cronometru("aliniere", lambda: align_scale(raw[m], raw["zoedepth"]))
             for m in MODELS}
        h = list(d.values())
        for _, sprite, plasare in pick_placements(gt, NYU, 1, seed=int(path.stem)):
            p = place(sprite, plasare, NYU)
            masti = lambda: [occlusion_mask(x, p) for x in h]  # noqa: E731
            cronometru("ruta_A", lambda: majority_vote(masti()))
            cronometru("ruta_B_soft", lambda: soft_weighted_vote([margin(x, p) for x in h], w,
                                                                 [e * x for e, x in zip(err, h)]))
            cronometru("ruta_C", lambda: occlusion_mask(fuse_depth_median(h), p))
            cronometru("ruta_C_medie", lambda: occlusion_mask(mean_depth(h), p))
            cronometru("ruta_C_pond", lambda: occlusion_mask(mean_depth(h, [1 / e ** 2 for e in err]), p))
            cronometru("ruta_D", lambda: ruta_d.for_image(path.stem).mask(d, p))
            cronometru("ruta_E", lambda: region_vote(rgb, vote_count(masti()) / 3, p))
    return {k: float(np.median(v)) for k, v in timpi.items()}


def cost(metoda: str, varianta: str, t: dict[str, float]) -> float:
    """Timpul total al unei metode. Fără adâncime reală, DA V2 și MiDaS au nevoie și de ZoeDepth, pentru scară."""
    if metoda == "zoedepth":
        return t["zoedepth"]
    if metoda in MODELS:
        return t[metoda] + t["aliniere"] + (t["zoedepth"] if varianta.startswith("1") else 0)
    return sum(t[m] for m in MODELS) + 2 * t["aliniere"] + t[metoda]


def deseneaza(randuri: list[dict], cale) -> None:
    fig = Figure(figsize=(12, 5.4), layout="constrained", facecolor="white")
    axe = fig.subplots(1, 2, sharex=True, sharey=True)
    ms, iou = [r["ms"] for r in randuri], [r["iou"] for r in randuri]
    coloana, pas = 1.1 * max(ms), 0.055 * (max(iou) - min(iou) + 0.03)  # unde stau etichetele rutelor
    for ax, (varianta, titlu) in zip(axe, VARIANTE.items()):
        puncte = sorted((r for r in randuri if r["varianta"] == varianta), key=lambda r: r["iou"])
        modele = [r for r in puncte if r["metoda"] in MODELS]
        rute = [r for r in puncte if r["metoda"] not in MODELS]
        ax.axhline(next(r["iou"] for r in modele if r["metoda"] == "zoedepth"), color="#898781", lw=1, ls="--", zorder=1)
        # etichetele rutelor stau într-o coloană la dreapta, la distanțe egale, ca să nu se suprapună
        mijloc = np.mean([r["iou"] for r in rute])
        # cel mai bun model e etichetat deasupra punctului, celelalte dedesubt, spre stânga, departe de rute
        bun = modele[-1]
        locuri = [(r, r["ms"] + (-12 if r is bun else 20), r["iou"] + (0.012 if r is bun else -0.012)) for r in modele]
        locuri += [(r, coloana, mijloc + pas * (i - (len(rute) - 1) / 2)) for i, r in enumerate(rute)]
        for r, x, y in locuri:
            ruta = r in rute
            ax.scatter(r["ms"], r["iou"], s=70, color=CULORI["ruta" if ruta else "model"], edgecolor="white", zorder=3)
            ax.annotate(f"{NUME[r['metoda']]}  {r['iou']:.3f}".replace(".", ","), (r["ms"], r["iou"]), (x, y),
                        fontsize=13, va="center", ha="left" if ruta or r is bun else "right", color="#0b0b0b", bbox={"fc": "white", "ec": "none", "pad": 1},
                        arrowprops={"arrowstyle": "-", "color": "#c3c2b7", "lw": 0.8} if ruta else None)
        ax.set_title(titlu, fontsize=15, loc="left", color="#0b0b0b")
        ax.set_xlabel("milisecunde pe imagine (mai puțin e mai bine)", color="#52514e", fontsize=12)
        ax.grid(color="#e1e0d9", lw=0.7)
        ax.tick_params(colors="#52514e", length=0, labelsize=12)
        ax.spines[:].set_visible(False)
    axe[0].set(xlim=(0, 1.6 * max(ms)), ylim=(min(iou) - 0.015, max(iou) + 0.03))
    axe[0].yaxis.set_major_locator(MultipleLocator(0.05))
    axe[0].yaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    axe[0].set_ylabel("IoU ocluzie, 1962 de cazuri (mai mult e mai bine)", color="#52514e", fontsize=12)
    for nume, eticheta in (("model", "un singur model"), ("ruta", "rută de vot (3 modele)")):
        axe[0].scatter([], [], s=70, color=CULORI[nume], label=eticheta)
    axe[0].legend(loc="upper left", frameon=False, fontsize=12)
    fig.savefig(cale, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=50, help="pe câte imagini se măsoară timpul")
    t = masoara(parser.parse_args().n)
    print("  ".join(f"{k} {v:.1f} ms" for k, v in t.items()))
    randuri = []
    for varianta in VARIANTE:
        with open(ROOT / "rezultate" / "ocluzie_nyu" / f"{varianta}.csv", encoding="utf-8") as f:
            iou = {r["metoda"]: float(r["iou"]) for r in csv.DictReader(f)}
        randuri += [{"varianta": varianta, "metoda": m, "iou": iou[m], "ms": round(cost(m, varianta, t), 1)} for m in NUME]
    with open(ROOT / "rezultate" / "viteza_nyu.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["varianta", "metoda", "iou", "ms"])
        w.writeheader()
        w.writerows(randuri)
    deseneaza(randuri, ROOT / "figures" / "iou_viteza.png")


if __name__ == "__main__":
    main()
