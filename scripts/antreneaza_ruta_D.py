"""Antrenează ruta D (votul învățat) pe imaginile NYU cu adâncime reală.

Rulare, din rădăcina proiectului:
    python scripts/antreneaza_ruta_D.py data/nyu_test data/nyu_depth config/ruta_D.json

Pe fiecare imagine pune câteva obiecte virtuale (alte plasări decât cele din evaluare), ia
la întâmplare pixeli de pe obiect și notează, pentru fiecare, ce spune fiecare model și
răspunsul corect din adâncimea reală. Antrenează trei rețele mici: câte una pe fiecare
jumătate a setului (folosită la evaluare pe cealaltă jumătate) și una pe tot setul
(pentru fotografii din afara lui). Detalii în ooviri/learned.py.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ooviri.camera import NYU  # noqa: E402
from ooviri.depthio import load_depth  # noqa: E402
from ooviri.evaluate import pick_placements  # noqa: E402
from ooviri.learned import BLOCK, VOTERS, LearnedVote, RouteD, fold_of, pixel_features  # noqa: E402
from ooviri.occlusion import occlusion_mask, valid_depth  # noqa: E402
from ooviri.placement import place  # noqa: E402

PLACEMENTS, PIXELS, SEED_OFFSET = 4, 400, 50_000   # per imagine; per plasare; plasări diferite de cele din evaluare
HIDDEN, EPOCHS, BATCH = (32, 32), 12, 4096


def samples_of(image_id: str, images: Path, maps: Path, rng: np.random.Generator):
    gt = load_depth(images / f"{image_id}_depth.png")
    depths = {name: np.load(maps / f"{image_id}_{name}.npy") for name in VOTERS}
    camera = NYU.resized(gt.shape[1], gt.shape[0])
    xs, ys = [], []
    for _, sprite, placement in pick_placements(gt, camera, PLACEMENTS, seed=int(image_id) + SEED_OFFSET):
        placed = place(sprite, placement, camera)
        x = pixel_features(depths, placed)
        y = occlusion_mask(gt, placed)[placed.footprint]
        keep = np.flatnonzero(valid_depth(gt)[placed.footprint])   # doar pixelii unde răspunsul corect există
        keep = rng.choice(keep, size=min(PIXELS, keep.size), replace=False)
        xs.append(x[keep])
        ys.append(y[keep])
    return (np.concatenate(xs), np.concatenate(ys)) if xs else (np.zeros((0, 8), np.float32), np.zeros(0, bool))


def train(x: np.ndarray, y: np.ndarray, seed: int) -> LearnedVote:
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sizes = [x.shape[1], *HIDDEN, 1]
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [torch.nn.Linear(a, b), torch.nn.ReLU()]
    net = torch.nn.Sequential(*layers[:-1]).to(device)
    xt = torch.from_numpy(x).to(device)
    yt = torch.from_numpy(y.astype(np.float32)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    steps = EPOCHS * (len(xt) // BATCH + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-3, total_steps=steps)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for _ in range(EPOCHS):
        order = torch.randperm(len(xt), device=device)
        for i in range(0, len(xt), BATCH):
            idx = order[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(net(xt[idx])[:, 0], yt[idx])
            loss.backward()
            opt.step()
            sched.step()
    linear = [m for m in net if isinstance(m, torch.nn.Linear)]
    return LearnedVote([(m.weight.detach().cpu().numpy(), m.bias.detach().cpu().numpy()) for m in linear])


def accuracy(model: LearnedVote, x: np.ndarray, y: np.ndarray) -> float:
    return float(((model.probability(x) > 0.5) == y).mean())


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    images, maps, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    rng = np.random.default_rng(0)
    ids = sorted(p.stem[:-len("_depth")] for p in images.glob("*_depth.png"))
    ids = [i for i in ids if i.isdigit() and all((maps / f"{i}_{n}.npy").exists() for n in VOTERS)]
    data = {i: samples_of(i, images, maps, rng) for i in ids}
    part = {f: [i for i in ids if fold_of(i) == f] for f in (0, 1)}
    stack = lambda group: (np.concatenate([data[i][0] for i in group]), np.concatenate([data[i][1] for i in group]))  # noqa: E731
    (x0, y0), (x1, y1) = stack(part[0]), stack(part[1])
    print(f"{len(ids)} imagini; pliul 0: {len(part[0])} imagini, {len(y0)} pixeli; pliul 1: {len(part[1])} imagini, {len(y1)} pixeli")

    for_fold_0 = train(x1, y1, seed=1)   # folosită pe pliul 0, antrenată doar pe pliul 1
    for_fold_1 = train(x0, y0, seed=2)
    everything = train(np.concatenate([x0, x1]), np.concatenate([y0, y1]), seed=3)
    majority = lambda x: (x[:, 4] > 0)  # noqa: E731  (mediana distanțelor > 0 = votul majoritar)
    print(f"acuratețe per pixel, pe imagini nevăzute la antrenare: ruta D {accuracy(for_fold_0, x0, y0):.3f} / "
          f"{accuracy(for_fold_1, x1, y1):.3f}; votul majoritar {(majority(x0) == y0).mean():.3f} / {(majority(x1) == y1).mean():.3f}")
    info = {"descriere": "Ruta D: vot invatat per pixel. pliuri[k] = reteaua folosita pe imaginile din pliul k, antrenata pe celalalt pliu.",
            "antrenat_pe": str(maps).replace("\\", "/"), "bloc": BLOCK, "straturi_ascunse": list(HIDDEN),
            "plasari_pe_imagine": PLACEMENTS, "pixeli_pe_plasare": PIXELS}
    print("scris:", RouteD({0: for_fold_0, 1: for_fold_1}, everything, info).save(out))


if __name__ == "__main__":
    main()
