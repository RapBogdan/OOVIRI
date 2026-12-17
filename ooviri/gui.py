"""The demonstrator: put a virtual object into a photo and see what every model and every route hides.

    python -m ooviri gui

Click or drag in the picture to move the object, turn the mouse wheel (or use the slider)
to push it deeper into the scene, and pick a method in the table to see its result.

`Studio` holds everything that is not a window (loading, calibration, the run, the picture
to show), so it can be tested without a screen; `App` is the Tk window around it.
Depth maps are read from data/depth and data/nyu_depth; for an image that has none, the
three models of `depth/` (P1) are run on the spot and the maps are kept in data/depth.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .camera import NYU, Camera
from .compose import overlay_mask, vote_overlay
from .depthio import load_depth, load_rgb, resize_depth, save_image
from .learned import RouteD
from .measure import calibrate_depth, load_control_points
from .pipeline import ROUTE_LABELS, ModelPrior, RunResult, load_priors, run
from .placement import Placement
from .sprite import PRIMITIVES

WORK_SIDE = 760          # the picture is worked on and shown at this size (longer side), to stay interactive
FOCAL35 = 24.0           # main lens of the phone our photos were taken with
OBJECT_COLOUR = (40, 120, 255)
MODEL_LABELS = {"depth_anything_v2": "Depth Anything V2", "midas": "MiDaS", "zoedepth": "ZoeDepth"}
OBJECT_LABELS = {"sphere": "Sferă", "box": "Cub", "cylinder": "Cilindru"}
NO_OCCLUSION, VOTES, REFERENCE = "fara_ocluzie", "voturi", "referinta"


@dataclass
class Scene:
    name: str
    rgb: np.ndarray                          # (h, w, 3) uint8 at working size
    depths: dict[str, np.ndarray]            # model -> metres, at working size, as the models gave them
    calibrated: dict[str, np.ndarray] | None  # the same after the tape-measure correction, when the photo has points
    gt: np.ndarray | None                    # reference depth (NYU), at working size
    camera: Camera
    points: int = 0                          # number of measured points used for the correction


def find_images(root: Path, nyu_limit: int = 40) -> list[Path]:
    """Our own photos first, then the first NYU images that already have depth maps."""
    photos = sorted(p for p in (root / "data" / "photos").glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    nyu = [p for p in sorted((root / "data" / "nyu_test").glob("[0-9]*.png"))
           if not p.stem.endswith("_depth") and any((root / "data" / "nyu_depth").glob(f"{p.stem}_*.npy"))]
    return photos + nyu[:nyu_limit]


def _stored_maps(root: Path, image_id: str) -> dict[str, np.ndarray]:
    for folder in (root / "data" / "depth", root / "data" / "nyu_depth"):
        maps = {f.stem[len(image_id) + 1:]: load_depth(f) for f in sorted(folder.glob(f"{image_id}_*.npy"))}
        maps = {n: d for n, d in maps.items() if not n.startswith("ruta_")}
        if maps:
            return maps
    return {}


def _estimate_maps(root: Path, image_id: str, rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Run the three models of depth/ (P1) on a new image and keep the maps for next time."""
    from depth.models import MODELS, estimate_depth   # imports PyTorch: only when really needed
    zoe = estimate_depth(rgb, "zoedepth")
    maps = {name: zoe if name == "zoedepth" else estimate_depth(rgb, name, zoe) for name in MODELS}
    out = root / "data" / "depth"
    out.mkdir(parents=True, exist_ok=True)
    for name, d in maps.items():
        np.save(out / f"{image_id}_{name}.npy", d.astype(np.float32))
    return maps


def load_scene(path: str | Path, root: Path, estimate: bool = True, work_side: int = WORK_SIDE) -> Scene:
    path = Path(path)
    full = load_rgb(path)
    H, W = full.shape[:2]
    maps = _stored_maps(root, path.stem)
    if not maps:
        if not estimate:
            raise FileNotFoundError(f"nu există hărți de adâncime pentru {path.name}")
        maps = _estimate_maps(root, path.stem, full)
    maps = {n: (d if d.shape == (H, W) else resize_depth(d, (H, W))) for n, d in maps.items()}

    gt_path = path.with_name(f"{path.stem}_depth.png")
    gt = load_depth(gt_path) if gt_path.exists() else None
    kinect = gt is not None or (W, H) == (NYU.width, NYU.height)
    camera = NYU.resized(W, H) if kinect else Camera.from_focal35(W, H, FOCAL35)

    calibrated, points = None, []
    measurements = root / "data" / "photos" / "masuratori.json"
    if measurements.exists() and path.stem in json.loads(measurements.read_text(encoding="utf-8")).get("poze", {}):
        points = load_control_points(measurements, path.stem)[0]
        if points:
            calibrated = {n: calibrate_depth(d, points, (W, H))[0] for n, d in maps.items()}

    k = min(1.5, work_side / max(H, W))   # small images (NYU is 640x480) are enlarged a little, to be seen
    w, h = max(1, round(W * k)), max(1, round(H * k))
    small = lambda d: resize_depth(d, (h, w))  # noqa: E731
    rgb = full if k == 1.0 else np.array(Image.fromarray(full).resize((w, h), Image.Resampling.LANCZOS))
    return Scene(name=path.stem, rgb=rgb, depths={n: small(d) for n, d in maps.items()},
                 calibrated=None if calibrated is None else {n: small(d) for n, d in calibrated.items()},
                 gt=None if gt is None else small(gt), camera=camera.resized(w, h), points=len(points))


class Studio:
    """The state of the demonstrator and the pictures it produces. No window code in here."""

    def __init__(self, root: str | Path, priors: dict[str, ModelPrior] | None = None, work_side: int = WORK_SIDE):
        self.root = Path(root)
        self.work_side = work_side
        priors_file = self.root / "config" / "priors.json"
        self.priors = priors if priors is not None else (load_priors(priors_file) if priors_file.exists() else None)
        route_d_file = self.root / "config" / "ruta_D.json"
        self.route_d = RouteD.load(route_d_file) if route_d_file.exists() else None   # the learned vote, when trained
        self.scene: Scene | None = None
        self.kind, self.scale = "sphere", 1.0
        self.x = self.y = self.z = 0.0
        self.use_calibration = False
        self._result: RunResult | None = None

    def open(self, path: str | Path, estimate: bool = True) -> None:
        self.scene = load_scene(path, self.root, estimate, self.work_side)
        self.use_calibration = self.scene.calibrated is not None
        h, w = self.scene.rgb.shape[:2]
        self.x, self.y = w / 2.0, h / 2.0
        self.z = float(np.median(self.reference()))
        self._result = None

    def depths(self) -> dict[str, np.ndarray]:
        s = self.scene
        return s.calibrated if (self.use_calibration and s.calibrated is not None) else s.depths

    def reference(self) -> np.ndarray:
        """What "the scene" means for the readouts: the reference depth on NYU, else the median of the models."""
        if self.scene.gt is not None:
            return self.scene.gt
        return np.median(np.stack(list(self.depths().values())), axis=0)

    def depth_at(self, x: float, y: float) -> float:
        h, w = self.scene.rgb.shape[:2]
        return float(self.reference()[int(np.clip(y, 0, h - 1)), int(np.clip(x, 0, w - 1))])

    def z_range(self) -> tuple[float, float]:
        ref = self.reference()
        ok = ref[np.isfinite(ref) & (ref > 0)]
        return 0.3, round(float(np.percentile(ok, 99)) * 1.15 + 0.2, 1)

    def set(self, **changes) -> None:
        """Change x, y, z, scale, kind or use_calibration; the result is recomputed on the next request."""
        for key, value in changes.items():
            if key not in {"x", "y", "z", "scale", "kind", "use_calibration"}:
                raise KeyError(key)
            setattr(self, key, value)
        self._result = None

    def result(self) -> RunResult:
        if self._result is None:
            sprite = PRIMITIVES[self.kind](color=OBJECT_COLOUR)
            placement = Placement(x=self.x, y=self.y, z=max(0.05, self.z), scale=self.scale)
            self._result = run(self.scene.rgb, self.depths(), sprite, placement, camera=self.scene.camera,
                               priors=self.priors, gt_depth=self.scene.gt,
                               learned=self.route_d.for_image(self.scene.name) if self.route_d else None)
        return self._result

    def masks(self) -> dict[str, np.ndarray]:
        r = self.result()
        out = {**r.model_masks, **{f"ruta_{k}": m for k, m in r.route_masks.items()}}
        if r.gt_mask is not None:
            out[REFERENCE] = r.gt_mask
        return out

    def methods(self) -> list[tuple[str, str, str, str]]:
        """Rows of the table: (key, label, share of the object hidden, IoU against the reference or "")."""
        r = self.result()
        total = max(int(r.placed.footprint.sum()), 1)
        rows = [(NO_OCCLUSION, "Fără ocluzie", "0%", "")]
        for key, mask in self.masks().items():
            if key in r.model_masks:
                label = MODEL_LABELS.get(key, key)
            elif key == REFERENCE:
                label = "Referință · adâncime reală"
            else:
                label = ROUTE_LABELS[key[len("ruta_"):]]
            score = r.scores.get(key)
            rows.append((key, label, f"{mask.sum() / total:.0%}", f"{score['iou']:.2f}" if score else ""))
        rows.append((VOTES, "Harta voturilor", "", ""))
        return rows

    def picture(self, key: str, show_hidden: bool = False) -> np.ndarray:
        """The image for one row of the table; with show_hidden the hidden part is painted red instead of removed."""
        r = self.result()
        naive = r.composites[NO_OCCLUSION]
        if key == VOTES:
            return vote_overlay(naive, r.counts, r.placed.footprint, len(r.model_masks))
        if key == NO_OCCLUSION:
            return naive
        mask = self.masks()[key]
        return overlay_mask(naive, mask) if show_hidden else r.composites[key]

    def disagreement(self) -> float:
        r = self.result()
        n = len(r.model_masks)
        return float(((r.counts > 0) & (r.counts < n)).sum() / max(int(r.placed.footprint.sum()), 1))


def main_gui(root: str | Path = ".", snapshot: str | None = None, first: str | None = None) -> int:
    """Open the window. snapshot (a PNG path) is for checking the layout: it saves a picture of the
    window showing image `first` and closes it again."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    from PIL import ImageTk

    studio = Studio(root)
    images = find_images(studio.root)
    if not images:
        print("nu am găsit imagini în data/photos sau data/nyu_test")
        return 1

    try:   # on a scaled Windows display, ask for real pixels: otherwise the window is stretched and blurry
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    win = tk.Tk()
    f = win.winfo_fpixels("1i") / 96.0                      # display scaling: 1.0, 1.25, 1.5 ...
    px = lambda v: int(round(v * f))  # noqa: E731
    studio.work_side = int(np.clip(win.winfo_screenheight() - px(170), 480, 960))
    win.title("OOVIRI · ocluzia obiectelor virtuale prin votul a trei modele de adâncime")
    win.configure(bg="#1b1f3b")
    style = ttk.Style(win)
    style.theme_use("clam")
    style.configure(".", font=("Segoe UI", 10))
    style.configure("Treeview", rowheight=px(24), font=("Segoe UI", 10))
    style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"))
    style.configure("Title.TLabel", font=("Segoe UI", 11, "bold"))

    canvas = tk.Canvas(win, width=studio.work_side, height=studio.work_side, bg="#1b1f3b", highlightthickness=0, cursor="crosshair")
    canvas.grid(row=0, column=0, padx=(12, 6), pady=12)
    side = ttk.Frame(win, padding=14)
    side.grid(row=0, column=1, sticky="ns", padx=(6, 12), pady=12)

    state = {"photo": None, "pending": None, "key": "ruta_A", "paths": {p.stem: p for p in images}}
    image_var = tk.StringVar(value=images[0].stem)
    kind_var = tk.StringVar(value=OBJECT_LABELS["sphere"])
    z_var, scale_var = tk.DoubleVar(), tk.DoubleVar(value=1.0)
    cal_var, red_var = tk.BooleanVar(), tk.BooleanVar(value=False)
    info_var, status_var = tk.StringVar(), tk.StringVar()

    def row(label: str) -> None:
        ttk.Label(side, text=label, style="Title.TLabel").pack(anchor="w", pady=(10, 2))

    row("Imaginea")
    pick = ttk.Frame(side)
    pick.pack(fill="x")
    image_box = ttk.Combobox(pick, textvariable=image_var, values=list(state["paths"]), state="readonly", width=26)
    image_box.pack(side="left")
    open_button = ttk.Button(pick, text="Deschide…")
    open_button.pack(side="left", padx=(6, 0))

    row("Obiectul virtual")
    kind_box = ttk.Combobox(side, textvariable=kind_var, values=list(OBJECT_LABELS.values()), state="readonly", width=12)
    kind_box.pack(anchor="w")
    ttk.Label(side, text="Mărime (× dimensiunea reală)").pack(anchor="w", pady=(6, 0))
    scale_slider = tk.Scale(side, variable=scale_var, from_=0.4, to=2.5, resolution=0.05, orient="horizontal", length=px(330))
    scale_slider.pack(anchor="w")
    ttk.Label(side, text="Adâncimea obiectului (metri) · și cu rotița mouse-ului").pack(anchor="w", pady=(6, 0))
    z_slider = tk.Scale(side, variable=z_var, from_=0.3, to=6.0, resolution=0.01, orient="horizontal", length=px(330))
    z_slider.pack(anchor="w")
    ttk.Label(side, textvariable=info_var, foreground="#33407a").pack(anchor="w", pady=(2, 0))

    cal_check = ttk.Checkbutton(side, text="Corecția scării cu punctele măsurate cu ruleta", variable=cal_var)
    cal_check.pack(anchor="w", pady=(10, 0))
    ttk.Checkbutton(side, text="Arată cu roșu partea ascunsă", variable=red_var,
                    command=lambda: show()).pack(anchor="w")

    row("Ce ascunde fiecare metodă")
    table = ttk.Treeview(side, columns=("ascuns", "iou"), height=13, selectmode="browse")
    table.heading("#0", text="Metodă")
    table.heading("ascuns", text="Ascuns")
    table.heading("iou", text="IoU")
    table.column("#0", width=px(235))
    table.column("ascuns", width=px(62), anchor="e")
    table.column("iou", width=px(50), anchor="e")
    table.pack(anchor="w")
    ttk.Label(side, textvariable=status_var, wraplength=px(340), foreground="#444").pack(anchor="w", pady=(8, 0))
    save_button = ttk.Button(side, text="Salvează imaginea…")
    save_button.pack(anchor="w", pady=(10, 0))

    def show() -> None:
        picture = studio.picture(state["key"], red_var.get())
        state["photo"] = ImageTk.PhotoImage(Image.fromarray(picture))   # keep a reference, or Tk drops the image
        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=state["photo"])

    def refresh() -> None:
        state["pending"] = None
        rows = studio.methods()
        keys = [r[0] for r in rows]
        if state["key"] not in keys:
            state["key"] = "ruta_A"
        table.delete(*table.get_children())
        for key, label, hidden, score in rows:
            table.insert("", "end", iid=key, text=label, values=(hidden, score))
        table.selection_set(state["key"])
        scene = studio.scene
        info_var.set(f"Scena în punctul ales: {studio.depth_at(studio.x, studio.y):.2f} m   ·   obiectul: {studio.z:.2f} m")
        where = "adâncime reală NYU disponibilă" if scene.gt is not None else (
            f"scară corectată pe {scene.points} puncte măsurate" if studio.use_calibration else "scară necorectată")
        status_var.set(f"{scene.name} · {where}. Modelele se contrazic pe {studio.disagreement():.0%} din obiect. "
                       "Click sau tragere pe poză: mută obiectul.")
        show()

    def later() -> None:
        """Recompute shortly after the last change, so dragging stays smooth."""
        if state["pending"] is not None:
            win.after_cancel(state["pending"])
        state["pending"] = win.after(60, refresh)

    def open_image(path: Path) -> None:
        status_var.set(f"Se încarcă {path.name}… (prima dată, pe o imagine nouă, rulează cele 3 modele)")
        win.update_idletasks()
        try:
            studio.open(path)
        except Exception as error:   # a broken file or missing models must not close the window
            messagebox.showerror("OOVIRI", f"Nu pot deschide {path.name}:\n{error}")
            return
        h, w = studio.scene.rgb.shape[:2]
        canvas.configure(width=w, height=h)
        lo, hi = studio.z_range()
        z_slider.configure(from_=lo, to=hi)
        z_var.set(round(studio.z, 2))
        scale_var.set(1.0)
        studio.set(scale=1.0, kind=next(k for k, v in OBJECT_LABELS.items() if v == kind_var.get()))
        cal_var.set(studio.use_calibration)
        cal_check.state(["!disabled"] if studio.scene.calibrated is not None else ["disabled"])
        refresh()

    def browse() -> None:
        chosen = filedialog.askopenfilename(title="Alege o imagine", filetypes=[("Imagini", "*.jpg *.jpeg *.png")])
        if chosen:
            path = Path(chosen)
            state["paths"][path.stem] = path
            image_box.configure(values=list(state["paths"]))
            image_var.set(path.stem)
            open_image(path)

    def save() -> None:
        target = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")],
                                              initialfile=f"{studio.scene.name}__{state['key']}.png")
        if target:
            save_image(target, studio.picture(state["key"], red_var.get()))

    def move(event) -> None:
        studio.set(x=float(event.x), y=float(event.y))
        later()

    def wheel(event) -> None:
        lo, hi = float(z_slider.cget("from")), float(z_slider.cget("to"))
        z_var.set(round(float(np.clip(z_var.get() + (0.05 if event.delta > 0 else -0.05), lo, hi)), 2))
        studio.set(z=z_var.get())
        later()

    def pick_method(_event) -> None:
        chosen = table.selection()
        if chosen and chosen[0] != state["key"]:
            state["key"] = chosen[0]
            show()

    image_box.bind("<<ComboboxSelected>>", lambda e: open_image(state["paths"][image_var.get()]))
    kind_box.bind("<<ComboboxSelected>>", lambda e: (
        studio.set(kind=next(k for k, v in OBJECT_LABELS.items() if v == kind_var.get())), later()))
    open_button.configure(command=browse)
    save_button.configure(command=save)
    z_slider.configure(command=lambda v: (studio.set(z=float(v)), later()))
    scale_slider.configure(command=lambda v: (studio.set(scale=float(v)), later()))
    cal_check.configure(command=lambda: (studio.set(use_calibration=cal_var.get()), later()))
    canvas.bind("<Button-1>", move)
    canvas.bind("<B1-Motion>", move)
    canvas.bind("<MouseWheel>", wheel)
    table.bind("<<TreeviewSelect>>", pick_method)

    start = state["paths"].get(first or "", images[0])
    image_var.set(start.stem)
    open_image(start)
    if snapshot:
        def grab() -> None:
            from PIL import ImageGrab
            x, y = win.winfo_rootx(), win.winfo_rooty()
            ImageGrab.grab(bbox=(x, y, x + win.winfo_width(), y + win.winfo_height())).save(snapshot)
            win.destroy()
        win.attributes("-topmost", True)
        win.after(900, grab)
    win.mainloop()
    return 0
