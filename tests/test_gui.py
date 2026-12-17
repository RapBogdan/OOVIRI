"""The demonstrator's logic (ooviri.gui.Studio), tested without opening a window."""
import json

import numpy as np
import pytest
from PIL import Image

from ooviri.gui import NO_OCCLUSION, REFERENCE, VOTES, Studio, find_images
from ooviri.synthetic import make_scene, simulate_models


@pytest.fixture()
def project(tmp_path):
    """A tiny project folder: one NYU-style image with reference depth, one photo with a measured point."""
    rgb, gt = make_scene(0)
    nyu, maps, photos, own = (tmp_path / "data" / d for d in ("nyu_test", "nyu_depth", "photos", "depth"))
    for d in (nyu, maps, photos, own):
        d.mkdir(parents=True)
    Image.fromarray(rgb).save(nyu / "0007.png")
    Image.fromarray(np.round(gt * 1000).astype(np.uint16)).save(nyu / "0007_depth.png")
    Image.fromarray(rgb).save(photos / "poza.jpg")
    for name, d in simulate_models(gt, 0).items():
        np.save(maps / f"0007_{name}.npy", d)
        np.save(own / f"poza_{name}.npy", d * 1.5)             # the photo's maps see everything 50% too far
    np.save(own / "poza_ruta_C.npy", gt)                        # fused maps on disk are not voters
    h, w = gt.shape
    (photos / "masuratori.json").write_text(json.dumps({"telefon": {"focal35": 24}, "poze": {"poza": {
        "dimensiune": [w, h], "puncte": [{"nume": "perete", "pixel": [20, 20], "adancime": float(gt[20, 20])}]}}}),
        encoding="utf-8")
    return tmp_path, gt


def test_find_images_lists_photos_then_nyu_with_maps(project):
    root, _ = project
    assert [p.stem for p in find_images(root)] == ["poza", "0007"]


def test_studio_on_an_image_with_reference_depth(project):
    root, gt = project
    studio = Studio(root, work_side=320)
    studio.open(root / "data" / "nyu_test" / "0007.png", estimate=False)
    assert max(studio.scene.rgb.shape[:2]) == 320 and studio.scene.gt is not None and not studio.use_calibration
    studio.set(x=150, y=150, z=2.0)                             # behind the pillar of the synthetic room
    rows = studio.methods()
    keys = [r[0] for r in rows]
    assert keys[0] == NO_OCCLUSION and keys[-1] == VOTES and REFERENCE in keys and "ruta_E" in keys
    assert len(studio.scene.depths) == 3                        # no "ruta_*" file sneaked in as a voter
    by_key = {r[0]: r for r in rows}
    assert by_key["ruta_A"][3] != "" and by_key[NO_OCCLUSION][3] == ""      # IoU only where a mask exists
    for key in keys:
        picture = studio.picture(key, show_hidden=True)
        assert picture.shape == studio.scene.rgb.shape and picture.dtype == np.uint8
    hidden = studio.picture("ruta_A")
    assert not np.array_equal(hidden, studio.picture(NO_OCCLUSION))          # part of the object is removed
    assert 0.0 <= studio.disagreement() <= 1.0
    lo, hi = studio.z_range()
    assert lo < float(np.median(gt)) < hi


def test_studio_changes_invalidate_the_result_and_reject_unknown_fields(project):
    root, _ = project
    studio = Studio(root, work_side=320)
    studio.open(root / "data" / "nyu_test" / "0007.png", estimate=False)
    first = studio.result()
    assert studio.result() is first                             # cached while nothing changes
    studio.set(kind="box", scale=1.5)
    assert studio.result() is not first
    with pytest.raises(KeyError):
        studio.set(culoare="rosu")


def test_studio_applies_the_tape_correction_on_own_photos(project):
    root, gt = project
    studio = Studio(root, work_side=320)
    studio.open(root / "data" / "photos" / "poza.jpg", estimate=False)
    assert studio.scene.gt is None and studio.scene.points == 1 and studio.use_calibration
    k = 320 / max(gt.shape)
    true = float(gt[20, 20])
    assert studio.depth_at(20 * k, 20 * k) == pytest.approx(true, rel=0.08)          # corrected with the point
    studio.set(use_calibration=False)
    assert studio.depth_at(20 * k, 20 * k) == pytest.approx(1.5 * true, rel=0.08)    # as the models gave it
    assert all(r[3] == "" for r in studio.methods())            # no reference, so no IoU


def test_studio_without_depth_maps_says_so(project):
    root, _ = project
    Image.new("RGB", (64, 48)).save(root / "noua.png")
    with pytest.raises(FileNotFoundError):
        Studio(root, work_side=320).open(root / "noua.png", estimate=False)
