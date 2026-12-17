"""Sprint 2: routes that can differ from the majority vote, the edge score and the evaluation harness."""
import math

import numpy as np
import pytest

from ooviri.camera import NYU
from ooviri.cli import main
from ooviri.evaluate import BASELINE, ORACLE, evaluate_image, pick_placements, summarize
from ooviri.metrics import boundary_band, boundary_iou, iou
from ooviri.occlusion import occlusion_mask
from ooviri.pipeline import run
from ooviri.placement import Placement, place
from ooviri.regions import region_vote, superpixels
from ooviri.sprite import make_box, make_sphere
from ooviri.synthetic import make_scene, simulate_models
from ooviri.voting import majority_vote, mean_depth


def test_mean_depth_can_overrule_the_majority():
    # two models see a surface at 1.0 m, one sees it at 3.0 m; the object stands at 1.5 m
    depths = [np.full((4, 4), 1.0, np.float32), np.full((4, 4), 1.0, np.float32), np.full((4, 4), 3.0, np.float32)]
    assert majority_vote([d < 1.5 for d in depths]).all()            # A: hidden, two against one
    fused = mean_depth(depths)
    assert np.allclose(fused, 5.0 / 3.0) and not (fused < 1.5).any()  # the mean is behind the object: visible
    heavy = mean_depth(depths, [10.0, 10.0, 1.0])                     # trusted models pull the mean back
    assert (heavy < 1.5).all()


def test_mean_depth_skips_holes_and_checks_weights():
    a = np.array([[2.0, 0.0], [np.nan, 0.0]], np.float32)
    b = np.array([[4.0, 3.0], [1.0, 0.0]], np.float32)
    assert np.allclose(mean_depth([a, b]), [[3.0, 3.0], [1.0, 0.0]])   # 0 where nobody has a value
    with pytest.raises(ValueError):
        mean_depth([a, b], [1.0])
    with pytest.raises(ValueError):
        mean_depth([])


def test_superpixels_follow_a_colour_edge():
    rgb = np.zeros((40, 60, 3), np.uint8)
    rgb[:, :33] = (200, 40, 40)      # the edge is not on the regular grid of region centres
    rgb[:, 33:] = (40, 40, 200)
    labels = superpixels(rgb, step=8)
    assert labels.shape == (40, 60) and labels.max() >= 10
    left, right = set(np.unique(labels[:, :33])), set(np.unique(labels[:, 33:]))
    assert not (left & right)        # no region straddles the edge


def test_region_vote_snaps_a_blurred_mask_to_the_photo_edge():
    rgb = np.zeros((120, 160, 3), np.uint8)
    rgb[:, :80] = (60, 60, 60)       # a dark occluder on the left half
    rgb[:, 80:] = (220, 220, 220)
    placed = place(make_box(px=64), Placement(80, 60, 2.0), NYU.resized(160, 120))
    truth = placed.footprint & (np.arange(160)[None, :] < 80)
    # the models bleed 2 px over the edge; a region can only undo an error narrower than half its width
    blurred = placed.footprint & (np.arange(160)[None, :] < 82)
    fixed = region_vote(rgb, blurred.astype(np.float32), placed, step=6)
    assert not (fixed & ~placed.footprint).any()
    assert iou(fixed, truth, placed.footprint) > iou(blurred, truth, placed.footprint)
    assert iou(fixed, truth, placed.footprint) > 0.97


def test_region_vote_with_nothing_to_decide():
    rgb = np.full((60, 80, 3), 128, np.uint8)
    placed = place(make_sphere(px=32), Placement(40, 30, 2.0), NYU.resized(80, 60))
    assert not region_vote(rgb, np.zeros((60, 80), np.float32), placed).any()
    assert np.array_equal(region_vote(rgb, np.ones((60, 80), np.float32), placed), placed.footprint)
    off_frame = place(make_sphere(px=32), Placement(-500, 30, 2.0), NYU.resized(80, 60))
    assert not region_vote(rgb, np.ones((60, 80), np.float32), off_frame).any()


def test_boundary_band_and_boundary_iou():
    region = np.zeros((30, 40), bool)
    region[5:25, 5:35] = True
    ref = region & (np.arange(40)[None, :] < 20)
    band = boundary_band(ref, region, width=3)
    assert band.any() and not (band & ~region).any()
    assert set(np.unique(np.nonzero(band)[1])) == set(range(17, 23))   # 3 px on each side of the edge at x = 20
    assert set(np.unique(np.nonzero(band)[0])) == set(range(5, 25))    # the outline of the region is not an edge
    assert boundary_iou(ref, ref, region, 3) == 1.0
    shifted = region & (np.arange(40)[None, :] < 22)
    assert boundary_iou(shifted, ref, region, 3) == pytest.approx(3 / 5)   # 3 columns right, 2 extra
    assert iou(shifted, ref, region) > boundary_iou(shifted, ref, region, 3)   # the plain IoU hides the edge error
    assert math.isnan(boundary_iou(region, region, region, 3))         # fully hidden: there is no edge


def test_pipeline_scores_every_route_including_the_edge():
    rgb, gt = make_scene(0)
    res = run(rgb, simulate_models(gt, 0), make_sphere(px=64), Placement(262, 300, 1.72), camera=NYU, gt_depth=gt)
    assert {"ruta_A", "ruta_C_medie", "ruta_C_pond", "ruta_E"} <= set(res.scores)
    for s in res.scores.values():
        assert 0.0 <= s["iou"] <= 1.0 and 0.0 <= s["f1"] <= 1.0 and 0.0 <= s["iou_margine"] <= 1.0
    for m in res.route_masks.values():
        assert not (m & ~res.placed.footprint).any()
    perfect = run(rgb, {"a": gt, "b": gt, "c": gt}, make_sphere(px=64), Placement(262, 300, 1.72), camera=NYU, gt_depth=gt)
    for name in ("ruta_A", "ruta_B", "ruta_C_medie", "ruta_C_pond"):   # exact depth in, reference mask out
        assert perfect.scores[name]["iou"] == 1.0 and perfect.scores[name]["iou_margine"] == 1.0


def test_pick_placements_are_partial_and_reproducible():
    _, gt = make_scene(1)
    picks = pick_placements(gt, NYU, 6, seed=1)
    assert 1 <= len(picks) <= 6
    for _, sprite, placement in picks:
        placed = place(sprite, placement, NYU)
        share = occlusion_mask(gt, placed).sum() / placed.footprint.sum()
        assert 0.1 <= share <= 0.9
    again = pick_placements(gt, NYU, 6, seed=1)
    assert [p for _, _, p in picks] == [p for _, _, p in again]


def test_evaluate_and_summarize():
    rows = []
    for seed in range(2):
        rgb, gt = make_scene(seed)
        rows += evaluate_image(f"s{seed}", rgb, gt, simulate_models(gt, seed), NYU, n=3, seed=seed)
    summary = {r["metoda"]: r for r in summarize(rows)}
    cases = len({(r["imagine"], r["caz"]) for r in rows})
    assert cases >= 2 and {BASELINE, ORACLE, "ruta_E", "ruta_C_medie", "sim_blur"} <= set(summary)
    assert summary[BASELINE]["iou_fata_de_A"] == 0.0 and summary[BASELINE]["egal_cu_A"] == cases
    assert summary["ruta_B"]["egal_cu_A"] == cases                     # equal weights: B is A
    assert summary[ORACLE]["iou"] >= max(summary[m]["iou"] for m in ("sim_bias", "sim_blur", "sim_drift"))
    for r in summary.values():
        assert r["mai_bun_ca_A"] + r["egal_cu_A"] + r["mai_slab_ca_A"] == r["cazuri"] == cases


def test_cli_eval_on_synthetic_scenes(tmp_path, capsys):
    assert main(["eval", "--sintetic", "2", "--n", "2", "--out", str(tmp_path)]) == 0
    lines = (tmp_path / "ocluzie_rezumat.csv").read_text(encoding="utf-8").strip().splitlines()
    assert lines[0].startswith("metoda,cazuri,iou,f1,iou_margine") and any(x.startswith("ruta_E,") for x in lines)
    assert (tmp_path / "ocluzie_cazuri.csv").exists() and "ruta_A" in capsys.readouterr().out


def test_cli_eval_reads_a_folder_with_reference_depth(tmp_path):
    from PIL import Image
    rgb, gt = make_scene(3)
    Image.fromarray(rgb).save(tmp_path / "0003.png")
    Image.fromarray(np.round(gt * 1000).astype(np.uint16)).save(tmp_path / "0003_depth.png")
    for name, d in simulate_models(gt, 3).items():
        np.save(tmp_path / f"0003_{name}.npy", d)
    out = tmp_path / "out"
    assert main(["eval", "--images", str(tmp_path), "--depth-dir", str(tmp_path), "--n", "2", "--out", str(out)]) == 0
    assert "0003" in (out / "ocluzie_cazuri.csv").read_text(encoding="utf-8")


def test_calibration_on_reference_points_fixes_the_scale():
    from ooviri.evaluate import calibrate_on_reference
    _, gt = make_scene(0)
    off = {"a": gt * 1.4 + 0.3, "b": gt * 0.7}
    fixed = calibrate_on_reference(off, gt, 50, seed=0)
    for d in fixed.values():
        assert np.abs(d - gt).max() < 0.02
    assert calibrate_on_reference(off, gt, 0, seed=0) is off       # k = 0 changes nothing
    again = calibrate_on_reference(off, gt, 3, seed=5)
    assert np.array_equal(again["a"], calibrate_on_reference(off, gt, 3, seed=5)["a"])   # reproducible
