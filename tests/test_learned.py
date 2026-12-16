"""Route D: the learned vote. The trained weights are data; here we test the machinery around them."""
import numpy as np
import pytest

from ooviri.camera import NYU
from ooviri.learned import FEATURES, VOTERS, LearnedVote, RouteD, fold_of, pixel_features
from ooviri.pipeline import run
from ooviri.placement import Placement, place
from ooviri.sprite import make_sphere
from ooviri.synthetic import make_scene


def _majority_network() -> LearnedVote:
    """A hand-made network that reproduces the majority vote: hidden when the median gap is positive."""
    w = np.zeros((1, len(FEATURES)), np.float32)
    w[0, FEATURES.index("gap_median")] = 50.0
    return LearnedVote([(w, np.zeros(1, np.float32))])


def test_folds_alternate_in_blocks_and_ignore_other_pictures():
    assert [fold_of(i) for i in ("0000", "0108", "0109", "0217", "0218", "0653")] == [0, 0, 1, 1, 0, 1]
    assert fold_of("foto_02_scaun_fata") is None


def test_pixel_features_describe_the_gaps():
    placed = place(make_sphere(px=32), Placement(80, 60, 2.0), NYU.resized(160, 120))
    flat = lambda z: np.full((120, 160), z, np.float32)  # noqa: E731
    depths = dict(zip(VOTERS, (flat(1.0), flat(4.0), flat(0.0))))      # in front, behind, no value
    x = pixel_features(depths, placed)
    assert x.shape == (int(placed.footprint.sum()), len(FEATURES)) and np.isfinite(x).all()
    assert (x[:, 0] > 0).all() and (x[:, 1] < 0).all() and (x[:, 2] == 0).all()
    assert (x[:, 3] <= x[:, 4]).all() and (x[:, 4] <= x[:, 5]).all()   # min, median, max
    assert (x[:, 6] > 0).all()                                         # the two valid models disagree


def test_a_network_that_copies_the_majority_gives_route_a():
    rgb, gt = make_scene(0)
    depths = dict(zip(VOTERS, (gt * 1.04, gt * 0.97, gt + 0.05)))
    res = run(rgb, depths, make_sphere(px=64), Placement(262, 300, 1.72), camera=NYU, gt_depth=gt,
              learned=_majority_network())
    assert np.array_equal(res.route_masks["D"], res.route_masks["A"]) and res.route_masks["A"].any()
    assert "ruta_D" in res.scores and "ruta_D" in res.composites


def test_route_d_is_skipped_without_its_three_models():
    rgb, gt = make_scene(0)
    res = run(rgb, {"alt_model": gt}, make_sphere(px=64), Placement(262, 300, 1.72), camera=NYU,
              learned=_majority_network())
    assert "D" not in res.route_masks


def test_route_d_file_round_trip_and_choice_of_network(tmp_path):
    a, b, c = (LearnedVote([(np.full((1, len(FEATURES)), v, np.float32), np.array([v], np.float32))]) for v in (1, 2, 3))
    path = RouteD({0: a, 1: b}, c, {"bloc": 109}).save(tmp_path / "d.json")
    loaded = RouteD.load(path)
    x = np.ones((2, len(FEATURES)), np.float32)
    assert np.allclose(loaded.for_image("0005").probability(x), a.probability(x))     # fold 0
    assert np.allclose(loaded.for_image("0120").probability(x), b.probability(x))     # fold 1
    assert np.allclose(loaded.for_image("poza_mea").probability(x), c.probability(x))  # outside the dataset
    text = path.read_text(encoding="utf-8").replace('"midas"', '"alt_model"')
    (tmp_path / "bad.json").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        RouteD.load(tmp_path / "bad.json")
