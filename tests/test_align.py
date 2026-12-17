"""Alinierea la metri pe imaginile NYU: rama albă nu trebuie să strice scara."""
import numpy as np
import pytest

pytest.importorskip("torch")   # depth/ încarcă PyTorch

from depth.align import align_scale  # noqa: E402
from evaluation.metrics import EIGEN_CROP, depth_metrics, in_crop  # noqa: E402


def test_alignment_ignores_the_white_frame():
    gt = np.linspace(1.0, 6.0, 480 * 640, dtype=np.float32).reshape(480, 640)
    relative = 20.0 / gt + 3.0                       # disparitate corectă, cu altă scară și alt offset
    frame = np.ones(gt.shape, bool)
    frame[EIGEN_CROP] = False
    relative[frame] = 0.0                            # pe ramă, modelul dă o valoare fără sens
    assert depth_metrics(align_scale(relative, in_crop(gt)), gt)["AbsRel"] < 1e-3
    assert depth_metrics(align_scale(relative, gt), gt)["AbsRel"] > 0.02   # greșeala de dinainte
