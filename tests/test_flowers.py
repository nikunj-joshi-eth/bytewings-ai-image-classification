import numpy as np
from PIL import Image

from flowers import build, infer


def test_inference_and_grad_cam():
    model, _ = build(5, weights=None)
    scores, image, overlay = infer(model, Image.new("RGB", (45, 68), "green"))
    assert scores.shape == (5,)
    assert np.isclose(scores.sum(), 1)
    assert overlay.size == image.size
