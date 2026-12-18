"""
Tests for the classifier transform.
The last test locks the NB11 behaviour: Resize(256) keeps the aspect ratio, so the centre crop drops the edges.
"""
import numpy as np
import pytest
import torch
from PIL import Image

from src.preprocessing.transforms import build_classifier_transform


@pytest.mark.parametrize("size", [(640, 480), (300, 600), (500, 500)])
def test_output_shape_and_dtype(size):
    img = Image.fromarray(np.random.randint(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    out = build_classifier_transform()(img)
    assert out.shape == (3, 224, 224)
    assert out.dtype == torch.float32


def test_wide_image_edges_are_cropped():
    # 400x200 image with a white strip on the far right. Resize(256) gives 512x256, the crop keeps x 144..368,
    # so the strip (resized x >= 409) must not appear. A squashed resize would show it.
    arr = np.zeros((200, 400, 3), dtype=np.uint8)
    arr[:, 320:] = 255
    out = build_classifier_transform()(Image.fromarray(arr))
    assert out.max() < 0          # all pixels are normalized black (about -2)