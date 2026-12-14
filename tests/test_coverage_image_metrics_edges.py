"""Input-shape validation and pyramid cutoffs in patch-SWD metrics."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from auralite import image_metrics


def test_grayscale_tensor_empty_input_and_too_small_patch_validation():
    tensor = torch.zeros((2, 8, 8), dtype=torch.uint8)
    assert image_metrics.as_uint8_nchw(tensor).shape == (2, 1, 8, 8)
    with pytest.raises(ValueError, match="no images"):
        image_metrics.as_uint8_nchw([])
    with pytest.raises(ValueError, match="smaller than"):
        image_metrics._patch_centres(2, 5, 6, 1, torch.Generator())


def test_distance_rejects_when_all_pyramid_levels_are_filtered_out():
    images = np.zeros((2, 8, 8), dtype=np.uint8)
    with pytest.raises(ValueError, match="too small"):
        image_metrics.sliced_wasserstein_distance(images, images, patches=2, min_resolution=9)
