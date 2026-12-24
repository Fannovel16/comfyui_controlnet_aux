"""Regression tests for issue #648: image_gen_width / image_gen_height below 64.

ComfyUI refuses the whole prompt when an input is below the node's ``min``, so
the two nodes have to accept the small sizes that clients such as Krita AI
Diffusion send, and must be able to run at those sizes.

Runs on CPU only and does not download any model. ``comfy`` and
``folder_paths`` are replaced with stubs, so ComfyUI is not needed.

Note: as with test_animalpose_json.py, use pytest 7.4.4.
"""

import importlib
import os
import sys
import types
from unittest import mock

import pytest
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture(scope="module")
def nodes():
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.add_model_folder_path = lambda *args: None
    folder_paths.get_folder_paths = lambda *args: []
    # Import through a bare package, because the real __init__.py loads every node
    package = types.ModuleType("controlnet_aux_under_test")
    package.__path__ = [REPO_ROOT]
    stubs = {
        "comfy": types.ModuleType("comfy"),
        "folder_paths": folder_paths,
        package.__name__: package,
    }
    with mock.patch.dict(sys.modules, stubs), mock.patch.dict(os.environ):
        yield importlib.import_module(package.__name__ + ".hint_image_enchance")


@pytest.mark.parametrize("node", ["PixelPerfectResolution", "HintImageEnchance"])
@pytest.mark.parametrize("name", ["image_gen_width", "image_gen_height"])
def test_accepts_sizes_below_64(nodes, node, name):
    _, options = getattr(nodes, node).INPUT_TYPES()["required"][name]
    # 128x96 in Krita AI Diffusion sends a height of 48
    assert options["min"] <= 48
    assert 48 % options["step"] == 0


@pytest.mark.parametrize("resize_mode", ["Just Resize", "Crop and Resize", "Resize and Fill"])
@pytest.mark.parametrize("size", [(64, 48), (8, 8), (8, 512)])
@pytest.mark.parametrize("hint_size", [(96, 128), (64, 1024), (1024, 64)])
def test_runs_at_small_sizes(nodes, hint_size, size, resize_mode):
    width, height = size
    hint_image = torch.rand(2, *hint_size, 3)

    (result,) = nodes.HintImageEnchance().execute(hint_image, width, height, resize_mode)
    assert result.shape == (2, height, width, 3)

    (resolution,) = nodes.PixelPerfectResolution().execute(hint_image, width, height, resize_mode)
    assert resolution >= 0
