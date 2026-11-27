"""Shared fixtures (data builders live in tests/synthetic.py)."""

import numpy as np
import pytest
import torch

from tests.synthetic import write_steady_sample

TARGETS = ["pressure", "velocity"]  # every field of the synthetic samples, sorted


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    np.random.seed(0)


@pytest.fixture
def sample_dir(tmp_path):
    """One sample on the 6 x 4 channel mesh."""
    path = tmp_path / "sample_000"
    write_steady_sample(path)
    return str(path)


@pytest.fixture
def data_root(tmp_path):
    """Three samples on meshes of different sizes."""
    root = tmp_path / "data"
    for k, (nx, ny) in enumerate(((6, 4), (7, 5), (5, 4))):
        write_steady_sample(root / ("sample_%03d" % k), nx=nx, ny=ny, seed=k)
    return str(root)


@pytest.fixture
def data_root_3d(tmp_path):
    """Two 3D samples (tetrahedral ducts of different sizes)."""
    root = tmp_path / "data3d"
    write_steady_sample(root / "sample_000", nx=5, ny=3, nz=3, seed=0)
    write_steady_sample(root / "sample_001", nx=6, ny=3, nz=3, seed=1)
    return str(root)


@pytest.fixture
def small_model_kwargs():
    return {"dim": 32, "depth": 2, "n_heads": 2}
