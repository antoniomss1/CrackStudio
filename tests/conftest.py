import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.make_synthetic_dataset import make  # noqa: E402


@pytest.fixture(scope="session")
def syn_dataset(tmp_path_factory):
    """Dataset SINTÉTICO pequeno (12 imagens por classe)."""
    d = tmp_path_factory.mktemp("syn")
    make(str(d), 12)
    return d
