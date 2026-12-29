"""Datasets that are downloaded or generated instead of read from a CSV. NumPy only, like the CI engine job."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from benchmark_core import dataset_files
from benchmark_core.downloads import download, sha256
from benchmark_core.text_tokens import token_ids

ROOT = Path(__file__).resolve().parent.parent


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def prepare_script(monkeypatch, tmp_path):
    pytest.importorskip("pandas")  # scripts/prepare_datasets.py reads CSVs with it
    module = load(ROOT / "scripts" / "prepare_datasets.py", "prepare_datasets_under_test")
    monkeypatch.setattr(module, "OUT_DIR", tmp_path / "out")
    return module


def run(module, monkeypatch, private: Path, *ids):
    monkeypatch.setattr(sys, "argv", ["prepare_datasets.py", "--private", str(private), "--only", *ids])
    assert module.main() == 0


def test_dataset_without_csv_gets_the_cache_folder(prepare_script, monkeypatch, tmp_path):
    private = tmp_path / "private"
    (private / "prepare").mkdir(parents=True)
    (private / "manifest.toml").write_text("[datasets.gen]\n\n[datasets.ids]\nstandardise = false\n")
    script = (
        "import numpy as np\n"
        "def prepare(cache):\n"
        "    assert cache.name == 'cache'\n"
        "    return np.array([[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]]), np.array(['b', 'a', 'b'])\n"
    )
    (private / "prepare" / "gen.py").write_text(script)
    (private / "prepare" / "ids.py").write_text(script)
    run(prepare_script, monkeypatch, private, "gen", "ids")

    X, y, n_classes = dataset_files.load_arrays(tmp_path / "out" / "gen.npz")
    np.testing.assert_allclose(X.mean(axis=0), 0, atol=1e-6)
    np.testing.assert_array_equal(y, [1, 0, 1])
    assert n_classes == 2
    X, _, _ = dataset_files.load_arrays(tmp_path / "out" / "ids.npz")
    np.testing.assert_array_equal(X, [[1, 10], [3, 20], [5, 30]])  # kept as given


def test_download_is_cached_and_checked(tmp_path):
    source = tmp_path / "remote.bin"
    source.write_bytes(b"dataset")
    digest = sha256(source)
    cache = tmp_path / "cache"
    path = download(source.as_uri(), cache, digest)
    assert path.read_bytes() == b"dataset"
    source.unlink()  # a second call must not need the source any more
    assert download(source.as_uri(), cache, digest) == path
    with pytest.raises(ValueError, match="SHA-256"):
        download(source.as_uri(), cache, "0" * 64)


def test_token_ids():
    X = token_ids(["the cat", "The dog, the CAT!", "a b c d e"], vocab_size=4, length=3)
    # "the" (3 times) -> 2, "cat" (2 times) -> 3, everything else unknown (1), padding 0
    np.testing.assert_array_equal(X, [[2, 3, 0], [2, 1, 2], [1, 1, 1]])
    assert X.dtype == np.float32
