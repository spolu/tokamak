"""Energy reconstruction: deterministic fixtures only."""

from pathlib import Path

import numpy as np
import pytest
from numcodecs import Blosc


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_padded_chunks_and_read_only_original(tmp_path):
    import energy_data as ed

    codec = Blosc()
    spec = {
        "zarr_format": 2,
        "filters": None,
        "compressor": codec.get_config(),
        "order": "C",
        "dtype": "<f8",
        "shape": [3, 3],
        "chunks": [2, 2],
    }
    (tmp_path / "a").mkdir()
    with pytest.raises(ValueError, match="original"):
        ed.array(tmp_path, "a", spec)
    data = np.arange(16, dtype="<f8").reshape(4, 4)
    for i, j in np.ndindex(2, 2):
        chunk = data[2 * i : 2 * i + 2, 2 * j : 2 * j + 2].copy()
        (tmp_path / f"a/{i}.{j}").write_bytes(codec.encode(chunk))
    np.testing.assert_array_equal(ed.array(tmp_path, "a", spec), data[:3, :3])
    with pytest.raises(ValueError, match="Unexpected"):
        ed.validate({**spec, "shape": [20000, 20000]})
