import io

import numpy as np
import pytest

import frame_clip as clip


def test_boundaries_and_header():
    out = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        out, {"descr": "<f4", "fortran_order": False, "shape": (1000, *clip.SHAPE)}
    )
    clip.validate_header(out.getvalue())
    with pytest.raises(ValueError):
        clip.validate_header(out.getvalue().replace(b"1000", b"1001"))
    assert clip.span(1000)[1] == clip.FILE_BYTES - 1
    assert clip.span(520)[0] == 128 + 420 * clip.STRIDE
    for bad in (99, 1001, False):
        with pytest.raises(ValueError):
            clip.span(bad)


def test_prediction_time_field_and_pixel_order():
    z = np.zeros((100, 9, 36, 24, 16), dtype="<f4")
    z[8, 6, 9, 20, 8] = 21
    z[8, 6, 9, 20, 9] = 45
    a = clip.prediction(z.tobytes(), {"mean": list(range(9)), "std": [2] * 9})
    p = np.frombuffer(clip.pack(a), dtype="<f4").reshape(9, 100, 24, 36)
    assert p[6, 8, 20, 9] == 48
    with pytest.raises(ValueError):
        clip.prediction(b"", {})


def test_reference_windows_and_signed_samples():
    m = np.ones((200, 8, 36, 24), dtype="<f4")
    phi = np.zeros((200, 36, 24, 3), dtype="<f4")
    phi[:, 8, 4, 1] = np.arange(848, 1048)
    m[53, 0, 1, 7] = -1
    a = clip.reference(m, phi, 1047, 1000)
    assert a[[0, -1], 8, 8, 4].tolist() == [901, 1000]
    assert clip.reference(m, phi, 1047, 1047)[-1, 8, 8, 4] == 1047
    assert np.frombuffer(clip.pack(a), dtype="<f4").reshape(9, 100, 24, 36)[0, 0, 7, 1] == -1
    bad = np.zeros((2, 34), dtype=int)
    w = np.full((34, 24), 1 / 24)
    with pytest.raises(AssertionError):
        clip.verify(a, w, bad, np.ones(34))
    bad[0, 0] = 1
    assert clip.verify(a, w, bad, np.ones(34)) == 33
    with pytest.raises(ValueError):
        clip.reference(m, phi, 900, 1000)
