import pytest

from e0.catalog import common, timing
from e0.estimate import CPU, IP, concurrent, projection, scope, transfer


def test_jitter_gaps_and_misalignment():
    p = {0: 0.0, 1: 2.004e-6, 3: 6.002e-6}
    assert timing(p, 1)["missing"] == [2]
    k = {0: 0.0, 5: 10e-6, 10: 20e-6, 20: 40e-6}
    assert timing(k, None)["missing"] == [15]
    assert common({"e": p, "i": k}, ["e", "i"]) == {0: 0.0}
    with pytest.raises(ValueError, match="disagree"):
        common({"e": p, "i": {1: 2e-6}}, ["e", "i"])
    for bad in [
        {0: 0.0, 1: 0.0},
        {0: 0.0, 1: 2e-6, 2: 2e-6},
        {1: 1e-6, 2: 4e-6},
        {0: 0.0, 1: float("nan")},
    ]:
        with pytest.raises(ValueError):
            timing(bad, 1)


def test_time_model():
    r = transfer(
        "Mon Dec 14 13:52:48 2026 00192 waiting for HPSS tape\n2026-12-14T13:58:39Z 4194304 1000000000 0.01 MB/s\n2026-12-14T13:59:09Z 724194304 1000000000 1.94 MB/s"
    )
    assert r["MB_s"] == 24 and r["first_chunk_s"] == 351
    assert len(scope(64, False)) == 80 and sum(scope(64, False)) == 24_056_251_409_920
    assert len(scope(224, True)) == 232 and sum(scope(224, False)) == 72_811_415_675_392
    assert sum(scope(224, True)) == 71_028_430_985_728
    s = projection([36e9] * 4, 2, "PRO2-S", 10.0, 0.0, 0.0)
    assert s["hours"] == 2 and s["worker_hours"] == 4
    assert s["compute_ipv4_eur"] == 4 * (CPU["PRO2-S"] + IP)
    assert s["eur"] == pytest.approx(4 * (0.22338 + 0.005 + 0.0559) + 0.13 * 2)
    with pytest.raises(ValueError):
        projection([1] * 12, 9, "DEV1-L", 10.0, 0.0, 0.0)


def test_tape_slots():
    # 1 h transfer, 1 h processing. Two workers can keep one slot busy.
    z = projection([36e9] * 4, 2, "DEV1-L", 10.0, 0.0, 3600.0, slots=1)
    assert z["hours"] == 5 and z["queued_worker_hours"] == 1
    assert z["worker_hours"] == 9
    with pytest.raises(ValueError):
        projection([36e9] * 4, 2, "DEV1-L", 10.0, 0.0, 0.0, slots=0)


def test_one_day_capacity():
    sizes = scope(224, True)
    z = projection(sizes, 48, "PRO2-S", 24.0, 900, 3300, hypothetical=True)
    assert z["minimum_24h_MB_s"] == pytest.approx(822.0883)
    assert z["minimum_24h_slots"] == 37 and z["block_GB"] == 21640
    assert 23 < z["hours"] < 24
    staged = projection(sizes, 20, "PRO2-S", 120.0, 0, 3300, slots=10, hypothetical=True)
    assert 20 < staged["hours"] < 21 and staged["block_GB"] == 9600
    assert 113 < staged["eur"] < 114


def test_concurrent_only():
    def log(offset):
        return "\n".join(
            f"2026-12-14T13:59:{t + offset:02d}Z {t * 1000000 + 1} 1000000000 1.0 MB/s"
            for t in (0, 10, 20)
        )

    z = concurrent([log(0), log(5), log(10)])
    assert z["observed_s"] == 10 and z["total_MB_s"] == 3
    with pytest.raises(ValueError, match="concurrent"):
        concurrent([log(0), log(20)])
