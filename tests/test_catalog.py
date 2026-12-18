import io
import struct
import tarfile

import msgpack
import pytest

from e0.catalog import REVISIONS, Archive, common, timing, two_rank_extent
from e0.estimate import CPU, IP, after_pilot, concurrent, projection, scope, transfer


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


def test_revision_is_not_layout(tmp_path):
    old, new = REVISIONS
    root = "gkeyll_tcv_miller_scan_00192"
    path = tmp_path / "00192.tar"

    def index(revision=new, order=1):
        with tarfile.open(path, "w") as tar:
            # Members can appear out of time order. Geometry has its own revision.
            for key, frame, rev, p in [
                ("bmag", None, new, 1),
                ("field", 1, new, order),
                ("field", 0, old, 1),
                ("ion", 1, revision, 1),
            ]:
                meta = msgpack.packb(
                    {
                        "Git_commit_hash": rev,
                        "frame": frame,
                        "time": (frame or 0) * 2e-6,
                        "polyOrder": p,
                    }
                )
                raw = struct.pack("<5s3Q", b"gkyl0", 1, 1, len(meta)) + meta
                raw += struct.pack("<3Q2d2Q", 2, 1, 1, 0.0, 1.0, 8, 1) + bytes(8)
                name = key if frame is None else f"{key}_{frame}"
                entry = tarfile.TarInfo(f"{root}/{root}-{name}.gkyl")
                entry.size = len(raw)
                tar.addfile(entry, io.BytesIO(raw))
        a = Archive(path)
        a.row = {"id": "00192"}
        a.marker = {"bytes": path.stat().st_size}
        with path.open("rb") as a.fd:
            a.index()
        return a

    inventory = index().inventory()
    assert inventory["frame_revision"] == {0: old, 1: new}
    assert inventory["unframed_header_revision"] == {"bmag": new}
    with pytest.raises(ValueError, match="Conflicting revisions"):
        index(old)
    with pytest.raises(ValueError, match="Unknown frame revision"):
        index("unreviewed")
    with pytest.raises(ValueError, match="Layout changed"):
        index(order=2)


def test_htar_padding(tmp_path):
    path = tmp_path / "00192.tar"
    member = tarfile.TarInfo("gkeyll_tcv_miller_scan_00192/note")
    member.size = 512
    content = member.tobuf() + b"x" * member.size
    archive = Archive(path)
    archive.row = {"id": "00192"}

    def index(padding):
        path.write_bytes(content + padding)
        archive.marker = {"bytes": path.stat().st_size}
        with path.open("rb") as archive.fd:
            archive.index()

    for blocks in (1, 2):
        index(bytes(512 * blocks))
        assert archive.skipped == [[member.name, member.size]]
    for bad in (b"", bytes(511), bytes(513), bytes(512) + b"!" * 512 + bytes(512)):
        with pytest.raises(ValueError, match="trailing archive content"):
            index(bad)


def test_restart_requires_complete_two_rank_array_and_exact_length():
    def data(parts, *, frame=0):
        meta = msgpack.packb({"Git_commit_hash": REVISIONS[-1], "frame": frame})
        raw = struct.pack("<5s3Q", b"gkyl0", 1, 3, len(meta)) + meta
        raw += struct.pack("<5Q6d3Q", 2, 3, 1, 1, 4, 0, 0, 0, 1, 1, 1, 8, 4, parts)
        n = 4 // parts
        for k in range(parts):
            raw += struct.pack("<7Q", 1, 1, k * n + 1, 1, 1, (k + 1) * n, n) + bytes(n * 8)
        return raw

    four, two = data(4), data(2)
    tail = four[-112:]
    assert two_rank_extent(two + tail, four, static=True) == len(two)
    assert two_rank_extent(data(2, frame=1) + bytes(112), four, static=False) == len(two)
    for wrong in (two, two + tail[1:], two + tail + b"!", four, two + bytes(112)):
        with pytest.raises(ValueError):
            two_rank_extent(wrong, four, static=True)
    with pytest.raises(ValueError, match="MPI subrange"):
        two_rank_extent(two[:-24] + bytes(24) + tail, four, static=True)


@pytest.mark.parametrize("sid,valid", [("00255", False), ("00254", True), ("00255", True)])
def test_unlabelled_cannot_supply_a_missing_field(tmp_path, sid, valid):
    path = tmp_path / (sid + ".tar")
    with tarfile.open(path, "w") as t:
        t.addfile(tarfile.TarInfo(f"gkeyll_tcv_miller_scan_{sid}/tcv_miller_scan-B3.gkyl"))
    a = Archive(path, validation=valid)
    a.row = {"id": sid}
    a.marker = {"bytes": path.stat().st_size}
    with path.open("rb") as a.fd, pytest.raises(ValueError, match="Wrong run|unlabelled"):
        a.index()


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


def test_post_pilot_priority():
    sizes, ends = after_pilot()
    assert sorted(sizes[:40]) == sorted(scope(32, True))
    assert sorted(sizes) == sorted(scope(64, True))
    z = projection(sizes, 8, "PRO2-S", 24, 900, 3300, slots=5, milestones=ends)
    assert z["runs"] == 72
    assert list(z["ready_hours"].values()) == pytest.approx([14.5, 34.5, 58.4], abs=0.05)
    # Second job dispatches immediately, not after the first group finishes.
    shared = projection([36e9, 72e9], 2, "PRO2-S", 10, 0, 0, milestones={"a": 1, "b": 2})
    assert shared["ready_hours"] == {"a": 1.0, "b": 2.0}
    with pytest.raises(ValueError):
        projection(sizes, 8, "PRO2-S", 24, 900, 3300, milestones={"a": 40})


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
