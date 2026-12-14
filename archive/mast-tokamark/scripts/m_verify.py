"""M-0. Independently recount per-campaign support without exporting private shot records."""

import json
from collections import Counter
from zipfile import ZipFile

import m_data as m
import m_zero as audit
import numpy as np
import yaml

from tokop.data.source import digest


def read(path):
    return json.loads(path.read_text())


def groups(shot, campaign, counts, labeled, minimum):
    if not (len(shot) == len(campaign) == len(counts) == len(labeled)):
        raise ValueError("Wrong number of origins")
    if len(shot) % 10 or not np.array_equal(shot, np.repeat(shot[::10], 10)):
        raise ValueError("Incomplete shot blocks")
    if len(np.unique(shot)) * 10 != len(shot) or not np.array_equal(
        campaign, np.repeat(campaign[::10], 10)
    ):
        raise ValueError("Split shot")
    result = {}
    for value in [None, *np.unique(campaign)]:
        use = np.ones(len(shot), bool) if value is None else campaign == value
        support = counts[use] >= minimum
        both = support & labeled[use]
        result["all" if value is None else str(value)] = {
            "shots": int(use.sum() // 10),
            "origins": int(use.sum()),
            "supported_sensors": int(support.sum()),
            "valid_fields": int(labeled[use].sum()),
            "joint": int(both.sum()),
            "joint_shots": int(both.reshape(-1, 10).any(1).sum()),
            "median_sensors": float(np.median(counts[use])),
        }
    return result


def sources(stage, ids):
    path = m.PRIVATE / f"sources-{stage}.json"
    record = read(path)
    if (
        set(record["hashes"]) != set(map(str, ids))
        or record["manifest_sha256"] != digest(m.DATA / "manifest.json")
        or record["task_sha256"] != digest(m.TASK)
    ):
        raise ValueError("Unverified source inventory")
    sparse = Counter()
    size = 0
    count = 0
    for sid, sha in record["hashes"].items():
        archive = m.CACHE / f"{sid}.zip"
        if digest(archive) != sha:
            raise ValueError("Changed archive")
        size += archive.stat().st_size
        with ZipFile(archive) as z:
            if "sparse.json" not in z.NameToInfo:
                continue
            count += 1
            meta = json.loads(z.read("meta.json"))
            for part in json.loads(z.read("sparse.json")):
                key = part.rsplit("/", 1)[0]
                a = meta[key][0]
                m.validate(key, a)
                block = np.frombuffer(m.Blosc().decode(z.read(part)), dtype=a["dtype"])
                if (
                    key not in m.EQUILIBRIUM
                    or a["fill_value"] != "NaN"
                    or block.size != np.prod(a["chunks"])
                    or not np.isnan(block).all()
                ):
                    raise ValueError("Incorrect sparse mask")
                sparse[key] += 1
    if size != record["bytes"]:
        raise ValueError("Archive size mismatch")
    return {
        "shots": len(ids),
        "bytes": size,
        "source_sha256": digest(path),
        "sparse_shots": count,
        "sparse_chunks": dict(sparse),
    }


def training():
    check = read(m.PUBLIC / "M-0-training.json")
    pilot = read(m.PUBLIC / "M-0-audit.json")
    plan = yaml.safe_load(audit.PLAN.read_text())["input"]
    if (
        not check["passed"]
        or not pilot["passed"]
        or check["checks"] != pilot["checks"]
        or check["checks"]["plan_sha256"] != digest(audit.PLAN)
    ):
        raise ValueError("Training gate not passed")
    index = read(m.PRIVATE / "floor-train.json")
    manifest = m.manifest()
    ids = manifest["train"][100:]
    if set(index) != set(map(str, ids)) or len(ids) != 5541:
        raise ValueError("Unexpected audit cohort")
    raw = sources("train", manifest["train"])
    if check["source_sha256"] != raw["source_sha256"]:
        raise ValueError("Source index changed")
    path = m.DATA / "train.npz"
    if digest(path) != read(m.REPORT / "audit.json")["sha256"]["train.npz"]:
        raise ValueError("Unknown training arrays")
    with np.load(path) as arrays:
        campaigns = arrays["campaign"][1000:]
        shots = arrays["shot_id"][1000:]
        np.testing.assert_array_equal(shots, np.repeat(ids, 10))
    result = {}
    for label in [None, *np.unique(campaigns)]:
        use = np.ones(len(ids), bool) if label is None else campaigns[::10] == label
        rows = [index[str(sid)] for sid in np.asarray(ids)[use]]
        counts = np.asarray([row["sensor_counts"] for row in rows])
        supported = (counts >= plan["minimum_sensors"]).sum(1)
        joint = np.asarray([row["joint"] for row in rows])
        if any(
            s != row["supported_sensors"] or j > min(s, row["valid_fields"])
            for s, j, row in zip(supported, joint, rows, strict=True)
        ):
            raise ValueError("Impossible joint support")
        result["all" if label is None else str(label)] = {
            "shots": len(rows),
            "origins": len(rows) * 10,
            "joint_shots": int(np.count_nonzero(joint)),
            "joint": int(joint.sum()),
            "supported_sensors": int(supported.sum()),
            "valid_fields": sum(row["valid_fields"] for row in rows),
            "median_sensors": float(np.median(counts)),
        }
    for k, v in result["all"].items():
        if check[k] != v:
            raise ValueError("Support mismatch")
    for key in ("field", "gradient"):
        values = [r["svd"][key] for r in index.values() if "svd" in r]
        np.testing.assert_allclose(
            np.percentile(values, [50, 90]), check["svd"][key], rtol=1e-12, atol=0
        )
    return {
        "training": raw,
        "remaining_train": result,
        "gate_sha256": digest(m.PUBLIC / "M-0-training.json"),
    }


def payload_support(w, split):
    root = m.PRIVATE / "payload" / ("train" if split == "train" else "validation")
    summary = read(root / "summary.json")["splits"][split]
    path = root / f"{split}.npz"
    if digest(path) != summary["sha256"]:
        raise ValueError("Payload mismatch")
    with np.load(path) as d:
        np.testing.assert_array_equal(d["shot"], w.shot_id)
        np.testing.assert_array_equal(d["origin"], w.profile_t)
        counts = np.isfinite(d["sensors"][:, -1]).sum(1)
        labels = d["map_index"][:, -1] > 0
    if len(counts) != summary["windows"] or int(labels.sum()) != summary["labeled_origins"]:
        raise ValueError("Unexpected support")
    if split in ("isolated", "sustained"):
        return {"windows": len(counts), "labeled_origins": int(labels.sum())}
    minimum = yaml.safe_load(audit.PLAN.read_text())["input"]["minimum_sensors"]
    result = groups(w.shot_id, w.campaign, counts, labels, minimum)
    if split == "train":
        remaining = groups(w.shot_id[1000:], w.campaign[1000:], counts[1000:], labels[1000:], minimum)
        cert = read(m.PRIVATE / "acquisition/campaign/support.json")
        if remaining != cert["remaining_train"]:
            raise ValueError("Assembled support differs from training audit")
    return result


if __name__ == "__main__":
    print(json.dumps(training(), allow_nan=False))
