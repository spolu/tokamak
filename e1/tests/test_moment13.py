import json

import numpy as np
import pytest
import torch

from forecast import big, data, fit, panels, stats
from forecast import moment13 as m
from forecast.exports import cohort
from forecast.model import AxialT, rollout_loss


def test_channel_names_order_units_missing():
    labels = [[k, 0, m.UNITS] for k in reversed(m.M3)]
    assert m.columns({"fields_component_units": labels, "missing": []}) == [3, 2, 1, 0]
    for wrong in (labels[:3], labels + labels[:1], [[m.M3[-1], 0, "s^-3"], *labels[1:]]):
        with pytest.raises(ValueError):
            m.columns({"fields_component_units": wrong, "missing": []})
    with pytest.raises(ValueError):
        m.columns({"fields_component_units": labels, "missing": [[m.M3[-1], 2]]})


def synthetic(name):
    rng = np.random.default_rng(42 if name == "train32" else 91)
    runs = []
    for i, c in enumerate(cohort(name)):
        t = np.arange(37 + i % 4)
        z = rng.normal(size=(len(t), 13, 2, 2, 2)).astype("f4")
        z[:, 9:] += 2 if name == "train32" else 5
        g = rng.normal(size=(11, 2, 2, 2)).astype("f4")
        runs.append(data.Run(c, t, t * 2e-6, t >= 33, z, g, c.sid))
    return runs


@pytest.fixture
def pair():
    torch.set_num_threads(1)
    training = synthetic("train32")
    nine = stats.fit([m.common(r) for r in training], "train32")
    scales = m.extend(nine, training)
    return (
        m.Panel(training, "train32", scales, "cpu", nine=nine, monitor=2),
        m.Panel(synthetic("validation"), "validation", scales, "cpu", nine=nine, monitor=2),
    )


def test_training_only_scales_matched_samples(pair):
    a, b = pair
    with pytest.raises(ValueError):
        m.extend(a.nine, b.runs)
    target = np.concatenate([r.fields for r in a.runs]).astype(float)
    np.testing.assert_allclose(a.scales.fields.mean, target.mean((0, 2, 3, 4)), atol=1e-14)
    np.testing.assert_allclose(a.scales.fields.std, target.std((0, 2, 3, 4)), rtol=1e-13)
    control = panels.Panel(
        [m.common(r) for r in a.runs],
        "train32",
        a.nine,
        "cpu",
        history=4,
        support_history=32,
        sample_group=4,
        monitor=2,
    )
    left, right = np.random.default_rng(17), np.random.default_rng(17)
    for _ in range(10):
        history, geo, ctrl, truth = a.sample(left, 4)
        h9, g9, c9, y9 = control.sample(right, 4)
        assert all(
            torch.equal(x, y)
            for x, y in ((history[:, :, :9], h9), (geo, g9), (ctrl, c9), (truth[:, :, :9], y9))
        )
    assert left.bit_generator.state == right.bit_generator.state
    assert b.frames[:, 9:].mean() > 2


def small():
    model = AxialT(grid=(2, 2, 2), width=12, heads=3, depth=1, history=4)
    model.variant = "test"
    return model


def test_projection_and_gradient(pair):
    a, _ = pair
    h, g, c, y = a.sample(np.random.default_rng(9), 4)
    control = small()
    model = m.Moment13(control)
    z = model(h, g, c)
    torch.testing.assert_close(z[:, :9], control(h[:, :, :9], g, c))
    assert torch.count_nonzero(model.encoder.weight[:, 72:]) == 0
    loss = rollout_loss(model, h, g, c, y)
    torch.testing.assert_close(loss, ((z - y[:, 0]) ** 2).mean())
    loss.backward()
    assert model.encoder.weight.grad[:, 72:].abs().sum() > 0
    assert model.decoder.weight.grad[72:].abs().sum() > 0
    with pytest.raises(ValueError):
        model(h[:, :, :9], g, c)


def test_m3_feedback_is_autoregressive(pair):
    _, v = pair

    class Toy(torch.nn.Module):
        def forward(self, history, geo, ctrl):
            last = history[:, -1].clone()
            last[:, :4] = last[:, 9:]
            last[:, 9:] += 2
            return last

    scores = v.four_scores(Toy(), full=True, bf16=False)
    assert scores["origins"] == sum(map(len, v.support(4)))
    for i, t in enumerate(v.support(4)):
        expected = []
        for lead in range(4):
            pred = v.frames[t, 9:].double() + 2 * lead
            target = v.frames[t + lead + 1, :4]
            expected.append((pred - target).square().mean((0, 2, 3, 4)).numpy())
        np.testing.assert_allclose(np.array(scores["by_run"][i])[:, :4], expected, rtol=1e-6)
    assert np.isclose(scores["mse13"], (9 * scores["mse"] + 4 * scores["m3"]["mse"]) / 13)


def test_identity_and_common_selection(pair, tmp_path):
    model = m.Moment13(small())
    schedule = fit.Schedule(
        batch=4, updates=2, warmup=1, log_every=1, recover_every=1, select_at=(1, 2)
    )
    out = tmp_path / "case"
    seen = []
    res = fit.train(
        model,
        *pair,
        {},
        out,
        "test",
        lambda p: seen.append(str(p.relative_to(out))),
        lambda: None,
        plan=schedule,
        bf16=False,
        track_four=True,
        identity_factory=m.contract,
    )
    assert set(seen) == set(fit.artifacts(schedule))
    ck = torch.load(out / res["checkpoint"], map_location="cpu", weights_only=True)
    assert ck["identity"]["field_order"] == m.FIELDS
    assert ck["identity"]["selection_fields"] == data.FIELDS
    scores = [
        json.loads((out / f"scores/{step:05d}.json").read_bytes())["validation"] for step in (1, 2)
    ]
    assert res["selected"]["valid_loss"] == min(v["mse"] for v in scores)
    for v in scores:
        assert len(v["fields"]) == 9 and len(v["m3"]["fields"]) == 4
        assert np.isclose(v["mse13"], (9 * v["mse"] + 4 * v["m3"]["mse"]) / 13)


def test_xl_control():
    with torch.device("meta"):
        new, old = m.build(), big.build("xl")
    assert m.PLAN == big.schedule(targets=400_000)
    assert len(set(m.artifacts())) == 306
    assert new.encoder.in_features == new.decoder.out_features == 104
    assert sum(p.numel() for p in new.parameters()) == 28_084_552
    assert [(k, v.shape) for k, v in new.blocks.named_parameters()] == [
        (k, v.shape) for k, v in old.blocks.named_parameters()
    ]
