# Local run log

Equivalent commands from the repository root, in execution order. The first audit used the Python adapter before the CLI was wired up.

```sh
git init -b main
uv sync --python 3.12
source .venv/bin/activate
python -m tokop.cli smoke --fixture manufactured --device cpu
python -m tokop.cli audit --train-shots 1 --val-shots 16 --cache-limit-gb 50
python -m tokop.cli audit --train-shots 100 --val-shots 16 --cache-limit-gb 50
for model in persistence mean; do
  python -m tokop.cli baseline --model "$model" --split val
done
for model in cnn_lstm local fno attention; do
  python -m tokop.cli --threads 6 train --config configs/cpu.yaml --model "$model" --train-shots 100 --seed 17
done
python -m tokop.cli --threads 6 train --config configs/cpu.yaml --model fno --train-shots 100 --seed 17 --zero-actuators
# Repeat with full per-array verification; same train/val digests.
python -m tokop.cli audit --task 3-1 --split temporal --train-shots 100 --val-shots 16 --cache-limit-gb 50
python -m tokop.cli report --runs artifacts/runs
python - <<'PY'
import numpy as np
from tokop.data.windows import ForecastInputs
with np.load("artifacts/mast/val.npz") as w:
    np.savez_compressed("artifacts/mast/inputs.npz", **vars(ForecastInputs.from_mapping(w)))
PY
ckpt=artifacts/runs/attention-100-17-benchmark_replay/best.pt
python -m tokop.cli --threads 6 evaluate --checkpoint "$ckpt" --split val
python -m tokop.cli --threads 6 predict --checkpoint "$ckpt" --inputs artifacts/mast/inputs.npz --output artifacts/mast/attention.npz
pytest -q
ruff check src tests

# Follow-up: same pilot checkpoints, 84 more validation shots, no fitting.
python -m tokop.cli --threads 6 rescore --val-shots 100
python -m tokop.metrics.slices

# Isolated CPU sweep. The worker also runs the 1,000-shot audit if not already cached.
root=artifacts/runs/scale1000
mkdir -p "$root"
CUDA_VISIBLE_DEVICES='' nohup .venv/bin/python -u -m tokop.cli --threads 6 scale >"$root/training.log" 2>&1 </dev/null &
echo $! >"$root/pid"
tail -f "$root/training.log"
```

The initial serial run kept seed 17. Four additional CPU workers (four threads each) staged the other seeds' fits under `$root/workers/` and moved completed fits into `$root/fits/` for the original coordinator to reuse. For a fresh parallel run or a restart after stopping all workers, use the built-in pool instead:

```sh
python -m tokop.cli --threads 4 scale --jobs 4
```

After all three seeds finished, start the separate six-control sweep. Five CPU workers, four threads each. Frozen diagnostics can run alongside it.

```sh
root=artifacts/runs/scale1000
mkdir -p "$root/ablations"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 nohup .venv/bin/python -u -m tokop.cli --threads 4 scale --jobs 5 --ablations >"$root/ablations/training.log" 2>&1 </dev/null &
echo $! >"$root/ablations/pid"
python -m tokop.metrics.study
python -m tokop.metrics.error_maps
python -m tokop.metrics.sensitivity
python -m tokop.metrics.pulses
tail -f "$root/ablations/training.log"  # Ctrl-C after "CPU sweep complete"
python -m tokop.metrics.study --ablations
python -m tokop.metrics.error_maps --ablations
python -m tokop.metrics.sensitivity --ablations
pytest -q
ruff check src tests
```

Full temporal train/validation preparation, separate from both earlier cohorts. On the first run the cache was prefilled in the background (validation first); `prepare` also fetches missing stores itself.

```sh
root=artifacts/runs/full
mkdir -p "$root"
uv run --locked python -u -m tokop.cli prepare >"$root/prepare.log" 2>&1
uv run --locked python -m tokop.cli campaign --check
uv run --locked python scripts/bundle.py
```

See the [H100 runbook](../H100.md) for private transfer and GPU commands. Packaging or a CPU check is not a GPU run.

The tracked snapshots contain aggregate outputs, per-shot scores and hashes only. Weights, raw signals, per-window labels and predictions stay in ignored directories. The upstream checkout, archive inventory and S3 arrays require network access on the first audit.
