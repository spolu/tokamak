# Mapped LBO diffusion · isolated operator screen

**47.67 → 28.16 ms/species (1.692×)** on a fixed first-RHS input, with bitwise RHS and CFL parity. [Results](h100/README.md#custom-diffusion-kernel--isolated-not-in-the-primary-score) · [measurements](h100/diffusion.csv). The later [matched evolution test](h100-02/README.md) measured **1.200×** median paired solver speedup with this kernel.

## Candidate

[`diffusion.cuh`](diffusion.cuh) replaces the generic 5D traversal and indirect dispatch, **not** the generated FP64 equations. One block covers a single velocity pair; lanes span configuration cells. A warp no longer mixes interior and boundary formulas in either direction. This trades more regular branches and velocity-map access for larger strides across configuration cells. Compute the shared moment gate once, retain distinct distribution skip tests, then accumulate the stock volume, v∥ and μ contributions in order. Phase, velocity and Jacobian arrays use their own padded strides. Specialize only the pinned 36×24×16, 12×8, mapped 3x2v P1 case with both zero-flux boundaries. The exported entry point is for `lbo->diff` only.

The host test compares the same cell routine to `gkyl_hyper_dg_advance` on 73,728 synthetic cells with nonzero initial accumulators, different lower bounds, three padding widths, both velocity edges and threshold cases. Bitwise equality on all compared slots; 2,400,048 RHS values and 28,461 CFL values changed versus the additive inputs. Static SM90 resource report: 255 registers for both kernels; stack 25,688 → 6,832 bytes. This does not measure local-memory traffic or throughput.

## Reproduction

Use the [pilot build kit](PILOT.md) in a disposable tree. From the same kit root, run these **once in order**, with the scripts and headers in one directory:

```sh
bash "$kit/build.sh"
bash "$kit/build_diffusion.sh"  # host parity, SM90 build, resources
bash "$kit/build_replay.sh"     # separate replay-only library + original bench
```

Install the last `6362e2a19fa5/replay/` binary pair into a separate pilot runtime. The measured replay used the original `bench` and `libg0gyrokinetic.so` SHA-256 `a8e447f442eb8fe246cdf7862a02ae82be5cdef6c0c21d94ebf8f0de5708e158`. Do not mix its solver timings with any benchmark. Invoke `trial.run` with stock mode, limit 12, no profiler. Two fresh single-GPU processes, slots 0 and 1, same `00225:505` restart. The restart publication gate and normal RK checks still apply. The experiment runs only after the matched continuations finish.

[`replay.h`](replay.h) intercepts the first diffusion call for each species after drag. Before every invocation, copy that species' additive RHS and CFL into scratch. Time the generic update and 64/128/256-thread candidates on the same distribution and moment arrays. One warmup each, then eight measurements, rotating order. Synchronize before and after the operator, excluding resets and comparisons. On the last repetition require finite, nontrivially changed and bitwise-equal complete RHS and CFL buffers for every block size. Always use **stock** outputs to advance. No checkpoint contains experimental diffusion outputs.

Reduce with `summarize.py ... --diffusion REPLAY_ROOT`. Per GPU and species, take the median of eight invocations for each variant and divide the stock median by each variant median. Report the median [min, max] of these four ratios. Treat block-size selection as exploratory. A later matched run must test the selected variant in evolution before it can affect the primary score.
