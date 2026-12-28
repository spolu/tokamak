# The CUDA timestep reduction can lose the maximum

**Found in pinned Gkeyll `6362e2a19fa5`, including the H100-03 binary.** Both arms use the same reduction. We have not measured its error rate on H100 or established that it caused the [endpoint flag](h100-03/README.md). The previous speed measurements describe the original timestep path. No replacement has run in the solver.

## Why it matters

For [each dynamic species](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/apps/gk_species.c#L121-L139), Gkeyll computes `dt_cfl = cfl / max(local rates)` over the interior of a padded phase-space array. Underestimating a positive maximum makes this bound too large. Other species, the ωH bound, [the current proposal](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/apps/gyrokinetic.c#L1914-L1929) or an RK retry may still limit the accepted step. The [density maximum for ωH](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/apps/gk_species.c#L53-L69) also uses the range reducer.

[GPU dispatch](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/core/zero/array_reduce.c#L62-L75) → [range maximum kernel](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/core/zero/array_reduce_cu.cu#L78-L129). For the scalar CFL array, 5,184 blocks of 256 threads reduce 1,327,104 cells. Every thread stores `-DBL_MAX` into the **same output** before computing its block maximum. No grid-wide ordering separates those stores from the atomic updates. A legal block schedule illustrates the problem:

1. Block A initializes the output and publishes 100.
2. Block B starts later, resets the output and publishes 80.
3. The final result can be 80 instead of 100. Synchronizing after the kernel cannot recover 100.

The `threadIdx.x < BLOCKSIZE` guard also admits all lanes. Only thread zero owns the CUB block aggregate. Restricting that guard alone would not fix the resets. The H100 live audits compare the **arrays before reduction**, not the resulting scalar maximum.

## Evidence from the measured build

Disassembly of the [H100-03 library](h100-03/README.md#provenance), SHA-256 `d826d62ee8653e6b025e4cd925bc2cc581bac56ba759157fe07d7820a3e322dd`, CUDA 12.8.1 tools:

```sh
cuobjdump -sass -fun _Z33arrayMax_range_blockRedAtomic_cubILj256EEvPK10gkyl_array10gkyl_rangePd libg0gyrokinetic.so
```

SM90 offsets `0x0220`–`0x0260` assemble `0xffefffffffffffff` and unconditionally store it with `STG.E.64` to `out[k]`. `0x2aa0` is a block barrier. `0x2d40` reads the same address; `0x2da0` executes `ATOMG.E.CAS.64.STRONG.GPU`. The compiler did not eliminate the conflicting reset.

[First accepted steps](first_steps.csv) across eight fresh processes per arm, same restart, identical first proposal. Range = `100 × (max/min − 1)`. Last column: median first differing **accumulated clock** among 28 within-arm pairs. Adding a small step to a much larger clock can hide low-bit differences.

| Study | Arm | Min / median / max dt (ns) | Range | First clock difference |
|---|---|---:|---:|---:|
| 02 | Stock | 2.25674 / 2.27260 / 2.27260 | 0.70% | 5 |
| 02 | Direct | 2.27260 / 2.27260 / 2.27260 | <10⁻¹¹% | 7 |
| 03 | Direct | 2.25674 / 2.27260 / 2.32833 | 3.17% | 3 |
| 03 | Combined | 2.27260 / 2.27260 / 2.36239 | 3.95% | 5 |

Reproduce from verified private study folders with `PYTHONPATH=.. python3 first_steps.py H100_02 H100_03`. Each contains `inputs.json` and `readback/`. These are **accepted** steps, not stage-level CFL samples. The initial diagnostics already differ at roundoff scale. The logs cannot isolate the first wrong maximum.

## Fixed-input test

[Standalone probe](cfl_probe.cu), linked against the unmodified measured library. The probe plants a unique peak in the first, middle or last phase cell. A fourth case has negative inputs and a partial final block. Ghost cells contain larger sentinels. The alternative uses one partial maximum per block and a second single-block kernel. No atomics, no global reset, no solver changes.

From the Linux amd64 build kit with `env.sh` sourced, `src` pointing to the pinned source, `kit` to this folder, and the H100-03 library in the current directory:

```sh
export LD_LIBRARY_PATH="$PWD:$LD_LIBRARY_PATH"
nvcc -O3 -arch=sm_90 -I"$src/core/zero" -I"$src/core/minus" -I"$src/core/minus/STC/include" \
  -I"$d/cuda/include" "$kit/cfl_probe.cu" -L. -lg0gyrokinetic -o cfl_probe
./cfl_probe --host
```

**Offline:** SM90 build, dynamic linking, CPU maxima and padded indexing passed all four cases. **Pending:** `./cfl_probe --gpu` compares stock and two-pass outputs bitwise against the CPU maximum 32 times per fixture. It exits 1 on any mismatch; report counts separately. A clean run cannot exclude a schedule-dependent race.

Next, shadow both species’ live reductions on frozen buffers, including retries. Compare CPU, two-pass and stock maxima before any input changes. Measure both the frequency and size of errors and which bound determines the step. If a fix changes accepted steps, treat it as a numerical correction: validate separately and rebaseline both arms before claiming a speedup. Do not relax the endpoint gate.
