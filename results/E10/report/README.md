# Ion transport at the TCV edge

[**Read the nine-page E10 + E9 review**](TCV-ion-transport.pdf). Page 1 gives the verdict. Pages 2–4 trace a hypothesis from network weights to Gkeyll data. Pages 5–7 separate forecasts from time ordering and model sensitivity. Page 8 ranks follow-up tests; page 9 documents the evidence.

**A useful diagnostic, not yet a closure.** Local gradients and *observed* particle flux estimate the opposing ion heat component with 9.2% normalized error. They do not predict net heat or beat persistence in the next 20 µs. The next test is whether earlier separatrix flux improves a forecast of outer fluctuations beyond their own history.

**New descriptive check, page 3.** Pair FAFT’s validation derivative slope with the through-origin Gkeyll block slope by simulation ID. The pooled Pearson correlation is 0.619; leaving out one of 16 runs at a time gives 0.308–0.687. In the two eight-run geometry groups it is 0.886 and −0.054. The similar median slopes do not establish reliable run-level agreement. This post-hoc check uses the existing validation panel, not new simulations or a blind test.

## Rebuild

From this directory, run `uv run --no-project build.py`. The [builder](build.py) checks the source tables, draws seven figures, then compiles [review.typ](review.typ) with pinned Python dependencies and bundled fonts. It reads only public aggregates from the [Axial-T pilot](../README.md), [FAFT heat study](../xl/README.md) and [E9 transport study](../../E9/README.md). The PDF links to the [analysis revision](https://github.com/spolu/tokamak/tree/5270da49035d87e5c8482d15e9b25f342b7f7804). No checkpoint, cloud access or raw simulation data required.

Scientific discussion draft, not for publication. [Hoffmann et al., TCV Miller scan](https://doi.org/10.5281/zenodo.20146930) · [Analysis, Eqs. 12–13](https://arxiv.org/pdf/2605.01117v3#page=11) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial use only. Approval and co-authorship with Antoine C. D. Hoffmann remain outstanding.
