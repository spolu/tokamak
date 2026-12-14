# Tokamak simulation speed up using neural operator networks

Goal is:

- Accelerate tokamak physics simulation
- Investigate non-local transport and closure problem by introspecting trained networks.

## Experiments

Main experiment protocol is stored under PROTOCOL.md with a clear name for each experiments.

For each experiment create a folder under `results/` where you store technical reports for each
experiments and useful artefacts.

## Scaleway infrastructure

You can access scaleway with `scw` and you should follow user instructions for node scaling and
budget.

Nodes should always be shutdown after the experiments being run and agreeed with the user are done.

## Ping & Updates

When the user is not here they will generally leave a ping on which will ping you every 30mn to
babysit and check experiments

Update the user whenever you have new experimental results ready. Link to github after committing
and pushing.

## Structure

`archive/` contains previous experimental protocols and explorations.
