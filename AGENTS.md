# Tokamak simulation speed up using neural operator networks

Goal is:

- Accelerate tokamak physics simulation
- Investigate non-local transport and closure problem by introspecting trained networks.

## Experiments

Use the experiment names in `PROTOCOL.md`. Create a `results/<experiment>/` folder for each.

## Storage

- Use private Scaleway Object Storage for large persistent data: raw archives, extracted
  datasets, checkpoints and other large artifacts. Treat instance disks as temporary scratch.
- Commit and push code, experiment metadata, results and reports to this GitHub repository.
  Reference large artifacts by stable logical IDs instead of committing the payloads.
- This repository is public. Keep restricted data, private metadata, credentials and signed
  URLs out of Git.

## Scaleway infrastructure

Use `scw` and follow the user's scaling and budget instructions.

When a job finishes, verify that required outputs are safely stored off the instance. Release
temporary IPs and fully delete the job's instances and all dedicated disks, including boot and
detached volumes. Stopping an instance is not cleanup. Verify in Scaleway that the resources
are gone. Match exact resource IDs; never delete shared resources or another job's disks.
If verification fails, stop the worker, report the blocker and finish cleanup once resolved.

## Ping & Updates

When the user is not here they will generally leave a ping on which will ping you every 30mn to
babysit and check experiments

Update the user whenever you have new experimental results ready. Link to github after committing
and pushing.

## Structure

`archive/` contains previous experimental protocols and explorations.

## Communication

Use the terse skill for all writing and communication.
