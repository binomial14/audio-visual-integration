# Course-specific Cloud Bursting settings

This is an original factual summary of the settings supplied by the project
owner for the Fall 2026 NYU course. The course HTML handout is not redistributed
in this repository; consult the course portal for the authoritative instructions
and confirm your own allocation/access before submitting.

| Setting | Baseline value |
|---|---|
| Portal | https://ood.burst.hpc.nyu.edu/ |
| Slurm account | `csci_ga_2271-2026fa` |
| CPU partition | `n2c48m24` |
| L4 partition | `g2-standard-12` |
| A100 partition | `c12m85-a100-1` |
| Submission policy | `sbatch`, `--requeue`, persistent scratch outputs |

Configure your own persistent work directory; do not copy another student's
NetID or scratch path. The baseline software renderer requests the CPU partition.
The A100-node software option leaves the GPU unused and may encounter the
course's idle-GPU policy. GPU allocation is separate from graphics support.

Course workloads use Cloud Bursting. The scripts intentionally reject Torch
compute hosts. Account/partition settings live in the batch directives. The
submission helper clears inherited scheduler options so a Jupyter allocation
cannot override the independent batch request.
