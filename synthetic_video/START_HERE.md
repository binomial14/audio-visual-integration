# Cloud Bursting pilot v5 — complete offline bundle

These instructions apply to a full binary bundle assembled from the sources.
A source clone first needs the external worker/runtime artifacts or a build;
see [the team guide](docs/TEAM_HANDOFF.md).

**10 silent clips × 5 seconds, 640×360, 30 fps.** This bundle includes the compiled Linux Unity player, Unity sources, scene definitions, updated Slurm scripts, and the ready Ubuntu 22.04 amd64 SIF dependency image.

**Start with CPU-only software rendering.** No separate patch, container build, package installation, Docker daemon, Unity Editor, or Editor activation is needed on NYU. The setup job checks the included image's checksum and dependencies.

**Validation boundary:** the automated checks and the Docker CPU Vulkan preflight passed. A full native Linux Unity render on NYU is still unverified. Local Apple Silicon amd64 emulation has a known Unity Mono crash; the native NYU run is the next test.

## 1. Upload and extract

In [NYU OOD Files](https://ood.burst.hpc.nyu.edu/), create a fresh directory `/scratch/$USER/unity-pilot-v5`. Upload both `synthetic-video-cloudburst-v5-offline.tar.gz` and its `.sha256` file there. Open a CPU-only JupyterLab terminal and run:

```bash
cd /scratch/$USER/unity-pilot-v5
sha256sum -c synthetic-video-cloudburst-v5-offline.tar.gz.sha256
tar -xzf synthetic-video-cloudburst-v5-offline.tar.gz
cd synthetic_video
bash hpc/submit_pilot.sh setup
```

This submits one CPU setup job using `sbatch`. Replace `SETUP_ID` with its printed ID:

```bash
sacct -j SETUP_ID --format=JobID,JobName,State%40,ExitCode,Elapsed
tail -n 80 runtime-setup-SETUP_ID.out
```

Continue after **`COMPLETED`, `0:0`, and `RUNTIME_READY`**. Setup verifies the newly transferred copy; it does not download or install anything. Once it succeeds, reconnecting JupyterLab does not require running setup again.

## 2. Submit the CPU-only ten-clip test

```bash
bash hpc/submit_pilot.sh render-cpu
```

This submits one independent job to `n2c48m24`, requesting **4 CPUs, 8 GB RAM, 30 minutes, and no GPU**. Unity uses the included Mesa CPU Vulkan renderer. Replace `JOB_ID` with the printed ID:

```bash
squeue -j JOB_ID
sacct -j JOB_ID --format=JobID,JobName,State%40,ExitCode,Elapsed
tail -n 80 unity-cpu-JOB_ID.out
```

Success requires **`COMPLETED`, `0:0`, and `CLOUDBURST_SOFTWARE_PILOT_PASSED`**. Find the complete output folder with:

```bash
cat runs/cloudburst-JOB_ID/latest-success.txt
```

Download that output folder and open `preview.html` locally. It contains ten MP4s, annotations, trajectories, validation reports, and the gallery. If the job fails, retain its log and attempt directory for diagnosis.

Batch jobs continue after closing OOD. End interactive sessions you no longer need. No measured NYU CPU rendering time is available yet.

## Other explicit modes

Use one rendering command per experiment:

| Command after setup | Rendering backend | Partition | Log |
|---|---|---|---|
| `bash hpc/submit_pilot.sh render-cpu` | CPU software Vulkan | `n2c48m24` | `unity-cpu-JOB_ID.out` |
| `bash hpc/submit_pilot.sh render-a100-cpu` | CPU software Vulkan on an A100 node; GPU unused | `c12m85-a100-1` | `unity-a100-cpu-JOB_ID.out` |
| `bash hpc/submit_pilot.sh render` | L4 hardware Vulkan | `g2-standard-12` | `unity-cloud-JOB_ID.out` |

A100 software mode can encounter the course's low-GPU-utilization shutdown policy because it leaves the GPU unused. CPU-only is the recommended pilot. Hardware mode retains its separate `CLOUDBURST_PILOT_PASSED` success marker.

Details: [hpc/README.md](hpc/README.md), [CPU rendering](hpc/SOFTWARE_RENDERING.md), [local Docker checks and limitations](hpc/LOCAL_IMAGE.md).
