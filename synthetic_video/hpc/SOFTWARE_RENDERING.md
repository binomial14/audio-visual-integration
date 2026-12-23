# Unity software rendering on Cloud Bursting

The complete v5 bundle includes an explicit CPU Vulkan renderer. It uses the
existing Mesa lavapipe driver and compiled Linux Unity player. No container
rebuild, package installation, Unity Editor, or license activation is needed.
The scope remains ten silent five-second videos at 640×360 and 30 fps.

## Use the complete v5 bundle

Follow [START_HERE.md](../START_HERE.md) to upload the full archive, verify it,
extract it into a fresh scratch directory, and run the CPU setup check. No
separate patch needs to be applied. After that setup succeeds, run the rendering
command below. Reconnecting to JupyterLab does not invalidate the setup.

The previously delivered small patch remains an option for existing v4 users;
its own ZIP contains the application instructions and checksums. The complete
v5 bundle already contains those software-rendering changes.

## Submit one experiment

For this small test, CPU-only is the recommended starting point:

```bash
bash hpc/submit_pilot.sh render-cpu
```

To test on a node in the A100 partition instead, use this alternative:

```bash
bash hpc/submit_pilot.sh render-a100-cpu
```

Choose one command. Each submits exactly one independent `sbatch` job. Both
render on the node's CPUs, using four threads and 8 GB requested memory, with
a 30-minute job limit. The A100 variant requests one GPU because it uses the
GPU partition, but Unity does not use that GPU. The course's 20-minute policy
for low GPU utilization may therefore terminate a long A100 software run.
CPU-only avoids allocating an unused GPU.

| Mode | Partition | Log |
|---|---|---|
| `render-cpu` | `n2c48m24` | `unity-cpu-JOB_ID.out` |
| `render-a100-cpu` | `c12m85-a100-1` | `unity-a100-cpu-JOB_ID.out` |
| `render` (existing hardware mode) | `g2-standard-12` | `unity-cloud-JOB_ID.out` |

Replace `JOB_ID` with the ID printed by the helper:

```bash
squeue -j JOB_ID
sacct -j JOB_ID --format=JobID,State%40,ExitCode,Elapsed
# For render-cpu:
tail -n 80 unity-cpu-JOB_ID.out
# For render-a100-cpu:
tail -n 80 unity-a100-cpu-JOB_ID.out
```

Success requires `COMPLETED`, `0:0`, and
`CLOUDBURST_SOFTWARE_PILOT_PASSED`. Then find the output with:

```bash
cat runs/cloudburst-JOB_ID/latest-success.txt
```

Download the indicated output folder and open `preview.html` locally. On failure,
keep the batch log and the attempt folder, especially `diagnostics/vulkan-summary.txt`
and `output/logs/unity-render.log`. Software speed on NYU has not been measured.

## What changes

The software modes select only `/usr/share/vulkan/icd.d/lvp_icd.x86_64.json`,
omit NVIDIA library injection, and require exactly one Mesa CPU Vulkan device
before launching Unity. They explicitly select device index 0 and verify that
Unity's own report names llvmpipe/lavapipe afterward. A missing or wrong backend
fails the job. There is no automatic fallback from hardware rendering.

The same video decoding, timing, action, and physics replay checks still apply.
Actual device and API remain in `run_report.json`; the selected mode is also
saved in `diagnostics/render-mode.txt`. The hardware `render` mode still requires
NVIDIA/Vulkan and retains its original success marker.

## Validation boundary and scaling

All the automated checks passed, including scheduler/environment handling, mode
selection, failure propagation, and separate software/hardware acceptance.
The existing amd64 Docker image passed the software Vulkan preflight with
`llvmpipe (LLVM 15.0.7, 128 bits)`, without network access. These are not proof of
a completed Linux Unity render: the local ARM-to-amd64 environment has a known
Unity Mono emulation crash, and this new path has not yet rendered on NYU.

NVIDIA documents that A100 does not support graphics workloads, so its CUDA
availability does not make the Unity Vulkan graphics pipeline work. Software
rendering is a test path. For accelerated rendering on the A100 itself, a
compute renderer such as Blender Cycles using CUDA is an alternative that needs
its own renderer/container implementation and validation.

Sources: [NVIDIA GPU positioning, page 1 footnote 2](https://images.nvidia.com/data-center/technical-brief-gpu-positioning-virtualized-compute-and-graphics-workloads.pdf),
[Mesa software Vulkan implementation](https://docs.mesa3d.org/sourcetree),
[Blender Cycles CUDA rendering](https://docs.blender.org/manual/en/4.3/render/cycles/gpu_rendering.html).
