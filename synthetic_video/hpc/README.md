# NYU Cloud Bursting pilot v5

Follow [START_HERE.md](../START_HERE.md). Scope: ten silent five-second clips, 640×360, 30 fps, with procedural ball/person/dog actors in a blank room.

**Start with CPU-only software rendering.** It is included in this complete
bundle. Optional A100-node software and L4 hardware modes are also available;
see [SOFTWARE_RENDERING.md](SOFTWARE_RENDERING.md).

## Offline server workflow

```text
setup: sbatch → CPU node → verify included SIF checksum and dependencies
render-cpu: sbatch → CPU node → Singularity → Mesa CPU Vulkan → Unity frames
                                                            → FFmpeg → validation/gallery
```

The full v5 bundle includes `containers/unity-runtime.sif`, its SHA256 sidecar, and `containers/local-image-validation.json`. The CPU job verifies the transferred bytes before running dependency checks. It never installs packages or downloads a base image. If an image is missing, setup stops with instructions to upload the complete bundle.

For developers supplying `containers/unity-runtime.docker.tar` instead of a SIF, setup also supports offline Docker-archive conversion after checking its `.sha256` file. This uses `singularity build IMAGE.sif docker-archive:///absolute/path/archive.tar`, without a definition file or `%post` stage. The complete bundle already contains a SIF, so this conversion is skipped. Docker is unnecessary on NYU.

Both stages are explicit:

```bash
bash hpc/submit_pilot.sh setup
# Wait for COMPLETED / 0:0 and RUNTIME_READY in its log.
bash hpc/submit_pilot.sh render-cpu
```

Each helper invocation calls `sbatch` exactly once. Setup failure cannot strand a dependent GPU job. Running a `.sbatch` file with `bash` does not allocate its requested resources; use the helper above.

| Setting | Setup | CPU render |
|---|---|---|
| Batch file | `build_runtime.sbatch` | `cloudburst_software.sbatch` |
| Account | `csci_ga_2271-2026fa` | `csci_ga_2271-2026fa` |
| Partition | `n2c48m24` | `n2c48m24` |
| Resources | 2 CPUs, 8 GB, no GPU | 4 CPUs, 8 GB, no GPU |
| Time limit | 30 minutes | 30 minutes |
| Combined log | `runtime-setup-JOB_ID.out` | `unity-cpu-JOB_ID.out` |

These values and `--requeue` follow the owner-provided [Fall 2026 settings](COURSE_SETTINGS.md). Use Cloud Bursting for this course. A CPU-only Jupyter terminal can submit both jobs. The helper clears inherited scheduler options and GPU masks in its own process; batch jobs clear inherited notebook bind/fakeroot settings and use explicit project mounts. They keep outputs and caches on project scratch.

The server needs Singularity or Apptainer, provided by NYU. Hardware mode also needs the host NVIDIA graphics driver. It needs no Unity Hub, Editor activation, Docker daemon, PRoot, or package installation. The compiled player includes Unity's runtime; existing Unity licensing terms still apply. Old recipes remain in the sources for reference and are not used by offline setup.

## Results and acceptance

Each launch, including a requeue, gets a fresh persistent attempt folder:

```text
runs/cloudburst-JOB_ID/
  attempt-RESTART-RANDOM/
    diagnostics/                 selected renderer/Vulkan/shared-library checks
    output/
      videos/                    ten silent MP4s
      annotations/, trajectories/, raw/
      requested_spec.json, manifest.json
      verification.json, replay_verification.json, run_report.json
      logs/unity-render.log
      preview.html, contact_sheet.jpg, overview.mp4
  latest-success.txt             appears only after every check passes
```

Hardware checks require exactly one visible NVIDIA Vulkan device and NVIDIA/Vulkan in Unity's report. Explicit software mode instead requires Mesa CPU Vulkan and prints `CLOUDBURST_SOFTWARE_PILOT_PASSED`. Both require ten clips with 150 frames each, full video decoding, five-second timing, action checks, and reset/replay agreement. `nvidia-smi` alone does not establish graphics support. A software renderer cannot pass the hardware acceptance gate.

A requeue preserves previous attempts and restarts this small batch; it does not resume partially encoded clips. Logs append across attempts. `--requeue` allows scheduler requeue and does not retry every application failure.

To collect successful results, replace `JOB_ID`:

```bash
result_path="$(cat runs/cloudburst-JOB_ID/latest-success.txt)"
tar -czf cloudburst-results-JOB_ID.tar.gz -C "$result_path" .
```

Download with OOD Files. Batch jobs continue after closing the browser; end unused interactive sessions. Keep a downloaded copy of scratch results. The course's low-GPU-utilization shutdown policy still applies; this pipeline creates no artificial GPU load.

## Troubleshooting

| Failure | Next step |
|---|---|
| Missing image/checksum, or checksum mismatch | Upload/extract the full v5 archive into a fresh folder. Do not reuse a partially uploaded file. |
| No `sbatch` | Use JupyterLab Terminal on Cloud Bursting. |
| No container runtime | Load NYU's supported Singularity/Apptainer module; `/usr/bin/singularity` was confirmed in prior logs. |
| apt, PRoot, or fakeroot errors | An older script is being used; offline setup performs none of these actions. |
| Setup cannot enter the SIF | Keep `runtime-setup-JOB_ID.out`; site mount/runtime policy remains a remote check. |
| NVIDIA/Vulkan failure | Keep `diagnostics/vulkan-summary.txt`, `nvidia-smi.csv`, and `worker-ldd.txt`; host graphics driver/ICD passthrough may need site adjustment. |
| Unity/render/check failure | Keep the mode's batch log (`unity-cpu-JOB_ID.out` for CPU mode) and the complete attempt directory. |

## Validation and packaging

```bash
python3 -m unittest discover -s hpc -p 'test_*.py' -v
python3 hpc/package_pilot.py --include-runtime
```

The unit tests exercise Slurm submission and environment handling, checksums, offline import/publication, failure propagation, restart preservation, hardware/software acceptance, and legacy installer regressions. Scheduler/container commands in these tests are mocked. Build/runtime provenance belongs in the external artifact manifest. Historical logs and results are excluded from this source contribution; see [repository review](../docs/REPOSITORY_REVIEW.md).

The local amd64 Docker build and SIF conversion passed. The final SIF was extracted and its dependency checks executed in a chroot inside an ordinary Docker container without networking. The Linux FFmpeg/Python pipeline verified all ten prior macOS-rendered videos. This does not establish Linux Unity rendering: the worker crashes in Mono during amd64 emulation on this Apple Silicon Mac with both Rosetta and QEMU. No NVIDIA GPU or NYU Slurm execution was tested here.

The full archive includes the checked SIF, worker, JSON, pipeline, sources, and scripts. It excludes Docker caches/credentials, virtual environments, Unity Library, previous outputs, and build logs. C# sources and worker binaries are unchanged. See [LOCAL_IMAGE.md](LOCAL_IMAGE.md) for rebuilding the dependency image.

## References

- [Course settings](COURSE_SETTINGS.md): account, partitions, OOD, scratch, requeue.
- [Slurm sbatch](https://slurm.schedmd.com/sbatch.html): submission and environment precedence.
- [SingularityCE Docker archives](https://docs.sylabs.io/guides/4.5/user-guide/singularity_and_docker.html#containers-in-docker-archive-files): offline conversion.
- [SingularityCE exec](https://docs.sylabs.io/guides/4.5/user-guide/cli/singularity_exec.html): image execution.
- [Apptainer GPU support](https://apptainer.org/docs/user/latest/gpu.html): host NVIDIA library passthrough.
