# Minimal NYU Cloud Bursting GPU test

The batch workload only prints a startup marker, UTC time, hostname, and NVIDIA GPU identity/driver information, then exits. It requires no Python, PyTorch, Unity, container, package installation, or network download.

It requests the same resources as the Unity pilot: account `csci_ga_2271-2026fa`, partition `g2-standard-12`, one node/task, four CPUs, 8 GB, and one L4 GPU. The maximum job time is 30 minutes; the workload normally finishes in seconds after starting. There is no sleep or artificial GPU load. `--requeue` and append logs preserve the course policy and diagnostics across restarts.

## Upload and run

Upload `nyu-gpu-probe.zip` into a new `/scratch/$USER/gpu-probe` directory using OOD Files. In a CPU-only JupyterLab terminal, run each command separately:

```bash
cd /scratch/$USER/gpu-probe
unzip nyu-gpu-probe.zip
bash submit_gpu_probe.sh
```

The helper invokes `sbatch` exactly once and prints the actual job ID, log path and monitoring commands. It only clears inherited scheduler/GPU environment variables in its own process. No setup job or application bundle is needed.

The underlying direct submission is `sbatch gpu_probe.sbatch` from the directory containing that file. Prefer the helper in a Jupyter terminal so inherited `SBATCH_*` settings cannot override the file's resource directives. Use one submission method for a test.

## Interpret the result

- `COMPLETED / 0:0` and `GPU_PROBE_PASSED` with an NVIDIA GPU row: a GPU node started, executed the batch script, and exposed NVIDIA driver information. This does not test CUDA computation or Vulkan/Unity rendering.
- `BATCH_STARTED` followed by an error: the script started; inspect the error (for example, a missing or failing `nvidia-smi`).
- Still `CONFIGURING` with no output: the batch workload has not started.
- Cancellation with no startup marker and no batch log: consistent with the allocation/startup/cancellation issue; provide the job's final accounting and node state to NYU HPC staff.

Replace JOB_ID with the printed number:

```bash
scontrol show job JOB_ID
sacct -j JOB_ID --format=JobID,State%60,ExitCode,Elapsed,Timelimit,Reason%60
tail -n 40 gpu-probe-JOB_ID.out
```

## Tutorial command versus this batch test

The course's `srun --account=csci_ga_2271-2026fa --partition=g2-standard-12 --gres=gpu:1 --time=04:00:00 --pty /bin/bash` asks for an interactive Bash shell on a GPU allocation with a four-hour limit. Once the shell opens, you run commands yourself and release it with `exit`. It does not launch Unity by itself. From inside an existing allocation, `srun` can operate within that allocation; the batch helper requests a separate job from the CPU notebook.

Our pipeline uses `sbatch`, which reads matching account/partition/GPU directives from `cloudburst_pilot.sbatch` and automatically executes the rendering commands after the node is ready. The original pilot limit is 15 minutes; this probe's limit is 30 minutes. The L4 partition and GPU count are the same.

Sources: the supplied Fall 2026 course guide; [Slurm sbatch](https://slurm.schedmd.com/sbatch.html); [Slurm srun](https://slurm.schedmd.com/srun.html).

Local validation is limited to shell syntax and submission/command-flow checks with stub commands. Actual NYU allocation and GPU execution remain to be tested by submitting the probe.
