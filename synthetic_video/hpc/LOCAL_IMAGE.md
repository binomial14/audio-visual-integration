# Local Docker testing

The complete v5 bundle already contains a SIF. These instructions are for rebuilding dependencies locally; they are unnecessary on NYU.

## Build and check the amd64 dependency image

Start Docker Desktop, then from `synthetic_video/`:

```bash
bash hpc/build_local_image.sh --context desktop-linux
```

This builds `synthetic-video-runtime:pilot-amd64` from Ubuntu 22.04, tests Python/Pillow, FFmpeg/H.264, Xvfb and Vulkan tools, then exports `containers/unity-runtime.docker.tar`, its SHA256, and a validation record. The script finds Docker Desktop's CLI even if it is not on PATH. It never contacts a private registry or needs account credentials.

The image uses signed Ubuntu Jammy repositories only. It does not inherit the site image's broken Tesseract PPA or Xenial repository. The exported image contains the installed dependencies; importing it on NYU does not repeat apt/pip installation.

Optional Unity smoke test:

```bash
bash hpc/build_local_image.sh --context desktop-linux --smoke
```

A failed smoke test stops before exporting a new archive. Success means one new five-second clip passed the pipeline using software Vulkan. It never establishes NVIDIA/Slurm compatibility.

**Measured on this Apple M2 Pro:** the amd64 image builds and dependencies run. With Rosetta enabled, Unity's Mono runtime crashes. After disabling Rosetta, QEMU also reaches Vulkan initialization but crashes in Mono (`x86-codegen.h:410`, relative-offset assertion). QEMU additionally needed `QEMU_CPU=Nehalem` and a displayfd-based Xvfb readiness check; these emulation settings are confined to local testing. The NYU software modes explicitly select CPU Vulkan device 0, while hardware mode still requires NVIDIA rendering. Disabling Rosetta did not resolve the local Unity crash. No Docker setting change is required to use the completed upload bundle.

The Linux container successfully verified all ten prior macOS-generated videos with `generate_unity.py --verify-only`, including full decoding, 150 frames, five-second duration, 640×360 resolution, and matching annotations. These are existing videos, not newly rendered Linux clips.

## Produce a ready SIF locally

The included SIF was converted with official SingularityCE **4.5.0**, matching the server's reported version. The converter is a separate temporary image; it is not part of the runtime SIF. The official package SHA256 is pinned in `SifConverter.Dockerfile` and was checked before installation.

To reproduce on a development machine with the Docker CLI on PATH, from `synthetic_video/`:

```bash
mkdir -p containers/sif-builder
curl --fail --location --output containers/sif-builder/singularity.deb \
  https://github.com/sylabs/singularity/releases/download/v4.5.0/singularity-ce_4.5.0-jammy_amd64.deb
cp hpc/SifConverter.Dockerfile containers/sif-builder/Dockerfile
docker --context desktop-linux build --platform linux/amd64 \
  --tag synthetic-video-sif-converter:4.5.0 containers/sif-builder
```

Use a new output filename if one already exists. The conversion itself requires no network or privileged Docker mode:

```bash
docker --context desktop-linux run --rm --platform linux/amd64 --network none \
  --env GOMAXPROCS=2 --mount "type=bind,source=$PWD/containers,target=/images" \
  synthetic-video-sif-converter:4.5.0 \
  singularity build /images/unity-runtime.sif docker-archive:///images/unity-runtime.docker.tar
```

For the delivered artifact, `singularity sif list` confirmed an amd64 system filesystem. We extracted its SquashFS descriptor with `singularity sif dump`, expanded it with `unsquashfs`, and ran `chroot ROOTFS sh /opt/synthetic-video/check_runtime.sh` inside an ordinary, network-disabled Docker container. Those checks passed. An attempt using nested `singularity build --sandbox` was blocked by the local container namespace environment; the direct extraction/check avoided that restriction. This does not test NYU's container mounts or NVIDIA driver injection.

After rebuilding, compute a new SIF checksum and update the validation record with actual results before packaging. Do not reuse an older validation record for a new image. The packager rejects a SIF whose checksum or dependency-validation record does not match:

```bash
python3 hpc/package_pilot.py --include-runtime
```

The final bundle includes only the SIF, its checksum, and validation record from `containers/`. Docker archives, tool packages, builder caches and credentials are excluded.

## Sources

- [Docker multi-platform builds](https://docs.docker.com/build/building/multi-platform/): amd64 emulation on ARM hosts.
- [Docker Desktop GPU support](https://docs.docker.com/desktop/features/gpu/): the Mac test does not provide NYU's NVIDIA GPU environment.
- [Official SingularityCE release](https://github.com/sylabs/singularity/releases/tag/v4.5.0): converter package and published checksum.
- [Singularity Docker archives](https://docs.sylabs.io/guides/4.5/user-guide/singularity_and_docker.html#containers-in-docker-archive-files): archive-to-SIF conversion.
- [Unity's player arguments](https://docs.unity3d.com/2021.3/Documentation/Manual/PlayerCommandLineArguments.html): explicit Vulkan device selection.
