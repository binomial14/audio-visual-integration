# v5 upload checklist — CPU-only pilot

- [ ] Open NYU VPN if off campus, then https://ood.burst.hpc.nyu.edu/.
- [ ] Create `/scratch/$USER/unity-pilot-v5` and upload `synthetic-video-cloudburst-v5-offline.tar.gz` plus its `.sha256` file.
- [ ] Verify the archive with `sha256sum -c synthetic-video-cloudburst-v5-offline.tar.gz.sha256`.
- [ ] Extract it in a CPU-only JupyterLab terminal; enter `synthetic_video/`.
- [ ] Run `bash hpc/submit_pilot.sh setup`.
- [ ] Require setup `COMPLETED / 0:0` and `RUNTIME_READY`.
- [ ] Run `bash hpc/submit_pilot.sh render-cpu`.
- [ ] Require `COMPLETED / 0:0` and `CLOUDBURST_SOFTWARE_PILOT_PASSED`.
- [ ] Download the output folder named by `runs/cloudburst-JOB_ID/latest-success.txt`.
- [ ] End unused interactive sessions.

Follow [START_HERE.md](../START_HERE.md). The included SIF already contains dependencies. No package installation, PRoot, fakeroot, Docker, or Unity Editor is needed on NYU. A complete native Linux CPU render remains unverified; local emulation did not pass Unity's Mono initialization. Optional L4 hardware rendering is a separate mode.
