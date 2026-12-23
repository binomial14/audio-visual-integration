"""Cloud Bursting checks that don't consume a real allocation or GPU hours."""
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pilot import check as check_pilot
from check_vulkan import check as check_vulkan

ROOT = Path(__file__).resolve().parents[1]


def fake_proot(bin_dir: Path) -> None:
    executable = bin_dir / "proot"
    executable.write_text('#!/bin/bash\necho "proot version 5.5.0 (test double)"\n')
    executable.chmod(0o700)


def offline_setup_inputs(root: Path) -> None:
    """A tiny archive fixture: exercises hashing/control flow, not a real image."""
    (root / "hpc/check_runtime.sh").write_text((ROOT / "hpc/check_runtime.sh").read_text())
    (root / "containers").mkdir(exist_ok=True)
    archive = root / "containers/unity-runtime.docker.tar"
    archive.write_bytes(b"offline-image-fixture")
    archive.with_suffix(".tar.sha256").write_text(
        f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}\n")


def vulkan_summary(names: list[str]) -> str:
    return "Devices:\n" + "\n".join(f"GPU{i}:\n\tdeviceName = {name}\n" for i, name in enumerate(names))


class GraphicsPreflightTests(unittest.TestCase):
    def test_one_nvidia_gpu_with_optional_software_device(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            check_vulkan(vulkan_summary(["NVIDIA L4", "llvmpipe (LLVM)"]))

    def test_no_nvidia_gpu_is_rejected(self) -> None:
        with self.assertRaises(RuntimeError):
            check_vulkan(vulkan_summary(["llvmpipe (LLVM)"]))

    def test_multiple_visible_nvidia_gpus_are_rejected(self) -> None:
        with self.assertRaises(RuntimeError):
            check_vulkan(vulkan_summary(["NVIDIA L4", "NVIDIA L4"]))

    def test_explicit_software_mode_requires_only_the_cpu_device(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            check_vulkan(vulkan_summary(["llvmpipe (LLVM 15.0.7, 128 bits)"]), software=True)
        for names in [[], ["NVIDIA A100"], ["Null"], ["NVIDIA L4", "llvmpipe"]]:
            with self.subTest(names=names), self.assertRaises(RuntimeError):
                check_vulkan(vulkan_summary(names), software=True)


class AcceptanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.spec = json.loads((ROOT / "scenes.json").read_text())
        self.records = [{"id": clip["id"], "frames": 150, "duration_s": 5,
                         "video": f"videos/{clip['id']}.mp4", "checks": {"action": True}}
                        for clip in self.spec["clips"]]
        # These fixtures exercise acceptance logic only; they are not rendered video evidence.
        self.data = {
            "requested_spec.json": self.spec,
            "manifest.json": {"clips": copy.deepcopy(self.records)},
            "verification.json": {"passed": True, "clips": copy.deepcopy(self.records)},
            "replay_verification.json": {"clips": [{"id": r["id"], "frames": 150,
                  "passed": True, "max_position_error_m": 0} for r in self.records]},
            "run_report.json": {"execution_mode": "standalone_player", "clip_count": 10,
                                "graphics_api": "Vulkan", "graphics_device": "NVIDIA L4"},
        }
        (self.root / "videos").mkdir()
        for record in self.records:
            (self.root / record["video"]).touch()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def run_check(self, software: bool = False) -> str:
        for name, data in self.data.items():
            (self.root / name).write_text(json.dumps(data))
        with contextlib.redirect_stdout(io.StringIO()) as captured:
            check_pilot(self.root, software=software)
        return captured.getvalue()

    def test_complete_pilot_records(self) -> None:
        self.run_check()

    def test_missing_clip_is_rejected(self) -> None:
        self.data["manifest.json"]["clips"].pop()
        with self.assertRaises(AssertionError):
            self.run_check()

    def test_failed_last_clip_action_is_rejected(self) -> None:
        self.data["manifest.json"]["clips"][-1]["checks"]["action"] = False
        with self.assertRaises(AssertionError):
            self.run_check()

    def test_failed_runtime_replay_is_rejected(self) -> None:
        self.data["replay_verification.json"]["clips"][-1]["max_position_error_m"] = .1
        with self.assertRaises(AssertionError):
            self.run_check()

    def test_software_render_report_is_rejected(self) -> None:
        self.data["run_report.json"]["graphics_device"] = "llvmpipe"
        with self.assertRaises(AssertionError):
            self.run_check()

    def test_software_acceptance_is_explicit_and_has_a_distinct_marker(self) -> None:
        self.data["run_report.json"]["graphics_device"] = "llvmpipe (LLVM 15.0.7, 128 bits)"
        self.assertIn("CLOUDBURST_SOFTWARE_PILOT_PASSED", self.run_check(software=True))
        self.data["replay_verification.json"]["clips"][-1]["max_position_error_m"] = .1
        with self.assertRaises(AssertionError):
            self.run_check(software=True)

    def test_software_acceptance_rejects_a_hardware_or_null_report(self) -> None:
        for device in ["NVIDIA A100", "NVIDIA L4", "Null"]:
            self.data["run_report.json"]["graphics_device"] = device
            with self.subTest(device=device), self.assertRaises(AssertionError):
                self.run_check(software=True)


class SlurmWrapperTests(unittest.TestCase):
    def test_two_explicit_submissions_and_clean_jupyter_environment(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "hpc").mkdir()
            helper = root / "hpc/submit_pilot.sh"
            helper.write_text((ROOT / "hpc/submit_pilot.sh").read_text())
            (root / "hpc/common.sh").write_text((ROOT / "hpc/common.sh").read_text())
            (root / "builds/linux").mkdir(parents=True)
            worker = root / "builds/linux/SyntheticVideo.x86_64"
            worker.write_text("#!/bin/bash\nexit 0\n")
            worker.chmod(0o700)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            sbatch = bin_dir / "sbatch"
            sbatch.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$FAKE_SUBMISSIONS"\n'
                             'env > "$FAKE_SUBMISSION_ENV"\n'
                             'if [[ "$*" == *build_runtime* ]]; then echo "100;burst"; else echo "101;burst"; fi\n')
            sbatch.chmod(0o700)
            log = root / "submitted.txt"
            env_log = root / "submission-environment.txt"
            env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
                       FAKE_SUBMISSIONS=str(log), FAKE_SUBMISSION_ENV=str(env_log),
                       SBATCH_PARTITION="wrong-partition", SBATCH_GRES="gpu:8", SBATCH_EXPORT="NONE",
                       SLURM_JOB_ID="999", SLURM_MEM_PER_CPU="999999", SRUN_CPUS_PER_TASK="99",
                       CUDA_VISIBLE_DEVICES="", GPU_DEVICE_ORDINAL="7")
            # Rendering before setup must not request any GPU allocation.
            for mode in ["render", "render-cpu", "render-a100-cpu"]:
                result = subprocess.run(["bash", str(helper), mode], env=env, text=True, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
            self.assertFalse(log.exists())
            result = subprocess.run(["bash", str(helper), "setup"], env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            submissions = log.read_text().splitlines()
            self.assertEqual(len(submissions), 1)
            self.assertIn("hpc/build_runtime.sbatch", submissions[0])
            self.assertIn("CPU setup job: 100", result.stdout)
            for name in ["SBATCH_PARTITION", "SBATCH_GRES", "SBATCH_EXPORT", "SLURM_JOB_ID",
                         "SLURM_MEM_PER_CPU", "SRUN_CPUS_PER_TASK", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"]:
                self.assertNotIn(name + "=", env_log.read_text())
            (root / "containers").mkdir()
            (root / "containers/unity-runtime.sif").write_text("verified-image")
            log.unlink()
            result = subprocess.run(["bash", str(helper), "render"], env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            submissions = log.read_text().splitlines()
            self.assertEqual(len(submissions), 1)
            self.assertNotIn("--dependency", submissions[0])
            self.assertIn("hpc/cloudburst_pilot.sbatch", submissions[0])
            self.assertIn("--chdir=" + str(root), submissions[0])
            self.assertIn("GPU pilot job: 101", result.stdout)
            result = subprocess.run(["bash", str(helper)], env=env, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Usage:", result.stderr)
            self.assertEqual(len(log.read_text().splitlines()), 1)
            for mode, script, prefix in [
                ("render-cpu", "cloudburst_software.sbatch", "unity-cpu"),
                ("render-a100-cpu", "cloudburst_a100_software.sbatch", "unity-a100-cpu"),
            ]:
                log.unlink()
                result = subprocess.run(["bash", str(helper), mode], env=env, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(len(log.read_text().splitlines()), 1)
                self.assertIn("hpc/" + script, log.read_text())
                self.assertIn(prefix + "-101.out", result.stdout)
                self.assertNotIn("SBATCH_PARTITION=", env_log.read_text())
            sbatch.write_text("#!/bin/bash\nexit 19\n")
            result = subprocess.run(["bash", str(helper), "setup"], env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 19)
            self.assertNotIn("CPU setup job:", result.stdout)

    def test_container_failure_propagates_and_temp_is_cleaned(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "scenes.json").write_text("{}")
            (root / "generate_unity.py").touch()
            (root / "hpc").mkdir()
            (root / "hpc/common.sh").write_text((ROOT / "hpc/common.sh").read_text())
            (root / "containers").mkdir()
            (root / "containers/unity-runtime.sif").write_text("verified-image")
            (root / "builds/linux").mkdir(parents=True)
            player = root / "builds/linux/SyntheticVideo.x86_64"
            player.write_text("#!/bin/bash\nexit 0\n")
            player.chmod(0o700)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            clean_check = '[[ -z "${SINGULARITY_BINDPATH:-}${SINGULARITY_BIND:-}${APPTAINER_BINDPATH:-}${APPTAINER_BIND:-}${SINGULARITY_FAKEROOT:-}${APPTAINER_FAKEROOT:-}" ]] || exit 88\n'
            for name, code in {"singularity": clean_check + "exit 23", "nvidia-smi": "echo NVIDIA-L4"}.items():
                path = bin_dir / name
                path.write_text("#!/bin/bash\n" + code + "\n")
                path.chmod(0o700)
            env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
                       SLURM_JOB_ID="123", SLURM_SUBMIT_DIR=str(root), SLURM_TMPDIR=str(root),
                       SINGULARITY_BINDPATH="/scratch,/share/apps,/mnt", SINGULARITY_BIND="/unrelated",
                       APPTAINER_BINDPATH="/unrelated", APPTAINER_BIND="/unrelated",
                       SINGULARITY_FAKEROOT="1", APPTAINER_FAKEROOT="1")
            result = subprocess.run(["bash", str(ROOT / "hpc/cloudburst_pilot.sbatch")], env=env,
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 23, result.stderr)
            self.assertNotIn("SUCCESS", result.stdout)
            self.assertFalse(list(root.glob("unity-123.*")))
            run_root = root / "runs/cloudburst-123"
            first_attempt = next(run_root.glob("attempt-0-*"))
            (first_attempt / "preserve.txt").write_text("keep failed run diagnostics")
            result = subprocess.run(["bash", str(ROOT / "hpc/cloudburst_pilot.sbatch")],
                                    env=dict(env, SLURM_RESTART_COUNT="1"), text=True, capture_output=True)
            self.assertEqual(result.returncode, 23, result.stderr)
            self.assertEqual(len(list(run_root.glob("attempt-*"))), 2)
            self.assertTrue((first_attempt / "preserve.txt").is_file())
            self.assertFalse((run_root / "latest-success.txt").exists())
            executable = bin_dir / "singularity"
            executable.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$FAKE_EXEC_ARGS"\nexit 0\n')
            args_file = root / "exec-args.txt"
            result = subprocess.run(["bash", str(ROOT / "hpc/cloudburst_pilot.sbatch")],
                                    env=dict(env, SLURM_RESTART_COUNT="2", FAKE_EXEC_ARGS=str(args_file)),
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            pointer = Path((run_root / "latest-success.txt").read_text().strip())
            self.assertEqual(pointer.parent.name.split("-")[1], "2")
            self.assertTrue((first_attempt / "preserve.txt").exists())
            self.assertEqual(len(list(run_root.glob("attempt-*"))), 3)
            self.assertFalse(list(pointer.parent.glob(".runtime-*")))
            args = args_file.read_text().splitlines()
            self.assertIn("--nv", args)
            self.assertIn("--cleanenv", args)
            self.assertEqual(args[args.index("--pwd") + 1], str(root))
            self.assertIn("bash", args)
            self.assertIn("hpc/run_worker.sh", args)
            # Both thin software batch files execute the same body within their
            # existing allocation, with no NVIDIA passthrough or nested sbatch.
            (root / "hpc/cloudburst_pilot.sbatch").write_text((ROOT / "hpc/cloudburst_pilot.sbatch").read_text())
            for offset, name in enumerate(["cloudburst_software.sbatch", "cloudburst_a100_software.sbatch"], 124):
                result = subprocess.run(["bash", str(ROOT / "hpc" / name)],
                                        env=dict(env, SLURM_JOB_ID=str(offset), FAKE_EXEC_ARGS=str(args_file)),
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                args = args_file.read_text().splitlines()
                self.assertNotIn("--nv", args)
                self.assertEqual(args[-1], "software")
                self.assertIn("Rendering mode: software", result.stdout)
                self.assertTrue((root / f"runs/cloudburst-{offset}/latest-success.txt").is_file())


class DisplayRunnerTests(unittest.TestCase):
    def test_backend_selection_and_render_failure_prevent_acceptance(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "bin").mkdir()
            (root / "hpc").mkdir()
            (root / "diagnostics").mkdir()
            (root / "hpc/check_vulkan.py").write_text((ROOT / "hpc/check_vulkan.py").read_text())
            vulkaninfo = root / "bin/vulkaninfo"
            vulkaninfo.write_text('#!/bin/bash\ncat "$VULKAN_SUMMARY"\n')
            vulkaninfo.chmod(0o700)
            python = root / "bin/python3"
            python.write_text(f'#!{sys.executable}\n'
                              'import json, os, sys\n'
                              'with open(os.environ["CALL_LOG"], "a") as f: f.write(json.dumps(sys.argv[1:]) + "\\n")\n'
                              'if sys.argv[1] == "hpc/check_vulkan.py": os.execv(sys.executable, [sys.executable] + sys.argv[1:])\n'
                              'if sys.argv[1] == "generate_unity.py": sys.exit(int(os.environ.get("RENDER_EXIT", "0")))\n')
            python.chmod(0o700)
            summary = root / "summary.txt"
            log = root / "calls.jsonl"
            env = dict(os.environ, PATH=str(root / "bin") + os.pathsep + os.environ["PATH"],
                       VULKAN_SUMMARY=str(summary), CALL_LOG=str(log))
            for mode, device in [("nvidia", "NVIDIA L4"), ("software", "llvmpipe")]:
                summary.write_text(vulkan_summary([device]))
                for exit_code in [0, 23]:
                    log.unlink(missing_ok=True)
                    result = subprocess.run(["bash", str(ROOT / "hpc/render_in_display.sh"),
                                             "player", "output", "diagnostics", mode], cwd=root,
                                            env=dict(env, RENDER_EXIT=str(exit_code)), text=True, capture_output=True)
                    self.assertEqual(result.returncode, exit_code, result.stderr)
                    calls = [json.loads(line) for line in log.read_text().splitlines()]
                    render = next(call for call in calls if call[0] == "generate_unity.py")
                    self.assertEqual("--require-hardware-gpu" in render, mode == "nvidia")
                    if mode == "software":
                        self.assertEqual(render[render.index("--graphics-device-index") + 1], "0")
                    self.assertEqual(any(call[0] == "hpc/check_pilot.py" for call in calls), exit_code == 0)
                    if exit_code == 0:
                        self.assertEqual(calls[-1][-2:], ["--mode", mode])
            # A failed backend preflight must prevent Unity from starting.
            log.unlink()
            summary.write_text(vulkan_summary(["llvmpipe"]))
            result = subprocess.run(["bash", str(ROOT / "hpc/render_in_display.sh"),
                                     "player", "output", "diagnostics", "nvidia"], cwd=root,
                                    env=env, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("generate_unity.py", log.read_text())


class CloudBurstConfigurationTests(unittest.TestCase):
    def test_software_partition_requests(self) -> None:
        for name, partition, gpu in [("cloudburst_software.sbatch", "n2c48m24", False),
                                     ("cloudburst_a100_software.sbatch", "c12m85-a100-1", True)]:
            script = (ROOT / "hpc" / name).read_text()
            self.assertIn("#SBATCH --partition=" + partition, script)
            self.assertEqual("#SBATCH --gres=gpu:1" in script, gpu)
            self.assertIn("#SBATCH --account=csci_ga_2271-2026fa", script)
            self.assertIn("exec bash hpc/cloudburst_pilot.sbatch software", script)

    def test_offline_setup_refuses_missing_or_corrupted_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "hpc").mkdir()
            for name in ["common.sh", "check_runtime.sh"]:
                (root / "hpc" / name).write_text((ROOT / "hpc" / name).read_text())
            bin_dir = root / "bin"
            bin_dir.mkdir()
            runtime = bin_dir / "singularity"
            runtime.write_text('#!/bin/bash\n[[ "$1" == --version ]] && { echo singularity-ce; exit; }\n'
                               'touch "$RUNTIME_CALLED"\nexit 99\n')
            runtime.chmod(0o700)
            called = root / "runtime-called"
            env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
                       SLURM_SUBMIT_DIR=str(root), SLURM_JOB_ID="460", RUNTIME_CALLED=str(called))
            command = ["bash", str(ROOT / "hpc/build_runtime.sbatch")]
            result = subprocess.run(command, env=env, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("No prebuilt", result.stderr)
            offline_setup_inputs(root)
            archive = root / "containers/unity-runtime.docker.tar"
            archive.write_bytes(b"altered")
            result = subprocess.run(command, env=env, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            archive.with_suffix(".tar.sha256").unlink()
            result = subprocess.run(command, env=env, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Missing checksum", result.stderr)
            image = root / "containers/unity-runtime.sif"
            image.write_bytes(b"unverified")
            result = subprocess.run(command, env=env, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            image.with_suffix(".sif.sha256").write_text(f'{"0" * 64}  {image.name}\n')
            result = subprocess.run(command, env=env, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(called.exists())
            self.assertNotIn("RUNTIME_READY", result.stdout)

    def test_job_directives_match_supplied_course_guide(self) -> None:
        gpu = (ROOT / "hpc/cloudburst_pilot.sbatch").read_text()
        setup = (ROOT / "hpc/build_runtime.sbatch").read_text()
        for script in [gpu, setup]:
            self.assertIn("#SBATCH --account=csci_ga_2271-2026fa", script)
            self.assertIn("#SBATCH --requeue", script)
            self.assertIn("#SBATCH --open-mode=append", script)
        self.assertIn("#SBATCH --partition=g2-standard-12", gpu)
        self.assertIn("#SBATCH --gres=gpu:1", gpu)
        self.assertNotIn("--constraint", gpu)
        self.assertIn("#SBATCH --partition=n2c48m24", setup)
        self.assertNotIn("#SBATCH --gres", setup)

    def test_runtime_autodetection_and_explicit_override(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            bin_dir = Path(temp)
            for name in ["singularity", "apptainer"]:
                executable = bin_dir / name
                executable.write_text("#!/bin/bash\nexit 0\n")
                executable.chmod(0o700)
            command = ['bash', '-c', 'source "$1"; select_container_runtime', 'test', str(ROOT / 'hpc/common.sh')]
            env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"])
            env.pop("HPC_CONTAINER_RUNTIME", None)
            result = subprocess.run(command, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0)
            self.assertEqual(Path(result.stdout.strip()).name, "singularity")
            result = subprocess.run(command, env=dict(env, HPC_CONTAINER_RUNTIME="apptainer"), text=True, capture_output=True)
            self.assertEqual(Path(result.stdout.strip()).name, "apptainer")

    def test_partial_image_is_not_published_after_a_failed_build(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "hpc").mkdir()
            (root / "hpc/common.sh").write_text((ROOT / "hpc/common.sh").read_text())
            (root / "hpc/runtime.def").touch()
            (root / "hpc/proot.sh").write_text((ROOT / "hpc/proot.sh").read_text())
            offline_setup_inputs(root)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            fake_proot(bin_dir)
            executable = bin_dir / "singularity"
            executable.write_text('#!/bin/bash\n[[ "$1" == --version ]] && { echo "singularity-ce version 4.5.0"; exit 0; }\n'
                                  'for arg in "$@"; do if [[ "$arg" == *.sif ]]; then touch "$arg"; break; fi; done\nexit 17\n')
            executable.chmod(0o700)
            env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
                       SLURM_SUBMIT_DIR=str(root), SLURM_JOB_ID="456", SLURM_TMPDIR=str(root))
            result = subprocess.run(["bash", str(ROOT / "hpc/build_runtime.sbatch")], env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 17, result.stderr)
            self.assertFalse((root / "containers/unity-runtime.sif").exists())
            self.assertFalse(list((root / "containers").glob(".build-*")))
            self.assertNotIn("RUNTIME_READY", result.stdout)

    def test_successful_image_is_published_and_reused(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "hpc").mkdir()
            (root / "hpc/common.sh").write_text((ROOT / "hpc/common.sh").read_text())
            (root / "hpc/runtime.def").touch()
            (root / "hpc/proot.sh").write_text((ROOT / "hpc/proot.sh").read_text())
            offline_setup_inputs(root)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            fake_proot(bin_dir)
            executable = bin_dir / "singularity"
            executable.write_text('#!/bin/bash\n'
                'printf "%s\\n" "$*" >> "$FAKE_CONTAINER_LOG"\n'
                '[[ "$1" == --version ]] && { echo "singularity-ce version 4.5.0"; exit 0; }\n'
                '[[ "${SINGULARITY_FAKEROOT:-0}" == 0 && "${APPTAINER_FAKEROOT:-0}" == 0 ]] || exit 18\n'
                '[[ -z "${SINGULARITY_BINDPATH:-}${SINGULARITY_BIND:-}${APPTAINER_BINDPATH:-}${APPTAINER_BIND:-}" ]] || exit 19\n'
                'for arg in "$@"; do if [[ "$arg" == --mksquashfs-args || "$arg" == --fakeroot ]]; then echo "unsupported option or missing mapping: $arg" >&2; exit 1; fi; done\n'
                'if [[ "$1" == build ]]; then\n'
                '  for arg in "$@"; do if [[ "$arg" == *.sif ]]; then echo verified-image > "$arg"; break; fi; done\n'
                'else\n'
                '  for arg in "$@"; do if [[ "$arg" == *.sif ]]; then test -s "$arg"; exit; fi; done\n'
                '  exit 99\n'
                'fi\n')
            executable.chmod(0o700)
            log = root / "container-commands.txt"
            env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
                       SLURM_SUBMIT_DIR=str(root), SLURM_JOB_ID="457", SLURM_TMPDIR=str(root),
                       FAKE_CONTAINER_LOG=str(log), SINGULARITY_FAKEROOT="1", APPTAINER_FAKEROOT="1",
                       SINGULARITY_BINDPATH="/scratch,/share/apps,/mnt", SINGULARITY_BIND="/unrelated",
                       APPTAINER_BINDPATH="/unrelated", APPTAINER_BIND="/unrelated")
            command = ["bash", str(ROOT / "hpc/build_runtime.sbatch")]
            for _ in range(2):
                result = subprocess.run(command, env=env, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((root / "containers/unity-runtime.sif").read_text(), "verified-image\n")
            self.assertEqual(sum(line.startswith("build ") for line in log.read_text().splitlines()), 1)
            self.assertNotIn("--fakeroot", log.read_text())
            self.assertIn("docker-archive://", log.read_text())
            self.assertNotIn("hpc/runtime.def", log.read_text())
            self.assertTrue((root / "containers/unity-runtime.sif.sha256").is_file())
            self.assertFalse(list((root / "containers").glob(".build-*")))
            self.assertIn("RUNTIME_READY", result.stdout)

    def test_container_recipe_stops_on_failed_dependency_test(self) -> None:
        test_script = (ROOT / "hpc/check_runtime.sh").read_text()
        with tempfile.TemporaryDirectory() as temp:
            bin_dir = Path(temp)
            for name, code in {"python3": "exit 31", "ffmpeg": "echo libx264", "ffprobe": "exit 0",
                               "xvfb-run": "exit 0", "vulkaninfo": "exit 0"}.items():
                executable = bin_dir / name
                executable.write_text("#!/bin/sh\n" + code + "\n")
                executable.chmod(0o700)
            result = subprocess.run(["sh", "-c", test_script],
                                    env=dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"]),
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 31)

    def test_built_image_is_not_published_if_its_validation_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "hpc").mkdir()
            for name in ["common.sh", "proot.sh", "runtime.def"]:
                (root / "hpc" / name).write_text((ROOT / "hpc" / name).read_text())
            offline_setup_inputs(root)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            fake_proot(bin_dir)
            executable = bin_dir / "singularity"
            executable.write_text('#!/bin/bash\n'
                'case "$1" in\n'
                ' --version) echo "singularity-ce version 4.5.0" ;;\n'
                ' build) echo unverified-image > "$2" ;;\n'
                ' exec) exit 29 ;;\n'
                ' *) exit 99 ;;\n'
                'esac\n')
            executable.chmod(0o700)
            env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
                       SLURM_SUBMIT_DIR=str(root), SLURM_JOB_ID="458")
            result = subprocess.run(["bash", str(ROOT / "hpc/build_runtime.sbatch")], env=env,
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 29, result.stderr)
            self.assertFalse((root / "containers/unity-runtime.sif").exists())
            self.assertFalse(list((root / "containers").glob(".build-*")))
            self.assertNotIn("RUNTIME_READY", result.stdout)

    def test_torch_execution_is_rejected(self) -> None:
        result = subprocess.run(['bash', '-c', 'source "$1"; reject_torch_compute', 'test', str(ROOT / 'hpc/common.sh')],
                                env=dict(os.environ, SLURM_CLUSTER_NAME="torch"), text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Cloud Bursting", result.stderr)


class ProotBootstrapTests(unittest.TestCase):
    """Exercise real hashing and shell control flow, with download/execution test doubles."""
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="proot test ")
        self.root = Path(self.temp.name)
        self.bin_dir = self.root / "bin"
        self.bin_dir.mkdir()
        self.tools_dir = self.root / "tools"
        payload = self.root / "download-payload"
        payload.write_text('#!/bin/bash\necho "proot version 5.5.0"\ntouch "$EXECUTED_PROOT"\n')
        expected = hashlib.sha256(payload.read_bytes()).hexdigest()
        self.helper = self.root / "proot.sh"
        # Substitute only the expected fixture hash in this temporary copy.
        # The production helper always pins the publisher's official binary hash.
        self.helper.write_text((ROOT / "hpc/proot.sh").read_text().replace(
            "db185300a9daabbce86aca7632d8c7fdc4249f6f153171954013b70c5f491ec0", expected))
        scripts = {
            "uname": 'if [[ "$1" == -s ]]; then echo Linux; else echo x86_64; fi',
            "curl": 'echo download >> "$DOWNLOAD_LOG"\n'
                    '[[ "${MOCK_CURL_EXIT:-0}" == 0 ]] || exit "$MOCK_CURL_EXIT"\n'
                    'while [[ $# -gt 0 ]]; do\n'
                    ' if [[ "$1" == --output ]]; then cp "$PROOT_PAYLOAD" "$2"; exit; fi\n'
                    ' shift\ndone\nexit 99',
        }
        import shutil
        if not shutil.which("sha256sum"):
            scripts["sha256sum"] = 'exec shasum -a 256 "$@"'
        for name, code in scripts.items():
            executable = self.bin_dir / name
            executable.write_text("#!/bin/bash\n" + code + "\n")
            executable.chmod(0o700)
        self.env = dict(os.environ, PATH=str(self.bin_dir) + os.pathsep + os.environ["PATH"],
                        PROOT_PAYLOAD=str(payload), DOWNLOAD_LOG=str(self.root / "downloads.txt"),
                        EXECUTED_PROOT=str(self.root / "executed.txt"))

    def tearDown(self) -> None:
        self.temp.cleanup()

    def run_prepare(self, **overrides: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(['bash', '-c', 'set -euo pipefail; source "$1"; prepare_proot "$2"',
                               'test', str(self.helper), str(self.tools_dir)],
                              env=dict(self.env, **overrides), text=True, capture_output=True)

    def test_verified_download_is_reused(self) -> None:
        for _ in range(2):
            result = self.run_prepare()
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / "downloads.txt").read_text().splitlines(), ["download"])
        self.assertTrue((self.tools_dir / "proot").is_file())
        self.assertTrue((self.root / "executed.txt").is_file())
        self.assertFalse(list(self.tools_dir.glob(".proot-download.*")))

    def test_checksum_mismatch_is_not_executed_or_published(self) -> None:
        payload = Path(self.env["PROOT_PAYLOAD"])
        payload.write_text(payload.read_text() + "# altered download\n")
        result = self.run_prepare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("checksum mismatch", result.stderr)
        self.assertFalse((self.tools_dir / "proot").exists())
        self.assertFalse((self.root / "executed.txt").exists())
        self.assertFalse(list(self.tools_dir.glob(".proot-download.*")))

    def test_download_failure_is_not_published(self) -> None:
        result = self.run_prepare(MOCK_CURL_EXIT="22")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.tools_dir / "proot").exists())
        self.assertFalse((self.root / "executed.txt").exists())
        self.assertFalse(list(self.tools_dir.glob(".proot-download.*")))


class AptSourceTests(unittest.TestCase):
    def test_private_image_sources_are_replaced_with_signed_jammy_only(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "etc/apt/sources.list.d").mkdir(parents=True)
            (root / "etc/os-release").write_text('ID=ubuntu\nVERSION_ID="22.04"\n')
            (root / "usr/share/keyrings").mkdir(parents=True)
            (root / "usr/share/keyrings/ubuntu-archive-keyring.gpg").touch()
            (root / "etc/apt/sources.list").write_text("deb http://example.invalid xenial-security main\n")
            ppa = root / "etc/apt/sources.list.d/broken-ppa.list"
            ppa.write_text("broken ppa\n")
            deb822 = root / "etc/apt/sources.list.d/old.sources"
            deb822.write_text("old source\n")
            result = subprocess.run(["sh", str(ROOT / "hpc/configure_apt.sh"), str(root)],
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            sources = (root / "etc/apt/sources.list").read_text()
            self.assertEqual(len(sources.splitlines()), 3)
            self.assertNotIn("xenial", sources)
            self.assertTrue(all("signed-by=" in line and "jammy" in line for line in sources.splitlines()))
            self.assertFalse(ppa.exists())
            self.assertFalse(deb822.exists())

    def test_wrong_os_stops_before_modifying_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "etc/apt").mkdir(parents=True)
            (root / "etc/os-release").write_text('ID=ubuntu\nVERSION_ID="24.04"\n')
            sources = root / "etc/apt/sources.list"
            sources.write_text("preserve me\n")
            result = subprocess.run(["sh", str(ROOT / "hpc/configure_apt.sh"), str(root)],
                                    text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(sources.read_text(), "preserve me\n")


if __name__ == "__main__":
    unittest.main()
