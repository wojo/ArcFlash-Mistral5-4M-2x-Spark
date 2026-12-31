"""Tests for --derisk, arcflash/download.sh, and AF_WEIGHT_OVERLAY / --weight-overlay."""
import hashlib
import os
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(ROOT, "lib"))
sys.path.insert(0, HERE)
import af_config as C  # noqa: E402
from lab import KNOBS, WORKER, Lab, write  # noqa: E402

PRESETS = os.path.join(ROOT, "presets")
REG = C.parse_registry(KNOBS)
PAIR = {"AF_WORKER": WORKER, "AF_MODEL_DIR": "/home/u/models/NemoChonk-Flash-422B-FITQ2"}
LINKS = {"master_addr": "192.0.2.1", "ranks": [{"hcas": "a0,a1", "gid": 3, "ifname": "e0"}, {"hcas": "b0,b1", "gid": 2, "ifname": "e9"}]}
DOWNLOAD = os.path.join(ROOT, "download.sh")


def plan(cli=None, env=None, local=None, reg=REG, pair=True, **kw):
    return C.resolve(cli or {}, env or {}, {**(PAIR if pair else {}), **(local or {})}, reg, kw.pop("presets", PRESETS), home="/home/u", root="/repo", **kw)


def make_exec(path, text):
    write(path, text)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class DownloadScript(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="af-dl-test-")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.home = os.path.join(self.tmp, "home")
        self.bin = os.path.join(self.tmp, "bin")
        os.makedirs(self.home)
        os.makedirs(self.bin)

    def run_dl(self, *args, env=None, with_hf=True):
        if with_hf and not os.path.exists(os.path.join(self.bin, "hf")):
            make_exec(os.path.join(self.bin, "hf"), "#!/bin/sh\nexit 0\n")
        base_env = {
            "PATH": f"{self.bin}:/usr/bin:/bin:/usr/local/bin",
            "HOME": self.home,
            "ARCFLASH_NO_LOCAL": "1",
        }
        if env:
            base_env.update(env)
        return subprocess.run(["bash", DOWNLOAD, *args], env=base_env, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def test_is_executable(self):
        self.assertTrue(os.access(DOWNLOAD, os.X_OK), "arcflash/download.sh must be executable")

    def test_default_preview_dry_run(self):
        r = self.run_dl("--dry-run")
        self.assertEqual(r.returncode, 0, r.stdout)
        want_dir = f"{self.home}/models/hf/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw"
        self.assertIn("Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw", r.stdout)
        self.assertIn(f"HF_HUB_DISABLE_XET=1 {self.bin}/hf download Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw --local-dir {want_dir}", r.stdout)
        self.assertIn("fitq_manifest.json.sha256", r.stdout)
        self.assertIn(f"tools/af_pca.py --model-dir {want_dir} --out {want_dir}/nc_pca256.bin --rank 256", r.stdout)
        self.assertNotIn("rsync", r.stdout)
        self.assertFalse(os.path.exists(want_dir), "--dry-run must not create directories")

    def test_derisk_dry_run(self):
        r = self.run_dl("--derisk", "--dry-run")
        self.assertEqual(r.returncode, 0, r.stdout)
        want_dir = f"{self.home}/models/hf/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw"
        self.assertIn("Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw", r.stdout)
        self.assertIn(f"HF_HUB_DISABLE_XET=1 {self.bin}/hf download Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw --local-dir {want_dir}", r.stdout)
        self.assertIn(f"tools/af_pca.py --model-dir {want_dir} --out {want_dir}/nc_pca256.bin --rank 256", r.stdout)
        self.assertFalse(os.path.exists(want_dir))

    def test_custom_dir_skip_pca_and_existing_pca(self):
        custom = os.path.join(self.tmp, "my-derisk")
        r = self.run_dl("--derisk", "--dir", custom, "--skip-pca", "--dry-run")
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn(f"--local-dir {custom}", r.stdout)
        self.assertNotIn("tools/af_pca.py", r.stdout)
        self.assertIn("skipping nc_pca256.bin", r.stdout)

        os.makedirs(custom)
        write(os.path.join(custom, "nc_pca256.bin"), "pca")
        r2 = self.run_dl("--derisk", "--dir", custom, "--dry-run")
        self.assertEqual(r2.returncode, 0, r2.stdout)
        self.assertNotIn("tools/af_pca.py", r2.stdout)
        self.assertIn("nc_pca256.bin already present", r2.stdout)

    def test_sync_worker_flag_and_local_sh(self):
        want_rel = "models/hf/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw"
        want_dir = f"{self.home}/{want_rel}"
        r = self.run_dl("--derisk", "--sync-worker", "--worker", "user@spark-2", "--dry-run")
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("ssh -o BatchMode=yes", r.stdout)
        self.assertIn(f"user@spark-2:{want_rel}/", r.stdout)
        self.assertIn(f"rsync -a -e", r.stdout)
        self.assertIn(f"{want_dir}/", r.stdout)

        local_sh = os.path.join(self.tmp, "local.sh")
        write(local_sh, "AF_WORKER=robert@gx10-b\nAF_WORKER_WEIGHTS=local\n")
        r2 = self.run_dl("--derisk", "--dry-run", env={"ARCFLASH_NO_LOCAL": "0", "ARCFLASH_LOCAL_FILE": local_sh})
        self.assertEqual(r2.returncode, 0, r2.stdout)
        self.assertIn(f"robert@gx10-b:{want_rel}/", r2.stdout)

        r3 = self.run_dl("--derisk", "--no-sync-worker", "--dry-run", env={"ARCFLASH_NO_LOCAL": "0", "ARCFLASH_LOCAL_FILE": local_sh})
        self.assertEqual(r3.returncode, 0, r3.stdout)
        self.assertNotIn("rsync", r3.stdout)

        r4 = self.run_dl("--derisk", "--sync-worker", "--dry-run")
        self.assertNotEqual(r4.returncode, 0)
        self.assertIn("needs AF_WORKER", r4.stdout)

    def test_memory_cap_when_container_running(self):
        make_exec(os.path.join(self.bin, "docker"), "#!/bin/sh\necho true\n")
        make_exec(os.path.join(self.bin, "systemd-run"), "#!/bin/sh\nexit 0\n")
        make_exec(os.path.join(self.bin, "systemctl"), "#!/bin/sh\necho running\n")
        r = self.run_dl("--derisk", "--dry-run")
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("systemd-run --user --scope -p MemoryMax=1500M env HF_HUB_DISABLE_XET=1", r.stdout)

        os.unlink(os.path.join(self.bin, "systemd-run"))
        r2 = self.run_dl("--derisk", "--dry-run")
        self.assertEqual(r2.returncode, 0, r2.stdout)
        self.assertIn("WARN: container arcflash-m5 is running and systemd-run --user is unavailable", r2.stdout)
        self.assertIn("env HF_HUB_DISABLE_XET=1", r2.stdout)

        make_exec(os.path.join(self.bin, "docker"), "#!/bin/sh\necho false\n")
        r3 = self.run_dl("--derisk", "--dry-run")
        self.assertEqual(r3.returncode, 0, r3.stdout)
        self.assertNotIn("MemoryMax=1500M", r3.stdout)

    def test_downloader_fallback_detection(self):
        make_exec(os.path.join(self.bin, "huggingface-cli"), "#!/bin/sh\nexit 0\n")
        r = self.run_dl("--derisk", "--dry-run", with_hf=False)
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn(f"HF_HUB_DISABLE_XET=1 {self.bin}/huggingface-cli download Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw", r.stdout)

    def test_live_manifest_and_pca_execution(self):
        dest = os.path.join(self.tmp, "live-derisk")
        pca_log = os.path.join(self.tmp, "pca.log")
        manifest_body = b'{"version": 2}\n'
        good_sha = hashlib.sha256(manifest_body).hexdigest()
        make_exec(os.path.join(self.bin, "hf"), f"""#!/bin/sh
dest=""
while [ $# -gt 0 ]; do
  if [ "$1" = "--local-dir" ]; then dest="$2"; shift; fi
  shift
done
mkdir -p "$dest"
printf '%s\\n' '{{"version": 2}}' > "$dest/fitq_manifest.json"
printf '%s  fitq_manifest.json\\n' '{good_sha}' > "$dest/fitq_manifest.json.sha256"
""")
        fake_py = os.path.join(self.bin, "fake-python")
        make_exec(fake_py, f"""#!/bin/sh
printf '%s\\n' "$@" > "{pca_log}"
out=""
while [ $# -gt 0 ]; do
  if [ "$1" = "--out" ]; then out="$2"; shift; fi
  shift
done
printf 'NCPCA001' > "$out"
""")
        r = self.run_dl("--derisk", "--dir", dest, env={"AF_PYTHON": fake_py})
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertTrue(os.path.isfile(os.path.join(dest, "nc_pca256.bin")))
        with open(pca_log, encoding="utf-8") as f:
            logged = f.read().splitlines()
        self.assertIn("--model-dir", logged)
        self.assertIn(dest, logged)
        self.assertIn(os.path.join(dest, "nc_pca256.bin"), logged)

        # Corrupted manifest fails verification cleanly
        write(os.path.join(dest, "fitq_manifest.json"), "corrupted\n")
        make_exec(os.path.join(self.bin, "hf"), "#!/bin/sh\nexit 0\n")
        r_bad = self.run_dl("--derisk", "--dir", dest, env={"AF_PYTHON": fake_py})
        self.assertNotEqual(r_bad.returncode, 0)
        self.assertIn("fitq_manifest.json.sha256 verification failed", r_bad.stdout)


class DeriskConfig(unittest.TestCase):
    def test_default_is_unchanged(self):
        p = plan()
        self.assertEqual(p["errors"], [])
        self.assertEqual(p["settings"]["AF_DERISK"]["value"], "0")
        self.assertEqual(p["settings"]["AF_MODEL_DIR"]["value"], PAIR["AF_MODEL_DIR"])
        self.assertEqual(p["settings"]["AF_MODEL_NAME"]["value"], "NemoChonk-Flash-422B-FITQ2-3.5bpw")
        args = C.engine_args(p, "nc_pca256.bin", "192.0.2.1")
        self.assertNotIn("--weight-overlay", args)

    def test_cli_derisk_overrides_local_preview_dir_and_worker_dir(self):
        p = plan(cli={"AF_DERISK": "1"}, local={"AF_WORKER_MODEL_DIR": "/home/u/models/NemoChonk-Flash-422B-FITQ2"})
        self.assertEqual(p["errors"], [])
        want_dir = "/home/u/models/hf/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw"
        self.assertEqual(p["settings"]["AF_MODEL_DIR"]["value"], want_dir)
        self.assertEqual(p["settings"]["AF_WORKER_MODEL_DIR"]["value"], want_dir)
        self.assertEqual(p["settings"]["AF_MODEL_NAME"]["value"], "NemoChonk-Flash-422B-Derisked-FITQ2-3.5bpw")
        self.assertTrue(any("AF_MODEL_DIR=/home/u/models/NemoChonk-Flash-422B-FITQ2 from local is overridden" in n for n in p["notes"]), p["notes"])

    def test_cli_derisk_respects_explicit_cli_overrides(self):
        p = plan(cli={"AF_DERISK": "1", "AF_MODEL_DIR": "/data/my-derisk", "AF_MODEL_NAME": "custom-derisk"})
        self.assertEqual(p["errors"], [])
        self.assertEqual(p["settings"]["AF_MODEL_DIR"]["value"], "/data/my-derisk")
        self.assertEqual(p["settings"]["AF_WORKER_MODEL_DIR"]["value"], "/data/my-derisk")
        self.assertEqual(p["settings"]["AF_MODEL_NAME"]["value"], "custom-derisk")

    def test_env_derisk_overrides_local(self):
        p = plan(env={"AF_DERISK": "1"}, local={"AF_MODEL_DIR": "/models/preview", "AF_WORKER_MODEL_DIR": "/models/preview-r1"})
        self.assertEqual(p["errors"], [])
        want_dir = "/home/u/models/hf/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw"
        self.assertEqual(p["settings"]["AF_MODEL_DIR"]["value"], want_dir)
        self.assertEqual(p["settings"]["AF_WORKER_MODEL_DIR"]["value"], want_dir)
        self.assertEqual(p["settings"]["AF_MODEL_NAME"]["value"], "NemoChonk-Flash-422B-Derisked-FITQ2-3.5bpw")

    def test_local_derisk_overrides_preview_and_keeps_custom(self):
        want_dir = "/home/u/models/hf/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw"
        p_preview = plan(local={"AF_DERISK": "1", "AF_MODEL_DIR": "/home/u/models/NemoChonk-Flash-422B-FITQ2"})
        self.assertEqual((p_preview["errors"], p_preview["settings"]["AF_MODEL_DIR"]["value"]), ([], want_dir))

        p_empty = plan(pair=False, local={"AF_WORKER": WORKER, "AF_DERISK": "1"})
        self.assertEqual((p_empty["errors"], p_empty["settings"]["AF_MODEL_DIR"]["value"]), ([], want_dir))

        p_custom = plan(local={"AF_DERISK": "1", "AF_MODEL_DIR": "/data/custom-derisk"})
        self.assertEqual((p_custom["errors"], p_custom["settings"]["AF_MODEL_DIR"]["value"]), ([], "/data/custom-derisk"))
        self.assertEqual(p_custom["settings"]["AF_MODEL_NAME"]["value"], "NemoChonk-Flash-422B-Derisked-FITQ2-3.5bpw")


class WeightOverlay(unittest.TestCase):
    def test_config_validation_tilde_and_engine_args(self):
        p_bad = plan(cli={"AF_WEIGHT_OVERLAY": "relative/overlay.safetensors"})
        self.assertTrue(any("AF_WEIGHT_OVERLAY='relative/overlay.safetensors' must be an absolute path" in e for e in p_bad["errors"]))

        p_tilde = plan(cli={"AF_WEIGHT_OVERLAY": "~/overlays/patch.safetensors"})
        self.assertEqual(p_tilde["errors"], [])
        self.assertEqual(p_tilde["settings"]["AF_WEIGHT_OVERLAY"]["value"], "/home/u/overlays/patch.safetensors")
        args = C.engine_args(p_tilde, "nc_pca256.bin", "192.0.2.1")
        i = args.index("--weight-overlay")
        self.assertEqual(args[i + 1], "/overlay")

    def test_cmd_sh_mount_rules_and_nodes_probe(self):
        with tempfile.TemporaryDirectory(prefix="af-ov-") as d:
            ov_file = os.path.join(d, "custom.safetensors")
            ov_dir = os.path.join(d, "ovdir")
            empty_file = os.path.join(d, "empty.safetensors")
            empty_dir = os.path.join(d, "emptydir")
            os.makedirs(ov_dir)
            os.makedirs(empty_dir)
            write(ov_file, "weights")
            write(os.path.join(ov_dir, "overlay.safetensors"), "weights")
            write(empty_file, "")

            nodes = os.path.join(ROOT, "lib", "nodes.sh")
            probe_script = f"""
af_dir="{ROOT}"
source "{nodes}"
for p in "$@"; do
  printf '%s\\n' "$(af_overlay_probe "$p")"
done
"""
            r = subprocess.run(["bash", "-c", probe_script, "_", ov_file, ov_dir, empty_file, empty_dir, os.path.join(d, "nope")],
                               capture_output=True, text=True, check=True)
            self.assertEqual(r.stdout.splitlines(), ["file", "dir 1", "empty_file", "empty_dir", "missing"])

            # Verify cmd.sh mounts a file at /overlay/overlay.safetensors:ro and a dir at /overlay:ro
            with open(os.path.join(ROOT, "lib", "cmd.sh"), encoding="utf-8") as f:
                cmd_text = f.read()
            self.assertIn('ov_target="/overlay/overlay.safetensors"', cmd_text)
            self.assertIn('overlay0=(-v "$AF_WEIGHT_OVERLAY:$ov_target:ro")', cmd_text)
            self.assertIn('overlay1=(-v "$(af_worker_path "$AF_WEIGHT_OVERLAY"):$ov_target:ro")', cmd_text)

            # Verify --help on download.sh documents all new flags
            r_help = subprocess.run(["bash", DOWNLOAD, "--help"], capture_output=True, text=True, check=True)
            for flag in ("--derisk", "--dir", "--skip-pca", "--sync-worker", "--dry-run"):
                self.assertIn(flag, r_help.stdout)

    def test_ablit_host_dir_and_env(self):
        real_reg = C.load_registry(os.path.join(REPO, "include/af_knobs.def"))
        p_bad = plan(cli={"AF_ABLIT_HOST_DIR": "relative/ablit"}, reg=real_reg)
        self.assertTrue(any("AF_ABLIT_HOST_DIR='relative/ablit' must be an absolute path" in e for e in p_bad["errors"]))

        p_dir = plan(cli={"AF_ABLIT_HOST_DIR": "~/ablit-sidecar"}, reg=real_reg)
        self.assertEqual(p_dir["errors"], [])
        self.assertEqual(p_dir["settings"]["AF_ABLIT_HOST_DIR"]["value"], "/home/u/ablit-sidecar")
        self.assertEqual(p_dir["knobs"]["AF_ABLIT_SIDECAR"]["value"], "/ablit")
        self.assertTrue(any("AF_ABLIT_SIDECAR=/ablit (DECODE_NUM)" in x for x in p_dir["can_change"]))

        p_file = plan(cli={"AF_ABLIT_HOST_DIR": "/data/model-ablit-r1.safetensors"}, reg=real_reg)
        self.assertEqual(p_file["errors"], [])
        self.assertEqual(p_file["knobs"]["AF_ABLIT_SIDECAR"]["value"], "/ablit/model-ablit-r1.safetensors")


@unittest.skipUnless(sys.platform == "linux" and shutil.which("flock"), "runs in the dev container")
class DeriskLauncher(unittest.TestCase):
    def setUp(self):
        self.lab = Lab()
        self.addCleanup(self.lab.close)

    def shown(self):
        out = {}
        for key, head in (("r1", "[rank 1 on"), ("r0", "[rank 0 on"), ("http", "[http on")):
            i = self.lab.out.index(head)
            out[key] = shlex.split(self.lab.out[i:].splitlines()[1])
        return out

    def test_derisk_missing_dir_and_pca_errors_then_dry_run_passes(self):
        lab = self.lab
        rc = lab.start("--derisk", "--check")
        self.assertEqual(rc, 1, lab.out)
        self.assertIn("./arcflash/download.sh --derisk", lab.out)
        self.assertIn("--derisk --download", lab.out)

        derisk_dir = f"{lab.state}/node0/home/models/hf/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw"
        lab.weights(derisk_dir, sidecar=False)
        rc = lab.start("--derisk", "--check")
        self.assertEqual(rc, 1, lab.out)
        self.assertIn("nc_pca256.bin is missing", lab.out)
        self.assertIn("./arcflash/download.sh --derisk", lab.out)

        write(f"{derisk_dir}/nc_pca256.bin", "pca")
        rc = lab.start("--derisk", "--dry-run")
        self.assertEqual(rc, 0, lab.out)
        cmds = self.shown()
        self.assertIn("NemoChonk-Flash-422B-Derisked-FITQ2-3.5bpw", cmds["http"])
        self.assertIn(f"{derisk_dir}:/model:ro", cmds["r0"])
        self.assertIn("--pca-sidecar", cmds["r0"])

    def test_weight_overlay_file_and_dir_mounts_and_preflight(self):
        lab = self.lab
        ov_file = f"{lab.dir}/patch.safetensors"
        write(ov_file, "overlay-bytes")
        rc = lab.start("--weight-overlay", ov_file, "--dry-run")
        self.assertEqual(rc, 0, lab.out)
        cmds = self.shown()
        self.assertIn(f"{ov_file}:/overlay/overlay.safetensors:ro", cmds["r0"])
        self.assertIn(f"{ov_file}:/overlay/overlay.safetensors:ro", cmds["r1"])
        self.assertIn("--weight-overlay", cmds["r0"])
        self.assertEqual(cmds["r0"][cmds["r0"].index("--weight-overlay") + 1], "/overlay")
        self.assertIn("--weight-overlay", cmds["r1"])

        ov_dir = f"{lab.dir}/ovdir"
        write(f"{ov_dir}/overlay.safetensors", "overlay-bytes")
        rc = lab.start("--weight-overlay", ov_dir, "--dry-run")
        self.assertEqual(rc, 0, lab.out)
        cmds = self.shown()
        self.assertIn(f"{ov_dir}:/overlay:ro", cmds["r0"])
        self.assertIn(f"{ov_dir}:/overlay:ro", cmds["r1"])

        # Missing overlay fails preflight cleanly
        rc = lab.start("--weight-overlay", f"{lab.dir}/missing.safetensors", "--check")
        self.assertEqual(rc, 1, lab.out)
        self.assertRegex(lab.out, r"FAIL +overlay +rank 0: .*does not exist")


if __name__ == "__main__":
    unittest.main()
