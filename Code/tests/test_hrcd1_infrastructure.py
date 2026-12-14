"""Disposable Git/tensor fixture checks. No GPU, dataset, training or submission."""

from contextlib import nullcontext, redirect_stdout
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import prepare_hrcd1_experiment as preparation
import run_hrcd1_experiment as runtime
import preflight_hrcd1 as preflight


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="hrcd1_fixture_")
        self.root = Path(self.temp.name)
        self.code = self.root / "Code"
        self.code.mkdir()
        self.git("init", "-q")
        (self.root / ".gitignore").write_text("Code/experiments/\nCode/runs/\nCode/slurm_logs/\n*.pt\ndatasets/\n")
        for relative in preparation.REQUIRED:
            path = self.code / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# fixture runtime\n")
        (self.code / "train.py").write_text("print('immutable original fixture')\n")
        (self.code / preparation.MODEL).write_bytes((CODE / preparation.MODEL).read_bytes())
        (self.code / "ultralytics/additional_tracked.py").write_text("# complete tracked tree\n")
        (self.code / "yolov8s-worldv2.pt").write_bytes(b"ignored fixture weights")
        self.git("add", ".")
        self.commit()

    def tearDown(self):
        self.temp.cleanup()

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.root), *args], stderr=subprocess.STDOUT).decode().strip()

    def commit(self):
        self.git("-c", "user.name=Disposable Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "Fixture only")

    def prepare(self, name="hrcd1_p2_detection"):
        with redirect_stdout(io.StringIO()):
            return preparation.prepare(name, self.code)

    def test_clean_complete_snapshot_provenance_hashes_and_commands(self):
        stream = io.StringIO()
        with redirect_stdout(stream):
            snapshot = preparation.prepare(code_dir=self.code)
        manifest = preparation.verify(snapshot)
        self.assertEqual(manifest["git_commit"], self.git("rev-parse", "HEAD"))
        self.assertEqual(manifest["git_branch"], self.git("branch", "--show-current"))
        self.assertEqual(manifest["recipe"], preparation.RECIPE)
        self.assertIn("ultralytics/additional_tracked.py", manifest["files"])
        self.assertNotIn("yolov8s-worldv2.pt", manifest["files"])
        self.assertIn(str(snapshot / "train_hrcd1_p2.slurm"), stream.getvalue())
        self.assertIn(preparation.digest(snapshot / "source_manifest.json"), stream.getvalue())
        self.assertTrue((self.code / "slurm_logs").is_dir())

    def test_dirty_and_missing_tracked_runtime_fail(self):
        path = self.code / "train.py"
        original = path.read_text()
        path.write_text("# dirty\n")
        with self.assertRaisesRegex(RuntimeError, "Dirty"):
            self.prepare()
        path.write_text(original)
        (self.code / "untracked.py").write_text("# untracked\n")
        with self.assertRaisesRegex(RuntimeError, "Dirty"):
            self.prepare()
        (self.code / "untracked.py").unlink()
        self.git("rm", "Code/ultralytics/utils/p2_transfer.py")
        self.commit()
        with self.assertRaisesRegex(RuntimeError, "tracked"):
            self.prepare()

    def test_no_snapshot_or_output_overwrite(self):
        self.prepare()
        with self.assertRaises(FileExistsError):
            self.prepare()
        for category in ("detect", "hrcd1_metadata", "hrcd1_validation"):
            name = "collision_" + category
            (self.code / "runs" / category / name).mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                self.prepare(name)
        with self.assertRaises(ValueError):
            self.prepare("../escape")

    def test_snapshot_runs_same_source_after_later_live_commit(self):
        snapshot = self.prepare()
        checksum = preparation.digest(snapshot / "source_manifest.json")
        (self.code / "train.py").write_text("print('changed live source')\n")
        self.git("add", ".")
        self.commit()
        manifest = preparation.verify(snapshot, checksum)
        self.assertNotEqual(manifest["git_commit"], self.git("rev-parse", "HEAD"))
        output = subprocess.check_output([sys.executable, str(snapshot / "train.py")]).decode().strip()
        self.assertEqual(output, "immutable original fixture")

    def test_source_manifest_and_inventory_tampering_fail(self):
        snapshot = self.prepare()
        source = snapshot / "train.py"
        original = source.read_bytes()
        source.chmod(0o644)
        source.write_text("# altered\n")
        with self.assertRaisesRegex(RuntimeError, "source changed"):
            preparation.verify(snapshot)
        source.write_bytes(original)
        extra = snapshot / "extra.txt"
        extra.write_text("extra")
        with self.assertRaisesRegex(RuntimeError, "inventory"):
            preparation.verify(snapshot)
        extra.unlink()
        manifest = snapshot / "source_manifest.json"
        manifest.chmod(0o644)
        manifest.write_text("{}")
        with self.assertRaisesRegex(RuntimeError, "SHA256"):
            preparation.verify(snapshot)

    def test_exact_arguments_and_p2_config_compatibility(self):
        import yaml
        train, val, best = runtime.commands(self.code / "experiments/hrcd1_p2_detection", self.code, "hrcd1_p2_detection")
        actual = dict(zip(train[3::2], train[4::2]))
        self.assertEqual(actual, {"--model": str(self.code / "experiments/hrcd1_p2_detection" / preparation.MODEL),
                                  "--weights": str(self.code / preparation.RECIPE["weights"]),
                                  "--data": str(self.code / "experiments/hrcd1_p2_detection/ultralytics/data/VisDrone.yaml"),
                                  "--epochs": "75", "--batch": "8", "--imgsz": "1280", "--device": "0",
                                  "--confounder": str(self.code / "experiments/hrcd1_p2_detection/confounder.txt"),
                                  "--name": "hrcd1_p2_detection"})
        self.assertEqual(dict(zip(val[3::2], val[4::2]))["--conf"], "0.20")
        self.assertEqual(dict(zip(val[3::2], val[4::2]))["--iou"], "0.50")
        self.assertEqual(best, self.code / "runs/detect/hrcd1_p2_detection/weights/best.pt")
        cfg = yaml.safe_load((self.code / preparation.MODEL).read_text())
        self.assertTrue(cfg["hrcd1_p2"])
        self.assertEqual(cfg["head"][-1][0], [24, 15, 18, 21])

    def test_checkpoint_hash_and_preflight_provenance_gates(self):
        weights = self.code / "yolov8s-worldv2.pt"
        checksum = runtime.readable_checkpoint(weights)
        manifest = dict(experiment="hrcd1_p2_detection", git_commit="fixture_sha")
        passing = dict(status="passed", method="HRCD-1", experiment=manifest["experiment"], git_commit="fixture_sha",
                       manifest_sha256="source_sha", recipe=preparation.RECIPE, weights=str(weights), weights_sha256=checksum,
                       transfer=dict(status="passed", unexpected=[], checkpoint_sha256=checksum),
                       checkpoint_four_scale_verified=True, real_validation_batch_completed=True,
                       saved_checkpoint_validation_batch_completed=True, batches=[{}, {}, {}])
        path = self.root / "preflight_report.json"
        runtime.write_json(path, passing)
        runtime.require_preflight(path, manifest, "source_sha", weights, checksum)
        for key, bad in (("status", "failed"), ("git_commit", "other"), ("manifest_sha256", "other"),
                         ("checkpoint_four_scale_verified", False), ("saved_checkpoint_validation_batch_completed", False),
                         ("transfer", dict(status="passed", unexpected=[{"target": "model.25.cv2.1.weight"}]))):
            runtime.write_json(path, {**passing, key: bad})
            with self.assertRaises(RuntimeError):
                runtime.require_preflight(path, manifest, "source_sha", weights, checksum)
        runtime.write_json(path, passing)
        weights.write_bytes(b"changed weights")
        with self.assertRaises(RuntimeError):
            runtime.require_preflight(path, manifest, "source_sha", weights, runtime.readable_checkpoint(weights))
        weights.write_bytes(b"")
        with self.assertRaises(FileNotFoundError):
            runtime.readable_checkpoint(weights)
        with self.assertRaises(FileNotFoundError):
            runtime.readable_checkpoint(self.root / "missing.pt")

    def test_snapshot_pythonpath_environment_and_gpu_resource_contract(self):
        environment = (CODE / "hrcd1_environment.sh").read_text()
        self.assertIn('${SNAPSHOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}', environment)
        self.assertIn("PYTHONDONTWRITEBYTECODE=1", environment)
        for filename, duration in (("train_hrcd1_p2.slurm", "48:00:00"), ("preflight_hrcd1.slurm", "01:00:00")):
            script = (CODE / filename).read_text()
            for directive in ("--partition=convergence", "--qos=normal", "--cpus-per-task=8", "--mem=64G",
                              "--gres=gpu:a100_7g.80gb:1", "--time=" + duration):
                self.assertIn("#SBATCH " + directive, script)
            self.assertIn("set -euo pipefail", script)
        with patch.object(sys, "argv", ["runner", "--action", "preflight", "--snapshot", str(self.code), "--manifest-sha256", "sha"]), patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "Slurm"):
                runtime.main()

    def test_epoch_peak_is_separate_from_checkpoint_metrics(self):
        (self.code / "results.csv").write_text("epoch, metrics/mAP50(B)\n1,0.5\n2,0.6\n3,0.55\n")
        self.assertEqual(runtime.maximum_epoch_map50(self.code)["epoch"], 2)

    def test_x1536_profile_pins_global_batch_and_two_gpu_resources(self):
        config = preparation.PROFILES["x1536_2gpu"]
        path = self.code / config["recipe"]["model"]
        path.write_bytes((CODE / config["recipe"]["model"]).read_bytes())
        self.git("add", ".")
        self.commit()
        with redirect_stdout(io.StringIO()):
            snapshot = preparation.prepare("x1536_fixture", self.code, profile="x1536_2gpu")
        manifest = preparation.verify(snapshot)
        train, val, _ = runtime.commands(snapshot, self.code, "x1536_fixture",
                                         manifest["recipe"], manifest["validation"])
        actual = dict(zip(train[3::2], train[4::2]))
        self.assertEqual((actual["--batch"], actual["--imgsz"], actual["--device"]), ("4", "1536", "0,1"))
        self.assertEqual(manifest["resources"]["gpu"], "a100_7g.80gb:2")
        self.assertEqual(manifest["preflight"], {"batch": 2, "device": "0"})
        self.assertEqual(dict(zip(val[3::2], val[4::2]))["--imgsz"], "1536")
        self.assertEqual(manifest["checkpoint_selection"]["map50_weight"], .5)

    def test_x1536_batch8_changes_only_batch_and_per_gpu_preflight(self):
        base, batch8 = preparation.PROFILES["x1536_2gpu"], preparation.PROFILES["x1536_b8_2gpu"]
        self.assertEqual({**base["recipe"], "batch": 8}, batch8["recipe"])
        self.assertEqual(batch8["resources"], base["resources"])
        self.assertEqual(batch8["validation"], base["validation"])
        self.assertEqual(batch8["preflight"], {"batch": 4, "device": "0"})
        train, _, _ = runtime.commands(self.code / "snapshot", self.code, "b8_fixture",
                                       batch8["recipe"], batch8["validation"])
        actual = dict(zip(train[3::2], train[4::2]))
        self.assertEqual((actual["--batch"], actual["--device"], actual["--imgsz"]), ("8", "0,1", "1536"))


class HRAFProfileTests(unittest.TestCase):
    def test_low_confidence_is_not_rounded_to_zero_in_validation_command(self):
        for name,batch in (("hraf_x1536_b4_2gpu",4),("hraf_x1536_b8_2gpu",8)):
            profile=preparation.PROFILES[name]
            train,val,_=runtime.commands(Path('/tmp/source'),Path('/tmp/code'),name,
                                         profile['recipe'],profile['validation'])
            self.assertEqual(profile['method'],'HRCD-HRAF')
            self.assertEqual(profile['recipe']['batch'],batch)
            self.assertEqual(profile['preflight']['batch'],batch//2)
            self.assertEqual(val[val.index('--conf')+1],'0.001')
            self.assertEqual(train[train.index('--device')+1],'0,1')


class AMPBackoffTests(unittest.TestCase):
    def setup_probe(self, scale=65536.):
        import torch
        captured, assigned = [], []

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(.5))

            def forward(self, batch):
                # Half output gradients overflow at scale 65536; loss is finite.
                captured[:] = [self.weight.to(torch.float16).reshape(1) * batch for _ in range(4)]
                for output in captured:
                    output.retain_grad()
                total = sum(output.float().sum() for output in captured)
                assigned[:] = [dict(observed=True)]
                return total, torch.stack([total.detach()] * 3)

        model = Model()
        trainer = types.SimpleNamespace(model=model, optimizer=torch.optim.SGD(model.parameters(), lr=.1),
                                        scaler=torch.amp.GradScaler("cpu", init_scale=scale), amp=True)

        def finite(value, label):
            if not torch.isfinite(value).all():
                raise RuntimeError(f"Nonfinite forward: {label}")

        return trainer, captured, assigned, finite

    def test_real_amp_overflow_recovers_without_optimizer_step(self):
        import torch
        trainer, captured, assigned, finite = self.setup_probe()
        original = trainer.model.weight.detach().clone()
        _, _, norms, attempts = preflight.backward_with_backoff(
            trainer, torch.ones(1, dtype=torch.float16), captured, assigned, finite, lambda _: nullcontext())
        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0]["loss_scale"], 65536.)
        self.assertEqual(attempts[1]["loss_scale"], 32768.)
        self.assertTrue(attempts[0]["nonfinite_parameters"])
        self.assertEqual(attempts[-1]["nonfinite_parameters"], [])
        self.assertEqual(norms, [1.] * 4)
        self.assertTrue(torch.equal(original, trainer.model.weight))
        self.assertEqual(trainer.optimizer.state, {})

    def test_persistent_overflow_fails_at_retry_limit(self):
        import torch
        trainer, captured, assigned, finite = self.setup_probe(scale=1e10)
        with self.assertRaisesRegex(RuntimeError, "after 2 AMP attempts"):
            preflight.backward_with_backoff(trainer, torch.ones(1, dtype=torch.float16), captured,
                                           assigned, finite, lambda _: nullcontext(), max_attempts=2)
        self.assertEqual(trainer.model.weight.item(), .5)

    def test_nonfinite_forward_fails_without_backoff(self):
        import torch
        trainer, captured, assigned, finite = self.setup_probe()
        with self.assertRaisesRegex(RuntimeError, "Nonfinite forward"):
            preflight.backward_with_backoff(trainer, torch.tensor([float("nan")]), captured,
                                           assigned, finite, lambda _: nullcontext())
        self.assertEqual(trainer.scaler.get_scale(), 65536.)


class TensorDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_hrcd1_p2
        cls.actual = test_hrcd1_p2

    def test_actual_transfer_audit_passes_matching_source(self):
        actual = self.actual
        source, baseline, target = actual.make_model(False), actual.make_model(False), actual.make_model()
        baseline.load(source, verbose=False)
        with actual.transfer_imports():
            target.load(source, verbose=False)
        report = preflight.compare_transfer(source, baseline, target)
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["unexpected"], [])
        self.assertEqual(report["new_p2_parameter_count"], 601154)
        self.assertEqual(report["matched_parameter_count"], sum(p.numel() for p in baseline.parameters()))
        # A high percentage must not hide one semantically misloaded tensor.
        target.model[-1].cv2[1][0].conv.weight.data.add_(1.)
        report = preflight.compare_transfer(source, baseline, target)
        self.assertEqual(report["status"], "failed")
        self.assertIn("model.25.cv2.1.0.conv.weight", [item["target"] for item in report["unexpected"]])

    def test_audit_detects_stricter_loader_loss_even_when_bn_defaults_are_equal(self):
        actual = self.actual
        source, baseline, target = actual.make_model(False), actual.make_model(False), actual.make_model()
        class DifferentFixtureC2f(actual.NS["C2f"]):
            pass
        source.model[12].__class__ = DifferentFixtureC2f
        baseline.load(source, verbose=False)  # Actual baseline name/shape behavior.
        with actual.transfer_imports():
            target.load(source, verbose=False)
        report = preflight.compare_transfer(source, baseline, target)
        self.assertEqual(report["status"], "failed")
        self.assertIn("model.12.cv1.bn.weight", [item["target"] for item in report["unexpected"]])
        self.assertEqual(report["pre_existing_absent_from_checkpoint"], {})

    def test_existing_absence_is_not_misclassified_as_new_p2_or_transfer_failure(self):
        actual = self.actual
        source, baseline, target = actual.make_model(False), actual.make_model(False), actual.make_model()
        # Controlled old checkpoint lacking a local causal parameter.
        del source.model[15].feature_interaction.reliability_head.mlp[-2].bias
        baseline.load(source, verbose=False)
        with actual.transfer_imports():
            target.load(source, verbose=False)
        report = preflight.compare_transfer(source, baseline, target)
        self.assertEqual(report["status"], "passed")
        self.assertTrue(report["pre_existing_absent_from_checkpoint"])
        self.assertEqual(report["new_p2_parameter_count"], 601154)

    def test_four_scale_guard_rejects_three_scale_and_wrong_stride(self):
        actual = self.actual
        package = types.ModuleType("ultralytics.nn.modules")
        package.C2fAttn, package.WorldDetect = actual.C2fAttn, actual.NS["WorldDetect"]
        model = actual.make_model()
        with patch.dict(sys.modules, {"ultralytics.nn.modules": package}):
            runtime.assert_four_scale(model)
            with self.assertRaises(RuntimeError):
                runtime.assert_four_scale(actual.make_model(False))
            model.model[-1].stride[0] = 8
            with self.assertRaises(RuntimeError):
                runtime.assert_four_scale(model)

    def test_assignment_diagnostics_separate_geometry_from_actual_positives(self):
        import torch
        anchors = torch.tensor([[2., 2.], [6., 2.], [4., 4.], [8., 8.], [16., 16.]])
        boxes = torch.tensor([[[0., 0., 8., 8.], [30., 30., 32., 32.]]])
        valid = torch.ones(1, 2, 1)
        foreground = torch.tensor([[False, True, False, False, False]])
        indices = torch.zeros(1, 5, dtype=torch.long)
        args = (None, None, anchors, None, boxes, valid)
        result = (None, None, None, foreground, indices)
        report = preflight.assignment_summary(args, result, [2, 1, 1, 1])
        self.assertEqual(report["tiny_GT"], 2)
        self.assertEqual(report["actual_foreground_by_scale"], dict(P2=1, P3=0, P4=0, P5=0))
        self.assertEqual(report["GT_without_positive"], 1)
        sample = report["tiny_geometric_samples"][0]
        self.assertEqual(sample["geometric_anchor_centers_inside"], dict(P2=2, P3=1))
        self.assertEqual(sample["actual_TAL_positives"], dict(P2=1, P3=0))


if __name__ == "__main__":
    unittest.main()
