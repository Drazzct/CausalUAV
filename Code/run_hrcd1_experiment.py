"""Immutable HRCD-1 orchestration and guarded use of unchanged val.py."""

import argparse
import csv
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time

from prepare_hrcd1_experiment import MODEL, RECIPE, digest, verify


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def readable_checkpoint(path):
    path = Path(path).resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing/empty pretrained checkpoint: {path}")
    return digest(path)  # Opening the entire file also checks readability.


def commands(snapshot, code, name, recipe=None, validation=None):
    recipe = recipe or RECIPE
    validation = validation or dict(imgsz=1280, batch=8, device="0", conf=.20, iou=.50)
    snapshot, code = Path(snapshot), Path(code)
    best = code / "runs/detect" / name / "weights/best.pt"
    train = [sys.executable, "-u", str(snapshot / "train.py"), "--model", str(snapshot / recipe["model"]),
             "--weights", str(code / recipe["weights"]), "--data", str(snapshot / recipe["data"]),
             "--epochs", str(recipe["epochs"]), "--batch", str(recipe["batch"]),
             "--imgsz", str(recipe["imgsz"]), "--device", recipe["device"],
             "--confounder", str(snapshot / "confounder.txt"), "--name", name]
    val = [sys.executable, "-u", str(snapshot / "val.py"), "--weights", str(best),
           "--data", str(snapshot / recipe["data"]), "--imgsz", str(validation["imgsz"]),
           "--batch", str(validation["batch"]), "--device", validation["device"],
           "--conf", (f"{validation['conf']:g}" if validation['conf'] < .01 else f"{validation['conf']:.2f}"),
           "--iou", f"{validation['iou']:.2f}"]
    return train, val, best


def assert_four_scale(model):
    """Fail on any checkpoint/backend fallback to the three-scale model."""
    from ultralytics.nn.modules import C2fAttn, WorldDetect
    head = model.model[-1]
    causal = [m for m in model.modules() if isinstance(m, C2fAttn)]
    if model.yaml.get("gelan_e_backbone"):
        import torch
        from ultralytics.nn.modules import HRAF
        if (len(model.model) != 50 or not model.yaml.get("hrcd1_p2")
                or not model.yaml.get("hraf_p2") or not isinstance(head, WorldDetect)
                or head.nl != 4 or head.f != [48, 39, 42, 45]
                or model.stride.tolist() != [4, 8, 16, 32]
                or head.stride.tolist() != [4, 8, 16, 32]
                or any(len(getattr(head, k)) != 4 for k in ("cv2", "cv3", "cv4"))
                or len(causal) != 1 or model.model[39] is not causal[0]
                or causal[0].feature_interaction.gate_mode != "on"
                or hasattr(causal[0], "center_head") or getattr(model, "ocr2a_mode", None) is not None
                or not isinstance(model.model[46], HRAF) or model.model[46].f != [39, 29]
                or not isinstance(model.model[47], torch.nn.Identity)
                or [i for i, m in enumerate(model.model) if isinstance(m, HRAF)] != [46]):
            raise RuntimeError("GELAN-E lost the retained four-scale causal/HRAF topology")
        return
    if (not model.yaml.get("hrcd1_p2") or not isinstance(head, WorldDetect)
            or head.nl != 4 or head.f != [24, 15, 18, 21]
            or model.stride.tolist() != [4, 8, 16, 32] or head.stride.tolist() != [4, 8, 16, 32]
            or any(len(getattr(head, name)) != 4 for name in ("cv2", "cv3", "cv4"))
            or len(causal) != 1 or model.model[15] is not causal[0]
            or causal[0].feature_interaction.gate_mode != "on"
            or hasattr(causal[0], "center_head") or getattr(model, "ocr2a_mode", None) is not None):
        raise RuntimeError("Checkpoint/backend does not retain reviewed HRCD-1 four-scale architecture")
    if model.yaml.get("hraf_p2"):
        import torch
        from ultralytics.nn.modules import HRAF
        if (not isinstance(model.model[22], HRAF) or model.model[22].f != [15, 2]
                or not isinstance(model.model[23], torch.nn.Identity)
                or [i for i, m in enumerate(model.model) if isinstance(m, HRAF)] != [22]):
            raise RuntimeError("HRAF checkpoint/backend lost the reviewed P3-to-P2 fusion path")


def require_preflight(path, manifest, source_sha, weights, weights_sha):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if (report.get("status") != "passed" or report.get("method") != manifest.get("method", "HRCD-1")
            or report.get("experiment") != manifest["experiment"]
            or report.get("git_commit") != manifest["git_commit"]
            or report.get("manifest_sha256") != source_sha or report.get("recipe") != manifest.get("recipe", RECIPE)
            or report.get("weights_sha256") != weights_sha
            or Path(report.get("weights", "")).resolve() != Path(weights).resolve()
            or report.get("transfer", {}).get("status") != "passed"
            or report.get("transfer", {}).get("unexpected") != []
            or report.get("transfer", {}).get("checkpoint_sha256") != weights_sha
            or not report.get("checkpoint_four_scale_verified")
            or not report.get("real_validation_batch_completed")
            or not report.get("saved_checkpoint_validation_batch_completed")
            or len(report.get("batches", [])) < 2):
        raise RuntimeError("A reviewed passing real-checkpoint/GPU preflight for this exact snapshot and weights is required")
    return report


def check_runtime(snapshot, recipe=None):
    recipe = recipe or RECIPE
    import torch
    import ultralytics
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils import DATASETS_DIR, yaml_load
    if not Path(ultralytics.__file__).resolve().is_relative_to(snapshot / "ultralytics"):
        raise RuntimeError(f"Wrong Ultralytics import: {ultralytics.__file__}")
    if not torch.cuda.is_available():
        raise RuntimeError("Compute-node CUDA allocation required")
    yaml = snapshot / recipe["data"]
    data = yaml_load(yaml)
    root = Path(data["path"])
    root = root if root.is_absolute() else (DATASETS_DIR / root).resolve()
    for split in ("train", "val"):
        images = root / data[split]
        labels = images.parent / "labels"
        if not images.is_dir() or not labels.is_dir() or not any(images.iterdir()) or not any(labels.glob("*.txt")):
            raise FileNotFoundError(f"Missing prepared VisDrone {split} images/labels: {images}; {labels}")
    resolved = check_det_dataset(str(yaml), autodownload=False)
    return dict(ultralytics=str(Path(ultralytics.__file__).resolve()), torch=torch.__version__,
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                datasets_dir=str(DATASETS_DIR), dataset={k: str(resolved[k]) for k in ("path", "train", "val")})


def maximum_epoch_map50(directory):
    with (Path(directory) / "results.csv").open(encoding="utf-8", newline="") as stream:
        rows = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(stream)]
    row = max(rows, key=lambda r: float(r["metrics/mAP50(B)"]))
    return dict(epoch=int(float(row["epoch"])), mAP50=float(row["metrics/mAP50(B)"]),
                note="Maximum training-epoch mAP50; best.pt remains selected by original fitness.")


def validate_saved(snapshot, code, name, val, best):
    """Add only architecture guards, artifact placement and recording to val.py.main."""
    from ultralytics import YOLOWorld
    output = code / "runs/hrcd1_validation" / name
    if output.exists():
        raise FileExistsError(output)
    spec = importlib.util.spec_from_file_location("hrcd1_main_validation", snapshot / "val.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class GuardedWorld(YOLOWorld):
        def __init__(self, weights):
            super().__init__(weights)
            assert_four_scale(self.model)

        def val(self, **kwargs):
            base = self._smart_load("validator")

            class GuardedValidator(base):
                def init_metrics(self, model):
                    from ultralytics.nn.autobackend import AutoBackend
                    assert_four_scale(model.model if isinstance(model, AutoBackend) else model)
                    return super().init_metrics(model)

            started = time.perf_counter()
            metrics = super().val(**kwargs, validator=GuardedValidator,
                                  project=str(output.parent), name=name, exist_ok=False)
            if Path(metrics.save_dir).resolve() != output.resolve():
                raise RuntimeError("Validation output was unexpectedly renamed")
            write_json(output / "checkpoint_metrics.json",
                       dict(checkpoint=str(best), mAP50=float(metrics.box.map50), mAP50_95=float(metrics.box.map),
                            mAP75=float(metrics.box.map75), class_names=metrics.names,
                            per_class_AP50_95={str(k): float(metrics.box.maps[k]) for k in metrics.names},
                            conf=kwargs["conf"], iou=kwargs["iou"], speed_ms_per_image=metrics.speed,
                            validation_wall_seconds=time.perf_counter() - started, output=str(output)))
            return metrics

    module.YOLOWorld = GuardedWorld
    sys.argv = val[2:]
    module.main()
    print(f"Validation artifacts: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", required=True, choices=("preflight", "train", "validate"))
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--preflight-report", type=Path)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Use a compute-node Slurm GPU allocation")
    snapshot = args.snapshot.resolve()
    if Path(__file__).resolve().parent != snapshot:
        raise RuntimeError("Execute the prepared snapshot's runtime script")
    manifest = verify(snapshot, args.manifest_sha256)
    recipe = manifest["recipe"]
    code = snapshot.parent.parent
    if Path.cwd().resolve() != code:
        raise RuntimeError(f"Expected working directory: {code}")
    weights = (code / recipe["weights"]).resolve()
    weights_sha = readable_checkpoint(weights)
    train, val, best = commands(snapshot, code, manifest["experiment"], recipe, manifest["validation"])
    if args.action == "train":
        if args.preflight_report is None:
            raise RuntimeError("Official training requires the reviewed preflight report")
        require_preflight(args.preflight_report, manifest, args.manifest_sha256, weights, weights_sha)
        for path in (best.parent.parent, code / "runs/hrcd1_validation" / manifest["experiment"]):
            if path.exists():
                raise FileExistsError(f"Existing experiment output: {path}")
    runtime = check_runtime(snapshot, recipe)
    if args.action == "train":
        import torch
        if torch.cuda.device_count() < len(recipe["device"].split(",")):
            raise RuntimeError("GPU allocation is smaller than the pinned training recipe")
    if args.action == "validate":
        if not best.is_file():
            raise FileNotFoundError(f"Missing best checkpoint: {best}")
        validate_saved(snapshot, code, manifest["experiment"], val, best)
        verify(snapshot, args.manifest_sha256)
        return
    phase = "hrcd1_preflight" if args.action == "preflight" else "hrcd1_metadata"
    name = manifest["experiment"] + ("_" + os.environ["SLURM_JOB_ID"] if args.action == "preflight" else "")
    output = code / "runs" / phase / name
    output.mkdir(parents=True, exist_ok=False)  # Exclusive persistent reservation; do not silently retry/rename.
    metadata = dict(method=manifest["method"], experiment=manifest["experiment"], git_commit=manifest["git_commit"],
                    git_branch=manifest["git_branch"], manifest_sha256=args.manifest_sha256, recipe=recipe,
                    preflight=manifest.get("preflight", dict(batch=8, device="0")), validation=manifest["validation"],
                    source_manifest=str(snapshot / "source_manifest.json"), weights=str(weights), weights_sha256=weights_sha,
                    dataset_yaml=str(snapshot / recipe["data"]), train_argv=train, validation_argv=val,
                    run_directory=str(best.parent.parent), diagnostic_directory=str(output), runtime=runtime,
                    host=socket.gethostname(), slurm_job_id=os.environ["SLURM_JOB_ID"],
                    started_at_utc=datetime.now(timezone.utc).isoformat(),
                    requested_resources=(dict(partition="convergence", qos="normal", nodes=1, tasks=1,
                                              cpus_per_task=8, memory="64G", gpu="a100_7g.80gb:1", time="01:00:00")
                                         if args.action == "preflight" else manifest["resources"]),
                    slurm_resources={k: os.environ.get(k) for k in ("SLURM_CPUS_PER_TASK", "SLURM_JOB_GPUS", "SLURM_MEM_PER_NODE")})
    if args.preflight_report:
        metadata.update(preflight_report=str(args.preflight_report.resolve()), preflight_report_sha256=digest(args.preflight_report))
    write_json(output / "runtime.json", metadata)
    print(json.dumps(metadata, indent=2), flush=True)
    from preflight_hrcd1 import run, verify_real_checkpoint
    if args.action == "preflight":
        run(snapshot, output, metadata)
    else:
        # Reverify actual production transfer on every official launch, before train.py.
        verify_real_checkpoint(snapshot, weights, output / "transfer_report.json", model_cfg=recipe["model"])
        if readable_checkpoint(weights) != weights_sha:
            raise RuntimeError("Pretrained checkpoint changed during verification")
        started = time.perf_counter()
        print("Training command: " + shlex.join(train), flush=True)
        subprocess.run(train, check=True, cwd=code)
        metadata["training_wall_seconds"] = time.perf_counter() - started
        write_json(output / "runtime.json", metadata)
        if not best.is_file():
            raise FileNotFoundError(f"Training produced no best checkpoint: {best}")
        write_json(output / "maximum_epoch_map50.json", maximum_epoch_map50(best.parent.parent))
        print(f"Best checkpoint: {best}\nval.py arguments: {shlex.join(val)}", flush=True)
        launcher = [sys.executable, "-u", str(snapshot / "run_hrcd1_experiment.py"), "--action", "validate",
                    "--snapshot", str(snapshot), "--manifest-sha256", args.manifest_sha256]
        print("Guarded validation command: " + shlex.join(launcher), flush=True)
        subprocess.run(launcher, check=True, cwd=code)
    verify(snapshot, args.manifest_sha256)
    print(f"Completed at {datetime.now(timezone.utc).isoformat()}; artifacts: {output}", flush=True)


if __name__ == "__main__":
    main()
