"""Prepare/verify a clean HRCD-1 source snapshot. Never submit or run experiments."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess


MODEL = "ultralytics/cfg/models/v8/yolov8s-worldv2-p2.yaml"
RECIPE = dict(model=MODEL, weights="yolov8s-hrcd1-init.pt", data="ultralytics/data/VisDrone.yaml",
              epochs=75, batch=8, imgsz=1280, device="0", confounder="confounder.txt")
RESOURCES = dict(partition="convergence", qos="normal", nodes=1, tasks=1,
                 cpus_per_task=8, memory="64G", gpu="a100_7g.80gb:1", time="48:00:00")
RUNTIME_FILES = ("train.py", "val.py", "confounder.txt", "prepare_hrcd1_experiment.py",
                 "run_hrcd1_experiment.py", "preflight_hrcd1.py", "hrcd1_environment.sh",
                 "train_hrcd1_p2.slurm", "preflight_hrcd1.slurm", "prepare_hrcd1_weights.py")
REQUIRED = (*RUNTIME_FILES, MODEL, "ultralytics/utils/p2_transfer.py",
            "ultralytics/cfg/models/v8/yolov8-worldv2.yaml", "ultralytics/data/VisDrone.yaml")

PROFILES = {
    "s1280_1gpu": dict(recipe=RECIPE, resources=RESOURCES,
                      preflight=dict(batch=8, device="0"),
                      validation=dict(conf=.20, iou=.50, imgsz=1280, batch=8, device="0")),
    "x1536_2gpu": dict(
        recipe={**RECIPE, "model": "ultralytics/cfg/models/v8/yolov8x-worldv2-p2.yaml",
                "weights": "yolov8x-hrcd1-init.pt", "batch": 4, "imgsz": 1536, "device": "0,1"},
        resources={**RESOURCES, "cpus_per_task": 16, "memory": "128G", "gpu": "a100_7g.80gb:2"},
        preflight=dict(batch=2, device="0"),
        validation=dict(conf=.20, iou=.50, imgsz=1536, batch=8, device="0")),
}
PROFILES["x1536_b8_2gpu"] = {
    **PROFILES["x1536_2gpu"],
    "recipe": {**PROFILES["x1536_2gpu"]["recipe"], "batch": 8},
    "preflight": dict(batch=4, device="0"),
}
PROFILES["hraf_x1536_b4_2gpu"] = {
    **PROFILES["x1536_2gpu"],
    "method": "HRCD-HRAF",
    "recipe": {**PROFILES["x1536_2gpu"]["recipe"],
               "model": "ultralytics/cfg/models/v8/yolov8x-worldv2-hraf-p2.yaml"},
    "validation": {**PROFILES["x1536_2gpu"]["validation"], "conf": .001},
}
PROFILES["hraf_x1536_b8_2gpu"] = {
    **PROFILES["hraf_x1536_b4_2gpu"],
    "recipe": {**PROFILES["hraf_x1536_b4_2gpu"]["recipe"], "batch": 8},
    "preflight": dict(batch=4, device="0"),
}


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def git(code, *args):
    return subprocess.check_output(["git", "-C", str(code), *args]).decode("utf-8").strip()


def valid_name(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Invalid experiment name")


def verify(snapshot, expected_sha=None):
    snapshot = Path(snapshot).resolve()
    manifest_path = snapshot / "source_manifest.json"
    expected_sha = expected_sha or (snapshot.parent / (snapshot.name + ".manifest.sha256")).read_text().strip()
    if digest(manifest_path) != expected_sha:
        raise RuntimeError("Manifest SHA256 mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    profile = PROFILES.get(manifest.get("profile", "s1280_1gpu"))
    required = {*REQUIRED} - {MODEL}
    if profile is not None:
        required.add(profile["recipe"]["model"])
    valid_name(manifest["experiment"])
    if (manifest["experiment"] != snapshot.name or manifest["working_tree_clean"] is not True
            or profile is None or manifest["method"] != profile.get("method", "HRCD-1")
            or manifest["recipe"] != profile["recipe"] or manifest["resources"] != profile["resources"]
            or manifest["validation"] != profile["validation"]
            or not required.issubset(manifest["files"])):
        raise RuntimeError("Invalid snapshot identity or experiment contract")
    paths = list(snapshot.rglob("*"))
    if any(p.is_symlink() for p in paths):
        raise RuntimeError("Snapshot symlinks are forbidden")
    actual = {p.relative_to(snapshot).as_posix() for p in paths if p.is_file() and p != manifest_path}
    if actual != set(manifest["files"]):
        raise RuntimeError("Snapshot file inventory differs from manifest")
    for relative, checksum in manifest["files"].items():
        path = snapshot / relative
        if not path.resolve().is_relative_to(snapshot) or digest(path) != checksum:
            raise RuntimeError(f"Snapshot source changed: {relative}")
    return manifest


def prepare(name="hrcd1_p2_detection", code_dir=None, profile="s1280_1gpu"):
    valid_name(name)
    config = PROFILES[profile]
    required = (set(REQUIRED) - {MODEL}) | {config["recipe"]["model"]}
    code = Path(code_dir or Path(__file__).resolve().parent).resolve()
    commit, branch = git(code, "rev-parse", "HEAD"), git(code, "branch", "--show-current")
    if git(code, "status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError("Dirty checkout: review and commit runtime files before snapshot preparation")
    snapshot = code / "experiments" / name
    seal = snapshot.parent / (name + ".manifest.sha256")
    for path in (snapshot, seal, code / "runs/detect" / name, code / "runs/hrcd1_metadata" / name,
                 code / "runs/hrcd1_validation" / name):
        if path.exists():
            raise FileExistsError(f"Snapshot/output already exists: {path}")
    files = sorted(p for p in subprocess.check_output([
        "git", "-C", str(code), "ls-files", "-z", "--", "ultralytics", *RUNTIME_FILES
    ]).decode("utf-8").split("\0") if p)
    if not required.issubset(files):
        raise RuntimeError("Required runtime source, P2 YAML and transfer helper must all be tracked")
    for relative in files:
        path = code / relative
        if (path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(code)
                or any(p in {"datasets", "runs", "experiments", "slurm_logs", "__pycache__"}
                       for p in Path(relative).parts) or path.suffix in {".pt", ".pth", ".zip", ".pyc"}):
            raise RuntimeError(f"Invalid runtime source/artifact: {relative}")
    snapshot.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for relative in files:
        original, copied = code / relative, snapshot / relative
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, copied)
        hashes[relative] = digest(copied)
        if digest(original) != hashes[relative]:
            raise RuntimeError("Source changed while copying; do not use incomplete snapshot")
    if (git(code, "rev-parse", "HEAD") != commit or git(code, "branch", "--show-current") != branch
            or git(code, "status", "--porcelain", "--untracked-files=all")):
        raise RuntimeError("Git changed while copying; do not use incomplete snapshot")
    manifest = dict(experiment=name, method=config.get("method", "HRCD-1"), git_commit=commit, git_branch=branch,
                    working_tree_clean=True, prepared_at_utc=datetime.now(timezone.utc).isoformat(),
                    profile=profile, recipe=config["recipe"], validation=config["validation"],
                    resources=config["resources"], preflight=config["preflight"], files=hashes,
                    checkpoint_selection=dict(metric="fitness", map50_weight=.5, map50_95_weight=.5))
    manifest_path = snapshot / "source_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    checksum = digest(manifest_path)
    seal.write_text(checksum + "\n", encoding="utf-8")
    verify(snapshot, checksum)
    for path in [*(p for p in snapshot.rglob("*") if p.is_file()), seal]:
        path.chmod(0o444)
    logs = code / "slurm_logs"
    logs.mkdir(exist_ok=True)
    print(f"Snapshot: {snapshot}\nCommit: {commit}\nBranch: {branch}\nManifest SHA256: {checksum}")
    for phase, script in (("preflight", "preflight_hrcd1.slurm"), ("train", "train_hrcd1_p2.slurm")):
        command = ["sbatch", f"--chdir={code}", f"--output={logs / ('hrcd1_' + phase + '_%j.out')}",
                   f"--error={logs / ('hrcd1_' + phase + '_%j.err')}", str(snapshot / script), name, checksum]
        if phase == "train":
            resources = config["resources"]
            command[1:1] = [f"--gres=gpu:{resources['gpu']}", f"--mem={resources['memory']}",
                            f"--cpus-per-task={resources['cpus_per_task']}"]
            command.append(str(code / "runs/hrcd1_preflight" / (name + "_PREFLIGHT_JOB_ID") / "preflight_report.json"))
        print(shlex.join(command))
    print("Review the passing GPU preflight report, then replace PREFLIGHT_JOB_ID before manual official submission.")
    return snapshot


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--name")
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--profile", choices=PROFILES, default="s1280_1gpu")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.verify, args.manifest_sha256), indent=2))
    else:
        prepare(args.name, profile=args.profile)
