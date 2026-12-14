"""Materialize baseline MCR initialization before semantic P2 weight transfer.

Stock YOLO-World has different neck module types. First use the unchanged
baseline name/shape loader, then save its native three-scale architecture.
The strict P2 loader and architecture are unchanged.
"""

import argparse
import copy
import json
from pathlib import Path

from prepare_hrcd1_experiment import digest


def prepare(source, output, report_path, seed=0, scale="s"):
    import torch
    from ultralytics import YOLOWorld

    source, output, report_path = Path(source).resolve(), Path(output), Path(report_path)
    if output.exists() or report_path.exists():
        raise FileExistsError("Initialization weights/report already exist; use a new output name")
    source_sha = digest(source)
    torch.manual_seed(seed)
    code = Path(__file__).resolve().parent
    baseline = YOLOWorld(str(code / f"ultralytics/cfg/models/v8/yolov8{scale}-worldv2.yaml"))
    baseline.load(str(source))
    original = (baseline.ckpt.get("ema") or baseline.ckpt["model"]).float().state_dict()
    native = baseline.model.state_dict()
    matched = []
    for key, value in native.items():
        if key in original and original[key].shape == value.shape:
            if not torch.equal(value.cpu(), original[key].cpu()):
                raise RuntimeError(f"Baseline loading changed compatible source tensor: {key}")
            matched.append(key)
    if digest(source) != source_sha:
        raise RuntimeError("Source checkpoint changed during conversion")
    model = copy.deepcopy(baseline.model).cpu().float()
    if model.model[-1].nl != 3 or model.stride.tolist() != [8, 16, 32]:
        raise RuntimeError("Expected native three-scale baseline")
    provenance = dict(source=str(source), source_sha256=source_sha, seed=seed, scale=scale,
                      method="unchanged baseline YOLOWorld name/shape loading; no training",
                      original_tensors_preserved=matched,
                      baseline_initialized_tensors=sorted(native.keys() - set(matched)))
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=model, ema=None, train_args={}, epoch=-1,
                    initialization_only=True, hrcd1_initialization=provenance), output)
    reloaded = YOLOWorld(str(output))
    for key, value in native.items():
        if not torch.equal(value.cpu(), reloaded.model.state_dict()[key].cpu()):
            raise RuntimeError(f"Checkpoint round-trip changed baseline tensor: {key}")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(dict(status="passed", **provenance,
                                          checkpoint=str(output.resolve()), checkpoint_sha256=digest(output)), indent=2) + "\n")
    print(f"Native baseline initialization: {output}; preserved {len(matched)}/{len(native)} stock-compatible tensors")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=("s", "x"), default="s")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    code = Path(__file__).resolve().parent
    prepare(args.source or Path(f"/home/buiminhquan/CausalUAV/Code/yolov8{args.scale}-worldv2.pt"),
            args.output or code / f"yolov8{args.scale}-hrcd1-init.pt",
            args.report or code / f"slurm_logs/hrcd1_{args.scale}_initialization.json", scale=args.scale)
