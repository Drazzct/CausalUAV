"""HRCD-1 real-checkpoint and few-batch GPU diagnostics. No optimizer steps."""

import copy
import itertools
import logging
import math
import os
from pathlib import Path
import time
import traceback
import warnings

from prepare_hrcd1_experiment import MODEL, RECIPE, digest
from run_hrcd1_experiment import assert_four_scale, write_json


def semantic_key(key):
    if not key.startswith("model.22."):
        return key
    parts = key[len("model.22."):].split(".")
    if parts[0] in ("cv2", "cv3", "cv4"):
        parts[1] = str(int(parts[1]) + 1)
    return "model.25." + ".".join(parts)


def is_new_p2(key):
    return key.startswith(("model.22.", "model.24.")) or key.startswith(tuple(f"model.25.{b}.0." for b in ("cv2", "cv3", "cv4")))


def compare_transfer(source, baseline, target):
    """Compare ACTUAL baseline name/shape loading with ACTUAL HRCD-1 loading.

    Provenance and values must agree, including buffers. Equal default BN values
    alone do not prove that a tensor was transferred. This does not load/correct
    any model parameters and does not use an overall percentage as a pass rule.
    """
    import torch
    original, base, new = source.state_dict(), baseline.state_dict(), target.state_dict()
    declared = getattr(target, "p2_transfer_report", {}).get("transferred", {})
    matched, verified, absent, incompatible, unexpected = {}, {}, {}, {}, []
    for key, value in base.items():
        destination = semantic_key(key)
        if key not in original:
            absent[key] = destination
        elif original[key].shape != value.shape:
            incompatible[key] = dict(destination=destination, source_shape=list(original[key].shape), baseline_shape=list(value.shape))
        else:
            matched[destination] = key
            expected = original[key].detach().to(device=value.device, dtype=value.dtype)
            if not torch.equal(value, expected):
                unexpected.append(dict(baseline=key, target=destination, reason="baseline loader value differs from checkpoint"))
            if destination not in new or new[destination].shape != value.shape:
                unexpected.append(dict(baseline=key, target=destination, reason="compatible baseline tensor missing/incompatible in HRCD-1"))
            elif declared.get(destination) != key:
                unexpected.append(dict(baseline=key, target=destination, reason="HRCD-1 lost compatible baseline transfer provenance"))
            elif not torch.equal(new[destination], expected.to(device=new[destination].device, dtype=new[destination].dtype)):
                unexpected.append(dict(baseline=key, target=destination, reason="HRCD-1 transferred value mismatch"))
            elif torch.equal(value, expected):
                verified[destination] = key
    for destination, origin in declared.items():
        if matched.get(destination) != origin:
            unexpected.append(dict(baseline=origin, target=destination, reason="unexpected/nonsemantic transfer mapping"))
    parameters = dict(target.named_parameters())
    copied = sum(parameters[k].numel() for k in verified if k in parameters)
    p2 = {k: p.numel() for k, p in parameters.items() if is_new_p2(k)}
    return dict(status="failed" if unexpected else "passed", matched=verified, expected_baseline_matches=matched,
                matched_parameter_count=copied, target_parameter_count=sum(p.numel() for p in parameters.values()),
                transfer_coverage=copied / max(sum(p.numel() for p in parameters.values()), 1),
                intentionally_new_p2=p2, new_p2_parameter_count=sum(p2.values()),
                pre_existing_absent_from_checkpoint=absent, pre_existing_shape_incompatible=incompatible,
                source_tensors_unused_by_baseline=sorted(original.keys() - base.keys()), unexpected=unexpected,
                hrcd_transfer_report=getattr(target, "p2_transfer_report", None))


def verify_real_checkpoint(snapshot, weights, report_path, prediction_probe=True, model_cfg=MODEL):
    """Use production YOLOWorld.load, without changing the reviewed transfer helper."""
    import torch
    from ultralytics import YOLOWorld
    report = dict(status="started", checkpoint=str(weights), checkpoint_sha256=digest(weights))
    try:
        baseline_cfg = str(model_cfg).replace("-hraf-p2.yaml", ".yaml").replace("-p2.yaml", ".yaml")
        baseline = YOLOWorld(str(snapshot / baseline_cfg))
        baseline.load(str(weights))
        checkpoint = baseline.ckpt
        source = checkpoint.get("ema") or checkpoint["model"]
        report["source_architecture"] = dict(yaml=source.yaml, layer_types=[type(m).__name__ for m in source.model],
                                             head_type=type(source.model[-1]).__name__, head_levels=source.model[-1].nl,
                                             head_inputs=source.model[-1].f, strides=source.stride.tolist())
        if source.model[-1].nl != 3 or source.stride.tolist() != [8, 16, 32]:
            raise RuntimeError("Requested checkpoint is not the original three-scale World model")
        target = YOLOWorld(str(snapshot / model_cfg))
        target.load(str(weights))  # Actual three-to-four-scale production path.
        assert_four_scale(target.model)
        report.update(compare_transfer(source, baseline.model, target.model))
        write_json(report_path, report)
        if report["unexpected"]:
            names = ", ".join(item["target"] for item in report["unexpected"])
            raise RuntimeError(f"Unexpected loss/mismatch of baseline pretraining: {names}; inspect {report_path}")
        if prediction_probe:
            # Align ONLY scratch models' non-pretrained original tensors so this
            # architecture comparison is meaningful. Actual target is not modified.
            old, new = copy.deepcopy(baseline.model).eval(), copy.deepcopy(target.model).eval()
            shared = {semantic_key(k): v for k, v in old.state_dict().items()}
            new.load_state_dict(shared, strict=False)
            new.confunder = old.confunder.detach().clone()
            image, text = torch.rand(1, 3, 128, 192), torch.rand(1, 10, 512)
            with torch.no_grad():
                old_raw = old.predict(image, txt_feats=text)[1]
                new_raw = new.predict(image, txt_feats=text)[1][1:]
            differences = [(a - b).abs().max().item() for a, b in zip(old_raw, new_raw)]
            report["prediction_probe"] = dict(input=[1, 3, 128, 192], max_abs_difference_P3_P4_P5=differences,
                                               initialized_shared_tensors_aligned_in_scratch_models_only=True,
                                               note="Synthetic input, real checkpoint; identical text/dictionary and corresponding weights.")
            if differences != [0., 0., 0.]:
                report["status"] = "failed"
                raise RuntimeError("Equivalent original detection levels changed predictions")
        if digest(weights) != report["checkpoint_sha256"]:
            raise RuntimeError("Checkpoint changed during transfer verification")
        report["status"] = "passed"
        write_json(report_path, report)
        return target, report
    except Exception as error:
        report.update(status="failed", error=str(error), traceback=traceback.format_exc())
        write_json(report_path, report)
        raise


class LimitedLoader:
    def __init__(self, loader):
        self.loader, self.dataset = loader, loader.dataset

    def __iter__(self):
        return itertools.islice(iter(self.loader), 1)

    def __len__(self):
        return 1


def assignment_summary(arguments, result, counts, geometric_limit=32):
    """Read actual TAL results; geometric counts are separately labeled and bounded."""
    import torch
    anchors, boxes, valid = arguments[2].detach().cpu(), arguments[4].detach().cpu(), arguments[5].detach().cpu().squeeze(-1).bool()
    foreground, indices = result[3].detach().cpu().bool(), result[4].detach().cpu().long()
    if sum(counts) != foreground.shape[1]:
        raise RuntimeError("Assignment locations do not match four head scales")
    area = (boxes[..., 2] - boxes[..., 0]) * (boxes[..., 3] - boxes[..., 1])
    tiny = valid & (area > 0) & (area < 16 ** 2)
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    by_scale, tiny_by_scale, unassigned, unassigned_tiny, samples = {}, {}, 0, 0, []
    for i, name in enumerate(("P2", "P3", "P4", "P5")):
        start, end = offsets[i:i + 2]
        by_scale[name] = int(foreground[:, start:end].sum())
        selected = torch.zeros_like(foreground[:, start:end])
        for image in range(len(boxes)):
            if boxes.shape[1]:
                selected[image] = tiny[image, indices[image, start:end]] & foreground[image, start:end]
        tiny_by_scale[name] = int(selected.sum())
    for image in range(len(boxes)):
        assigned = torch.bincount(indices[image, foreground[image]], minlength=boxes.shape[1])
        unassigned += int((valid[image] & assigned.eq(0)).sum())
        unassigned_tiny += int((tiny[image] & assigned.eq(0)).sum())
        for gt in tiny[image].nonzero().flatten().tolist():
            if len(samples) >= geometric_limit:
                break
            box = boxes[image, gt]
            candidate, positive = {}, {}
            for i, name in enumerate(("P2", "P3")):
                start, end = offsets[i:i + 2]
                points = anchors[start:end]
                candidate[name] = int(((points[:, 0] > box[0]) & (points[:, 0] < box[2])
                                      & (points[:, 1] > box[1]) & (points[:, 1] < box[3])).sum())
                positive[name] = int((foreground[image, start:end] & indices[image, start:end].eq(gt)).sum())
            samples.append(dict(image_index=image, gt_index=gt, area_pixels=float(area[image, gt]),
                                geometric_anchor_centers_inside=candidate, actual_TAL_positives=positive))
    return dict(tiny_definition="post-augmentation GT area < 16^2 input pixels, positive area", tiny_GT=int(tiny.sum()),
                total_GT=int(valid.sum()), actual_foreground_by_scale=by_scale,
                actual_tiny_foreground_by_scale=tiny_by_scale, GT_without_positive=unassigned,
                tiny_GT_without_positive=unassigned_tiny, tiny_geometric_samples=samples,
                geometric_note="Strictly interior anchor centers, not TAL assignments; first at most 32 tiny objects.")


def backward_with_backoff(trainer, batch, captured, assigned, finite, autocast, max_attempts=12):
    """Let AMP reduce overflowing loss scales, without any optimizer steps.

    Finite forward losses remain mandatory on every attempt. Persistent gradient
    overflow fails after a bounded number of retries; it is never accepted.
    """
    import torch
    attempts = []
    for attempt in range(max_attempts):
        trainer.optimizer.zero_grad(set_to_none=True)
        captured.clear()
        assigned.clear()
        with autocast(trainer.amp):
            total, items = trainer.model(batch)
        if len(captured) != 4 or len(items) != 3:
            raise RuntimeError("Expected four detection levels and original three loss items")
        for value in (total, items, *captured):
            finite(value, "detection loss/output")
        scale = trainer.scaler.get_scale()
        trainer.scaler.scale(total).backward()
        trainer.scaler.unscale_(trainer.optimizer)
        invalid = [name for name, parameter in trainer.model.named_parameters()
                   if parameter.grad is not None and not torch.isfinite(parameter.grad).all()]
        if any(prediction.grad is None for prediction in captured):
            raise RuntimeError("A detection output has no retained gradient")
        invalid_outputs = [i for i, prediction in enumerate(captured)
                           if not torch.isfinite(prediction.grad).all()]
        attempts.append(dict(attempt=attempt + 1, loss_scale=scale,
                             nonfinite_parameters=invalid, nonfinite_outputs=invalid_outputs))
        if not invalid and not invalid_outputs:
            # Compute diagnostics before update() can change the scale.
            norms = [(p.grad.float() / scale).norm().item() for p in captured]
            trainer.scaler.update()
            return total, items, norms, attempts
        if not trainer.amp or not trainer.scaler.is_enabled():
            raise RuntimeError(f"Nonfinite gradients without AMP scaling: {invalid[:5]}")
        # Standard GradScaler backoff for parameter overflow. Retained-output
        # overflow needs an explicit backoff if parameter gradients are finite.
        if invalid:
            trainer.scaler.update()
        else:
            trainer.scaler.update(new_scale=scale * .5)
        if not 0 < trainer.scaler.get_scale() < scale:
            raise RuntimeError("AMP scaler did not decrease after gradient overflow")
        print(f"Preflight AMP backoff {attempt + 1}: {scale:g} -> {trainer.scaler.get_scale():g}", flush=True)
        del total, items
    raise RuntimeError(f"Persistent nonfinite gradients after {max_attempts} AMP attempts: {attempts[-1]}")


def run(snapshot, output, metadata, batches=3):
    recipe = metadata["recipe"]
    model_cfg = recipe["model"]
    batch_size = metadata.get("preflight", {}).get("batch", 8)
    imgsz = recipe["imgsz"]
    if not os.environ.get("SLURM_JOB_ID") or not 2 <= batches <= 5:
        raise RuntimeError("GPU preflight requires Slurm and 2-5 batches")
    import torch
    from ultralytics import YOLOWorld
    from ultralytics.models.yolo.world.train import WorldTrainer
    from ultralytics.utils import LOGGER
    from ultralytics.utils.torch_utils import autocast
    report = {**metadata, "status": "started", "batches": [], "warnings": [],
              "note": "Initialization diagnostic: no optimizer steps; no full epoch; not a benchmark."}
    path = output / "preflight_report.json"
    started = time.perf_counter()
    handles = []
    report["runtime_warnings"] = []

    class RecordWarnings(logging.Handler):
        def emit(self, record):
            report["runtime_warnings"].append(record.getMessage())

    logger_handler = RecordWarnings(level=logging.WARNING)
    LOGGER.addHandler(logger_handler)

    def finite(value, label):
        if not torch.isfinite(value).all():
            raise RuntimeError(f"NaN/Inf in {label}")

    def save():
        write_json(path, report)

    save()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            outer, transfer = verify_real_checkpoint(snapshot, Path(metadata["weights"]), output / "transfer_report.json", model_cfg=model_cfg)
            report["transfer"] = transfer
            save()
            trainer = WorldTrainer(overrides=dict(model=str(snapshot / model_cfg), data=str(snapshot / recipe["data"]),
                                                  epochs=recipe["epochs"], batch=batch_size, imgsz=imgsz, device="0",
                                                  project=str(output), name="diagnostic", plots=False))
            trainer.model = trainer.get_model(weights=outer.model, cfg=outer.model.yaml)
            assert_four_scale(trainer.model)
            for key, value in outer.model.state_dict().items():
                if not torch.equal(value, trainer.model.state_dict()[key]):
                    raise RuntimeError(f"WorldTrainer reconstruction changed weight: {key}")
            del outer
            trainer._setup_train(world_size=1)
            if not trainer.amp:
                raise RuntimeError("Baseline AMP check disabled AMP; review before official training")
            assert_four_scale(trainer.model)
            assert_four_scale(trainer.ema.ema)
            finite(trainer.ema.ema.confunder, "EMA dictionary")
            finite(trainer.model.confunder, "training dictionary")
            report["dictionary"] = dict(training_shape=list(trainer.model.confunder.shape),
                                         ema_shape=list(trainer.ema.ema.confunder.shape),
                                         note="Main's callback initializes EMA text/dictionary; training dictionary keeps baseline behavior.")
            trainer.model.train()
            head = trainer.model.model[-1]
            captured, counts, assigned = [], [], []

            def observe_head(module, inputs, predictions):
                captured[:] = predictions
                counts[:] = [p.shape[2] * p.shape[3] for p in predictions]
                for prediction in predictions:
                    prediction.retain_grad()

            handles.append(head.register_forward_hook(observe_head))
            trainer.model.criterion = trainer.model.init_criterion()
            assigner = trainer.model.criterion.assigner
            original_assignment = assigner.forward

            def observe_assignment(*args, **kwargs):
                result = original_assignment(*args, **kwargs)
                assigned[:] = [assignment_summary(args, result, counts)]
                return result

            assigner.forward = observe_assignment
            report["setup_seconds"] = time.perf_counter() - started
            save()
            try:
                for index, raw in enumerate(itertools.islice(iter(trainer.train_loader), batches)):
                    trainer.optimizer.zero_grad(set_to_none=True)
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    tick = time.perf_counter()
                    batch = trainer.preprocess_batch(raw)
                    if batch["img"].shape != (batch_size, 3, imgsz, imgsz):
                        raise RuntimeError(f"Preflight did not preserve batch {batch_size} / imgsz {imgsz}: {batch['img'].shape}")
                    finite(batch["txt_feats"], "CLIP text guidance")
                    total, items, output_norms, amp_attempts = backward_with_backoff(
                        trainer, batch, captured, assigned, finite, autocast)
                    if any("OutOfMemoryError" in message for message in report["runtime_warnings"]):
                        raise RuntimeError("Production assignment reported CUDA OOM/CPU fallback; review resources before proceeding")
                    norms = {}
                    for name, parameter in trainer.model.named_parameters():
                        if parameter.grad is not None:
                            finite(parameter.grad, name)
                    for name, parameter in (("P2_fusion", trainer.model.model[24].cv1.conv.weight),
                                             ("P2_regression", head.cv2[0][0].conv.weight),
                                             ("P2_embedding", head.cv3[0][0].conv.weight)):
                        if parameter.grad is None:
                            raise RuntimeError(f"Missing {name} gradient")
                        norms[name] = parameter.grad.float().norm().item()
                        if not math.isfinite(norms[name]) or norms[name] == 0:
                            raise RuntimeError(f"Nonfinite/zero {name} gradient norm")
                    if trainer.model.yaml.get("hraf_p2"):
                        hraf = trainer.model.model[22]
                        for name, parameter in (("HRAF_kernel", hraf.faus.kernel_encoder.weight),
                                                ("HRAF_detail", hraf.detail.conv.weight),
                                                ("HRAF_global_gate", hraf.global_gate[-1].weight),
                                                ("HRAF_local_gate", hraf.local_gate[-1].weight)):
                            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                                raise RuntimeError(f"Missing/nonfinite {name} gradient")
                            norms[name] = parameter.grad.float().norm().item()
                            if not math.isfinite(norms[name]) or norms[name] == 0:
                                raise RuntimeError(f"Nonfinite/zero {name} gradient norm")
                    if any(not math.isfinite(n) or not n > 0 for n in output_norms):
                        raise RuntimeError("A detection level received no loss gradient")
                    torch.cuda.synchronize()
                    measurement = dict(batch=index, loss_items=items.detach().tolist(), total_loss=total.item(),
                                       feature_outputs=[list(p.shape) for p in captured], P2_gradient_norms=norms,
                                       unscaled_output_gradient_norms_P2_P3_P4_P5=output_norms, amp_attempts=amp_attempts,
                                       actual_assignment=assigned[0], diagnostic_iteration_seconds=time.perf_counter() - tick,
                                       allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(),
                                       peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                       peak_reserved_bytes=torch.cuda.max_memory_reserved(), nan_inf=False)
                    report["batches"].append(measurement)
                    save()
                    captured.clear()
                    assigned.clear()
                    del raw, batch, total, items
                    trainer.optimizer.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    measurement["released_allocated_bytes"] = torch.cuda.memory_allocated()
                    save()
            finally:
                assigner.forward = original_assignment
                for handle in handles:
                    handle.remove()
                handles.clear()
            if len(report["batches"]) != batches:
                raise RuntimeError("Insufficient real batches")
            trainer.ema.update(trainer.model)
            trainer.ema.update_attr(trainer.model, include=["yaml", "nc", "args", "names", "stride", "class_weights"])
            assert_four_scale(trainer.ema.ema)
            trainer.epoch, trainer.loss_items = 0, torch.zeros(3, device=trainer.device)
            trainer.validator.dataloader = LimitedLoader(trainer.test_loader)
            validation = trainer.validator(trainer=trainer)
            if not all(torch.isfinite(torch.tensor(v)) for v in validation.values()):
                raise RuntimeError("Nonfinite EMA validation")
            report["real_validation_batch_completed"] = True
            report["one_batch_ema_validation"] = validation
            report["validation_note"] = "One actual batch; diagnostic metrics are not benchmark scores."
            checkpoint = output / "diagnostic_ema.pt"
            torch.save(dict(model=None, ema=copy.deepcopy(trainer.ema.ema).cpu().half(),
                            train_args=vars(trainer.args), epoch=-1, preflight_only=True), checkpoint)
            loaded = YOLOWorld(str(checkpoint))
            assert_four_scale(loaded.model)
            report["checkpoint_four_scale_verified"] = True
            # Use the unchanged validator for an actual saved-checkpoint validation batch.
            checkpoint_loader = trainer.get_dataloader(trainer.testset, batch_size=8, rank=-1, mode="val")
            bounded = LimitedLoader(checkpoint_loader)
            validator_class = loaded._smart_load("validator")

            class GuardedValidator(validator_class):
                def init_metrics(self, model):
                    from ultralytics.nn.autobackend import AutoBackend
                    assert_four_scale(model.model if isinstance(model, AutoBackend) else model)
                    return super().init_metrics(model)

            validator = GuardedValidator(dataloader=bounded, save_dir=output / "checkpoint_validation",
                                         args=dict(data=str(snapshot / recipe["data"]), imgsz=imgsz, batch=8,
                                                   device="0", conf=metadata["validation"]["conf"],
                                                   iou=metadata["validation"]["iou"], plots=False))
            validator(model=loaded.model)
            report["saved_checkpoint_validation_batch_completed"] = True
            # Tiny diagnostic checkpoint is temporary; do not keep tens of MB per preflight.
            checkpoint.unlink()
            report["diagnostic_checkpoint"] = "round-trip verified then removed; no trained result saved"
            report["python_warnings"] = [str(w.message) for w in caught]
        memory = [b["released_allocated_bytes"] for b in report["batches"]]
        report["released_memory_delta_bytes"] = memory[-1] - memory[0]
        report["warnings"].append("Three initialization batches cannot establish long-term memory stability or score gain.")
        if memory[-1] > memory[0]:
            report["warnings"].append("Released GPU allocations grew; inspect shapes, caches and dictionary state before approval.")
        if digest(metadata["weights"]) != metadata["weights_sha256"]:
            raise RuntimeError("Checkpoint changed during preflight")
        report.update(status="passed", total_seconds=time.perf_counter() - started)
        save()
        print(f"Passing preflight: {path}. Check the report before official submission.", flush=True)
    except Exception as error:
        for handle in handles:
            handle.remove()
        report.update(status="failed", error=str(error), traceback=traceback.format_exc())
        if (output / "transfer_report.json").is_file():
            import json
            report["transfer"] = json.loads((output / "transfer_report.json").read_text(encoding="utf-8"))
        save()
        raise
    finally:
        LOGGER.removeHandler(logger_handler)
        checkpoint = output / "diagnostic_ema.pt"
        if checkpoint.is_file():
            checkpoint.unlink()
