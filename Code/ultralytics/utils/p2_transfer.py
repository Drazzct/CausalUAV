"""HRCD-1 transfer from the original three-scale World model by semantic scale."""

import torch


def transfer_p2_weights(target, source):
    """Preserve layers 0:22 and map old P3/P4/P5 predictors to new slots 1/2/3.

    Never match unrelated layers by shape alone. A four-scale source follows the
    ordinary load path instead; this function accepts only the reviewed topology.
    Returns a detailed, serializable coverage report (parameter counts exclude buffers).
    """
    from ultralytics.nn.modules.head import WorldDetect

    old, new = source.model, target.model
    if (len(old) != 23 or len(new) != 26 or not isinstance(old[-1], WorldDetect)
            or not isinstance(new[-1], WorldDetect) or old[-1].nl != 3 or new[-1].nl != 4
            or old[-1].f != [15, 18, 21] or new[-1].f != [24, 15, 18, 21]):
        raise ValueError("HRCD-1 transfer requires original P3/P4/P5 topology and the additive P2 topology")
    if not torch.equal(old[-1].stride.cpu(), torch.tensor([8., 16., 32.])) or not torch.equal(
        new[-1].stride.cpu(), torch.tensor([4., 8., 16., 32.])
    ):
        raise ValueError("Unexpected semantic detection strides")
    source_state, target_state = source.state_dict(), target.state_dict()
    mapping, skipped = {}, {}
    for index in range(22):
        prefix = f"model.{index}."
        if type(old[index]) is not type(new[index]) or old[index].f != new[index].f:
            for key in target_state:
                if key.startswith(prefix):
                    skipped[key] = "source module type or feature connection differs"
            continue
        for key in target_state:
            if key.startswith(prefix):
                mapping[key] = key
    for key in target_state:
        if key.startswith("model.25."):
            suffix = key[len("model.25."):]
            parts = suffix.split(".")
            if parts[0] in ("cv2", "cv3", "cv4"):
                slot = int(parts[1])
                if slot == 0:
                    skipped[key] = "new P2 predictor"
                    continue
                parts[1] = str(slot - 1)
            mapping[key] = "model.22." + ".".join(parts)
    tensors, transferred = {}, {}
    for destination, origin in mapping.items():
        if origin not in source_state:
            skipped[destination] = "absent from source (e.g. local causal additions)"
        elif source_state[origin].shape != target_state[destination].shape:
            skipped[destination] = f"shape mismatch: source {list(source_state[origin].shape)}"
        else:
            tensors[destination] = source_state[origin].detach().to(dtype=target_state[destination].dtype)
            transferred[destination] = origin
    for key in target_state.keys() - tensors.keys() - skipped.keys():
        skipped[key] = "new P2 fusion block"
    target.load_state_dict(tensors, strict=False)
    parameters = dict(target.named_parameters())
    total = sum(p.numel() for p in parameters.values())
    copied = sum(parameters[k].numel() for k in tensors if k in parameters)
    initialized_counts = {key: parameters[key].numel() for key in skipped if key in parameters}
    reason_counts = {}
    for key, count in initialized_counts.items():
        reason_counts[skipped[key]] = reason_counts.get(skipped[key], 0) + count
    return dict(source_levels=[8, 16, 32], target_levels=[4, 8, 16, 32],
                target_parameters=total, transferred_parameters=copied,
                initialized_parameters=total - copied, parameter_coverage=copied / total,
                transferred=transferred, initialized=skipped,
                initialized_parameter_counts=initialized_counts, initialized_reason_counts=reason_counts)
