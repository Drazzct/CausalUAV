"""Model-owned WIoU-v3 state, synchronized across training ranks only."""
import torch
from torch import nn
import torch.distributed as dist


class WIoUState(nn.Module):
    def __init__(self, momentum=1 - .5 ** (1 / 7000)):
        super().__init__()
        self.momentum = momentum
        self.register_buffer('mean', torch.tensor(1., dtype=torch.float32))
        self.register_buffer('updates', torch.tensor(0, dtype=torch.long))

    def _apply(self, fn):
        saved_mean = self.mean.clone()
        super()._apply(fn)
        self.mean = saved_mean.to(device=self.mean.device, dtype=torch.float32)  # EMA/save-to-half must not quantize this running statistic.
        return self

    @torch.no_grad()
    def update(self, errors, enabled):
        if not self.training or not enabled:
            return
        # Every training rank enters, including a rank with zero assigned positives.
        values = torch.stack((errors.detach().float().sum(), errors.new_tensor(errors.numel(), dtype=torch.float32)))
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(values, op=dist.ReduceOp.SUM)
        # A skipped AMP optimizer step cannot undo a poisoned running mean.
        # Check after the collective so every rank takes the same error path.
        if not torch.isfinite(values).all() or not torch.isfinite(self.mean):
            raise RuntimeError('Nonfinite training inputs/state for WIoU; running statistics were not updated')
        valid = values[1] > 0
        candidate = self.mean * (1-self.momentum) + self.momentum * values[0] / values[1].clamp_min(1)
        self.mean.copy_(torch.where(valid, candidate, self.mean))
        self.updates.add_(valid.long())

    def scale(self, errors):
        beta = errors.detach().float() / self.mean.clamp_min(1e-6)
        return beta / (3 * torch.pow(1.9, beta - 3))
