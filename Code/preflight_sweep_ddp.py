"""Two-GPU smoke test: uneven/empty foreground, rank-zero validation, serialization."""
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist
from ultralytics.utils.wiou_state import WIoUState


def main():
    local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl')
    state = WIoUState(momentum=.5).cuda().train()
    values = torch.tensor([.2,.6] if local==0 else [.8], device='cuda')
    state.update(values, enabled=True)
    torch.testing.assert_close(state.mean, torch.tensor(23/30, device='cuda'))
    state.update(torch.tensor([] if local==0 else [.4], device='cuda'), enabled=True)
    torch.testing.assert_close(state.mean, torch.tensor(7/12, device='cuda'))
    if local==0:
        # Must not enter a collective when the other rank is waiting at a barrier.
        state.eval(); state.update(torch.tensor([.99], device='cuda'), enabled=True)
        torch.testing.assert_close(state.mean, torch.tensor(7/12, device='cuda'))
        state.train()
    dist.barrier()
    state.update(torch.empty(0, device='cuda'), enabled=True)
    assert state.updates.item()==2
    before={k:v.clone() for k,v in state.state_dict().items()}
    try:
        state.update(torch.tensor([float('nan')] if local==1 else [.2],device='cuda'),enabled=True)
    except RuntimeError as error:
        assert 'Nonfinite training inputs/state' in str(error)
    else:
        raise AssertionError('Both ranks must reject a nonfinite observation on either rank')
    for key,value in before.items():
        torch.testing.assert_close(state.state_dict()[key],value,rtol=0,atol=0)
    gathered = [torch.zeros_like(state.mean) for _ in range(2)]
    dist.all_gather(gathered, state.mean)
    torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)
    if local==0:
        destination=Path(os.environ['SWEEP_DDP_REPORT'])
        destination.write_text(json.dumps(dict(status='passed', ranks=2, mean=state.mean.item(),
                                               updates=state.updates.item(), rank_zero_eval_safe=True,
                                               nonfinite_rank_rejected_without_state_change=True),indent=2)+'\n')
        print('WIOU DDP PREFLIGHT PASSED', flush=True)
    dist.destroy_process_group()


if __name__=='__main__': main()
