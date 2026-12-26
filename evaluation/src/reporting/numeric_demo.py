"""Fixed two-variable regression for telemetry tests; no external data or model inputs."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from evaluation.src.reporting.monitoring import RunMonitor, finite


def _config(seed, epochs, device):
    import torch

    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError('seed must be an integer in [0, 2**31)')
    if type(epochs) is not int or not 1 <= epochs <= 1000:
        raise ValueError('epochs must be in [1, 1000]')
    if device not in ('cpu', 'cuda') or (device == 'cuda' and not torch.cuda.is_available()):
        raise ValueError('requested device is unavailable')
    source = Path(__file__).read_text(encoding='utf-8')
    return dict(task='synthetic-polynomial/v1', seed=seed, epochs=epochs, batch=16,
                train=96, validation=32, test=32, lr=0.035, momentum=0.6,
                device=device, torch_version=str(torch.__version__),
                source_sha256=sha256(source.encode()).hexdigest())


def _dataset(cfg):
    import torch

    generator = torch.Generator().manual_seed(cfg['seed'])
    n = cfg['train'] + cfg['validation'] + cfg['test']
    a, b = (2 * torch.rand(2, n, generator=generator) - 1).unbind()
    x = torch.stack((a, b, a * b, torch.ones_like(a)), dim=1)
    y = 2 * a - 0.5 * b + 1.25 * a * b + 0.2
    cfg['data_sha256'] = sha256(x.numpy().tobytes() + y.numpy().tobytes()).hexdigest()
    return x.to(cfg['device']), y.to(cfg['device'])


def _read_checkpoint(path, digest, cfg):
    import torch
    from safetensors.torch import load

    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
        raise ValueError('invalid demo checkpoint')
    with path.open('rb') as f:
        data = f.read(65537)
    if len(data) > 65536 or sha256(data).hexdigest() != digest:
        raise ValueError('checkpoint SHA-256 mismatch')
    tensors = load(data)
    expected = {'current', 'velocity', 'best', 'state'}
    if set(tensors) != expected:
        raise ValueError('unexpected checkpoint keys')
    for key in ('current', 'velocity', 'best'):
        t = tensors[key]
        if t.shape != (4,) or t.dtype != torch.float32 or not torch.isfinite(t).all():
            raise ValueError(f'bad checkpoint tensor: {key}')
    state = tensors['state']
    if state.ndim != 1 or state.dtype != torch.uint8:
        raise ValueError('bad checkpoint state')
    meta = json.loads(bytes(state.tolist()))
    if meta.get('config') != cfg:
        raise ValueError('checkpoint configuration, source or dataset mismatch')
    epoch, best_epoch = meta['epoch'], meta['best_epoch']
    if not (type(epoch) is type(best_epoch) is int and 1 <= best_epoch <= epoch < cfg['epochs']):
        raise ValueError('checkpoint is not a resumable epoch boundary')
    if finite(meta['best_loss'], 'checkpoint best loss') < 0:
        raise ValueError('invalid best loss')
    return tensors, meta


def _checkpoint(monitor, weights, optimizer, best, meta):
    import torch
    from safetensors.torch import save

    state = json.dumps(meta, allow_nan=False, sort_keys=True).encode()
    data = save({'state': torch.tensor(list(state), dtype=torch.uint8),
                 'current': weights.detach().cpu(), 'best': best.cpu(),
                 'velocity': optimizer.state[weights]['momentum_buffer'].detach().cpu()})
    filename = 'epoch-%04d.safetensors' % meta['epoch']
    with (monitor.directory / filename).open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    monitor.checkpoint(filename)


def _paired_numeric_check(x, y, weights):
    """Four masks on the same synthetic test rows, not four separately fitted models."""
    import torch

    errors = {}
    for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
        mask = weights.new_tensor([a, b, a * b, 1])
        errors[f'{a}{b}'] = ((x * mask) @ weights - y).square()
    effect = errors['11'] - errors['01'] - errors['10'] + errors['00']
    return dict(n=len(y), metric='MSE', selection='minimum_validation_loss',
                comparison='paired test input masking, no refitting',
                mse={k: finite(torch.mean(t), k) for k, t in errors.items()},
                paired_interaction=finite(effect.mean(), 'interaction'))


def run(out, *, seed=17, epochs=6, stop_after=None, device='cpu', progress='auto',
        tensorboard=True, resume=None, digest=None):
    import torch

    cfg = _config(seed, epochs, device)
    if (resume is None) != (digest is None):
        raise ValueError('provide both --resume and --sha256')
    stop = epochs if stop_after is None else stop_after
    x, y = _dataset(cfg)
    n = cfg['train']
    split = n + cfg['validation']
    steps = n // cfg['batch']
    prev = 0
    weights = torch.nn.Parameter(torch.zeros(4, device=device))
    opt = torch.optim.SGD([weights], lr=cfg['lr'], momentum=cfg['momentum'])
    best, best_loss, best_epoch = None, float('inf'), 0
    if resume is not None:
        state, meta = _read_checkpoint(resume, digest, cfg)
        prev, best_epoch, best_loss = meta['epoch'], meta['best_epoch'], meta['best_loss']
        with torch.no_grad():
            weights.copy_(state['current'])
        opt.state[weights]['momentum_buffer'] = state['velocity'].to(device)
        best = state['best'].to(device)
    if type(stop) is not int or not prev < stop <= epochs:
        raise ValueError('stop-after must be after resume epoch and at most the planned epochs')
    with RunMonitor(out, config=cfg, device=device, total=epochs * steps, initial=prev * steps,
                    progress=progress, tensorboard=tensorboard, parent_sha256=digest) as monitor:
        for epoch in range(prev + 1, stop + 1):
            # Independent epoch seeds make restarts insensitive to other RNG consumers.
            order = torch.randperm(n, generator=torch.Generator().manual_seed(cfg['seed'] + epoch))
            total = 0.0
            for idx in order.to(device).split(cfg['batch']):
                opt.zero_grad(set_to_none=True)
                loss = (x[idx] @ weights - y[idx]).square().mean()
                value = finite(loss.detach(), 'loss')
                loss.backward()
                norm = finite(weights.grad.norm(), 'gradient norm')
                opt.step()
                if not torch.isfinite(weights).all():
                    raise FloatingPointError('non-finite parameters')
                total += value * len(idx)
                monitor.update(epoch=epoch, loss=value, grad_norm=norm,
                               lr=opt.param_groups[0]['lr'], samples=len(idx))
            with torch.no_grad():
                val = finite((x[n:split] @ weights - y[n:split]).square().mean(), 'validation')
                if val < best_loss:
                    best, best_loss, best_epoch = weights.detach().clone(), val, epoch
            monitor.validation(epoch=epoch, train_loss=total / n, val_loss=val, best_loss=best_loss)
            _checkpoint(monitor, weights, opt, best, dict(config=cfg, epoch=epoch,
                                                         best_epoch=best_epoch, best_loss=best_loss))
        summary = dict(evidence='synthetic_only', best_epoch=best_epoch, best_loss=best_loss)
        if stop == epochs:
            summary['test'] = _paired_numeric_check(x[split:], y[split:], best)
        monitor.finish(paused=stop < epochs, **summary)
    return json.loads((Path(out) / 'status.json').read_bytes())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--stop-after', type=int, help='pause at this absolute epoch')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--progress', choices=('auto', 'on', 'off'), default='auto')
    p.add_argument('--no-tensorboard', dest='tensorboard', action='store_false')
    p.add_argument('--resume', type=Path)
    p.add_argument('--sha256', dest='digest')
    try:
        status = run(**vars(p.parse_args(argv)))
    except (ImportError, OSError, ValueError, RuntimeError, FloatingPointError) as exc:
        print(f'monitor-demo: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(status, ensure_ascii=False, allow_nan=False))
    return 0
