"""Scalar telemetry only. Importing this module does not import a training framework."""

from contextlib import ExitStack
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic, time


def progress_bar(mode, **kwargs):
    if mode not in ('auto', 'on', 'off'):
        raise ValueError('invalid progress setting')
    if mode == 'off' or (mode == 'auto' and not sys.stderr.isatty()):
        return None
    from tqdm import tqdm
    return tqdm(file=sys.stderr, dynamic_ncols=True, **kwargs)


def finite(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise FloatingPointError(f'non-finite {name}')
    return value


def write_json(path, obj):
    """Replace a small status file only after the new contents have been flushed."""
    payload = json.dumps(obj, allow_nan=False, ensure_ascii=False, indent=2) + '\n'
    temp = path.with_suffix('.partial')
    with temp.open('x', encoding='utf-8', newline='\n') as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


class RunMonitor:
    """One new directory per run or resume segment. Steps are absolute counters."""

    def __init__(self, directory, *, config, total, initial=0, progress='auto',
                 tensorboard=True, device='cpu', parent_sha256=None):
        if not (type(total) is int and type(initial) is int and 0 <= initial < total):
            raise ValueError('expected 0 <= initial < total')
        self.directory = Path(directory)
        self.step = self.initial = initial
        self.total = total
        self.progress, self.device = progress, device
        self.tensorboard = tensorboard
        self.info = dict(schema='scalar-monitor/v1', config=config, device=device,
                         total_steps=total, initial_step=initial, parent_sha256=parent_sha256,
                         tensorboard=tensorboard, checkpoint=None)
        self._stack = ExitStack()
        self._writer = self._bar = self._stream = None
        self._end = None

    def _status(self, state, **fields):
        write_json(self.directory / 'status.json', dict(self.info, state=state,
                   step=self.step, updated_unix=time(), **fields))

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=False)
        try:
            import psutil
            self._process = psutil.Process()
            self._stream = self._stack.enter_context(
                (self.directory / 'metrics.jsonl').open('x', encoding='utf-8', buffering=1))
            self._bar = progress_bar(self.progress, total=self.total, initial=self.step,
                                     desc='Train', unit='step')
            if self._bar is not None:
                self._stack.callback(self._bar.close)
            if self.tensorboard:
                from tensorboardX import SummaryWriter
                self._writer = SummaryWriter(str(self.directory / 'events'))
                self._stack.callback(self._writer.close)
            self._start = self._previous = monotonic()
            self._status('running')
            return self
        except BaseException as error:
            self._stack.close()
            self._status('failed', error=type(error).__name__)
            raise

    def _write(self, kind, values):
        if self._end is not None:
            raise RuntimeError('run already finished')
        values = {k: finite(v, k) for k, v in values.items()}
        record = dict(kind=kind, step=self.step, elapsed_s=monotonic() - self._start,
                      unix_time=time(), metrics=values)
        self._stream.write(json.dumps(record, allow_nan=False) + '\n')
        if self._writer:
            for name, value in values.items():
                self._writer.add_scalar(f'{kind}/{name}', value, self.step)

    def update(self, *, epoch, loss, lr, grad_norm, samples):
        if self.step >= self.total or self._end is not None:
            raise RuntimeError('no further steps permitted')
        if type(samples) is not int or samples <= 0 or type(epoch) is not int or epoch <= 0:
            raise ValueError('invalid epoch or sample count')
        loss, lr, grad_norm = finite(loss, 'loss'), finite(lr, 'lr'), finite(grad_norm, 'grad_norm')
        if grad_norm < 0 or lr < 0:
            raise ValueError('negative norm or learning rate')
        now = monotonic()
        duration = max(now - self._previous, 1e-9)
        metrics = dict(epoch=epoch, loss=loss, lr=lr, grad_norm=grad_norm,
                       samples_per_s=samples / duration, step_s=duration,
                       rss_mib=self._process.memory_info().rss / 2**20)
        if str(self.device).startswith('cuda'):
            import torch
            metrics.update(gpu_allocated_mib=torch.cuda.memory_allocated(self.device) / 2**20,
                           gpu_reserved_mib=torch.cuda.memory_reserved(self.device) / 2**20,
                           gpu_peak_mib=torch.cuda.max_memory_allocated(self.device) / 2**20)
        self.step += 1
        self._write('train', metrics)
        if self._bar is not None:
            self._bar.set_postfix(epoch=epoch, loss=f'{loss:.5g}', lr=f'{lr:.3g}',
                                  grad=f'{grad_norm:.3g}', refresh=False)
            self._bar.update(1)
        self._previous = monotonic()

    def validation(self, *, epoch, train_loss, val_loss, best_loss):
        self._write('validation', dict(epoch=epoch, train_loss=train_loss,
                                       loss=val_loss, best_loss=best_loss))
        self._stream.flush()
        os.fsync(self._stream.fileno())
        if self._writer:
            self._writer.flush()
        self._previous = monotonic()

    def checkpoint(self, filename):
        path = self.directory / filename
        if path.parent != self.directory or not path.is_file() or path.is_symlink():
            raise ValueError('checkpoint must be a regular file in this run')
        with path.open('rb') as handle:
            digest = sha256()
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(block)
        self.info['checkpoint'] = dict(file=filename, sha256=digest.hexdigest(), step=self.step)
        self._status('running')
        self._previous = monotonic()

    def finish(self, *, paused=False, **summary):
        if self._end is not None or (self.step < self.total) != paused:
            raise ValueError('finish state inconsistent with completed steps')
        if paused and (self.info['checkpoint'] or {}).get('step') != self.step:
            raise ValueError('pause requires a current checkpoint')
        json.dumps(summary, allow_nan=False)
        self._end = ('paused' if paused else 'completed', summary)

    def __exit__(self, exc_type, error, traceback):
        try:
            self._stack.close()
            if error is None and self._end is None:
                raise RuntimeError('run closed without finish()')
        except BaseException as close_error:
            self._status('failed', error=type(close_error).__name__)
            raise
        if error is not None:
            state = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
            self._status(state, error=type(error).__name__)
        else:
            state, summary = self._end
            self._status(state, summary=summary)
