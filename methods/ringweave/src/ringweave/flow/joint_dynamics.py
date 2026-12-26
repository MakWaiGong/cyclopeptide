"""Joint endpoint supervision and event-driven discrete/coordinate integration.

Only ``make_joint_path`` accepts endpoint coordinates.  The loss exposes labels
to its objective, never to the model.  The sampler knows no endpoint: every
reveal is sampled from a fresh conditional prediction at the event's left limit.
The endpoint-posterior cross entropy is not a CTMC path likelihood.  Generated
tokens are not projected to valid chemistry; endpoint decoding is a separate
admission step.  All coordinate slots, including ghosts, always move.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from numbers import Real
from typing import Any

import torch
from torch.nn import functional as F

from .joint_schema import JointLayout


TIE_RULE = 'equal times in coordinate dtype are ordered by token_index'
_REQUIRED_CONTEXT = frozenset({
    'target_coordinates', 'target_elements', 'target_residues', 'interface_mask',
})
_OPTIONAL_CONTEXT = frozenset({'mode', 'retained_positions', 'retained_mask'})


@dataclass(frozen=True)
class JointState:
    tokens: torch.Tensor
    x: torch.Tensor
    t: torch.Tensor


@dataclass(frozen=True)
class JointPath:
    state: JointState
    endpoint_tokens: torch.Tensor
    target_velocity: torch.Tensor
    layout: JointLayout
    mode: str


@dataclass(frozen=True)
class JointLoss:
    total: torch.Tensor
    coordinate: torch.Tensor
    discrete: torch.Tensor
    prediction: Any


@dataclass(frozen=True)
class JointEvent:
    time: float
    token_index: int
    token: int
    model_call: int


@dataclass(frozen=True)
class JointStep:
    start_time: float
    end_time: float
    model_call: int
    tokens: tuple[int, ...]


@dataclass(frozen=True)
class JointSample:
    tokens: torch.Tensor
    x: torch.Tensor
    events: tuple[JointEvent, ...]
    steps: tuple[JointStep, ...]
    model_calls: int
    integrator: str
    max_step: float
    max_model_calls: int
    seed: int | None
    rng_state_before: torch.Tensor
    rng_state_after: torch.Tensor
    final_time: float
    tie_rule: str = TIE_RULE


class ModelCallBudgetExceeded(RuntimeError):
    """No call beyond ``model_calls == max_model_calls`` was dispatched."""

    def __init__(self, model_calls: int, max_model_calls: int):
        self.model_calls = model_calls
        self.max_model_calls = max_model_calls
        super().__init__(f'model call budget exhausted ({model_calls}/{max_model_calls})')


def _finite(tensor, name):
    if not torch.isfinite(tensor).all().item():
        raise ValueError(f'{name} must be finite')


def _float_tensor(value, name, *, reference=None, shape=None, check_finite=True):
    if not isinstance(value, torch.Tensor) or not value.is_floating_point():
        raise TypeError(f'{name} must be a floating Tensor')
    if reference is not None and (value.device != reference.device or value.dtype != reference.dtype):
        raise ValueError(f'{name} must match coordinates dtype and device')
    if shape is not None and tuple(value.shape) != shape:
        raise ValueError(f'{name} must have shape {shape}')
    if check_finite:
        _finite(value, name)
    return value


def _integer_tensor(value, name, device, shape, *, boolean=False, check_nonnegative=True):
    dtype = torch.bool if boolean else torch.long
    if not isinstance(value, torch.Tensor) or value.dtype != dtype:
        raise TypeError(f'{name} must be a {dtype} Tensor')
    if value.device != device or tuple(value.shape) != shape:
        raise ValueError(f'{name} has invalid shape or device')
    if not boolean and check_nonnegative and (value < 0).any().item():
        raise ValueError(f'{name} must be nonnegative')
    return value


def _layout(value):
    if not isinstance(value, JointLayout):
        raise TypeError('layout must be a JointLayout')
    return value


def _tokens(value, layout, device, *, allow_mask):
    _integer_tensor(value, 'tokens', device, (layout.num_tokens,))
    layout.validate_tokens(tuple(value.detach().cpu().tolist()), allow_mask=allow_mask)
    return value


def _mask(tokens, layout):
    return torch.cat((tokens[:-1] == layout.residue_mask_token,
                      (tokens[-1] == layout.closure_mask_token).reshape(1)))


def _mode(value):
    if type(value) is not str or value not in ('glob', 'repair'):
        raise ValueError("mode must be 'glob' or 'repair'")
    return value


def _scalar_number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite real number')
    return float(value)


def _time(value, reference, *, interior):
    if not isinstance(value, torch.Tensor):
        value = reference.new_tensor(_scalar_number(value, 'time'))
    _float_tensor(value, 'time', reference=reference, shape=())
    scalar = value.item()
    if not (0 < scalar < 1 if interior else 0 <= scalar <= 1):
        raise ValueError('time must be in (0,1)' if interior else 'time must be in [0,1]')
    return value


def _context(context, x, *, mode=None):
    if not isinstance(context, Mapping):
        raise TypeError('context must be a mapping of allowed target/repair fields')
    keys = set(context)
    if keys - (_REQUIRED_CONTEXT | _OPTIONAL_CONTEXT):
        raise ValueError('context contains unsupported fields (state and endpoint fields are forbidden)')
    if _REQUIRED_CONTEXT - keys:
        raise ValueError('context is missing required target fields')
    result = dict(context)
    actual_mode = _mode(result.get('mode', mode if mode is not None else 'glob'))
    if mode is not None and actual_mode != mode:
        raise ValueError('context mode does not match path mode')
    result['mode'] = actual_mode
    target = _float_tensor(result['target_coordinates'], 'target_coordinates', reference=x,
                           check_finite=False)
    if target.ndim != 2 or target.shape[1] != 3 or target.shape[0] == 0:
        raise ValueError('target_coordinates must have shape [M,3] with M>0')
    m = target.shape[0]
    interface = _integer_tensor(result['interface_mask'], 'interface_mask', x.device, (m,), boolean=True)
    if not interface.any().item():
        raise ValueError('interface_mask must select at least one target atom')
    # Unselected target/retained rows are absent conditions, not observations:
    # inspect their structure but never let their numerical values gate a call.
    _finite(target[interface], 'selected target_coordinates')
    for key in ('target_elements', 'target_residues'):
        _integer_tensor(result[key], key, x.device, (m,), check_nonnegative=False)
        if (result[key][interface] < 0).any().item():
            raise ValueError(f'selected {key} must be nonnegative')
    positions, mask = result.get('retained_positions'), result.get('retained_mask')
    if (positions is None) != (mask is None):
        raise ValueError('retained_positions and retained_mask must be supplied together')
    if positions is not None:
        _float_tensor(positions, 'retained_positions', reference=x, shape=tuple(x.shape),
                      check_finite=False)
        _integer_tensor(mask, 'retained_mask', x.device, (x.shape[0],), boolean=True)
        if actual_mode == 'glob' and mask.any().item():
            raise ValueError('global mode cannot have retained positions selected')
        _finite(positions[mask], 'selected retained_positions')
    return result


def _model_layout(model, x):
    if not isinstance(model, torch.nn.Module):
        raise TypeError('model must implement the joint protocol as a torch.nn.Module')
    try:
        layout = _layout(model.catalog.layout)
    except AttributeError as exc:
        raise TypeError('model must expose catalog.layout') from exc
    for tensor in (*model.parameters(), *model.buffers()):
        if tensor.device != x.device:
            raise ValueError('model and coordinates must use the same device')
        if tensor.is_floating_point():
            if tensor.dtype != x.dtype:
                raise ValueError('floating model tensors and coordinates must use the same dtype')
            _finite(tensor, 'model tensor')
    return layout


def _prediction(prediction, x, layout):
    try:
        _float_tensor(prediction.velocity, 'predicted velocity', reference=x, shape=tuple(x.shape))
        _float_tensor(prediction.residue_logits, 'residue_logits', reference=x,
                      shape=(layout.max_residues, layout.pad_token + 1))
        _float_tensor(prediction.closure_logits, 'closure_logits', reference=x,
                      shape=(layout.closure_mask_token,))
        valid = prediction.geometry_valid
    except AttributeError as exc:
        raise TypeError('model must return the JointPrediction protocol') from exc
    if not isinstance(valid, torch.Tensor) or valid.ndim != 1:
        raise ValueError('geometry_valid must be a one-dimensional bool Tensor')
    _integer_tensor(valid, 'geometry_valid', x.device, tuple(valid.shape), boolean=True)
    return prediction


def make_joint_path(endpoint_tokens, endpoint_x_extended, start_x, *, t,
                    reveal_uniforms, layout, mode):
    """Build one supervised path point, keeping labels outside its current state.

    All tensors must already share the coordinate dtype/device; no occupancy or
    real-length normalization is accepted.  Uniforms are explicit ``[N+1]``
    floats in (0,1), also in repair mode (where they do not change identities).
    This constructor does not sample any random source.
    """
    layout, mode = _layout(layout), _mode(mode)
    start = _float_tensor(start_x, 'start_x', shape=(layout.num_atom_slots, 3))
    endpoint = _float_tensor(endpoint_x_extended, 'endpoint_x_extended', reference=start,
                             shape=tuple(start.shape))
    labels = _tokens(endpoint_tokens, layout, start.device, allow_mask=False).clone()
    time = _time(t, start, interior=True)
    uniforms = _float_tensor(reveal_uniforms, 'reveal_uniforms', reference=start,
                             shape=(layout.num_tokens,))
    if not ((uniforms > 0) & (uniforms < 1)).all().item():
        raise ValueError('reveal_uniforms must be in (0,1)')
    tokens = labels.clone()
    if mode == 'glob':
        mask_tokens = torch.full_like(labels, layout.residue_mask_token)
        mask_tokens[-1] = layout.closure_mask_token
        tokens = torch.where(uniforms <= time, labels, mask_tokens)
    x = (1 - time) * start + time * endpoint
    velocity = endpoint - start
    _finite(x, 'interpolated coordinates')
    _finite(velocity, 'target velocity')
    return JointPath(JointState(tokens, x, time.clone()), labels, velocity, layout, mode)


def joint_flow_loss(model, path, context, *, coordinate_weight, discrete_weight):
    """Return weighted all-slot MSE and masked endpoint CE/(N+1).

    Weights are explicit nonnegative finite scalars, with at least one positive.
    Zero weights permit diagnostic ablations; ordinary global joint training
    should enable both.  No tensor from ``path`` other than current tokens/x/t
    reaches ``model``.  This function neither changes training flags nor disables
    autograd.
    """
    coordinate_weight = _scalar_number(coordinate_weight, 'coordinate_weight')
    discrete_weight = _scalar_number(discrete_weight, 'discrete_weight')
    if min(coordinate_weight, discrete_weight) < 0 or max(coordinate_weight, discrete_weight) == 0:
        raise ValueError('loss weights must be nonnegative and at least one must be positive')
    if not isinstance(path, JointPath) or not isinstance(path.state, JointState):
        raise TypeError('path must be a JointPath containing a JointState')
    layout, mode, state = _layout(path.layout), _mode(path.mode), path.state
    x = _float_tensor(state.x, 'state.x', shape=(layout.num_atom_slots, 3))
    if _model_layout(model, x) != layout:
        raise ValueError('path layout differs from model catalog layout')
    time = _time(state.t, x, interior=True)
    _tokens(state.tokens, layout, x.device, allow_mask=(mode == 'glob'))
    _tokens(path.endpoint_tokens, layout, x.device, allow_mask=False)
    _float_tensor(path.target_velocity, 'target_velocity', reference=x, shape=tuple(x.shape))
    masked = _mask(state.tokens, layout)
    if not torch.equal(state.tokens[~masked], path.endpoint_tokens[~masked]):
        raise ValueError('known path tokens must equal their endpoint labels')
    condition = _context(context, x, mode=mode)
    prediction = _prediction(model(tokens=state.tokens, x=x, t=time, **condition), x, layout)
    coordinate = (prediction.velocity - path.target_velocity).square().mean()
    discrete = x.new_zeros(())
    if masked[:-1].any().item():
        discrete = discrete + F.cross_entropy(prediction.residue_logits[masked[:-1]],
                                               path.endpoint_tokens[:-1][masked[:-1]], reduction='sum')
    if masked[-1].item():
        discrete = discrete + F.cross_entropy(prediction.closure_logits.unsqueeze(0),
                                               path.endpoint_tokens[-1:].reshape(1), reduction='sum')
    discrete = discrete / layout.num_tokens
    total = coordinate_weight * coordinate + discrete_weight * discrete
    for value, name in ((coordinate, 'coordinate loss'), (discrete, 'discrete loss'), (total, 'total loss')):
        _finite(value, name)
    return JointLoss(total, coordinate, discrete, prediction)


def _generator(x, seed, generator):
    if (seed is None) == (generator is None):
        raise ValueError('supply exactly one of seed or generator')
    if x.device.type not in ('cpu', 'cuda'):
        raise ValueError('sampling currently supports CPU and CUDA generators only')
    if seed is not None:
        if type(seed) is not int or not 0 <= seed < 2 ** 64:
            raise ValueError('seed must be an integer in [0,2**64)')
        generator = torch.Generator(device=x.device).manual_seed(seed)
    if not isinstance(generator, torch.Generator):
        raise TypeError('generator must be a torch.Generator')
    if generator.device != x.device:
        raise ValueError('generator and coordinates must use the same device')
    defaults = (torch.default_generator,)
    if x.device.type == 'cuda':
        defaults += tuple(torch.cuda.default_generators)
    if any(generator is default for default in defaults):
        raise ValueError('a private generator is required, not a global default generator')
    return generator


def _event_schedule(event_times, indices, x, generator):
    """Quantize once into model time dtype; reject rounded endpoints, never clamp."""
    count = len(indices)
    if event_times is None:
        values = torch.rand((count,), dtype=x.dtype, device=x.device, generator=generator)
        # torch.rand is [0,1).  Rejection of exact zero is an open-interval
        # discrete uniform draw, not an epsilon substitution or endpoint repair.
        zero = values == 0
        retries = 0
        while zero.any().item():
            if retries >= 128:
                raise RuntimeError('random source unavailable: zero event uniforms after 128 redraws')
            values[zero] = torch.rand((int(zero.sum().item()),), dtype=x.dtype,
                                      device=x.device, generator=generator)
            retries += 1
            zero = values == 0
    elif isinstance(event_times, torch.Tensor):
        values = _float_tensor(event_times, 'event_times', reference=x, shape=(count,))
    else:
        if isinstance(event_times, Mapping):
            if any(type(key) is not int for key in event_times) or set(event_times) != set(indices):
                raise ValueError('event_times keys must be exactly the unknown token indices')
            raw = [event_times[index] for index in indices]
        elif isinstance(event_times, Sequence) and not isinstance(event_times, (str, bytes)):
            raw = list(event_times)
            if len(raw) != count:
                raise ValueError('event_times must contain one time per unknown token')
        else:
            raise TypeError('event_times must be a mapping, sequence, or floating Tensor')
        raw = [_scalar_number(value, 'event time') for value in raw]
        if any(not 0 < value < 1 for value in raw):
            raise ValueError('event times must be in (0,1)')
        values = x.new_tensor(raw)
    if not ((values > 0) & (values < 1)).all().item():
        raise ValueError('event times must be finite and strictly in (0,1) in coordinate dtype')
    return sorted(zip(values.detach().cpu().tolist(), indices), key=lambda item: (item[0], item[1]))


def _next_time(current, target, max_step, x):
    upper = min(current + max_step, target)
    candidate = x.new_tensor(upper)
    # Round toward the current time if nearest rounding would cross a step or
    # event boundary.  Never increase a too-small step to an epsilon.
    if candidate.item() > upper or candidate.item() - current > max_step:
        candidate = torch.nextafter(candidate, x.new_tensor(current))
    following = candidate.item()
    if following <= current:
        raise ValueError('max_step is too small to advance time in coordinate dtype')
    return following


def sample_joint_flow(model, context, *, initial_x, seed=None, generator=None,
                      max_step, max_model_calls, initial_tokens=None,
                      event_times=None, method='euler'):
    """Integrate all slots and reveal tokens one event at a time.

    The only integrator is explicit Euler. ``event_times`` is an optional testing
    /replay schedule: a mapping keyed by every unknown token index, or a vector
    in increasing unknown-index order. Times are represented in coordinate dtype;
    equal represented times use increasing token index. Rounding to 0/1 is an
    error. There is no endpoint hazard multiplier or terminal argmax.

    A supplied private generator is advanced; seed creates a private generator.
    Global torch RNG state and each module's original training flag are restored
    even on failure. Calls are reserved before dispatch, including event calls.
    Failure raises without returning a partial object labeled as complete.
    ``geometry_valid`` is a model diagnostic, not chemical success.
    """
    if method != 'euler':
        raise ValueError("method must be 'euler'")
    max_step = _scalar_number(max_step, 'max_step')
    if max_step <= 0:
        raise ValueError('max_step must be positive')
    if type(max_model_calls) is not int or max_model_calls < 0:
        raise ValueError('max_model_calls must be a nonnegative integer')
    x = _float_tensor(initial_x, 'initial_x')
    layout = _model_layout(model, x)
    _float_tensor(x, 'initial_x', shape=(layout.num_atom_slots, 3))
    condition = _context(context, x)
    if initial_tokens is None:
        if condition['mode'] == 'repair':
            raise ValueError('repair requires fully known initial_tokens')
        tokens = torch.full((layout.num_tokens,), layout.residue_mask_token,
                            dtype=torch.long, device=x.device)
        tokens[-1] = layout.closure_mask_token
    else:
        tokens = _tokens(initial_tokens, layout, x.device,
                         allow_mask=(condition['mode'] == 'glob')).detach().clone()
    rng = _generator(x, seed, generator)
    rng_before = rng.get_state().clone()
    unknown = _mask(tokens, layout).nonzero(as_tuple=True)[0].cpu().tolist()
    schedule = _event_schedule(event_times, unknown, x, rng)
    x = x.detach().clone()
    flags = tuple((module, module.training) for module in model.modules())
    events, steps, calls = [], [], 0
    current = 0.0

    def predict(time):
        nonlocal calls
        if calls >= max_model_calls:
            raise ModelCallBudgetExceeded(calls, max_model_calls)
        calls += 1
        return _prediction(model(tokens=tokens, x=x, t=x.new_tensor(time), **condition), x, layout)

    def integrate(target):
        nonlocal x, current
        while current < target:
            following = _next_time(current, target, max_step, x)
            prediction = predict(current)
            x = x + x.new_tensor(following - current) * prediction.velocity
            _finite(x, 'integrated coordinates')
            steps.append(JointStep(current, following, calls, tuple(tokens.cpu().tolist())))
            current = following

    devices = [x.device.index] if x.device.type == 'cuda' else []
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            model.eval()
            for time, index in schedule:
                integrate(time)
                prediction = predict(time)  # Fresh left-limit call, never cached from a step.
                logits = (prediction.residue_logits[index] if index < layout.max_residues
                          else prediction.closure_logits)
                token = int(torch.multinomial(logits.softmax(dim=-1), 1, generator=rng).item())
                tokens[index] = token
                events.append(JointEvent(time, index, token, calls))
            integrate(1.0)
    finally:
        # Calling model.train(flag) here would destroy heterogeneous child flags.
        for module, training in flags:
            module.training = training
    return JointSample(tokens.detach().clone(), x.detach().clone(), tuple(events), tuple(steps),
                       calls, method, max_step, max_model_calls, seed, rng_before,
                       rng.get_state().clone(), current)
