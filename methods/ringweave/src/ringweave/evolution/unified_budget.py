"""Opt-in, in-memory attempt and resource authorization for trusted callers.

One live process, one instance, one lock: never combine with other ledgers as if
those separate locks formed a transaction. No persistence, fork, cross-process,
asynchronous interruption, exactly-once external execution, or hard resource
limit is provided. The caller retains an exact request ID *before* reserve and
must only execute when start returns NEW, at most once. If a receipt is lost,
lookup by ID; ALREADY never authorizes execution. After NEW, reserve/start of
other IDs is blocked until outcome and all actual resource costs are known;
this deliberately serializes execution. Cancellation of unstarted IDs and
reconciliation remain possible. Actual measurements and conclusions are caller
assertions, never inferred from reservations or outcome. IDs/configuration are
retained, so do not put secrets in them. A caller must settle even on failure.
Synchronous publication exceptions leave either the complete old or new root.
"""
from dataclasses import dataclass, field, replace
from threading import Lock


class UnifiedError(ValueError):
    """Invalid input, conflict, unavailable capacity, or blocked transition."""


def _identifier(value):
    if type(value) is not str or not value or value != value.strip():
        raise UnifiedError('identifiers must be exact nonempty trimmed strings')


def _amounts(value, *, unknown=False, empty=False):
    if type(value) is not dict or (not value and not empty):
        raise UnifiedError('amounts must be a nonempty exact dict')
    result = []
    for key, amount in value.items():
        _identifier(key)
        if not (unknown and amount is None):
            if type(amount) is not int or amount < 0:
                raise UnifiedError('amounts must be exact nonnegative integers')
        result.append((key, amount))
    return tuple(sorted(result))


@dataclass(frozen=True, slots=True)
class Record:
    request_id: str = field(repr=False)
    configuration: str = field(repr=False)
    estimate: tuple
    state: str
    initial_outcome: str = ''
    initial_actual: tuple = ()
    outcome: str = ''
    actual: tuple = ()


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Point-in-time immutable ledger view, not an authorization decision.

    ``blocked`` means an authorization is unsettled or a settled outcome or
    cost is unknown. False does not imply capacity or permission to execute:
    attempt capacity may be exhausted, known costs may exceed limits, and
    request identity or state can independently prevent reserve/start.
    ``unknown_dimensions`` counts None values in settled records only; it does
    not include actual costs of authorized work that is still running.
    """
    limits: tuple
    spent: tuple
    reserved: tuple
    unknown_dimensions: tuple
    committed_attempts: int
    authorized_attempts: int
    blocked: bool
    records: tuple


class UnifiedBudget:
    """Atomic authorization and accounting; no user callbacks while locked.

    reserve(id, config, estimate) binds ID/config/all dimensions forever.
    start(id) -> 'NEW' exactly once; 'ALREADY' is never permission. A lost NEW
    receipt leaves AUTHORIZED in the root and blocks other reserve/start calls.
    cancel(id) only cancels an unstarted reservation, retaining its ID.
    settle(id, outcome, actual) records 'success', 'failure' or 'unknown' and
    each dimension as an exact nonnegative integer or None; it is repeatable
    only with the identical original payload. resolve(id, actual, outcome=None)
    fills confirmed unknown values and/or unknown outcome; repeat identical
    confirmations are idempotent, conflicts rejected. None is never zero.
    Blocked operations raise UnifiedError; read/identical retry/cancel allowed.
    Resource costs may exceed estimates or limits and are never clamped.
    """
    def __init__(self, attempt_limit, limits):
        if type(attempt_limit) is not int or attempt_limit < 0:
            raise UnifiedError('attempt_limit must be an exact nonnegative integer')
        self._limits = _amounts(limits)
        self._attempt_limit = attempt_limit
        self._root = ()
        self._lock = Lock()

    def __copy__(self):
        raise TypeError('UnifiedBudget cannot be copied')

    def __deepcopy__(self, memo):
        raise TypeError('UnifiedBudget cannot be copied')

    def _publish(self, root):
        self._root = root

    def _find(self, request_id):
        return next((r for r in self._root if r.request_id == request_id), None)

    def _change(self, previous, updated):
        self._publish(tuple(updated if r is previous else r for r in self._root))
        return updated

    def _blocked(self):
        return any(r.state == 'authorized' or
                   (r.state == 'settled' and
                    (r.outcome == 'unknown' or any(v is None for _, v in r.actual)))
                   for r in self._root)

    def _totals(self):
        spent = {k: 0 for k, _ in self._limits}
        reserved = {k: 0 for k, _ in self._limits}
        unknown = {k: 0 for k, _ in self._limits}
        for r in self._root:
            if r.state in ('reserved', 'authorized'):
                for k, v in r.estimate:
                    reserved[k] += v
            elif r.state == 'settled':
                for k, v in r.actual:
                    if v is None:
                        unknown[k] += 1
                    else:
                        spent[k] += v
        return spent, reserved, unknown

    def lookup(self, request_id):
        _identifier(request_id)
        with self._lock:
            return self._find(request_id)

    def snapshot(self):
        """Return a consistent view, not a capacity or execution permit.

        ``blocked`` reports unresolved authorization/outcome/cost only; false
        does not guarantee reserve or start can succeed. Known resource overage,
        attempt limits, identity and state may still reject them. Per-dimension
        unknown counts exclude the actual costs of currently authorized work.
        """
        with self._lock:
            spent, reserved, unknown = self._totals()
            return Snapshot(self._limits, tuple(spent.items()), tuple(reserved.items()),
                            tuple(unknown.items()),
                            sum(r.state != 'cancelled' for r in self._root),
                            sum(r.state in ('authorized', 'settled') for r in self._root),
                            self._blocked(), self._root)

    def reserve(self, request_id, configuration, estimate):
        _identifier(request_id)
        _identifier(configuration)
        values = _amounts(estimate)
        if tuple(k for k, _ in values) != tuple(k for k, _ in self._limits):
            raise UnifiedError('estimate must exactly cover all resources')
        with self._lock:
            old = self._find(request_id)
            if old is not None:
                if old.configuration != configuration or old.estimate != values:
                    raise UnifiedError('request ID conflicts with its binding')
                return old
            if self._blocked():
                raise UnifiedError('unfinished authorization blocks reservations')
            if sum(r.state != 'cancelled' for r in self._root) >= self._attempt_limit:
                raise UnifiedError('attempt capacity exhausted')
            spent, reserved, _ = self._totals()
            if any(spent[k] + reserved[k] + v > limit
                   for (k, limit), (_, v) in zip(self._limits, values)):
                raise UnifiedError('resource capacity exhausted')
            record = Record(request_id, configuration, values, 'reserved')
            self._publish(self._root + (record,))
            return record

    def start(self, request_id):
        _identifier(request_id)
        with self._lock:
            old = self._find(request_id)
            if old is None:
                raise UnifiedError('unknown ID')
            if old.state in ('authorized', 'settled'):
                return 'ALREADY'
            if old.state != 'reserved':
                raise UnifiedError('cancelled ID cannot start')
            if self._blocked():
                raise UnifiedError('unfinished authorization blocks starts')
            spent, reserved, _ = self._totals()
            if any(spent[k] + reserved[k] > limit for k, limit in self._limits):
                raise UnifiedError('resources exceed limit')
            self._change(old, replace(old, state='authorized'))
            return 'NEW'

    def cancel(self, request_id):
        _identifier(request_id)
        with self._lock:
            old = self._find(request_id)
            if old is None:
                raise UnifiedError('unknown ID')
            if old.state == 'cancelled':
                return old
            if old.state != 'reserved':
                raise UnifiedError('only unstarted reservations may be cancelled')
            return self._change(old, replace(old, state='cancelled'))

    def settle(self, request_id, outcome, actual):
        _identifier(request_id)
        if type(outcome) is not str or outcome not in ('success', 'failure', 'unknown'):
            raise UnifiedError('invalid outcome')
        values = _amounts(actual, unknown=True)
        if tuple(k for k, _ in values) != tuple(k for k, _ in self._limits):
            raise UnifiedError('actual must exactly cover all resources')
        with self._lock:
            old = self._find(request_id)
            if old is None:
                raise UnifiedError('unknown ID')
            if old.state == 'settled':
                if old.initial_outcome == outcome and old.initial_actual == values:
                    return old
                raise UnifiedError('conflicting settlement')
            if old.state != 'authorized':
                raise UnifiedError('only authorized work may be settled')
            return self._change(old, replace(old, state='settled', initial_outcome=outcome,
                                              initial_actual=values, outcome=outcome,
                                              actual=values))

    def resolve(self, request_id, actual, *, outcome=None):
        _identifier(request_id)
        values = _amounts(actual, empty=True)
        if outcome is not None and (type(outcome) is not str or outcome not in ('success', 'failure')):
            raise UnifiedError('invalid conclusion')
        if not values and outcome is None:
            raise UnifiedError('resolution must confirm something')
        with self._lock:
            old = self._find(request_id)
            if old is None or old.state != 'settled':
                raise UnifiedError('only settled work may be resolved')
            current = dict(old.actual)
            for key, value in values:
                if key not in current or (current[key] is not None and current[key] != value):
                    raise UnifiedError('conflicting or invalid resource confirmation')
                current[key] = value
            if outcome is not None and old.outcome not in ('unknown', outcome):
                raise UnifiedError('conflicting conclusion')
            result = replace(old, actual=tuple(sorted(current.items())),
                             outcome=old.outcome if outcome is None else outcome)
            if result == old:
                return old
            return self._change(old, result)