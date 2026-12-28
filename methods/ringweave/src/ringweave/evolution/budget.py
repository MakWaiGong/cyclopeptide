"""Thread-safe, in-process global resource reservations, independent of scheduling.

A single instance may be shared across generations/threads in one process. It is
not durable or process/distributed safe. Amounts are nonnegative integer units
chosen by the caller (e.g. milliseconds or microdollars), never floating point.
Reservations must precede side effects; all executed work, including failures,
must be settled explicitly. The caller owns complete and truthful accounting.
"""
from dataclasses import dataclass
from threading import Lock
from types import MappingProxyType


def _token_id(token):
    if type(token) is not object:
        raise ValueError("token must be the exact built-in object returned by reserve")


def _amounts(values, name, *, nonempty=True, allow_unknown=False):
    if type(values) is not dict or (nonempty and not values):
        raise ValueError(f"{name} must be a nonempty dict")
    result = {}
    for key, value in values.items():
        if type(key) is not str or not key or key != key.strip():
            raise ValueError(f"{name} keys must be nonempty, trimmed strings")
        if not (allow_unknown and value is None):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} values must be nonnegative integers")
        result[key] = value
    return result


@dataclass(frozen=True)
class BudgetSnapshot:
    """Immutable point-in-time view; spent is a lower bound if unknown > 0."""
    limits: object
    spent: object
    reserved: object
    unknown: int
    open_reservations: int
    successes: int
    failures: int


class GlobalBudget:
    """Atomic multi-resource preflight and actual-cost ledger for one process.

    reserve requires all configured dimensions and returns a fresh opaque
    object identity token, or None if blocked. Retain the exact object; do not
    serialize or reconstruct it. Before *any* side effect, the caller must
    call start(token); False means it must not start and the reservation remains
    available for retry or cancel. Start atomically rechecks unknown costs and
    spent + all reservations against limits. It cannot prevent costs or stop
    work after start; concurrent started work can still exceed the limit.

    cancel only releases an unstarted reservation and must not be used after
    any side effect. A started task must be settled exactly once even on failure,
    using all known actual costs and None for unknown. Costs may exceed limits;
    unknown blocks all starts/reservations until resolve fills every unknown
    dimension. If a started task never settles, its reservation remains held.
    Accounting accuracy and obeying this protocol are caller responsibilities.
    """

    def __init__(self, limits):
        self._limits = _amounts(limits, "limits")
        self._spent = dict.fromkeys(self._limits, 0)
        self._reserved = dict.fromkeys(self._limits, 0)
        self._open = {}
        self._unknown = {}
        self._successes = self._failures = 0
        self._lock = Lock()

    def reserve(self, estimate):
        estimate = _amounts(estimate, "estimate")
        if estimate.keys() != self._limits.keys():
            raise ValueError("estimate must cover exactly the configured resources")
        with self._lock:
            if self._unknown or any(
                self._spent[k] + self._reserved[k] + estimate[k] > self._limits[k]
                for k in self._limits
            ):
                return None
            token = object()
            self._open[token] = (estimate, False)
            for k, value in estimate.items():
                self._reserved[k] += value
            return token

    def start(self, token):
        """Atomically authorize an unstarted reservation, or return False."""
        _token_id(token)
        with self._lock:
            if token not in self._open:
                raise ValueError("invalid or closed reservation")
            estimate, started = self._open[token]
            if started:
                raise ValueError("reservation already started")
            if self._unknown or any(
                self._spent[k] + self._reserved[k] > self._limits[k]
                for k in self._limits
            ):
                return False
            self._open[token] = (estimate, True)
            return True

    def cancel(self, token):
        """Release an unstarted reservation without recording an outcome."""
        _token_id(token)
        with self._lock:
            if token not in self._open:
                raise ValueError("invalid or closed reservation")
            estimate, started = self._open[token]
            if started:
                raise ValueError("started reservation cannot be cancelled")
            for k, value in estimate.items():
                self._reserved[k] -= value
            del self._open[token]

    def settle(self, token, actual, *, outcome):
        _token_id(token)
        actual = _amounts(actual, "actual", allow_unknown=True)
        if actual.keys() != self._limits.keys():
            raise ValueError("actual must cover exactly the configured resources")
        if type(outcome) is not str or outcome not in ("success", "failure"):
            raise ValueError("outcome must be success or failure")
        with self._lock:
            if token not in self._open:
                raise ValueError("invalid or already settled reservation")
            estimate, started = self._open[token]
            if not started:
                raise ValueError("reservation has not started")
            unknown = {k for k, value in actual.items() if value is None}
            for k, value in actual.items():
                self._reserved[k] -= estimate[k]
                if value is not None:
                    self._spent[k] += value
            del self._open[token]
            if unknown:
                self._unknown[token] = unknown
            if outcome == "success":
                self._successes += 1
            else:
                self._failures += 1

    def resolve(self, token, actual):
        _token_id(token)
        actual = _amounts(actual, "actual")
        with self._lock:
            try:
                unknown = self._unknown[token]
            except (KeyError, TypeError):
                raise ValueError("invalid or fully resolved reservation") from None
            if not actual.keys() <= unknown:
                raise ValueError("actual must contain only unresolved resources")
            for k, value in actual.items():
                self._spent[k] += value
            unknown.difference_update(actual)
            if not unknown:
                del self._unknown[token]

    def snapshot(self):
        with self._lock:
            freeze = lambda values: MappingProxyType(values.copy())
            return BudgetSnapshot(freeze(self._limits), freeze(self._spent),
                                  freeze(self._reserved), len(self._unknown),
                                  len(self._open), self._successes, self._failures)
