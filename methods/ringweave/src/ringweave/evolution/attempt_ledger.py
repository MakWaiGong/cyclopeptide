"""In-process attempt authorization for cooperating, trusted callers.

Create and retain an exact built-in nonempty string request_id *before* calling
reserve. Use a stable, non-sensitive configuration identifier, not business
payload, secrets, or an object whose equality can execute caller code. IDs and
configuration identifiers are retained and visible in records; this primitive
has no logging, payload, exception, or result storage.

All operations on one instance use one lock. Each change constructs a complete
immutable tuple of immutable records, then publishes it with one assignment;
counts are always derived from those records. The capacity bounds authorized
attempts plus unconsumed reservations, not physical calls or resource usage.
Cancelled IDs stay recorded and cannot be reused. Authorizations never refund.

Only the thread receiving StartResult.NEW may execute the external operation,
and it must execute at most once. ALREADY is never permission to execute. If an
exception or lost return leaves authorization ambiguous, lookup with the retained
ID: AUTHORIZED means authorization was consumed, not that execution did or did
not occur. Never retry execution from that observation. Report UNKNOWN if the
outcome is uncertain, and reconcile it only with a caller-confirmed conclusion.
Only an explicitly recorded UNKNOWN blocks new reservations and new
authorizations; the ledger cannot detect a lost receipt or ambiguous external
outcome itself. In particular, between losing a receipt while AUTHORIZED and
recording UNKNOWN, another thread may reserve or authorize a different ID.
For a stronger fail-closed policy, trusted callers must coordinate externally:
block their own new reserve/start calls and keep them blocked until uncertainty
has been recorded as UNKNOWN (and later resolved), including when a caller loses
control. This primitive cannot enforce that coordination or guarantee that it
survives arbitrary asynchronous exceptions. Idempotent lookups and retries of
existing reservations remain available once UNKNOWN is recorded. Finishing an
AUTHORIZED record is the caller's assertion about its attempt, not independent
proof. Callers must ensure exactly one owner consumes NEW and must not act on
retries, fabricate conclusions, mutate private state, or share across fork.

Scope: a live single Python 3.10+ process with standard threading.Lock, trusted
callers, and normal synchronous exceptions. An exception around publication may
leave either the old or the new complete state; recover by lookup, never by
re-executing. Arbitrary asynchronous exceptions (including lock interruption),
process termination, memory corruption, persistence, cross-process/distributed
coordination, side effects, and exactly-once execution are not guaranteed.
"""

from dataclasses import dataclass, field, replace
from enum import Enum
from threading import Lock
from typing import Optional, Tuple


class State(str, Enum):
    RESERVED = "reserved"
    AUTHORIZED = "authorized"
    CANCELLED = "cancelled"
    SUCCESS = "success"
    FAILURE = "failure"
    UNKNOWN = "unknown"


class StartResult(str, Enum):
    NEW = "new"
    ALREADY = "already"


class LedgerError(ValueError):
    """Invalid transition, conflicting identity, or unavailable capacity."""


@dataclass(frozen=True, slots=True)
class Record:
    request_id: str = field(repr=False)
    configuration: str = field(repr=False)
    state: State
    reconciled: bool = False


@dataclass(frozen=True, slots=True)
class Counts:
    reserved: int
    authorized: int
    cancelled: int
    success: int
    failure: int
    unknown: int
    consumed: int
    committed: int


def _identifier(value: str) -> None:
    if type(value) is not str or not value:
        raise LedgerError("identifier must be an exact nonempty built-in str")


class AttemptLedger:
    """Capacity-bounded ledger; no user code is invoked while holding the lock."""

    def __init__(self, limit: int):
        if type(limit) is not int or limit < 0:
            raise LedgerError("limit must be a nonnegative exact int")
        self._limit = limit
        self._lock = Lock()
        self._records: Tuple[Record, ...] = ()

    def __copy__(self):
        raise TypeError("AttemptLedger cannot be copied")

    def __deepcopy__(self, memo):
        raise TypeError("AttemptLedger cannot be copied")

    def _publish(self, records: Tuple[Record, ...]) -> None:
        self._records = records

    def _find(self, request_id: str) -> Optional[Record]:
        return next((r for r in self._records if r.request_id == request_id), None)

    def _change(self, previous: Record, state: State, *, reconciled: bool = False) -> Record:
        updated = replace(previous, state=state, reconciled=reconciled)
        new_root = tuple(updated if r is previous else r for r in self._records)
        self._publish(new_root)
        return updated

    def lookup(self, request_id: str) -> Optional[Record]:
        _identifier(request_id)
        with self._lock:
            return self._find(request_id)

    def counts(self) -> Counts:
        with self._lock:
            states = tuple(r.state for r in self._records)
            reserved = states.count(State.RESERVED)
            authorized = states.count(State.AUTHORIZED)
            cancelled = states.count(State.CANCELLED)
            success = states.count(State.SUCCESS)
            failure = states.count(State.FAILURE)
            unknown = states.count(State.UNKNOWN)
            consumed = authorized + success + failure + unknown
            return Counts(reserved, authorized, cancelled, success, failure,
                          unknown, consumed, consumed + reserved)

    def reserve(self, request_id: str, configuration: str) -> Record:
        _identifier(request_id)
        _identifier(configuration)
        with self._lock:
            existing = self._find(request_id)
            if existing is not None:
                if existing.configuration != configuration:
                    raise LedgerError("request ID conflicts with configuration")
                return existing
            if any(r.state is State.UNKNOWN for r in self._records):
                raise LedgerError("unknown outcome blocks new reservations")
            if sum(r.state is not State.CANCELLED for r in self._records) >= self._limit:
                raise LedgerError("attempt capacity exhausted")
            record = Record(request_id, configuration, State.RESERVED)
            new_root = self._records + (record,)
            self._publish(new_root)
            return record

    def start(self, request_id: str) -> StartResult:
        _identifier(request_id)
        with self._lock:
            record = self._find(request_id)
            if record is None:
                raise LedgerError("unknown request ID")
            if record.state in (State.AUTHORIZED, State.SUCCESS, State.FAILURE, State.UNKNOWN):
                return StartResult.ALREADY
            if record.state is not State.RESERVED:
                raise LedgerError("cancelled reservation cannot be authorized")
            if any(r.state is State.UNKNOWN for r in self._records):
                raise LedgerError("unknown outcome blocks authorization")
            self._change(record, State.AUTHORIZED)
            return StartResult.NEW

    def cancel(self, request_id: str) -> Record:
        _identifier(request_id)
        with self._lock:
            record = self._find(request_id)
            if record is None:
                raise LedgerError("unknown request ID")
            if record.state is State.CANCELLED:
                return record
            if record.state is not State.RESERVED:
                raise LedgerError("only an un-authorized reservation may be cancelled")
            return self._change(record, State.CANCELLED)

    def finish(self, request_id: str, outcome: State) -> Record:
        _identifier(request_id)
        if type(outcome) is not State or outcome not in (State.SUCCESS, State.FAILURE, State.UNKNOWN):
            raise LedgerError("outcome must be State.SUCCESS, FAILURE, or UNKNOWN")
        with self._lock:
            record = self._find(request_id)
            if record is None:
                raise LedgerError("unknown request ID")
            if record.state is outcome:
                return record
            if record.state is not State.AUTHORIZED:
                raise LedgerError("conflicting outcome or attempt not authorized")
            return self._change(record, outcome)

    def reconcile(self, request_id: str, conclusion: State) -> Record:
        """Record a caller-confirmed conclusion; no evidence is checked here."""
        _identifier(request_id)
        if type(conclusion) is not State or conclusion not in (State.SUCCESS, State.FAILURE):
            raise LedgerError("conclusion must be State.SUCCESS or FAILURE")
        with self._lock:
            record = self._find(request_id)
            if record is None:
                raise LedgerError("unknown request ID")
            if record.state is conclusion and record.reconciled:
                return record
            if record.state is not State.UNKNOWN:
                raise LedgerError("conflicting conclusion or outcome is not unknown")
            return self._change(record, conclusion, reconciled=True)
