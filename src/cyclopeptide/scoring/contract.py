"""Caller-supplied three-stage scoring contract, independent of search.

The caller supplies the candidate, context, and all scientific implementations.
Identity and version fields are provenance claims, not proof that inputs are
immutable or that cached scores are compatible. Payloads and evidence may be
mutable; callers and providers must keep them stable for the intended operation.
External effects of providers cannot be rolled back. No provider exception is
classified or caught here, and no backend is imported or invoked implicitly.
"""
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Any, Callable, Optional


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _identity(value, name):
    if not isinstance(value, bytes) or not value:
        raise ValueError(f"{name} must be nonempty immutable bytes")


def _axis(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real in [0, 1]")
    try:
        # Check before conversion: rounding can hide a value outside the range.
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be a finite real in [0, 1]")
        value = float(value)
    except (TypeError, OverflowError, ValueError):
        raise ValueError(f"{name} must be a finite real in [0, 1]") from None
    if not isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite real in [0, 1]")
    return value


@dataclass(frozen=True)
class ScoreCandidate:
    """Caller-identified candidate; this contract does not interpret payload."""

    identity: bytes
    payload: Any

    def __post_init__(self):
        _identity(self.identity, "candidate identity")


@dataclass(frozen=True)
class ScoreContext:
    """Caller-declared context, versions, and input units; payload is opaque.

    The context identity must cover every score-affecting input for any use
    needing that property. This module cannot verify the claim or enforce that
    mutable payloads, provider state, or the external environment stay fixed.
    """

    identity: bytes
    version: str
    units: str
    chemistry_version: str
    proxy_version: str
    payload: Any
    physical_version: Optional[str] = None

    def __post_init__(self):
        _identity(self.identity, "context identity")
        for name in ("version", "units", "chemistry_version", "proxy_version"):
            _text(getattr(self, name), name)
        if self.physical_version is not None:
            _text(self.physical_version, "physical_version")


@dataclass(frozen=True)
class ChemistryAssessment:
    """A provider's explicit hard-check decision and optional evidence."""

    admitted: bool
    reason: str = ""
    evidence: Any = None

    def __post_init__(self):
        if type(self.admitted) is not bool:
            raise ValueError("admitted must be a bool")
        if not isinstance(self.reason, str):
            raise ValueError("chemistry reason must be a string")
        if not self.admitted:
            _text(self.reason, "rejection reason")


@dataclass(frozen=True)
class ProxyAssessment:
    """Caller-defined, higher-is-better search axes and optional evidence.

    [0, 1] matches the existing selection interface; it is not a calibration.
    Values are converted to float, which may round; arbitrary adversarial Real
    implementations are not an input security boundary.
    """

    interface: float
    geometry: float
    evidence: Any = None

    def __post_init__(self):
        object.__setattr__(self, "interface", _axis(self.interface, "interface"))
        object.__setattr__(self, "geometry", _axis(self.geometry, "geometry"))


@dataclass(frozen=True)
class PhysicalAssessment:
    """Independent provider report; units and result are not interpreted.

    Providers may report completed, unavailable, unsupported, or failed. For a
    completed report they must supply a result and its units. Other provider
    statuses require a reason and cannot carry a result or units. not_requested
    and skipped are orchestration statuses, not valid provider returns.
    Exceptions, including system/environment exceptions, always propagate.
    The result is opaque: presence does not verify its scientific meaning or
    successful execution. A scalar real result must nevertheless be finite.
    """

    status: str
    result: Any = None
    units: Optional[str] = None
    reason: str = ""
    evidence: Any = None

    def __post_init__(self):
        statuses = ("completed", "unavailable", "unsupported", "failed",
                    "not_requested", "skipped")
        if self.status not in statuses:
            raise ValueError("invalid physical assessment status")
        if not isinstance(self.reason, str):
            raise ValueError("physical reason must be a string")
        if self.status == "completed":
            if self.result is None:
                raise ValueError("completed physical assessment requires a result")
            if isinstance(self.result, Real) and not isfinite(self.result):
                raise ValueError("physical scalar result must be finite")
            _text(self.units, "physical units")
            if self.reason.strip():
                raise ValueError("completed physical assessment cannot have a failure reason")
        else:
            if self.result is not None or self.units is not None:
                raise ValueError("incomplete physical assessment cannot have a result or units")
            _text(self.reason, "physical status reason")


@dataclass(frozen=True)
class ScoreReport:
    """Report with separate hard-check, proxy, and physical outcomes."""

    candidate: ScoreCandidate
    context: ScoreContext
    chemistry: ChemistryAssessment
    proxy: Optional[ProxyAssessment]
    physical: PhysicalAssessment

    def __post_init__(self):
        if not isinstance(self.candidate, ScoreCandidate) or not isinstance(self.context, ScoreContext):
            raise ValueError("report requires a candidate and context")
        if not isinstance(self.chemistry, ChemistryAssessment) or not isinstance(self.physical, PhysicalAssessment):
            raise ValueError("report requires chemistry and physical assessments")
        if self.chemistry.admitted:
            if not isinstance(self.proxy, ProxyAssessment) or self.physical.status == "skipped":
                raise ValueError("admitted report requires a proxy and a physical status")
        elif self.proxy is not None or self.physical.status != "skipped":
            raise ValueError("rejected report must skip proxy and physical review")
        if self.physical.status not in ("not_requested", "skipped") and self.context.physical_version is None:
            raise ValueError("physical review requires a physical version")


def evaluate(candidate: ScoreCandidate, context: ScoreContext, *,
             chemistry: Callable, proxy: Callable,
             physical: Optional[Callable] = None) -> ScoreReport:
    """Evaluate hard check, then proxy, then optional independent physical review.

    Each provider receives ``(candidate, context)`` and returns its corresponding
    assessment type. A rejected chemistry assessment skips both later providers.
    A completed proxy is required before physical review. Physical results never
    change the proxy values. Errors and exceptions propagate without conversion;
    status classification and scientific meaning belong to the providers. Static
    contract checks happen before providers are called, but effects of earlier
    provider calls cannot be undone if a later call or validation fails.
    """
    if not isinstance(candidate, ScoreCandidate) or not isinstance(context, ScoreContext):
        raise ValueError("candidate and context must use the scoring contract")
    if not callable(chemistry) or not callable(proxy):
        raise ValueError("chemistry and proxy providers must be callable")
    if physical is not None:
        if not callable(physical):
            raise ValueError("physical provider must be callable")
        if context.physical_version is None:
            raise ValueError("physical_version is required for physical review")

    chemistry_result = chemistry(candidate, context)
    if not isinstance(chemistry_result, ChemistryAssessment):
        raise TypeError("chemistry provider must return ChemistryAssessment")
    if not chemistry_result.admitted:
        return ScoreReport(candidate, context, chemistry_result, None,
                           PhysicalAssessment("skipped", reason="chemistry rejected"))

    proxy_result = proxy(candidate, context)
    if not isinstance(proxy_result, ProxyAssessment):
        raise TypeError("proxy provider must return ProxyAssessment")
    if physical is None:
        physical_result = PhysicalAssessment("not_requested", reason="no physical provider")
    else:
        physical_result = physical(candidate, context)
        if not isinstance(physical_result, PhysicalAssessment):
            raise TypeError("physical provider must return PhysicalAssessment")
        if physical_result.status in ("not_requested", "skipped"):
            raise ValueError("physical provider cannot return an orchestration status")
    return ScoreReport(candidate, context, chemistry_result, proxy_result, physical_result)
