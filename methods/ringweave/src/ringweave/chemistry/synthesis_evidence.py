"""Caller-declared synthesis evidence, separate from scoring and selection.

These records represent statements, not verified facts or synthesis predictions.
Listing a monomer or supporting a process does not imply a manufacturer's quote
or delivery of the whole candidate. No status, expiry, conflict, identity
equivalence, or scientific conclusion is inferred by this module.
An affirmative claim with unknown or unverified verification remains only an
unverified claim and must not be presented as an established affirmative fact.
"""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Optional, Tuple


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _optional_text(value, name):
    if value is not None:
        _text(value, name)


def _optional_time(value, name):
    if value is not None and (
        not isinstance(value, datetime)
        or value.tzinfo is None
        or value.utcoffset() is None
    ):
        raise ValueError(f"{name} must be a timezone-aware datetime or None")


def _optional_pairs(value, name):
    if value is None:
        return
    if not isinstance(value, tuple):
        raise ValueError(f"{name} must be a tuple of string pairs or None")
    for pair in value:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f"{name} must contain string pairs")
        _text(pair[0], f"{name} key")
        _text(pair[1], f"{name} value")


class VerificationStatus(Enum):
    """The caller's verification declaration, not verification by this module."""

    UNKNOWN = "unknown"
    UNVERIFIED = "unverified"
    VERIFIED = "verified"
    DISPUTED = "disputed"


class MonomerStatus(Enum):
    UNKNOWN = "unknown"
    CATALOG_LISTED = "catalog_listed"
    SUPPORTED = "supported"
    REJECTED = "rejected"


class ProcessStatus(Enum):
    UNKNOWN = "unknown"
    SUPPORTED = "supported"
    REJECTED = "rejected"


class CandidateDeliveryStatus(Enum):
    UNKNOWN = "unknown"
    REJECTED = "rejected"
    MANUFACTURER_QUOTE = "manufacturer_quote"
    DELIVERED = "delivered"


@dataclass(frozen=True)
class CandidateIdentity:
    """Exact caller-supplied identity and snapshot reference, not proof of either.

    ``identity`` is not a near-duplicate or conformation-deduplication key.
    The caller defines and records what the identity and snapshot cover; this
    module does not inspect the snapshot or verify that they agree.
    """

    identity: bytes
    identity_version: str
    structure_snapshot_ref: str

    def __post_init__(self):
        if not isinstance(self.identity, bytes) or not self.identity:
            raise ValueError("candidate identity must be nonempty bytes")
        _text(self.identity_version, "identity version")
        _text(self.structure_snapshot_ref, "structure snapshot reference")


@dataclass(frozen=True)
class EvidenceContext:
    """Scope and provenance supplied by the caller for one statement.

    None denotes unknown, not a negative result. Conditions and evidence are
    explicit immutable tuples of caller-defined string pairs; an empty tuple
    is distinct from None. ``valid_until`` is recorded without interpreting it.
    A VERIFIED value is only the caller's declaration and requires a reference
    and time for that declaration as well as the source and observation time.
    """

    supplier: Optional[str] = None
    region: Optional[str] = None
    conditions: Optional[Tuple[Tuple[str, str], ...]] = None
    source_ref: Optional[str] = None
    observed_at: Optional[datetime] = None
    evidence: Optional[Tuple[Tuple[str, str], ...]] = None
    valid_until: Optional[datetime] = None
    verification: VerificationStatus = VerificationStatus.UNKNOWN
    verification_ref: Optional[str] = None
    verified_at: Optional[datetime] = None

    def __post_init__(self):
        for name in ("supplier", "region", "source_ref", "verification_ref"):
            _optional_text(getattr(self, name), name)
        for name in ("observed_at", "valid_until", "verified_at"):
            _optional_time(getattr(self, name), name)
        _optional_pairs(self.conditions, "conditions")
        _optional_pairs(self.evidence, "evidence")
        if not isinstance(self.verification, VerificationStatus):
            raise ValueError("verification must be a VerificationStatus")
        if self.verification is VerificationStatus.VERIFIED and (
            self.source_ref is None or self.observed_at is None
            or self.verification_ref is None or self.verified_at is None
        ):
            raise ValueError("verified declaration requires source, observation, verification reference and time")


@dataclass(frozen=True)
class MonomerClaim:
    """Statement about one explicitly described commercial monomer or form."""

    subject: str
    context: EvidenceContext
    status: MonomerStatus = MonomerStatus.UNKNOWN

    def __post_init__(self):
        _text(self.subject, "monomer subject")
        if not isinstance(self.context, EvidenceContext) or not isinstance(self.status, MonomerStatus):
            raise ValueError("monomer claim requires its own context and status")


@dataclass(frozen=True)
class ProcessClaim:
    """Statement about an explicitly described process service and its scope."""

    subject: str
    context: EvidenceContext
    status: ProcessStatus = ProcessStatus.UNKNOWN

    def __post_init__(self):
        _text(self.subject, "process subject")
        if not isinstance(self.context, EvidenceContext) or not isinstance(self.status, ProcessStatus):
            raise ValueError("process claim requires its own context and status")


@dataclass(frozen=True)
class CandidateDeliveryClaim:
    """Statement about the whole exact candidate, not a component or process."""

    subject: CandidateIdentity
    context: EvidenceContext
    status: CandidateDeliveryStatus = CandidateDeliveryStatus.UNKNOWN

    def __post_init__(self):
        if not isinstance(self.subject, CandidateIdentity):
            raise ValueError("delivery claim requires a candidate identity")
        if not isinstance(self.context, EvidenceContext) or not isinstance(self.status, CandidateDeliveryStatus):
            raise ValueError("delivery claim requires its own context and status")


@dataclass(frozen=True)
class SynthesisEvidenceReport:
    """Independent caller-supplied claims; no layer implies another layer.

    Multiple or contradictory claims remain separate. Whole-candidate claims
    must carry the identical declared identity and snapshot reference. A match
    does not establish that either declaration describes the actual molecule.
    Empty claim tuples mean no statements supplied, not a negative conclusion;
    the caller is responsible for the association of component and process
    claims with the candidate and for specifying their exact applicable scope.
    """

    schema_version: str
    candidate: CandidateIdentity
    monomers: Tuple[MonomerClaim, ...] = ()
    processes: Tuple[ProcessClaim, ...] = ()
    deliveries: Tuple[CandidateDeliveryClaim, ...] = ()

    def __post_init__(self):
        _text(self.schema_version, "schema version")
        if not isinstance(self.candidate, CandidateIdentity):
            raise ValueError("report requires a candidate identity")
        for name, expected in (("monomers", MonomerClaim),
                               ("processes", ProcessClaim),
                               ("deliveries", CandidateDeliveryClaim)):
            value = getattr(self, name)
            if not isinstance(value, tuple) or any(not isinstance(item, expected) for item in value):
                raise ValueError(f"{name} must be a tuple of {expected.__name__}")
        if any(item.subject != self.candidate for item in self.deliveries):
            raise ValueError("delivery claim candidate identity does not match report")
