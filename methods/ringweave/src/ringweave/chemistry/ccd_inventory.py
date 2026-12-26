"""Isolated declarations for CCD source records and manual candidate review.

References and SHA-256 values are supplied by the caller: this module does not
read snapshots, verify their contents or authenticate their source. Raw CCD
bytes remain in the referenced snapshot; no chemical fields are inferred here.
Neither a record nor a review declaration creates or admits a usable template.
"""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import re
from typing import Optional, Tuple


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _optional_text(value, name):
    if value is not None:
        _text(value, name)


def _digest(value, name):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 hex string")


def _time(value, name):
    if (not isinstance(value, datetime) or value.tzinfo is None
            or value.utcoffset() is None):
        raise ValueError(f"{name} must be a timezone-aware datetime")


def _evidence(value):
    if not isinstance(value, tuple) or any(not isinstance(item, Evidence) for item in value):
        raise ValueError("evidence must be a tuple of Evidence records")


class RecordStatus(Enum):
    """Caller-declared source record state, not a verification result."""

    UNKNOWN = "unknown"
    UNREVIEWED = "unreviewed"
    REVIEWED = "reviewed"
    DISPUTED = "disputed"
    WITHDRAWN = "withdrawn"


class CandidateStatus(Enum):
    """Candidate state only; approval is a separate manual declaration."""

    PENDING = "pending"
    NOT_APPROVED = "not_approved"


class ReviewDecision(Enum):
    APPROVED = "approved"
    REJECTED = "rejected"
    WITHDRAWN = "withdrawn"


@dataclass(frozen=True)
class Evidence:
    """A caller-supplied reference and optional description, not verified evidence."""

    reference: str
    description: Optional[str] = None

    def __post_init__(self):
        _text(self.reference, "evidence reference")
        _optional_text(self.description, "evidence description")


@dataclass(frozen=True)
class CCDSourceRecord:
    """Reference to the original bytes and caller-declared provenance.

    ``source_version=None`` is unknown. ``raw_sha256`` is a declaration about
    the bytes at ``raw_snapshot_ref``, not a digest verified by this module.
    The reference must retain the original bytes externally, including unknown
    or omitted charge, hydrogen, bonding and stereochemistry fields.
    """

    ccd_id: str
    source_uri: str
    retrieved_at: datetime
    raw_snapshot_ref: str
    raw_sha256: str
    content_type: str
    source_version: Optional[str] = None
    status: RecordStatus = RecordStatus.UNKNOWN
    evidence: Tuple[Evidence, ...] = ()

    def __post_init__(self):
        for name in ("ccd_id", "source_uri", "raw_snapshot_ref", "content_type"):
            _text(getattr(self, name), name)
        _time(self.retrieved_at, "retrieved_at")
        _digest(self.raw_sha256, "raw_sha256")
        _optional_text(self.source_version, "source_version")
        if not isinstance(self.status, RecordStatus):
            raise ValueError("status must be a RecordStatus")
        _evidence(self.evidence)


@dataclass(frozen=True)
class CCDCandidate:
    """Unapproved candidate bound to a source declaration and snapshot digest.

    A candidate record remains pending or not approved even if a separate
    review declaration is later recorded. ``None`` for the template snapshot
    and transformation declaration means unknown, not an empty transformation.
    Snapshot references and hashes are caller declarations and are not checked.
    This class contains no template constructor or chemical conversion.
    """

    candidate_id: str
    source: CCDSourceRecord
    candidate_snapshot_ref: str
    candidate_sha256: str
    template_snapshot_ref: Optional[str] = None
    template_sha256: Optional[str] = None
    transformation_declaration: Optional[str] = None
    status: CandidateStatus = CandidateStatus.PENDING
    evidence: Tuple[Evidence, ...] = ()

    def __post_init__(self):
        _text(self.candidate_id, "candidate_id")
        if not isinstance(self.source, CCDSourceRecord):
            raise ValueError("source must be a CCDSourceRecord")
        _text(self.candidate_snapshot_ref, "candidate_snapshot_ref")
        _digest(self.candidate_sha256, "candidate_sha256")
        if (self.template_snapshot_ref is None) != (self.template_sha256 is None):
            raise ValueError("template snapshot reference and digest must be supplied together")
        if self.template_snapshot_ref is not None:
            _text(self.template_snapshot_ref, "template_snapshot_ref")
            _digest(self.template_sha256, "template_sha256")
        _optional_text(self.transformation_declaration, "transformation_declaration")
        if not isinstance(self.status, CandidateStatus):
            raise ValueError("status must be a CandidateStatus")
        _evidence(self.evidence)


@dataclass(frozen=True)
class ManualReview:
    """A human review declaration about one exact candidate snapshot.

    The caller declares the reviewer, decision and scope; this module does not
    authenticate the reviewer, verify the snapshots or implement an admission
    gate. Approval is not generated by CCD data and is not a statement that a
    reaction, protonation state or formal generation use has been validated.
    A later review or withdrawal is a separate record; conflict resolution and
    authorization are outside this isolated data contract.
    """

    candidate: CCDCandidate
    reviewer: str
    reviewed_at: datetime
    decision: ReviewDecision
    scope: str
    evidence: Tuple[Evidence, ...] = ()

    def __post_init__(self):
        if not isinstance(self.candidate, CCDCandidate):
            raise ValueError("candidate must be a CCDCandidate")
        _text(self.reviewer, "reviewer")
        _time(self.reviewed_at, "reviewed_at")
        if not isinstance(self.decision, ReviewDecision):
            raise ValueError("decision must be a ReviewDecision")
        _text(self.scope, "scope")
        _evidence(self.evidence)
        if self.decision is ReviewDecision.APPROVED and self.candidate.template_sha256 is None:
            raise ValueError("approval declaration requires a template snapshot reference and digest")
