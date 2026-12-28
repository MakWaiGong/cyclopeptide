"""Joint-flow endpoints adapted to the existing bounded search and score contract.

No legacy assembly/STOP result is fabricated. Global attempts start all-MASK;
repair attempts supply an already edited, completely known child graph. Editing,
reaction and donor-lineage policies remain explicit trusted caller operations.
The real sampler updates ALL coordinate slots, including retained ones.

Only decoded real atoms are exposed to scoring and parent builders. Ghosts and
sampling traces are occurrence evidence, not chemical identity. Identities use
ordered graph rows, exact target-frame coordinates, layout, tokens, mapping,
mode, metadata and the complete supported ScoreContext value. They are NOT
chemical canonicalization or ring-rotation deduplication. Extra immutable bytes
must cover otherwise invisible provider versions/state. Providers must be pure
and trusted: value snapshots detect ordinary mutation, not transient mutation,
hidden closure state or hostile Python. Concurrent use is unsupported.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from hashlib import sha256
import json
import math

import torch

from ..chemistry.expansion import AtomGraph
from ..data.joint_catalog import JointCatalog, InvalidJointEndpoint
from ..flow.joint_dynamics import JointSample, sample_joint_flow
from ringweave.models.torch_joint_flow import TorchJointFlow
from ..scoring.contract import ScoreCandidate, ScoreContext, evaluate
from ..scoring.stereo_endpoint import _graph_snapshot
from .generation import CandidateFailure, Individual, Proposal
from .search import run_search
from .selection import Candidate


def _snapshot(value):
    """Lossless supported visible values, including tensor contents, not pickle.

    Context payloads must be acyclic records/containers of scalar values and
    dense tensors. Opaque objects are refused rather than silently considered
    immutable; use explicit caller-prepared records for such inputs.
    """
    active = set()

    def visit(item):
        kind = type(item)
        if item is None or kind in (str, int, bool):
            return (kind.__name__, item)
        if kind is bytes:
            return ('bytes', item.hex())
        if kind is float:
            if not math.isfinite(item):
                raise ValueError('snapshot values must be finite')
            return ('float', item.hex())
        if isinstance(item, torch.Tensor):
            if item.layout != torch.strided or item.is_complex():
                raise TypeError('only dense real tensors can be snapshotted')
            return ('tensor', str(item.dtype), str(item.device), tuple(item.shape),
                    item.requires_grad, visit(item.detach().cpu().tolist()))
        record = is_dataclass(item) and not isinstance(item, type)
        if kind not in (tuple, list, dict) and not record:
            raise TypeError(f'unsupported snapshot value: {kind.__name__}')
        if id(item) in active:
            raise ValueError('cyclic snapshot values are unsupported')
        active.add(id(item))
        try:
            if record:
                return ('record', kind.__module__, kind.__qualname__,
                        tuple((f.name, visit(getattr(item, f.name))) for f in fields(item)))
            if kind is dict:
                return ('dict', tuple((visit(k), visit(v)) for k, v in item.items()))
            return (kind.__name__, tuple(visit(v) for v in item))
        finally:
            active.remove(id(item))
    return visit(value)


def _same(value, witness, label):
    if _snapshot(value) != witness:
        raise ValueError(f'{label} changed during callback or sampling')


@dataclass(frozen=True)
class JointEndpointCandidate:
    graph: AtomGraph
    coords: tuple[tuple[float, float, float], ...]
    layout_fingerprint: str
    tokens: tuple[int, ...]
    slot_mapping: tuple[int, ...]
    residue_codes: tuple[str, ...]
    closure: tuple[str, int, int]
    mode: str
    coordinate_unit: str
    coordinate_frame: str
    metadata: bytes = b''


def _validate_candidate(catalog, candidate):
    if type(catalog) is not JointCatalog or type(candidate) is not JointEndpointCandidate:
        raise TypeError('exact JointCatalog and JointEndpointCandidate required')
    if candidate.layout_fingerprint != catalog.layout.fingerprint():
        raise ValueError('candidate layout fingerprint differs from catalog')
    if candidate.mode not in ('glob', 'repair'):
        raise ValueError('candidate mode must be glob or repair')
    for value in (candidate.coordinate_unit, candidate.coordinate_frame):
        if type(value) is not str or not value.strip():
            raise ValueError('explicit coordinate unit and target frame required')
    if type(candidate.metadata) is not bytes:
        raise TypeError('metadata must be immutable bytes')
    decoded = catalog.decode_endpoint(candidate.tokens)
    if (candidate.graph != decoded.graph or candidate.slot_mapping != decoded.slot_indices
            or candidate.residue_codes != decoded.residue_codes or candidate.closure != decoded.closure):
        raise ValueError('candidate graph/mapping differs from decoded tokens')
    if (type(candidate.coords) is not tuple or len(candidate.coords) != len(decoded.graph.atoms)
            or any(type(row) is not tuple or len(row) != 3 or
                   any(type(v) is not float or not math.isfinite(v) for v in row)
                   for row in candidate.coords)):
        raise ValueError('candidate needs finite float coordinate triples in decoded atom order')
    _graph_snapshot(candidate.graph, len(candidate.coords))


def decode_joint_sample(catalog, sample, *, mode, coordinate_unit, coordinate_frame,
                        metadata=b''):
    """Structurally decode a completed sample; this is NOT a chemistry hard gate.

    InvalidJointEndpoint alone denotes a generated-invalid terminal. Malformed
    tensor shapes, nonfinite coordinates and incomplete integration propagate as
    ordinary errors. All slots are checked; only real atoms enter the candidate.
    """
    if type(catalog) is not JointCatalog or type(sample) is not JointSample:
        raise TypeError('exact JointCatalog and completed JointSample required')
    layout = catalog.layout
    if sample.final_time != 1.0:
        raise ValueError('joint sample has not reached time one')
    if (not isinstance(sample.tokens, torch.Tensor) or sample.tokens.dtype != torch.long
            or tuple(sample.tokens.shape) != (layout.num_tokens,)):
        raise ValueError('sample tokens must be a layout-sized long tensor')
    if (not isinstance(sample.x, torch.Tensor) or not sample.x.is_floating_point()
            or tuple(sample.x.shape) != (layout.num_atom_slots, 3)
            or not torch.isfinite(sample.x).all().item()):
        raise ValueError('sample coordinates must be finite and cover every slot')
    witness = _snapshot(sample)
    tokens = tuple(sample.tokens.detach().cpu().tolist())
    decoded = catalog.decode_endpoint(tokens)
    rows = sample.x.detach().cpu().tolist()
    candidate = JointEndpointCandidate(
        decoded.graph, tuple(tuple(float(v) for v in rows[i]) for i in decoded.slot_indices),
        layout.fingerprint(), tokens, decoded.slot_indices, decoded.residue_codes,
        decoded.closure, mode, coordinate_unit, coordinate_frame, metadata)
    _validate_candidate(catalog, candidate)
    _same(sample, witness, 'joint sample')
    return candidate


def identify_joint_candidate(candidate, *, context, score_affecting_extra):
    """Ordered v2 identity; exact score reuse, never chemical equivalence.

    V2 serializes this module's complete typed snapshots as compact, sorted-key
    JSON with strict UTF-8. Floats use exact hex strings; lone surrogate code
    points (including manually supplied surrogate pairs) are rejected by UTF-8.
    This identity and both key namespaces are incompatible with v1 caches.
    """
    if type(candidate) is not JointEndpointCandidate:
        raise TypeError('candidate must be JointEndpointCandidate')
    if type(context) is not ScoreContext:
        raise TypeError('context must be an exact ScoreContext')
    ScoreContext.__post_init__(context)
    if type(score_affecting_extra) is not bytes or not score_affecting_extra:
        raise ValueError('nonempty score_affecting_extra bytes required')
    _graph_snapshot(candidate.graph, len(candidate.coords))
    graph_bytes = json.dumps(dict(schema='cyclopeptide.joint-ordered-graph.v2',
        graph=_snapshot(candidate.graph)), sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False).encode('utf8')
    identity = json.dumps(dict(
        schema='cyclopeptide.joint-endpoint-identity.v2', candidate=_snapshot(candidate),
        context=_snapshot(context), score_affecting_extra_hex=score_affecting_extra.hex()),
        sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf8')
    return Proposal('joint-ordered-graph.v2:sha256:' + sha256(graph_bytes).hexdigest(),
                    'joint-endpoint.v2:sha256:' + sha256(identity).hexdigest(), identity)


@dataclass(frozen=True)
class JointGlobalAttempt:
    initial_x: torch.Tensor
    context: dict
    seed: int
    max_step: float
    max_model_calls: int
    metadata: bytes = b''


@dataclass(frozen=True)
class JointRepairAttempt:
    """Caller-produced child AFTER chemistry editing; no edit is inferred here.

    child_graph must exactly match decoding child_tokens. Existing chemistry
    editors can be used in make_attempt, but callers must explicitly map their
    edited AtomGraph into this layout and supply new all-slot initial_x. No
    same-number donor-slot or complete old hint/lineage conversion is implied.
    """
    child_tokens: torch.Tensor
    child_graph: AtomGraph
    initial_x: torch.Tensor
    context: dict
    seed: int
    max_step: float
    max_model_calls: int
    metadata: bytes = b''


@dataclass(frozen=True)
class JointArtifact:
    candidate: JointEndpointCandidate
    individual: Individual
    report: object


class JointArtifactStore:
    """Only successfully scored candidates are published for parent lookup."""
    def __init__(self):
        self._items = {}

    def lookup(self, individual):
        if type(individual) is not Individual:
            raise TypeError('lookup requires a scored Individual')
        artifact = self._items[individual.key]
        if artifact.individual != individual:
            raise ValueError('parent identity or scores differ from stored artifact')
        return artifact.candidate

    def _publish(self, proposal, candidate, report):
        if not report.chemistry.admitted or report.proxy is None:
            raise ValueError('unadmitted/unscored candidate cannot be published')
        individual = Individual(Candidate(*proposal.key, report.proxy.interface,
                                          report.proxy.geometry), proposal.identity)
        artifact = JointArtifact(candidate, individual, report)
        old = self._items.get(individual.key)
        if old is not None and (old.individual != individual or old.candidate != candidate):
            raise ValueError('conflicting scored joint artifact')
        self._items.setdefault(individual.key, artifact)
        return individual


@dataclass(frozen=True)
class JointAttemptRecord:
    generation: int
    number: int
    mode: str
    sample: JointSample | None
    candidate: JointEndpointCandidate | None
    proposal: Proposal | None
    report: object
    failure: str


@dataclass(frozen=True)
class JointSearchResult:
    search: object
    artifacts: JointArtifactStore
    attempts: tuple[JointAttemptRecord, ...]
    initial_reports: tuple
    initial_evaluations: int


def run_joint_search(initial=(), *, catalog, model, context, coordinate_frame,
                     score_affecting_extra, make_attempt, plan, generations,
                     population_target, parent_target, max_attempts,
                     max_completed_scores, max_initial_evaluations,
                     chemistry, proxy, physical=None,
                     allow_locked_breeding=True):
    """Run actual joint sampling through the existing run_search selection/cache.

    make_attempt(g, parent_candidates, number) receives ONLY stored scored parent
    endpoints and returns JointGlobalAttempt or JointRepairAttempt. Global mode
    must be explicit ``glob`` and starts all-MASK. Repair must use ``repair`` and
    completely known child_tokens; input and returned tokens are checked against
    the declared child. There is no coordinate-freezing switch.

    plan follows search.GenerationPlan unchanged. Initial entries are endpoint
    candidates, not trusted scores: they are validated and hard-gated/scored here
    before inclusion. Required max_initial_evaluations is an exact nonnegative
    int. All initial candidates are validated and deduplicated by complete identity
    BEFORE any provider call; exceeding that unique count budget rejects the whole
    initial batch. Zero rejects any nonempty initial tuple. Reports and actual
    initial_evaluations (including chemistry rejections) are separate from
    run_search offspring counters/budgets. Rejected initial candidates are skipped;
    exact repeated initial identities are evaluated once, even if rejected.
    Per-attempt model-call limits are NOT a global
    compute budget; duplicate/cache-hit proposals can still incur sampling work.

    Only InvalidJointEndpoint from decoding a generated sample and explicit
    CandidateFailure are candidate failures. All configuration, numerical and
    provider errors propagate. Evidence is returned for completed/expected-failed
    attempts; an unexpected exception returns no partial success object. Provider
    side effects cannot be undone. Context and provider evidence use the supported
    snapshot values (records, dict/list/tuple, scalars and dense real tensors);
    opaque toolkit objects must be replaced with explicit evidence records.
    Context must cover target, interface selection,
    scoring configuration and versions; extra bytes cover invisible dependencies.

    A real TorchJointFlow must already bind its complete target encoding; this
    function checks its unit against context.units and keeps that binding stable.
    Callers MUST encode every attempt's target indices using precisely those frozen
    label/index mappings and include their declaration in the scoring context/extra
    when score-affecting. Integer tensors alone cannot prove label provenance.
    Other trusted protocol models (e.g. synthetic tests) retain caller responsibility
    for their target encoding; no binding is inferred or installed here.
    """
    if type(catalog) is not JointCatalog or type(context) is not ScoreContext:
        raise TypeError('exact JointCatalog and ScoreContext required')
    if type(initial) is not tuple:
        raise TypeError('initial must be a tuple of unscored endpoint candidates')
    if any(not callable(f) for f in (make_attempt, plan, chemistry, proxy)):
        raise TypeError('builders, planning and scoring providers must be callable')
    if physical is not None and (not callable(physical) or context.physical_version is None):
        raise ValueError('physical review requires callable and explicit physical_version')
    if type(score_affecting_extra) is not bytes or not score_affecting_extra:
        raise ValueError('nonempty score_affecting_extra bytes required')
    if type(coordinate_frame) is not str or not coordinate_frame.strip():
        raise ValueError('explicit coordinate_frame required')
    for value, name, lower in ((generations, 'generations', 1),
                              (population_target, 'population_target', 0),
                              (parent_target, 'parent_target', 0),
                              (max_attempts, 'max_attempts', 0),
                              (max_completed_scores, 'max_completed_scores', 0),
                              (max_initial_evaluations, 'max_initial_evaluations', 0)):
        if type(value) is not int or value < lower:
            raise ValueError(f'invalid {name}')
    if initial and max_initial_evaluations == 0:
        raise ValueError('initial evaluation budget exceeded: nonempty initial with zero budget')
    if type(allow_locked_breeding) is not bool:
        raise ValueError('allow_locked_breeding must be bool')
    fingerprint = catalog.layout.fingerprint()
    if (not hasattr(model, 'layout') or model.layout.fingerprint() != fingerprint
            or not hasattr(model, 'catalog') or type(model.catalog) is not JointCatalog
            or model.catalog != catalog):
        raise ValueError('model layout differs from catalog')
    model_metadata_witness = None
    if isinstance(model, TorchJointFlow):
        metadata = model.get_extra_state()
        encoding = metadata['target_encoding']
        if encoding is None:
            raise ValueError('TorchJointFlow requires a bound target encoding before search')
        if encoding['coordinate_unit'] != context.units:
            raise ValueError('model target encoding coordinate unit differs from score context')
        model_metadata_witness = _snapshot(metadata)
    context_witness = _snapshot(context)
    catalog_witness = _snapshot(catalog)
    watches, pending, records, initial_reports = [], {}, [], []
    artifacts = JointArtifactStore()

    def stable():
        _same(context, context_witness, 'score context')
        _same(catalog, catalog_witness, 'catalog')
        _same(model.catalog, catalog_witness, 'model catalog')
        if model_metadata_witness is not None:
            _same(model.get_extra_state(), model_metadata_witness, 'model target encoding/metadata')
        if catalog.layout.fingerprint() != fingerprint or model.layout.fingerprint() != fingerprint:
            raise ValueError('catalog/model layout changed')
        for value, witness, name in watches:
            _same(value, witness, name)

    def call(callback, *args):
        stable()
        try:
            return callback(*args)
        finally:
            stable()

    def provider(callback):
        def checked(candidate, score_context):
            witness = _snapshot(candidate)
            try:
                result = call(callback, candidate, score_context)
            finally:
                _same(candidate, witness, 'scoring candidate')
            watches.append((result, _snapshot(result), 'provider assessment'))
            return result
        return checked

    def evaluate_endpoint(proposal, candidate):
        scored = ScoreCandidate(proposal.identity, candidate)
        report = evaluate(scored, context, chemistry=provider(chemistry), proxy=provider(proxy),
                          physical=None if physical is None else provider(physical))
        watches.append((report, _snapshot(report), 'score report'))
        return report

    def identify(candidate):
        return identify_joint_candidate(candidate, context=context,
                                        score_affecting_extra=score_affecting_extra)

    population = []
    initial_items = {}
    for candidate in initial:
        _validate_candidate(catalog, candidate)
        if candidate.coordinate_unit != context.units or candidate.coordinate_frame != coordinate_frame:
            raise ValueError('initial candidate units/frame differ from search context')
        watches.append((candidate, _snapshot(candidate), 'initial candidate'))
        proposal = identify(candidate)
        initial_items.setdefault(proposal.identity, (proposal, candidate))
    if len(initial_items) > max_initial_evaluations:
        raise ValueError('initial evaluation budget exceeded: unique initial identities exceed limit')
    initial_evaluations = 0
    for proposal, candidate in initial_items.values():
        initial_evaluations += 1
        report = evaluate_endpoint(proposal, candidate)
        initial_reports.append(report)
        if report.chemistry.admitted:
            population.append(artifacts._publish(proposal, candidate, report))

    def propose(generation, parents, number):
        row = dict(generation=generation, number=number, mode='', sample=None,
                   candidate=None, proposal=None, report=None, failure='')
        records.append(row)
        try:
            parent_candidates = tuple(artifacts.lookup(parent) for parent in parents)
            spec = call(make_attempt, generation, parent_candidates, number)
            if type(spec) not in (JointGlobalAttempt, JointRepairAttempt):
                raise TypeError('make_attempt must return an explicit joint attempt')
            mode = 'glob' if type(spec) is JointGlobalAttempt else 'repair'
            row['mode'] = mode
            if type(spec.context) is not dict or spec.context.get('mode') != mode:
                raise ValueError('attempt context must explicitly declare the matching mode')
            if type(spec.metadata) is not bytes:
                raise TypeError('attempt metadata must be immutable bytes')
            tokens = None
            if mode == 'repair':
                if (not isinstance(spec.child_tokens, torch.Tensor) or spec.child_tokens.dtype != torch.long
                        or tuple(spec.child_tokens.shape) != (catalog.layout.num_tokens,)):
                    raise ValueError('repair child_tokens must be a layout-sized long tensor')
                tokens = tuple(spec.child_tokens.detach().cpu().tolist())
                # This is a declared CHILD configuration, not a sampled failure.
                decoded = catalog.decode_endpoint(tokens)
                if _snapshot(decoded.graph) != _snapshot(spec.child_graph):
                    raise ValueError('declared child graph differs from child tokens')
            spec_witness = _snapshot(spec)
            watches.append((spec, spec_witness, 'declared joint attempt'))
            sample = sample_joint_flow(model, spec.context, initial_x=spec.initial_x,
                                       seed=spec.seed, max_step=spec.max_step,
                                       max_model_calls=spec.max_model_calls,
                                       initial_tokens=None if tokens is None else spec.child_tokens)
            _same(spec, spec_witness, 'declared joint attempt')
            stable()
            row['sample'] = sample
            if type(sample) is not JointSample:
                raise TypeError('sampler must return an exact JointSample')
            if (type(sample.model_calls) is not int or not 0 <= sample.model_calls <= spec.max_model_calls
                    or sample.max_model_calls != spec.max_model_calls or sample.max_step != spec.max_step
                    or sample.seed != spec.seed or sample.integrator != 'euler'):
                raise ValueError('sample evidence differs from declared per-attempt budget/settings')
            watches.append((sample, _snapshot(sample), 'completed joint sample'))
            if tokens is not None and tuple(sample.tokens.detach().cpu().tolist()) != tokens:
                raise ValueError('sampler changed fixed child tokens')
            if tokens is not None and (sample.events or any(step.tokens != tokens for step in sample.steps)):
                raise ValueError('repair sample history must keep child tokens fixed without reveals')
            try:
                candidate = decode_joint_sample(catalog, sample, mode=mode,
                    coordinate_unit=context.units, coordinate_frame=coordinate_frame,
                    metadata=spec.metadata)
            except InvalidJointEndpoint as exc:
                raise CandidateFailure(f'invalid joint endpoint: {exc}') from exc
            watches.append((candidate, _snapshot(candidate), 'joint candidate'))
            row['candidate'] = candidate
            proposal = identify(candidate)
            row['proposal'] = proposal
            old = pending.get(proposal.key)
            if old is not None and old[0].identity != proposal.identity:
                raise ValueError('conflicting pending joint identity')
            pending.setdefault(proposal.key, (proposal, candidate))
            return proposal
        except CandidateFailure as exc:
            row['failure'] = str(exc)
            raise

    def score(proposal):
        stored, candidate = pending[proposal.key]
        if stored != proposal:
            raise ValueError('score proposal differs from stored identity')
        try:
            report = evaluate_endpoint(proposal, candidate)
            records[-1]['report'] = report
            if not report.chemistry.admitted:
                raise CandidateFailure(f'chemistry rejected: {report.chemistry.reason}')
            artifacts._publish(proposal, candidate, report)
            return report.proxy.interface, report.proxy.geometry
        except CandidateFailure as exc:
            records[-1]['failure'] = str(exc)
            raise

    search = run_search(tuple(population), generations=generations,
                        population_target=population_target, parent_target=parent_target,
                        max_attempts=max_attempts, max_completed_scores=max_completed_scores,
                        plan=lambda g, p: call(plan, g, p), propose=propose, score=score,
                        allow_locked_breeding=allow_locked_breeding)
    stable()
    return JointSearchResult(search, artifacts,
                             tuple(JointAttemptRecord(**row) for row in records),
                             tuple(initial_reports), initial_evaluations)
