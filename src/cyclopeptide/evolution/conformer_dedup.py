"""Bounded, fixed-frame deduplication of caller-certified labelled graphs.

This is an independent primitive, not connected to generation or score caches.
The caller must certify chemical identity, the same numbered graph for each
graph key, and a common target frame. Crucially, the caller must independently
certify for EACH graph that EVERY label-preserving automorphism preserves the
real stereochemical semantics. Ordinary node/edge strings do not in general
encode tetrahedral orientation or permutation parity. If that condition is not
established, change the representation so forbidden permutations are excluded,
or do not use this primitive. A caller's declaration is not verified here.
This is not general chemical symmetry or stereochemistry handling. We neither
infer chemistry nor canonicalize graphs across different graph keys. All
comparisons use the entire explicitly labelled graph, not aligned peptides.
Inputs must be trusted, ordinary data objects; type checks in this module are
not a sandbox against arbitrary hostile Python objects.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import hypot, isfinite, sqrt


_MAX_NODES = 32
_MAX_ATTEMPTS = 1_000_000


def _name(value, field):
    if type(value) is not str or not value.strip():
        raise ValueError(f"{field} must be a nonempty built-in str")
    return value


def _integer(value, field, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{field} must be a built-in int in [{minimum}, {maximum}]")
    return value


def _real(value, field):
    # Exact concrete types prevent a numeric subclass from spoofing equality,
    # conversion or ratio methods. No third-party scalars are accepted implicitly.
    if type(value) not in (float, int, Fraction):
        raise ValueError(f"{field} must be a built-in float, int, or Fraction exactly representable as binary64")
    try:
        result = float(value)
    except (ValueError, OverflowError):
        raise ValueError(f"{field} must be finite and exactly representable as binary64") from None
    if not isfinite(result):
        raise ValueError(f"{field} must be finite and exactly representable as binary64")
    if type(value) is not float:
        numerator, denominator = result.as_integer_ratio()
        if type(value) is int:
            exact = numerator == value * denominator
        else:
            exact = numerator * value.denominator == value.numerator * denominator
        if not exact:
            raise ValueError(f"{field} must be finite and exactly representable as binary64")
    return result


@dataclass(frozen=True)
class LabelledGraph:
    """An undirected simple graph with caller-defined string node/edge labels.

    Node numbers are tuple positions, starting at zero. Edges are (i, j, label)
    with i < j; edge order must be lexicographic. Indices must be exact built-in
    ints, not subclasses. Labels and graph/conformation keys must be exact
    built-in str objects, not subclasses. Labels must encode every
    distinction that the caller wants preserved. A True declaration of
    ``stereo_automorphisms_certified`` is required for each graph: the caller
    certifies that *every* automorphism preserving these exact labels preserves
    the intended actual stereochemical semantics, including orientation and
    permutation parity where relevant. This is an assertion, not verification.
    A centre's string stereolabel alone cannot guarantee that condition. This
    representation does not check actual atoms, bonds, or stereochemistry and
    cannot filter individual stereochemically forbidden permutations. Relabel
    or otherwise represent the graph to exclude them, or do not use it.
    """
    labels: tuple[str, ...]
    edges: tuple[tuple[int, int, str], ...]
    stereo_automorphisms_certified: bool

    def __post_init__(self):
        if self.stereo_automorphisms_certified is not True:
            raise ValueError("caller must certify every labelled-graph automorphism preserves stereochemical semantics")
        if not isinstance(self.labels, tuple) or not self.labels:
            raise ValueError("labels must be a nonempty tuple")
        for label in self.labels:
            _name(label, "node label")
        if not isinstance(self.edges, tuple):
            raise ValueError("edges must be a tuple")
        previous = (-1, -1)
        for edge in self.edges:
            if not isinstance(edge, tuple) or len(edge) != 3:
                raise ValueError("each edge must be an (i, j, label) tuple")
            i, j, label = edge
            _integer(i, "edge index", 0, len(self.labels) - 1)
            _integer(j, "edge index", 0, len(self.labels) - 1)
            _name(label, "edge label")
            if i >= j or (i, j) <= previous:
                raise ValueError("edges must have unique, increasing index pairs")
            previous = (i, j)


@dataclass(frozen=True)
class Conformer:
    """Coordinates accept only exact builtin float, int, and Fraction types.

    Integer and Fraction values must be exactly representable in binary64.
    Subclasses and other numeric scalar types are rejected; callers must
    explicitly validate and convert them themselves before constructing this.
    """
    graph_key: str
    conformation_key: str
    graph: LabelledGraph
    coordinates: tuple[tuple[float, float, float], ...]
    old: bool = False
    locked: bool = False

    def __post_init__(self):
        _name(self.graph_key, "graph_key")
        _name(self.conformation_key, "conformation_key")
        if not isinstance(self.graph, LabelledGraph):
            raise ValueError("graph must be a LabelledGraph")
        if not isinstance(self.old, bool) or not isinstance(self.locked, bool):
            raise ValueError("old and locked must be bool")
        if self.locked and not self.old:
            raise ValueError("locked conformers must be old")
        if not isinstance(self.coordinates, tuple) or len(self.coordinates) != len(self.graph.labels):
            raise ValueError("coordinates must be a tuple with one point per node")
        points = []
        for point in self.coordinates:
            if not isinstance(point, tuple) or len(point) != 3:
                raise ValueError("each coordinate must be a three-tuple")
            points.append(tuple(_real(x, "coordinate") for x in point))
        object.__setattr__(self, "coordinates", tuple(points))

    @property
    def key(self):
        return self.graph_key, self.conformation_key


class EnumerationBudgetExceeded(ValueError):
    """The complete automorphism set could not be enumerated within budget."""


def automorphisms(graph, *, max_nodes, max_attempts):
    """Return all label-preserving permutations; reject incomplete enumeration.

    max_attempts counts every attempted source-to-target assignment, including
    rejected assignments, rather than just complete permutations. Both limits
    are per graph. They have hard ceilings of 32 nodes and 1,000,000 attempts.
    Both budgets must be exact built-in ints, not subclasses.
    """
    if not isinstance(graph, LabelledGraph):
        raise ValueError("graph must be a LabelledGraph")
    _integer(max_nodes, "max_nodes", 1, _MAX_NODES)
    _integer(max_attempts, "max_attempts", 1, _MAX_ATTEMPTS)
    n = len(graph.labels)
    if n > max_nodes:
        raise EnumerationBudgetExceeded("node budget exceeded")
    edge = {(i, j): label for i, j, label in graph.edges}
    def bond(i, j):
        return edge.get((min(i, j), max(i, j)))
    candidates = [tuple(j for j in range(n) if graph.labels[i] == graph.labels[j])
                  for i in range(n)]
    mapping = [-1] * n
    used = set()
    result = []
    attempts = 0
    def visit(i):
        nonlocal attempts
        if i == n:
            result.append(tuple(mapping))
            return
        for j in candidates[i]:
            attempts += 1
            if attempts > max_attempts:
                raise EnumerationBudgetExceeded("candidate assignment budget exceeded")
            if j in used or any(bond(i, k) != bond(j, mapping[k]) for k in range(i)):
                continue
            mapping[i] = j
            used.add(j)
            visit(i + 1)
            used.remove(j)
            mapping[i] = -1
    visit(0)
    return tuple(result)


def _distance(a, b, permutations):
    n = len(a.coordinates)
    # Enumeration is already complete. Exact equality is the global minimum;
    # check it first so unrelated overflowing permutations cannot hide it.
    zeros = (permutation for permutation in permutations
             if all(a.coordinates[i] == b.coordinates[j]
                    for i, j in enumerate(permutation)))
    zero = min(zeros, default=None)
    if zero is not None:
        return 0.0, zero
    factor = sqrt(n)
    best = None
    for permutation in permutations:
        differences = []
        for i, j in enumerate(permutation):
            for x, y in zip(a.coordinates[i], b.coordinates[j]):
                difference = x - y
                if not isfinite(difference):
                    raise ValueError("coordinate difference is not finite")
                differences.append(difference)
        scale = max(map(abs, differences))
        # Scaling before squaring avoids overflow and keeps a lone subnormal
        # displacement from disappearing before the norm is calculated.
        distance = (scale * (hypot(*(d / scale for d in differences)) / factor)
                    if scale else 0.0)
        if not isfinite(distance) or (scale and distance == 0):
            raise ValueError("RMSD is not representable as a finite nonzero float")
        candidate = (distance, permutation)
        if best is None or candidate < best:
            best = candidate
    return best


@dataclass(frozen=True)
class Merge:
    """Mapping uses removed node i -> retained node permutation[i]."""
    removed: tuple[str, str]
    retained: tuple[str, str]
    distance: float
    permutation: tuple[int, ...]


@dataclass(frozen=True)
class DedupResult:
    retained: tuple[Conformer, ...]
    merges: tuple[Merge, ...]
    requested: int
    shortage: int


def deduplicate(conformers, threshold, *, target, max_nodes, max_attempts):
    """Greedily retain by locked, old, then key; merge only to retained items.

    A candidate within the inclusive threshold of multiple retained items maps
    to the nearest, then lexicographically smallest key on a distance tie.
    The returned permutation maps removed indices to retained indices; among
    equal-distance permutations the lexicographically smallest is chosen.
    Proximity is not transitive: merged candidates never serve as representatives.
    Two locked items within threshold are an error. Different graph keys are
    never compared. `target` only reports shortage, it does not cap retained
    items or pad the result. Enumerating any graph beyond budget rejects the call.
    Target and both budgets must be exact built-in ints, not subclasses.
    Threshold comparison uses computed floating-point RMSD without a tolerance;
    unrepresentable differences or norms raise rather than silently overflow.
    Threshold has the same exact-input conversion and type rules as coordinates.
    Even with exact input conversion, subsequent IEEE floating-point arithmetic
    rounds; the computed RMSD and threshold decision are not mathematically exact.
    """
    threshold = _real(threshold, "threshold")
    if threshold < 0:
        raise ValueError("threshold must be nonnegative")
    _integer(target, "target", 0, 2**63 - 1)
    _integer(max_nodes, "max_nodes", 1, _MAX_NODES)
    _integer(max_attempts, "max_attempts", 1, _MAX_ATTEMPTS)
    if not isinstance(conformers, (tuple, list)):
        raise ValueError("conformers must be a tuple or list")
    graphs, seen = {}, set()
    for item in conformers:
        if not isinstance(item, Conformer):
            raise ValueError("all conformers must be Conformer instances")
        if item.key in seen:
            raise ValueError("conformer keys must be unique")
        seen.add(item.key)
        if item.graph_key in graphs and graphs[item.graph_key] != item.graph:
            raise ValueError("one graph key must have one identical numbered graph")
        graphs[item.graph_key] = item.graph
    perms = {key: automorphisms(graph, max_nodes=max_nodes, max_attempts=max_attempts)
             for key, graph in sorted(graphs.items())}
    ordered = sorted(conformers, key=lambda x: (not x.locked, not x.old, x.key))
    retained, merges = [], []
    for item in ordered:
        matches = []
        for rep in retained:
            if item.graph_key == rep.graph_key:
                d, permutation = _distance(item, rep, perms[item.graph_key])
                if d <= threshold:
                    if item.locked and rep.locked:
                        raise ValueError("locked conformers conflict within threshold")
                    matches.append((d, rep.key, permutation))
        if matches:
            distance, key, permutation = min(matches)
            merges.append(Merge(item.key, key, distance, permutation))
        else:
            retained.append(item)
    return DedupResult(tuple(retained), tuple(merges), target, max(0, target - len(retained)))
