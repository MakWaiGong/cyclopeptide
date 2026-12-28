"""Metadata-first, caller-declared train/validation pair construction.

Test metadata is validated, but this adapter never requests test bodies: test
truth must not be read without separate caller authorization. The caller must
provide a complete and correct frozen manifest and a trusted fetcher; declared
identities are not proof of provenance, licensing, split truth, absence of
homology or leakage. A fetcher can independently read arbitrary content, and
its side effects (including earlier fetches on failure) cannot be undone. This
module neither accesses files nor authenticates the fetched structure.
"""

from .core import _number
from .split_scoped_loading import fetch_authorized
from .training_data import LabeledStructure, build_training_pairs


def load_scoped_pairs(manifest, *, fetcher, seed, replicas=1, global_sigma=1.0,
                      retained_sigma=0.1, fragment_sigma=1.0):
    """Construct deterministic train/val pairs without requesting test bodies.

    Validate the entire declared manifest before invoking the caller's fetcher;
    both train and val must be nonempty. Calling this function requests the
    labeled structures, including endpoint truth, for BOTH train and validation;
    the caller must authorize both uses. Returned PairRecords contain endpoint
    truth. Validation repair starts are derived from endpoints and, together with
    exposed seeds and scales, may reveal them. Training and validation-based
    model selection using these pairs are controlled reconstruction diagnostics,
    not blind evaluation. Never expose these pairs or their construction metadata
    as blind-test inputs. Immediately match each fetched exact
    LabeledStructure's source and parent against its manifest entry and construct
    its pairs before the next fetch, insulating results from later mutations.
    Pair ordering and values match build_training_pairs on the selected subset
    with its own parent assignments. Exceptions propagate with no partial result;
    external callback effects remain. Inputs and callbacks must be trusted and
    not concurrently mutate the manifest or fetched values during consumption.
    """
    if not callable(fetcher):
        raise ValueError("fetcher must be callable")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if isinstance(replicas, bool) or not isinstance(replicas, int) or replicas <= 0:
        raise ValueError("replicas must be a positive integer")
    scales = tuple(_number(value, name) for value, name in (
        (global_sigma, "global_sigma"), (retained_sigma, "retained_sigma"),
        (fragment_sigma, "fragment_sigma")))
    if any(value <= 0 for value in scales):
        raise ValueError("noise scales must be positive")

    # The shared loader validates the complete manifest before its callback.
    # This callback is local and reads no sample body; its metadata are copies.
    selected = fetch_authorized(manifest, authorized_splits=("train", "val"),
                                fetcher=lambda source_id: None)
    entries = {item.metadata.source_id: item.metadata for item in selected}
    if {entry.split for entry in entries.values()} != {"train", "val"}:
        raise ValueError("manifest must contain at least one train and one val source")

    def fetch_and_build(source_id):
        entry = entries[source_id]
        example = fetcher(source_id)
        if type(example) is not LabeledStructure:
            raise ValueError("fetcher must return exact LabeledStructure values")
        if (type(example.source_id) is not str or type(example.parent_id) is not str or
                example.source_id != entry.source_id or example.parent_id != entry.parent_id):
            raise ValueError("fetched source/parent does not match manifest")
        assignments = {"train": [], "val": [], "test": []}
        assignments[entry.split].append(entry.parent_id)
        return build_training_pairs(
            (example,), assignments, seed=seed, replicas=replicas,
            global_sigma=scales[0], retained_sigma=scales[1], fragment_sigma=scales[2])

    fetched = fetch_authorized(manifest, authorized_splits=("train", "val"),
                               fetcher=fetch_and_build)
    records = [record for item in fetched for record in item.value]
    split_order = {"train": 0, "val": 1}
    mode_order = {"glob": 0, "repair": 1}
    return tuple(sorted(records, key=lambda record: (
        split_order[record.split], record.source_id, record.replica,
        mode_order[record.mode])))
