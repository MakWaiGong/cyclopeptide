# Target-only joint de novo diagnostic runner (V1)

## What this entry does — and does not establish

`methods/ringweave/scripts/evaluate_joint.py` is a separate entry; it does not modify or route through the older evaluation CLI/benchmark. Omitted mode is **preflight: zero sampling and zero optimization**. `run` explicitly launches the unchanged `methods/ringweave/scripts/train_joint.py sample` once per fixed target × seed, serially on CPU with one thread. No training, evolution, repair, rejection-resampling, best-seed selection or hidden fallback model is implemented.

The model condition is **every heavy atom of the selected receptor**, with `interface_mask` all `true`. The existing prior is centered on the centroid of those rows, not a native ligand/contact pocket. The collision diagnostic independently uses every declared receptor row. This does **not** imply inclusion of cofactors, water, crystal mates or every chain in a biological assembly. Scope and missing-atom declarations must be supplied.

The four reported axes are narrow diagnostics, not whole-molecule chemical validity, physical stability, binding or activity. RDKit may be unavailable: that is an unavailable graph check, not a pass. There is no energy, affinity or experimental scoring provider. Native RMSD/DockQ are deliberately absent for newly generated sequences.

Length bounds and every scientific threshold are explicit. First inspect the admitted real-data length distribution; freeze scientifically approved bounds only afterward. A checkpoint must match that exact layout. No lengths or policies here are optimized or calibrated.

## Entry and resource bounds

```text
python methods/ringweave/scripts/evaluate_joint.py [preflight|run] \
  --manifest TARGET_MANIFEST.json --policy POLICY.json \
  --ccd-library TRUSTED_CCD_DIRECTORY \
  --min-residues EXPLICIT_MIN --max-residues EXPLICIT_MAX \
  --seeds SEED_1 SEED_2 ... \
  --noise-scale EXPLICIT_ANGSTROM_SIGMA --max-step EXPLICIT_EULER_STEP \
  --max-model-calls EXPLICIT_PER_ATTEMPT_BUDGET \
  --output-dir NEW_DIRECTORY --trust-local-inputs
```

For `run`, add `--checkpoint TRAINED_STATE_ONLY.pt --trust-local-checkpoint`. No checkpoint is acceptable in preflight, but then `sampling_ready=false` and `sampling_readiness_reason=no_checkpoint; preflight_only`. If a checkpoint is supplied, preflight calls the existing controlled state-only loader with `weights_only=True`, validates bindings and architecture, and performs **no forward/sample call**. `sampling_ready` describes **engineering checkpoint readiness only**, not target independence. `independence_status` is separately `not_audited`, `passed` (declared-parent disjointness only), or `failed`. Without a checkpoint-bound complete training manifest it stays `not_audited`, with `heldout_evaluation_ready=false`; such a run cannot be claimed as an independent held-out evaluation. No seen-target override mode exists. Loading a checkpoint does not prove it was properly trained or scientifically useful; the caller must establish that provenance. Tests below explicitly use synthetic/untrained weights, never reported as real evaluation.

The default engineering subprocess timeout is 120 seconds (maximum 120); each timeout kills/waits for that direct Python child. There is one worker, CPU only, OMP/MKL/OpenBLAS thread count 1. The fixed plan reserves `targets × seeds × max_model_calls` against `--max-total-model-calls`. `--max-diagnostic-pairs` bounds the worst-case receptor-row × candidate-real-atom comparisons. Byte, target-count, seed-count and attempt-count limits reject oversized inputs rather than silently crop them.

These are trusted-local immutable-tree contracts, not a sandbox for hostile concurrent mutation. Existing `train_joint.py` owns bounded JSON reading, symlink checks, target validation, catalog construction and checkpoint parsing. The new entry imports those fixed repository helpers; it does not implement a second checkpoint loader. Actual sampling always uses the unchanged entry as a subprocess, without a shell. No files are downloaded and no dependencies installed.

## Strict target manifest

Top-level exact fields:

```json
{
  "schema": "joint-denovo-target-manifest-v1",
  "interface_policy": "all-receptor-heavy-atoms",
  "targets": [
    {
      "target_id": "unique-target-id",
      "parent_id": "declared-parent-or-family",
      "split": "test",
      "target": {"path": "targets/example.json", "sha256": "64-lowercase-hex"},
      "diagnostics": {"path": "contexts/example.json", "sha256": "64-lowercase-hex"}
    }
  ]
}
```

All paths are relative POSIX JSON paths beneath the manifest directory. Empty/dot/traversal segments, absolute paths, backslashes, symlinks, duplicate IDs/paths, unknown fields, bad hashes and non-test splits are rejected. Repeated parent IDs may represent multiple targets of a parent and must not be interpreted as independent families.

The target file remains the existing **joint-target-v1** exact schema:
`schema, target_coordinates, target_elements, target_residues, interface_mask, target_encoding, coordinate_unit, coordinate_frame`, optional `source`. The encoding mappings must equal the fixed model vocabulary, all coordinates use angstrom, and every mask row is `true`. Endpoint/peptide/tokens/graph fields are forbidden. Scientific target selection must not derive from native peptide contacts.

## Strict diagnostic context sidecar

Exact fields:

```json
{
  "schema": "joint-denovo-target-context-v1",
  "target_sha256": "64-lowercase-hex-of-target-file",
  "coordinate_unit": "angstrom",
  "coordinate_frame": "same-nonblank-target-frame",
  "atoms": [
    {"row_id": "source:model:chain:residue:icode:atom:altloc", "element": "C", "coordinates": [0, 0, 0]}
  ],
  "model_to_full_rows": [0],
  "scope": {"description": "selected whole receptor, heavy atoms only; source and omissions declared here"}
}
```

`atoms` and model target arrays have exactly equal lengths. `model_to_full_rows` is a complete integer bijection (booleans are not indices). It binds every model row to the exact same coordinate and element in diagnostic row order. IDs are nonblank and unique. H/D/T rows are refused. The sidecar never supplies radii: those are policy choices.

`scope` is a bounded plain JSON object (depth ≤8, ≤4096 nodes, ≤64 KiB). Supply structure/source byte hashes, receptor chain/model/assembly selection, atom naming/altloc rules, missing atom/residue policy, hydrogen stripping, and what is excluded. These remain provenance declarations, not authenticated completeness. Every diagnostic uses the supplied snapshot; there is no coordinate registration or unit conversion.

## Explicit policy — no scientific defaults

Exact top-level fields: `schema='joint-denovo-policy-v1', label, closure, stereo, clash`.

- `closure`: exact `HT, SS, length_epsilon, cross_epsilon`. Each HT/SS rule has `distance=[lower,upper]` in angstrom, `angles=[[lower,upper],[lower,upper]]` in degrees, and `dihedrals=[[lower,upper],...]` in degrees within [-180,180]. Intervals are inclusive; express a wrapped interval as two intervals. ±180 are equivalent. `length_epsilon` has coordinate units; `cross_epsilon` applies to normalized projected directions and is dimensionless.
- `stereo`: exact `length_threshold` (angstrom), `area_threshold`, `relative_volume_threshold` (both dimensionless), and `reference_review`. Review exact fields are `catalog_sha256, status=('verified'|'unreviewed'), evidence=(nonblank string|null)`. Verified requires actual externally supported evidence. The code does not infer review status. Unreviewed nonempty center sets yield `unavailable`; empty center sets yield `not_applicable`.
- `clash`: exact `radii` (element → positive radius in angstrom), `radii_source` (nonblank version/source declaration), `tolerance` (nonnegative angstrom), `comparison=('lt'|'le')`, `max_clashes` (explicit nonnegative integer). Cover all declared target elements and C/N/O/S for V1 candidates. Every radius sum minus tolerance must be positive.

No executable real-policy template or default numeric scientific values are shipped. `methods/ringweave/tests/unit/test_joint_endpoint.py:policy_fixture` is **SYNTHETIC TEST ONLY — NOT CALIBRATED**: its broad intervals and arbitrary radii exercise contract behavior, not real molecular acceptability. Do not promote that fixture into a research protocol.

### Axis meanings

1. **graph**: reconstruct frozen catalog binding and validate through existing RDKit valence/aromaticity sanitization (implicit H). Report a separate explicit unit-graph topology; template-internal rings are not counted as peptide macrocycles. The connected unit graph must have cycle rank one. The conservative existing topology cannot establish a one-residue self-closure as a peptide macrocycle, so it is unsupported, not silently passed. RDKit absence is unavailable. Stereo tags are not translated by that RDKit adapter.
2. **closure**: HT measures CA(last)-C(last)-N(first)-CA(first); SS measures CB(i)-SG(i)-SG(j)-CB(j). Require the actual middle single bond, then report its distance, two angles and signed dihedral. Degenerate/undefined quantities remain null/unknown, not zero success. This is local closure geometry only, **not** all-bond strain, intramolecular collisions or relaxation.
3. **stereo**: map independent CCD-ideal ordered tetrahedra/signs through the exact inverse `slot_indices` mapping, then call `diagnose_stereo_endpoint`. Generated coordinates never define expected signs. Report every center and unknown/mismatch outcomes. These are ordered-direction checks, not a complete CIP/protonation certification; caller review and complete-center claims remain explicit.
4. **full_target_clash**: call `diagnose_full_target_clashes` on every supplied receptor heavy atom versus every decoded real candidate atom, with row-bound radii, no interface filtering or intermolecular exclusions. Threshold is `r_target+r_candidate−tolerance`; report all clashes, minima, pair count and exact inputs.

Every applicable axis runs even if another fails. `qualification_pass=true` requires every axis to pass (or stereo not applicable); any measured failure yields false; unavailable/unknown/unsupported without a measured failure yields null. The name deliberately says diagnostic qualification, not molecular validity. Unassessed whole-graph bond geometry, intramolecular clashes, energy, affinity, synthesis and activity are listed explicitly.

## Persisted fixed attempt plan and failure accounting

Admission has an explicit boundary. First validate bounded manifest/target/context/policy/catalog inputs, limits and checkpoint bytes (without deserializing the checkpoint); invalid inputs at this stage create no plan and are not executed attempts. Then persist `admission.json` and the fixed all-`not_started` `plan.json` **before** the environment-dependent checkpoint loader and training-reference readiness audit. A checkpoint import/load/readiness failure after this boundary writes `preflight_failure.json`, `config.json`, the full `attempts.json` and `summary.json` with status `preflight_failed`, planned=N and started=0; no sampling occurs. `prepare_inputs` and `initialize_checkpoint` implement the two phases; convenience `prepare` is in-memory-only and the CLI supplies the persistence boundary.

Before sampling: freeze config, manifest/policy/checkpoint/catalog/layout/source hashes, seeds and target order. Each attempt is reserved in `plan.json`; ordinal IDs do not depend on target names. No duplicate seeds, no failure replacement draws.

```text
admission.json                            # admitted inputs before checkpoint environment load
config.json
plan.json
preflight_failure.json                    # only for post-freeze readiness failure
attempts/a000000/started.json
attempts/a000000/stdout.log
attempts/a000000/stderr.log
attempts/a000000/sampling/config.json
attempts/a000000/sampling/sample.json       # existing sampler raw result
attempts/a000000/sampling/failure.json      # existing sampler error, if any
attempts/a000000/diagnostics.json
attempts/a000000/result.json
attempts.json                              # every planned row, including not_started
summary.json
```

Raw discovery runs after every child outcome, including nonzero exit and timeout. `artifact_present`/legacy `raw_present` record actual file presence; bounded reads record its SHA256 even if JSON is malformed, or an explicit hash-unavailable reason if it exceeds bounds/is unreadable. `sample_contract_verified` and `sampling_completed` are separate: neither becomes true on nonzero exit/timeout, even when a normal-looking raw file exists. A zero exit alone is insufficient: raw execution, token/slot/finite-coordinate/catalog bindings must also verify before counting completion. The raw sample is already on disk before diagnostics. A diagnostic/environment failure cannot delete it. Invalid endpoints have raw tokens/coordinates/events, count as started sampling failures and continue to the next predeclared seed. Subprocess errors, timeouts, input mutation and unexpected diagnostic exceptions abort further work; remaining planned rows stay `not_started`, not silently dropped or counted as attempted molecules. No replay/resume mode currently exists; do not rerun into an old output directory. An interrupted write/run has `started.json` and a fixed plan for manual reconciliation, never an automatically inferred success.

Counters distinguish planned, started, `raw_artifacts` (present files), `sampled` (successful child plus complete verified sample contract), `sample_contract_verified`, decoded, diagnosed and qualified. Full-plan and per-started rates state numerator and denominator; zero denominator → null. Per-axis unavailable/unknown/unsupported/not_evaluated are separately counted. A generic exception's model calls are unknown unless the existing sampler reports them; unknown is never replaced with zero. Counts describe engineering outcomes, not confidence intervals or biological replicates. `by_target` is supplied; multiple seeds are not independent targets. Do not infer target-level uncertainty from pooled seed rates.

## Diversity and train-reference novelty

Recipe identity is **not** the exact coordinate/cache identity of `joint_search`, nor a general canonical SMILES identity. Within one frozen catalog:

- HT: lexicographically minimal **forward** cyclic rotation; never reverse a sequence or erase stereo semantics.
- SS: preserve N→C ordered sequence, free termini and sorted declared bridge endpoints. No ring rotation.

The identity includes catalog SHA256 and version. Different catalog bindings are deliberately incomparable. Report unique recipe counts per decoded and per qualified pool; no symmetry-aware conformer diversity is claimed in V1. The existing bounded conformer deduplicator is not plugged in because its ≤32-node and stereo-automorphism certification requirements are not generic full-peptide guarantees.

Optional `--training-reference` uses exact fields:

```text
schema: joint-denovo-training-reference-v1
identity_schema: joint-recipe-identity-v1
catalog_sha256, checkpoint_sha256, training_dataset_sha256
manifest_records: complete original train_joint manifest records array
records: [{source_id,parent_id,split:'train',record_sha256,residue_codes,closure}, ...]
```

Each original manifest row has `{source_id,parent_id,split,path,sha256}`. Its complete compact sorted-key JSON SHA256 (the original train_joint convention) must equal checkpoint metadata `training.dataset_sha256`. The reference rows must cover exactly all train IDs and match their parents and record hashes; source/parent split overlap is rejected. Paths resolve **relative to the training-reference file's directory**, so place it alongside the original record tree. After metadata binding, only train record JSON files are opened with the existing bounded readers, hash-checked and parsed with the existing record loader. Decode their actual tokens and require exact equality to the indexed sequence/closure. **Val/test paths are never opened.** No native held-out endpoint reaches sampling.

The complete checkpoint-byte-bound manifest's **train AND val parent IDs** are checked against every test target parent ID before any sample or optional train-record read. Any overlap is rejected; a missing/incomplete novelty recipe index cannot bypass this parent gate when the manifest itself is bound. Without that manifest, independence remains `not_audited`, not silently passed. A passed check establishes only equality-based declared-parent disjointness, not sequence homology decontamination, truthful parent labels or absence of all training exposure.

Missing index, checkpoint dataset binding, training record bytes or incompatible recipe declarations → novelty unavailable; it does not mean all generated designs are new. Bad path/hash contracts are input errors, not novel molecules. Available novelty is only against the byte-bound frozen training index, not external chemical space, experimental novelty or target generalization. Exact recipe novelty does not establish low sequence similarity. No homology clustering is implemented.

## Focused tests (CPU; no real training)

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=methods/ringweave/src:methods/ringweave/tests \
timeout 120s /data/L202500335/miniconda3/envs/cyclopeptide/bin/python \
  -m unittest unit.test_joint_endpoint integration.test_joint_denovo -v
```

For the optional real sampler test, set `JOINT_TEST_CCD_LIBRARY` to an existing trusted local 20-AA CCD reference directory. It creates a tiny model with synthetic deterministic output biases, exports a state-only artifact with `optimizer_steps=0`, reloads it, runs the unchanged sampler subprocess, and compares same-seed raw outputs from separate run directories. That test establishes engineering wiring and repeatability only, not learned performance. Without the environment variable it is explicitly skipped.

Other tests cover strict manifests/context row mapping, default zero sampling, invalid endpoint denominators, timeout/abort behavior, frozen-plan checkpoint import failures, train/val parent overlap rejection, raw-on-nonzero/timeout/malformed-output persistence, RDKit absence, mirrored/degenerate stereo, closure intervals and ±180 wrap, full-receptor collision rows, HT/SS identity rules and byte-bound train-only reference access.
