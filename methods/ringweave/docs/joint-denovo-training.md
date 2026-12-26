# Joint de novo training admission wrapper

`methods/ringweave/scripts/train_joint_denovo.py` wraps the existing `methods/ringweave/scripts/train_joint.py` trainer. It does not implement a second model, optimizer, checkpoint loader or sampler. The default is **preflight**, with no optimization. Explicit `train` or `--train` is required to optimize, and a consistent ready build receipt is additionally required. `sample` is refused here: use the separate target-only `methods/ringweave/scripts/evaluate_joint.py` entry.

## Protocol and current scientific boundary

- The endpoint is jointly generated standard-AA peptide identity, length, one HT or one SS closure, and heavy-atom coordinates. It is not a fixed-native-graph structure predictor.
- Source graph connectivity must be explicit and chemically compatible with the frozen CCD catalog. Missing atoms, unknown closure provenance and unsupported chemistry are not reconstructed.
- The model receives all observed selected-receptor heavy atoms (`interface_mask` exactly all true), not a native-contact-derived pocket. Missing receptor atoms and biological assembly completeness are not silently inferred. Known excluded covalent receptor appendages must be rejected by preparation, not silently cropped.
- Native held-out peptide graphs/coordinates are not loaded by this training wrapper. It checks the test target *inventory metadata* only for separation. This does not authenticate an external source declaration or prove that the receptor source itself was selected independently.
- Audit candidate lengths first. The user's formal min/max lengths remain undecided until there is an admitted real training population. Engineering fixtures and held-out lengths are not a basis for choosing them.
- Data-source readiness is not proof of independent homology clustering, unseen target families, usable sample size, or learned binding performance. A supplied homology artifact is a hash-bound external declaration; clustering is not recomputed here.

## Preparation and zero-update preflight

1. Prepare a strict `joint-denovo-source-manifest-v1` described in `methods/ringweave/docs/joint-denovo-data.md`.
2. Run `methods/ringweave/scripts/prepare_joint_data.py audit` with explicit bounded I/O and `--trust-local-inputs`. Preserve every candidate, rejection reason and original split.
3. Review admitted **train** lengths and parent/source/sequence/homology separation, then explicitly choose the formal length range. Do not choose it from the held-out test audit.
4. Run `prepare_joint_data.py build` with those exact bounds into a fresh output directory.
5. Run the following entry with actual reviewed values. Angle-bracket values are explanatory placeholders, not runnable defaults:

```text
python methods/ringweave/scripts/train_joint_denovo.py preflight \
  --data-receipt <BUILD_DIRECTORY/receipt.json> \
  --ccd-library <TRUSTED_CCD_DIRECTORY> \
  --min-residues <APPROVED_MIN> --max-residues <APPROVED_MAX> \
  --noise-scale <EXPLICIT_ANGSTROM_SIGMA> \
  --max-slot-target-pairs <EXPLICIT_RESOURCE_BUDGET> \
  --output-dir <FRESH_PREFLIGHT_DIRECTORY> --trust-local-inputs
```

See `--help` for the unchanged underlying trainer's byte, atom, staging, batch, architecture and device budgets. A slot/target pair limit bounds `catalog.layout.num_atom_slots × largest_receptor_atom_count`; it is **not** a peak-memory guarantee. Exceeding it rejects the run; no implicit receptor cropping occurs.

If preparation has no real train/val manifest, the wrapper refuses to invent one. An unready but internally consistent nonempty manifest can undergo engineering preflight. `train` remains blocked while readiness is false. Formal optimization was not authorized or run as part of this preparation task.

## What is independently cross-checked

- Strict build-receipt schema, zero preparation optimizer steps, positive exact length bounds and the actual CCD verification-manifest digest.
- SHA-256 of the preparation audit, training manifest and test target inventory, with safe local relative artifact paths and no symlink traversal. Before any training record or source-mapping body is opened, declared test target/context/mapping paths and existing file identities are excluded from training roles (including hard-link aliases); each manifest's own relative directory is respected. This is declared-role separation, not classification of undeclared copies by their contents.
- Candidate/endpoint/split/target denominators and exact admitted train/val membership.
- All audited candidates (including rejected and test candidates) are checked using the builder's shared separation rules: parent IDs, source bytes, exact receptor sequences and declared homology groups. Receptor sequence digests are recomputed from declared residue codes.
- The shared held-out registry and built-in dataset locks are applied to all train/val candidates. A caller cannot hide an overlap by supplying an empty conflict list.
- Receipt readiness must agree with the audit: nonempty train and val, no rejected training candidates, target-sequence audit complete, and a compatible provided-homology declaration. This is declaration consistency, not a second homology analysis.
- Every admitted training record is hash-checked, source-bound to the audit and passed to the existing trainer's validator. Its `source_observation_ref` must equal the audit reference; that training-only mapping sidecar is path/hash-checked and charged to the staging-byte budget, but is not fed into the model. Full sidecar semantics were checked by preparation, not independently reconstructed here. All receptor rows must be selected. Held-out native bodies and test mapping sidecars are never opened by this entry.

The loader assumes trusted local input trees remain immutable during a run; it is not a security boundary against an adversary replacing files concurrently.

## Outputs and failure behavior

The existing trainer exclusively creates its fresh output directory and writes its normal config/preflight/training artifacts. On a successful return, the wrapper adds `denovo-admission.json` describing the receipt, data hashes, model-pair resource check and authorized splits. A failed trainer call never writes that sidecar into a directory possibly owned by another process. Existing output directories are refused.

No fake trained checkpoint, optimizer history, success metric or generated molecule is produced by the admission layer. State-only checkpoints and sampling trust flags retain their existing semantics.

## Verification scope

Unit tests cover receipt contradictions, parent/source/sequence/homology and held-out conflicts, missing manifests, all-true receptor masks, resource limits, mode forwarding including `--`, early numeric validation, output races, path/hash tampering, and help without optional model dependencies. Synthetic fixtures test engineering contracts only. A real data-only audit does not count as a model forward; a zero-optimization model preflight does not count as training; a synthetic checkpoint sample does not establish learned design performance.
