"""In-memory integrity checks for synthetic v2 comparisons only.

The caller supplies bytes and independently recorded expected digests. Matching
digests do not establish origin, permissions, independence, or event ordering.
This module never reads or writes files and does not execute models. In
particular, it cannot establish when the batch was sealed relative to access to
truth; that is the responsibility of an externally audited process.
This module supports only the v2 comparator API in this upstream clone,
including the separate_numeric_truth and truth_independence result fields.
Do not mix it with other comparator versions without a separate compatibility
review and tests; the local synthetic gate does not establish equivalence.
"""
import json
import re

from evaluation.src.aggregation.comparison import canonical, compare, digest, report_files, task_id
from evaluation.src.metrics.metrics import check, scalar
from evaluation.src.validators.protocol import token


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        check(key not in result, 'duplicate JSON field: ' + key)
        result[key] = value
    return result


def _bad_constant(value):
    raise ValueError('invalid JSON constant: ' + value)


def _json(data):
    check(type(data) is bytes, 'inputs must be immutable bytes')
    return json.loads(data.decode('utf-8-sig'), object_pairs_hook=_pairs,
                      parse_constant=_bad_constant)


def _expected(value, name):
    check(type(value) is str and re.fullmatch(r'[0-9a-f]{64}', value) is not None,
          'invalid trusted ' + name)


def _preflight(task, submissions, baseline):
    """Reuse the comparator without exposing truth or modifying parsed inputs."""
    if task['kind'] != 'prediction':
        compare(task, submissions, baseline)
        return

    # The comparator requires truth before it even inspects prediction rows.
    # Validate each original prediction, then check its shape and ledger through
    # an errors-task surrogate with dummy values. Never interpret the discarded
    # surrogate statistics as actual errors or evidence of scoreability.
    surrogate = dict(task, kind='errors')
    surrogate_id = task_id(surrogate)
    converted = []
    for sub in submissions:
        clone = dict(sub, task_id=surrogate_id)
        if type(sub.get('rows')) is list:
            converted_rows = []
            for row in sub['rows']:
                check(type(row) is dict and set(row) ==
                      {'case', 'status', 'prediction', 'elapsed_s'},
                      'expected numeric prediction, not a score or label')
                if row['status'] == 'ok':
                    scalar(row['prediction'])
                    value = 0
                else:
                    check(row['prediction'] is None, 'failed prediction must be null')
                    value = None
                converted_rows.append({k: v for k, v in row.items() if k != 'prediction'} | {'value': value})
            clone['rows'] = converted_rows
        converted.append(clone)
    compare(surrogate, converted, baseline)


def _batch(task_bytes, submission_bytes, baseline, expected_task):
    _expected(expected_task, 'task digest')
    task = _json(task_bytes)
    check(type(task) is dict and task.get('evidence') == 'synthetic',
          'only synthetic evidence is supported by sealed_synthetic')
    check(task_id(task) == expected_task, 'task differs from trusted task digest')
    check(type(submission_bytes) in (list, tuple) and len(submission_bytes) >= 2,
          'at least two submission byte strings required')
    check(token(baseline), 'invalid baseline')
    submissions, hashes = [], {}
    for raw in submission_bytes:
        sub = _json(raw)
        check(type(sub) is dict and token(sub.get('method')), 'invalid submission method')
        method = sub['method']
        check(method not in hashes, 'duplicate submission method')
        check(sub.get('task_id') == expected_task, 'wrong task in submission')
        submissions.append(sub)
        hashes[method] = digest(raw)
    check(baseline in hashes, 'missing baseline')
    _preflight(task, submissions, baseline)
    inputs = {'task': digest(task_bytes), 'submissions': dict(sorted(hashes.items())),
              'baseline': baseline}
    return task, submissions, inputs, digest(canonical(inputs))


def batch_id(task_bytes, submission_bytes, baseline, *, expected_task):
    """Preflight and fingerprint immutable synthetic bytes without loading truth.

    The comparator validates envelopes, planned slots, statuses, numeric inputs,
    time budgets and ensemble matrices. Prediction errors depend on separate
    truth and are not checked: passing does not guarantee eventual scoreability.
    The check does not guarantee that a blinded sealing process is effective.
    Persist the returned digest using a trusted independent process. This
    function alone does not prove that persistence preceded unblinding.
    """
    return _batch(task_bytes, submission_bytes, baseline, expected_task)[3]


def build(task_bytes, submission_bytes, baseline, *, expected_task, expected_batch,
          truth_bytes=None):
    """Recompute a synthetic report using externally recorded task and batch IDs.

    Truth is separate from the batch; the comparator checks its canonical digest
    against the reference in the frozen task. Returned values are bytes, not
    paths. An external process must record the result.json digest independently.
    The truth-free batch preflight does not validate truth or truth-dependent
    prediction errors and does not guarantee that the batch can be scored.
    """
    _expected(expected_batch, 'batch digest')
    task, submissions, inputs, stamp = _batch(task_bytes, submission_bytes, baseline, expected_task)
    check(stamp == expected_batch, 'batch differs from trusted batch digest')
    truth = None if truth_bytes is None else _json(truth_bytes)
    result = compare(task, submissions, baseline, truth=truth)
    result.update(inputs=inputs, batch_id=stamp,
                  integrity_scope='digest_match_only; origin, isolation and ordering not verified')
    if truth_bytes is not None:
        result['truth_bytes_sha256'] = digest(truth_bytes)
    files = report_files(result)
    result['outputs'] = {name: digest(data) for name, data in sorted(files.items())}
    files['result.json'] = (json.dumps(result, ensure_ascii=False, allow_nan=False,
                                      indent=2) + '\n').encode('utf-8')
    return files


def verify(files, task_bytes, submission_bytes, baseline, *, expected_task,
           expected_batch, expected_result, truth_bytes=None):
    """Compare every output byte with a recomputation and a trusted result ID.

    Only the supplied in-memory bytes are checked. The caller must safely read
    any external files; symlink/path handling is intentionally outside this API.
    """
    _expected(expected_result, 'result digest')
    recomputed = build(task_bytes, submission_bytes, baseline, expected_task=expected_task,
                       expected_batch=expected_batch, truth_bytes=truth_bytes)
    check(digest(recomputed['result.json']) == expected_result,
          'recomputed result differs from trusted result digest')
    check(type(files) is dict and set(files) == set(recomputed), 'output file set mismatch')
    for name, content in recomputed.items():
        check(type(files[name]) is bytes and files[name] == content, 'output mismatch: ' + name)
    return True
