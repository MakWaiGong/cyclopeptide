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

from .comparison import canonical, compare, digest, report_files, task_id
from .metrics import check
from .protocol import token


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
    inputs = {'task': digest(task_bytes), 'submissions': dict(sorted(hashes.items())),
              'baseline': baseline}
    return task, submissions, inputs, digest(canonical(inputs))


def batch_id(task_bytes, submission_bytes, baseline, *, expected_task):
    """Fingerprint selected immutable bytes, without loading truth or scoring.

    This is not a preflight or a scorable-submission check: submission schema,
    row validity and completeness, and budget compliance are not fully checked.
    A digest can therefore be returned for an incomplete or invalid batch. It
    does not guarantee that a blinded sealing process is effective.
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
    Submission completeness and budget checks happen inside the comparator,
    after truth has been supplied; a batch ID is not a pre-unblinding validation.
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
