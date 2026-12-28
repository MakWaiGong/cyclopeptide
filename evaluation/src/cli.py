"""Offline comparison, replay and archive audits. Only explicit fetch uses the network."""
import argparse
from contextlib import ExitStack
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys

from evaluation.src.validators.assets import sync
from evaluation.src.aggregation.diagnostic_comparison import REPLAYS, canonical, compare, digest, highfold_replay, report_files, task_id
from evaluation.src.metrics.metrics import check
from evaluation.src.validators.protocol import evaluate, plan_id
from evaluation.src.validators.diagnostic_protocol import evaluate as diagnostic_evaluate, plan_id as diagnostic_plan_id
from evaluation.src.reporting.published import published
from evaluation.src.reporting.reported import reported


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        check(key not in result, 'duplicate JSON field: ' + key)
        result[key] = value
    return result


def _json(raw, **options):
    return json.loads(raw.decode('utf-8-sig'), object_pairs_hook=_pairs, **options)


def _numbers(value, path=''):
    if type(value) is dict:
        for key, item in value.items():
            yield from _numbers(item, path + '/' + key.replace('~', '~0').replace('/', '~1'))
    elif type(value) is list:
        for i, item in enumerate(value):
            yield from _numbers(item, f'{path}/{i}')
    elif type(value) in (int, float) or value is None:
        yield path, value


def _metrics_csv(result):
    stream = StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(['json_pointer', 'value'])
    writer.writerows(_numbers(result))
    return stream.getvalue().encode('utf-8-sig')


def _emit(result, out, *, verify=None, expected=None, extra_files=None):
    files = dict(extra_files or {})
    if result.get('schema') == 'cycle-comparison/v2':
        files = report_files(result)
    if files or result.get('schema') in ('numeric-attribution-result/v1', 'numeric-history-result/v1',
                                         'split-audit-result/v1'):
        files['metrics.csv'] = _metrics_csv(result)
        result = dict(result, outputs={k: digest(v) for k, v in files.items()})
    text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
    if verify is not None:
        check(out is None and expected, 'verification needs a trusted --sha256 and no --out')
        check(digest(text.encode('utf-8')) == expected, 'recomputed result differs from trusted digest')
        for name, data in {**files, 'result.json': text.encode('utf-8')}.items():
            path = verify / name
            check(not path.is_symlink() and path.read_bytes() == data, 'replay mismatch: ' + name)
        print(f'{verify}: verified {len(files)+1} files; no model invocation')
        return
    check(expected is None, '--sha256 requires --verify-out')
    if out is None:
        print(text)
        return
    out.mkdir(parents=True, exist_ok=False)
    if not files:
        files['metrics.csv'] = _metrics_csv(result)
    for name, data in files.items():
        with (out / name).open('xb') as f:
            f.write(data)
    # A complete result.json is the completion marker; never reuse a directory.
    with (out / 'result.json').open('x', encoding='utf-8', newline='\n') as f:
        f.write(text)
    print(f'{out}: offline statistics only; no model invocation')
    if 'outputs' in result:
        print('result_sha256=' + digest(text.encode('utf-8')))


def _comparison_inputs(args):
    raw = args.task.read_bytes()
    task = _json(raw)
    check(type(task) is dict, 'expected a task object')
    check(task.get('evidence') != 'observed' or args.diagnostic_observed,
          'observed inputs require --diagnostic-observed; not formal evaluation admission')
    check(task_id(task) == args.task_id, 'task differs from trusted --task-id')
    submissions, hashes = [], {}
    for path in args.submission:
        data = path.read_bytes()
        sub = _json(data)
        check(type(sub) is dict and type(sub.get('method')) is str, 'missing submission method')
        submissions.append(sub)
        hashes[sub['method']] = digest(data)
    check(len(hashes) == len(submissions) >= 2 and args.baseline in hashes, 'duplicate/missing method or baseline')
    check(all(sub.get('task_id') == args.task_id for sub in submissions), 'wrong task in submission')
    inputs = dict(task=digest(raw), submissions=dict(sorted(hashes.items())), baseline=args.baseline)
    return task, submissions, inputs, digest(canonical(inputs))


def _comparison_options(p):
    p.add_argument('--task', type=Path, required=True)
    p.add_argument('--task-id', required=True, help='independently recorded frozen fingerprint')
    p.add_argument('--submission', type=Path, action='append', required=True, help='one file per method')
    p.add_argument('--baseline', required=True)
    p.add_argument('--diagnostic-observed', action='store_true',
                   help='explicitly permit observed declarations for diagnostic use only')


def _source_hashes(names):
    # Statically imported dependencies execute before any command dispatch.
    names = set(names) | {'../__init__.py', '__init__.py', 'cli.py', 'assets.py',
                          'diagnostic_comparison.py', 'diagnostic_protocol.py',
                          'diagnostic_metrics.py', 'metrics.py', 'protocol.py',
                          'published.py', 'reported.py'}
    if 'attribution.py' in names:
        names.add('legacy_attribution.py')
    # Include the source-checkout wrapper when present; installed packages may
    # not ship it and can invoke this module through a different entry point.
    wrapper = '../scripts/evaluate.py'
    if (Path(__file__).parent / wrapper).is_file():
        names.add(wrapper)
    # Keep the protocol's logical names while hashing the relocated source files.
    root = Path(__file__).resolve().parent
    locations = {
        '../monitoring.py': root / 'reporting/monitoring.py',
        'assets.py': root / 'validators/assets.py',
        'attribution.py': root / 'aggregation/attribution.py',
        'benchmark.py': root / 'reporting/benchmark.py',
        'benchmark_groups.py': root / 'reporting/benchmark_groups.py',
        'comparison.py': root / 'aggregation/comparison.py',
        'diagnostic_comparison.py': root / 'aggregation/diagnostic_comparison.py',
        'diagnostic_metrics.py': root / 'metrics/diagnostic_metrics.py',
        'diagnostic_protocol.py': root / 'validators/diagnostic_protocol.py',
        'diagnostic_published.py': root / 'reporting/diagnostic_published.py',
        'ensemble_ledger.py': root / 'aggregation/ensemble_ledger.py',
        'evidence_audit.py': root / 'reporting/evidence_audit.py',
        'history_audit.py': root / 'validators/history_audit.py',
        'legacy_attribution.py': root / 'aggregation/legacy_attribution.py',
        'metrics.py': root / 'metrics/metrics.py',
        'observation_math.py': root / 'metrics/observation_math.py',
        'protocol.py': root / 'validators/protocol.py',
        'published.py': root / 'reporting/published.py',
        'reported.py': root / 'reporting/reported.py',
        'sealed_synthetic.py': root / 'validators/sealed_synthetic.py',
        'split_audit.py': root / '../../data_pipeline/src/deduplication/split_audit.py',
    }
    for group in ('aggregation', 'metrics', 'reporting', 'validators'):
        names.add(f'{group}/__init__.py')
    if 'split_audit.py' in names:
        names.update({'../../data_pipeline/__init__.py', '../../data_pipeline/src/__init__.py',
                      '../../data_pipeline/src/deduplication/__init__.py'})
    return {name: digest(locations.get(name, root / name).read_bytes().replace(b'\r\n', b'\n'))
            for name in sorted(names)}


def _ensemble_options(commands):
    for name, help_text in (
        ('ensemble-manifest-id', 'validate and seal ordered anonymous ensemble inventories'),
        ('ensemble-batch-id', 'bind the sealed manifest ID to two measurement files without scoring'),
        ('audit-ensemble', 'reconcile ordered ensemble ledgers and existing numeric distances'),
    ):
        p = commands.add_parser(name, help=help_text)
        if name != 'ensemble-batch-id':
            p.add_argument('--plan', type=Path, required=True)
            p.add_argument('--references', type=Path, required=True)
            p.add_argument('--observations', type=Path, required=True)
        if name != 'ensemble-manifest-id':
            p.add_argument('--manifest-id', required=name == 'ensemble-batch-id', help='trusted premeasurement ID')
            p.add_argument('--matrices', type=Path, required=True)
            p.add_argument('--pairs', type=Path, required=True)
        if name == 'audit-ensemble':
            p.add_argument('--inventory-memory-max-bytes', type=int,
                           help='opt in to memory snapshots with this combined raw inventory byte limit')
            p.add_argument('--batch-id', help='trusted measurement batch ID; mandatory for measured inputs')
            choice = p.add_mutually_exclusive_group()
            choice.add_argument('--out', type=Path)
            choice.add_argument('--verify-out', type=Path)
            p.add_argument('--sha256', help='trusted result digest for --verify-out')


def _ensemble_command(args):
    from decimal import Decimal, InvalidOperation
    from math import isfinite

    from evaluation.src.aggregation.ensemble_ledger import (audit_ensemble, ensemble_batch_id, ensemble_files,
                                  ensemble_manifest_id, validate_manifests)

    def measurement_float(text):
        # Do not turn a negative underflow into zero, or silently equate two
        # differing recorded decimals through a lossy JSON conversion.
        value = float(text)
        try:
            check(isfinite(value) and Decimal(str(value)) == Decimal(text),
                  'nonfinite or non-round-trippable decimal in ensemble ledger')
        except InvalidOperation as exc:
            raise ValueError('invalid decimal in ensemble ledger') from exc
        return value

    def decode(raw):
        return _json(raw, parse_float=measurement_float, parse_constant=measurement_float)

    def register_cleanup(stack, cleanup, label, attempted):
        # Preserve the currently propagating exception even if closing or
        # observational logging fails. Never suppress an active exception.
        def close_guard(exc_type, exc, traceback):
            if attempted[0]:
                return False
            attempted[0] = True
            try:
                cleanup(exc_type, exc, traceback)
            except BaseException:
                if exc is None:
                    raise
                try:
                    import logging
                    logging.getLogger(__name__).error(
                        'ensemble %s cleanup failed', label, exc_info=True)
                except BaseException:
                    pass
            return False
        try:
            stack.push(close_guard)
        except BaseException:
            # Even if registration partially succeeded, this guard attempts
            # cleanup at most once and never replaces the registration error.
            close_guard(*sys.exc_info())
            raise

    def enter_file(stack, path, label):
        # Match normal with/ExitStack ordering for trusted binary file streams.
        attempted = [False]
        manager = path.open('rb')
        try:
            stream = type(manager).__enter__(manager)
        except BaseException:
            try:
                manager.close()
            except BaseException:
                try:
                    import logging
                    logging.getLogger(__name__).error(
                        'ensemble %s cleanup failed after enter', label, exc_info=True)
                except BaseException:
                    pass
            raise
        try:
            register_cleanup(stack,
                lambda kind, exc, tb: type(manager).__exit__(manager, kind, exc, tb), label, attempted)
        except BaseException:
            if not attempted[0]:
                attempted[0] = True
                try:
                    manager.close()
                except BaseException:
                    pass
            raise
        return stream

    def file_hash(path):
        value = sha256()
        with ExitStack() as file_stack:
            stream = enter_file(file_stack, path, 'measurement')
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                value.update(block)
        return value.hexdigest()

    if args.command == 'ensemble-batch-id':
        print(ensemble_batch_id(args.manifest_id, file_hash(args.matrices), file_hash(args.pairs)))
        return 0
    memory_limit = getattr(args, 'inventory_memory_max_bytes', None)
    if memory_limit is not None:
        check(type(memory_limit) is int and 0 < memory_limit < sys.maxsize,
              'inventory memory byte limit must be a positive platform-sized integer')
    raw = args.plan.read_bytes()
    plan = decode(raw)
    hashes = {'plan': digest(raw)}
    if args.command == 'audit-ensemble':
        if args.out:
            check(not args.out.resolve().is_relative_to(Path.cwd().resolve() / 'data'),
                  'results cannot go in data/')
        if type(plan) is dict and plan.get('evidence') == 'measured':
            check(args.manifest_id and args.batch_id, 'measured ledgers require --manifest-id and --batch-id')

    def records(stream, name):
        value = sha256()
        for number, line in enumerate(stream, 1):
            value.update(line)
            try:
                obj = decode(line)
            except ValueError as exc:
                raise ValueError(f'{name} line {number}: {exc}') from exc
            yield obj
            del obj, line
        actual = value.hexdigest()
        if name in hashes:
            check(actual == hashes[name], name + ' snapshot changed after preflight')
        else:
            hashes[name] = actual

    # The hashes are of the very bytes parsed. Never publish on partial iteration,
    # extra records or a digest mismatch, even when the numeric summaries agree.
    with ExitStack() as stack:
        def source(name):
            return records(enter_file(stack, getattr(args, name), name), name)

        if args.command == 'ensemble-manifest-id':
            validate_manifests(plan, source('references'), source('observations'))
        else:
            from tempfile import TemporaryFile

            # Reuse the exact inventory bytes even if an original path changes.
            snapshots, original_hashes = {}, {}
            used = 0
            for name in ('references', 'observations'):
                attempted = [False]
                snapshot = None
                try:
                    if memory_limit is None:
                        snapshot = TemporaryFile(mode='w+b')
                    else:
                        from io import BytesIO
                        snapshot = BytesIO()
                    register_cleanup(stack, lambda *_, file=snapshot: file.close(), name, attempted)
                except BaseException:
                    if snapshot is not None and not attempted[0]:
                        attempted[0] = True
                        try:
                            snapshot.close()
                        except BaseException:
                            pass
                    raise
                original_hash = sha256()
                with ExitStack() as input_stack:
                    original = enter_file(input_stack, getattr(args, name), name + ' input')
                    while True:
                        size = 1024 * 1024 if memory_limit is None else min(1024 * 1024, memory_limit - used + 1)
                        block = original.read(size)
                        if not block:
                            break
                        if memory_limit is not None:
                            check(len(block) <= memory_limit - used,
                                  'ensemble inventories exceed combined memory byte limit')
                            used += len(block)
                        original_hash.update(block)
                        if snapshot.write(block) != len(block):
                            raise OSError('incomplete ensemble inventory snapshot')
                original_hashes[name] = original_hash.hexdigest()
                snapshot.flush()
                snapshot.seek(0)
                snapshots[name] = snapshot
            validate_manifests(plan, records(snapshots['references'], 'references'),
                               records(snapshots['observations'], 'observations'))
            for name in snapshots:
                check(hashes[name] == original_hashes[name], name + ' snapshot differs from source bytes')
            manifest = ensemble_manifest_id(plan, hashes['references'], hashes['observations'])
            if args.manifest_id is not None:
                check(manifest == args.manifest_id, 'ensemble inventory differs from trusted --manifest-id')
            for snapshot in snapshots.values():
                snapshot.seek(0)
            result = audit_ensemble(plan, records(snapshots['references'], 'references'),
                                    records(snapshots['observations'], 'observations'),
                                    source('matrices'), source('pairs'), manifest_id=args.manifest_id)
    manifest = ensemble_manifest_id(plan, hashes['references'], hashes['observations'])
    if args.command == 'ensemble-manifest-id':
        print(manifest)
        return 0
    if args.manifest_id is not None:
        check(manifest == args.manifest_id, 'ensemble inventory differs from trusted --manifest-id')
    batch = ensemble_batch_id(manifest, hashes['matrices'], hashes['pairs'])
    if args.batch_id is not None:
        check(batch == args.batch_id, 'ensemble measurements differ from trusted --batch-id')
    result.update(inputs=dict(sorted(hashes.items())), computed_manifest_id=manifest, batch_id=batch,
                  evaluator_sha256=_source_hashes(('cli.py', 'ensemble_ledger.py', 'diagnostic_comparison.py',
                                                  'diagnostic_metrics.py', 'diagnostic_protocol.py',
                                                  'metrics.py', 'protocol.py')))
    _emit(result, args.out, verify=args.verify_out, expected=args.sha256, extra_files=ensemble_files(result))
    return 0


def _benchmark_command(args):
    from evaluation.src.reporting.benchmark_groups import benchmark, benchmark_files, catalog
    keys = [k.upper() for k in args.groups]
    if keys == ['LIST']:
        check(args.out is args.verify_out is args.sha256 is None, 'benchmark list takes no output options')
        print(json.dumps(catalog(), ensure_ascii=False, indent=2))
        return 0
    check((args.verify_out is None) == (args.sha256 is None), 'use --verify-out and --sha256 together')
    if args.sha256 is not None:
        check(len(args.sha256) == 64 and all(c in '0123456789abcdef' for c in args.sha256),
              'expected a lowercase SHA-256 digest')
    root = args.root.resolve()
    if args.out:
        destination = args.out.resolve()
        for base in (root, Path.cwd().resolve(), Path(__file__).resolve().parents[2]):
            check(not destination.is_relative_to((base / 'data').resolve()), 'results cannot go in data/')
        check(not args.out.exists() and not args.out.is_symlink(), 'output already exists')
    if args.verify_out:
        check(not args.verify_out.is_symlink() and args.verify_out.is_dir(), 'invalid verification directory')
    result = benchmark(root, list(catalog()) if keys == ['ALL'] else keys)
    result['evaluator_sha256'] = _source_hashes((
        'benchmark_groups.py', 'evidence_audit.py', 'benchmark.py', 'diagnostic_published.py',
        'observation_math.py', 'attribution.py', 'comparison.py', '../monitoring.py'))
    files = benchmark_files(result)
    if args.verify_out:
        actual = {p.name for p in args.verify_out.iterdir()}
        check(actual == set(files) | {'metrics.csv', 'result.json'}, 'unexpected benchmark file inventory')
        check(all(p.is_file() and not p.is_symlink() for p in args.verify_out.iterdir()),
              'expected ordinary benchmark files')
    _emit(result, args.out, verify=args.verify_out, expected=args.sha256, extra_files=files)
    return 0 if result['state'] == 'completed' else 2


def main(argv=None):
    parser = argparse.ArgumentParser(prog='cycle-eval', description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    _ensemble_options(commands)
    groups = commands.add_parser('benchmark', help='audit public numbers by group, not a model run')
    groups.add_argument('groups', nargs='+', metavar='GROUP', help='list | all | one or more A-H IDs')
    groups.add_argument('--root', type=Path, default=Path.cwd(), help='source checkout root')
    choice = groups.add_mutually_exclusive_group()
    choice.add_argument('--out', type=Path, help='new directory for reports and per-group tables')
    choice.add_argument('--verify-out', type=Path, help='recompute and verify saved reports')
    groups.add_argument('--sha256', help='trusted result digest for --verify-out')
    commands.add_parser('plan-id', help='validate and fingerprint a protocol').add_argument(
        '--plan', type=Path, required=True)
    commands.add_parser('diagnostic-plan-id', help='fingerprint a diagnostic v1 protocol').add_argument(
        '--plan', type=Path, required=True)
    commands.add_parser('history-plan-id', help='fingerprint an anonymous history plan').add_argument(
        '--plan', type=Path, required=True)
    split = commands.add_parser('audit-splits', help='audit explicitly supplied group identifiers, offline')
    split.add_argument('--input', type=Path, required=True, help='JSON object with train, validation and test arrays')
    split.add_argument('--input-sha256', help='independently recorded input file digest')
    choice = split.add_mutually_exclusive_group()
    choice.add_argument('--out', type=Path)
    choice.add_argument('--verify-out', type=Path)
    split.add_argument('--sha256', help='trusted result digest for --verify-out')
    task_parser = commands.add_parser('task-id', help='fingerprint a diagnostic comparison task')
    task_parser.add_argument('--task', type=Path, required=True)
    task_parser.add_argument('--diagnostic-observed', action='store_true',
                             help='explicitly permit observed declarations for diagnostic use only')
    commands.add_parser('truth-id', help='fingerprint private numerical truth for a prediction task').add_argument(
        '--truth', type=Path, required=True)
    _comparison_options(commands.add_parser('batch-id', help='fingerprint the selected files and baseline without scoring'))
    archive = commands.add_parser('archive', help='audit both public aggregate and numeric archives')
    archive.add_argument('--root', type=Path, default=Path.cwd())
    archive.add_argument('--out', type=Path, required=True)
    archive.add_argument('--progress', choices=('auto', 'on', 'off'), default='auto')
    for name, help_text in [('attribution', 'audit numeric contrasts and uncertainty without models'),
                            ('audit-history', 'audit anonymous historical costs and paired events'),
                            ('evidence', 'recheck A-H published numbers, not a model benchmark')]:
        p = commands.add_parser(name, help=help_text)
        if name in ('attribution', 'audit-history'):
            p.add_argument('--input', type=Path, required=True)
            p.add_argument('--input-sha256', help='trusted file digest; mandatory for measured data')
            if name == 'audit-history':
                p.add_argument('--plan-id', help='independently frozen history plan ID; mandatory for measured data')
        else:
            p.add_argument('--root', type=Path, default=Path.cwd())
        choice = p.add_mutually_exclusive_group()
        choice.add_argument('--out', type=Path)
        choice.add_argument('--verify-out', type=Path)
        p.add_argument('--sha256', help='trusted result digest for --verify-out')
    for name, help_text in [('compare', 'diagnostic comparison of separate submissions under a frozen task'),
                            ('replay', 'diagnostically replay a verified public numerical table')]:
        p = commands.add_parser(name, help=help_text)
        if name == 'compare':
            _comparison_options(p)
            p.add_argument('--batch-id', help='trusted input digest; mandatory for observed measurements')
            p.add_argument('--truth', type=Path, help='separate evaluator-only numerical truth, prediction tasks only')
        else:
            p.add_argument('dataset', choices=sorted(REPLAYS))
            p.add_argument('--root', type=Path, default=Path.cwd())
        choice = p.add_mutually_exclusive_group()
        choice.add_argument('--out', type=Path)
        choice.add_argument('--verify-out', type=Path, help='recompute and compare all four outputs')
        p.add_argument('--sha256', help='trusted result digest, required for --verify-out')
    for name, help_text in [('verify', 'check local asset sizes and digests'),
                            ('fetch', 'opt in to retrieving the locked assets'),
                            ('reported', 'audit five published aggregate tables without downloads'),
                            ('published', 'recalculate published numerical tables'),
                            ('ledger', 'audit a frozen plan and anonymized result ledger under the original v1 protocol'),
                            ('diagnostic-ledger', 'audit an anonymized ledger using diagnostic v1 numeric semantics')]:
        p = commands.add_parser(name, help=help_text)
        if name in ('fetch', 'verify'):
            p.add_argument('--group', choices=('tables', 'references'), required=True)
        if name in ('ledger', 'diagnostic-ledger'):
            p.add_argument('--plan', type=Path, required=True)
            p.add_argument('--records', type=Path, required=True)
        else:
            p.add_argument('--root', type=Path, default=Path.cwd(), help='repository root')
        if name in ('published', 'ledger', 'diagnostic-ledger', 'reported'):
            p.add_argument('--out', type=Path, help='new output directory; default: stdout JSON')
    args = parser.parse_args(argv)
    try:
        if args.command == 'benchmark':
            return _benchmark_command(args)
        if args.command in ('ensemble-manifest-id', 'ensemble-batch-id', 'audit-ensemble'):
            return _ensemble_command(args)
        if args.command == 'history-plan-id':
            from evaluation.src.validators.history_audit import history_plan_id
            print(history_plan_id(_json(args.plan.read_bytes())))
            return 0
        if args.command == 'audit-splits':
            from data_pipeline.src.deduplication.split_audit import audit_splits
            if args.out:
                check(not args.out.resolve().is_relative_to(Path.cwd().resolve() / 'data'),
                      'results cannot go in data/')
            raw = args.input.read_bytes()
            stamp = digest(raw)
            if args.input_sha256 is not None:
                check(stamp == args.input_sha256, 'incorrect trusted input digest')
            result = audit_splits(_json(raw))
            result['schema'] = 'split-audit-result/v1'
            result['input_sha256'] = stamp
            result['evaluator_sha256'] = _source_hashes(('cli.py', 'split_audit.py'))
            _emit(result, args.out, verify=args.verify_out, expected=args.sha256)
            return 0 if result['status'] == 'verified_disjoint' else 2
        if args.command in ('attribution', 'audit-history', 'evidence'):
            root = getattr(args, 'root', Path.cwd()).resolve()
            if args.out:
                check(not args.out.resolve().is_relative_to(root / 'data'), 'results cannot go in data/')
            names = ['cli.py', 'attribution.py', 'metrics.py', 'protocol.py', 'comparison.py',
                     'diagnostic_metrics.py', 'diagnostic_protocol.py', 'diagnostic_comparison.py']
            files = None
            if args.command in ('attribution', 'audit-history'):
                raw = args.input.read_bytes()
                payload = _json(raw)
                check(type(payload) is dict, 'expected an input object')
                if payload.get('evidence') == 'measured' or args.input_sha256 is not None:
                    check(digest(raw) == args.input_sha256, 'missing or incorrect trusted input digest')
                if args.command == 'audit-history':
                    from evaluation.src.validators.history_audit import audit_history
                    names.append('history_audit.py')
                    result = audit_history(payload, expected_plan_id=args.plan_id)
                else:
                    from evaluation.src.aggregation.attribution import analyze
                    result = analyze(payload)
                result['input_sha256'] = digest(raw)
            else:
                from evaluation.src.reporting.evidence_audit import evidence, summaries
                names.extend(['evidence_audit.py', 'diagnostic_published.py', 'published.py',
                              'reported.py', 'assets.py', 'benchmark.py', '../monitoring.py'])
                result = evidence(root)
                files = summaries(result)
            result['evaluator_sha256'] = _source_hashes(names)
            _emit(result, args.out, verify=args.verify_out, expected=args.sha256, extra_files=files)
            return 0 if result.get('state') != 'incomplete' else 2
        if args.command == 'archive':
            from evaluation.src.reporting.benchmark import run_archive
            return run_archive(args)
        if args.command == 'task-id':
            task = _json(args.task.read_bytes())
            check(type(task) is dict, 'expected a task object')
            check(task.get('evidence') != 'observed' or args.diagnostic_observed,
                  'observed inputs require --diagnostic-observed; not formal evaluation admission')
            print(task_id(task))
            return 0
        if args.command == 'truth-id':
            print(digest(canonical(_json(args.truth.read_bytes()))))
            return 0
        if args.command in ('batch-id', 'compare', 'replay'):
            if getattr(args, 'out', None):
                root = getattr(args, 'root', Path.cwd()).resolve()
                check(not args.out.resolve().is_relative_to(root / 'data'), 'results cannot go in data/')
            if args.command == 'replay':
                result = highfold_replay(args.root, args.dataset)
            else:
                task, submissions, inputs, stamp = _comparison_inputs(args)
                if args.command == 'batch-id':
                    print(stamp)
                    return 0
                if args.batch_id is not None or task['evidence'] == 'observed':
                    check(args.batch_id == stamp, 'missing or mismatched trusted --batch-id')
                truth = None
                if args.truth is not None:
                    raw = args.truth.read_bytes()
                    truth = _json(raw)
                    check(type(truth) is dict, 'expected truth object')
                    # The blind batch covers only pre-unblinding files; truth is bound separately.
                    truth_bytes = digest(raw)
                result = compare(task, submissions, args.baseline, truth=truth)
                result.update(inputs=inputs, batch_id=stamp)
                if truth is not None:
                    result['truth_bytes_sha256'] = truth_bytes
            result['evaluator_sha256'] = _source_hashes(('cli.py', 'diagnostic_comparison.py',
                                                        'diagnostic_protocol.py', 'diagnostic_metrics.py',
                                                        'metrics.py', 'diagnostic_published.py',
                                                        'published.py', 'assets.py', 'benchmark.py',
                                                        '../monitoring.py'))
            _emit(result, args.out, verify=args.verify_out, expected=args.sha256)
            return 0
        if args.command in ('plan-id', 'diagnostic-plan-id'):
            fingerprint = plan_id if args.command == 'plan-id' else diagnostic_plan_id
            print(fingerprint(_json(args.plan.read_bytes())))
            return 0
        if args.command in ('ledger', 'diagnostic-ledger'):
            plan, records = args.plan.read_bytes(), args.records.read_bytes()
            evaluator = evaluate if args.command == 'ledger' else diagnostic_evaluate
            result = evaluator(_json(plan), _json(records))
            if args.command == 'diagnostic-ledger':
                result['evaluation_scope'] = 'diagnostic_only_not_formal_admission'
                result['evaluator_sha256'] = _source_hashes(('cli.py', 'diagnostic_protocol.py',
                                                             'diagnostic_metrics.py', 'metrics.py'))
            result['inputs'] = {'plan': sha256(plan).hexdigest(), 'records': sha256(records).hexdigest()}
        elif args.command == 'reported':
            result = reported(args.root)
        elif args.command == 'published':
            result = published(args.root)
        else:
            data = sync(args.root, args.group, download=args.command == 'fetch')
            print(json.dumps(data, indent=2))
            return 0
        _emit(result, args.out)
    except (ValueError, OSError, KeyError, IndexError, TypeError, ImportError) as exc:
        print(f'cycle-eval: {exc}', file=sys.stderr)
        return 2
    return 0
