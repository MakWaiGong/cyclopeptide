"""Diagnostic comparison of declared measurements; not the synthetic-only API.

Observed labels and digests are declarations, not evidence of provenance,
isolation, timing, or authorization for a formal evaluation.
"""
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from math import fsum
from random import Random
import re
from statistics import median

from evaluation.src.metrics.diagnostic_metrics import check, compare_values, coverage_matching, nonnegative, paired_difference, scalar
from evaluation.src.validators.diagnostic_protocol import (_case_events, _events, _index, _method_summary, token, validate_plan)

BASE = {'schema', 'benchmark', 'split', 'cases', 'evidence', 'kind', 'input_policy',
        'selection', 'budget', 'metric_version', 'reference_sha256', 'split_sha256', 'primary'}
EXTRA = {'events': {'gates', 'k', 'attempts'}, 'errors': {'metric', 'unit', 'below'},
         'prediction': {'metric', 'unit', 'below'},
         'scalar': {'metric', 'unit', 'direction'},
         'ensemble': {'metric', 'unit', 'threshold', 'sizes'}}
BOOTSTRAPS = 4000
SEED = 1729


def digest(data):
    return sha256(data).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii')


def _hash(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _layout(task, methods):
    """Use the same slot, status, name and measurement rules as the original ledger."""
    kind = task['kind']
    fields = {'kind', 'cases', 'benchmark', 'split', 'evidence'} | (EXTRA[kind] - {'below', 'sizes', 'direction'})
    layout = {k: task[k] for k in fields}
    layout.update(schema='cycle-eval/v1', methods=methods)
    if kind == 'prediction':
        layout['kind'] = 'errors'
    if kind in ('errors', 'scalar', 'prediction'):
        layout['baseline'] = next(iter(methods))
    validate_plan(layout, extended=True)
    return layout


def endpoints(task):
    """Map reported columns to (direction, unit, aggregation)."""
    if task['kind'] == 'events':
        names = ['joint_all'] + [f'{mode}_{k}' for mode in ('first', 'random') for k in task['k']]
        return {name: ('higher', 'fraction', 'mean') for name in names}
    if task['kind'] == 'ensemble':
        return {k: ('higher', 'fraction', 'mean') if k.startswith('cov') else
                ('lower', task['unit'], 'mean') for k in ('cov_r', 'cov_p', 'mat_r', 'mat_p')}
    metrics = {agg: (task.get('direction', 'lower'), task['unit'], agg) for agg in ('mean', 'median')}
    for label in task.get('below', {}):
        metrics['below_' + label] = ('higher', 'fraction', 'mean')
    return metrics


def task_id(task):
    check(type(task) is dict and task.get('schema') == 'cycle-task/v2', 'unknown task schema')
    kind = task.get('kind')
    check(token(kind) and kind in EXTRA and set(task) == BASE | EXTRA[kind], 'incorrect task fields')
    _layout(task, {'placeholder': 'v1'})
    for key in ('input_policy', 'selection', 'metric_version', 'primary'):
        check(token(task[key]), f'invalid {key}')
    for key in ('split_sha256', 'reference_sha256'):
        check(_hash(task[key]), f'invalid {key}')
    budget = task['budget']
    check(type(budget) is dict and set(budget) == {'count', 'unit', 'seconds_per_case'} and
          type(budget['count']) is int and budget['count'] > 0 and token(budget['unit']), 'invalid budget')
    if budget['seconds_per_case'] is not None:
        check(nonnegative(budget['seconds_per_case'], 'time limit') > 0, 'invalid time limit')
    if kind == 'events':
        check(budget['count'] == task['attempts'], 'attempt budget mismatch')
    elif kind == 'scalar':
        check(task['direction'] in ('higher', 'lower'), 'invalid direction')
    elif kind in ('errors', 'prediction'):
        if kind == 'prediction':
            check(task['metric'] in ('absolute_error', 'squared_error'), 'invalid prediction metric')
        below = task['below']
        check(type(below) is dict and all(token(k) and nonnegative(v, 'cutoff') > 0
                                         for k, v in below.items()), 'invalid cutoffs')
    elif kind == 'ensemble':
        sizes = task['sizes']
        check(type(sizes) is list and len(sizes) == len(task['cases']) and all(
            type(s) is list and len(s) == 2 and all(type(n) is int and n > 0 for n in s)
            and s[1] <= budget['count'] for s in sizes), 'invalid per-case matrix sizes')
    check(task['primary'] in endpoints(task), 'unknown primary endpoint')
    return digest(canonical(task))


def _blind_labels(task, truth):
    if task['kind'] != 'prediction':
        check(truth is None, 'truth is only valid for numeric predictions')
        return None
    check(type(truth) is dict and set(truth) == {'schema', 'values'} and truth['schema'] == 'cycle-truth/v2',
          'numeric predictions require separate truth')
    check(digest(canonical(truth)) == task['reference_sha256'], 'truth fingerprint mismatch')
    values = truth['values']
    check(type(values) is dict and set(values) == set(task['cases']), 'truth case mismatch')
    return {c: scalar(v) for c, v in values.items()}


def _score_row(row, labels, metric):
    check(set(row) == {'case', 'status', 'prediction', 'elapsed_s'} and token(row['case'])
          and row['case'] in labels, 'expected numeric prediction, not a score or label')
    copy = dict(row)
    value = copy.pop('prediction')
    if row['status'] == 'ok':
        difference = abs(scalar(value) - labels[row['case']])
        value = difference if metric == 'absolute_error' else difference ** 2
    else:
        check(value is None, 'failed prediction must be null')
    return dict(copy, value=value)


def _submissions(task, submissions, baseline, *, archive, truth):
    stamp = task_id(task)
    check((task['evidence'] == 'published') == archive, 'published evidence requires archive replay')
    check(token(baseline), 'invalid baseline')
    labels = _blind_labels(task, truth)
    rows, metadata = [], {}
    fields = {'schema', 'task_id', 'method', 'version', 'rows', 'exposure', 'run_sha256',
              'weights_sha256', 'config_sha256'}
    for sub in submissions:
        check(type(sub) is dict and set(sub) == fields and sub['schema'] == 'cycle-submission/v2',
              'incorrect submission fields')
        method = sub['method']
        check(token(method) and token(sub['version']) and method not in metadata, 'duplicate or invalid method')
        check(sub['task_id'] == stamp, 'submission does not match task, split, reference or budget')
        check(sub['exposure'] in ('unknown', 'overlap', 'audited'), 'invalid exposure status')
        check(_hash(sub['run_sha256']), 'missing run digest')
        for k in ('weights_sha256', 'config_sha256'):
            check(_hash(sub[k]) or (sub[k] is None and (archive or k == 'weights_sha256')),
                  'invalid ' + k)
        check(type(sub['rows']) is list, 'expected submission rows')
        metadata[method] = {k: sub[k] for k in sorted(fields - {'method', 'schema', 'task_id', 'rows'})}
        for row in sub['rows']:
            check(type(row) is dict and 'method' not in row, 'method may only be set in the envelope')
            if labels is not None:
                row = _score_row(row, labels, task['metric'])
            rows.append(dict(row, method=method))
    check(len(metadata) >= 2 and baseline in metadata, 'need a baseline and at least one other method')
    versions = {m: metadata[m]['version'] for m in sorted(metadata)}
    layout = _layout(task, versions)
    index = _index(layout, rows, published_time_unknown=archive)
    return stamp, {m: metadata[m] for m in versions}, index


def _columns(task, groups, summary):
    kind = task['kind']
    if kind == 'events':
        cases = [_case_events(task, g) for g in groups]
        summary.update(_events(task, groups, cases))
        return {key: [v[key] for v in cases] for key in endpoints(task)}
    if kind == 'ensemble':
        cases = []
        for group, size in zip(groups, task['sizes'], strict=True):
            row = group[0]
            stats = {}
            if row['status'] == 'ok':
                stats = coverage_matching(row['distances'], task['threshold'])
                check([stats['n_reference'], stats['n_observed']] == size, 'matrix budget or reference mismatch')
            cases.append(stats)
        return {k: [s.get(k) for s in cases] for k in endpoints(task)}
    values = [g[0]['value'] for g in groups]
    columns = {'mean': values, 'median': values}
    for key, cutoff in task.get('below', {}).items():
        hits = [int(v is not None and v < cutoff) for v in values]
        columns['below_' + key] = hits
        summary.setdefault('cutoffs', {})[key] = dict(hits=sum(hits), planned=len(hits),
            observed=summary['counts']['ok'], rate_observed=sum(hits) / summary['counts']['ok']
            if summary['counts']['ok'] else None)
    return columns


def _paired(rows, method, baseline, aggregation, direction):
    pairs = [(r[method], r[baseline]) for r in rows if r[method] is not None and r[baseline] is not None]
    n = len(pairs)
    info = paired_difference(rows, method, baseline)
    info['estimate'] = info['ci95'] = None
    info['direction'] = direction
    if not n:
        return info

    def estimate(sample):
        if aggregation == 'median':
            return median(x for x, _ in sample) - median(y for _, y in sample)
        return fsum(x - y for x, y in sample) / n

    info['estimate'] = estimate(pairs)
    if n >= 2:
        rng = Random(SEED)
        draws = sorted(estimate(rng.choices(pairs, k=n)) for _ in range(BOOTSTRAPS))
        info['ci95'] = [draws[BOOTSTRAPS // 40 - 1], draws[39 * BOOTSTRAPS // 40 - 1]]
    return info


def compare(task, submissions, baseline, *, truth=None, _archive=False):
    """Compare cases, not rows, seeds or repeated observations.

    Direct calls do not verify a trusted batch-id. The submitted run and config
    hashes are format-checked declarations, not bindings to the submitted rows;
    evidence='observed' is likewise an unauthenticated declaration. For the
    normal sealed-input workflow, use the CLI and its independently recorded
    batch-id; the caller remains responsible for the inputs' provenance.
    The 'independent_numeric_truth' scoring label means separately supplied
    numeric truth is checked against its declared digest; it does not establish
    independent provenance, actual isolation, or submission timing.
    """
    stamp, meta, index = _submissions(task, submissions, baseline, archive=_archive, truth=truth)
    methods, cases = list(meta), task['cases']
    summaries, columns, completed = {}, {}, {}
    for m in methods:
        groups = [[index[m, c, a] for a in range(1, task.get('attempts', 1) + 1)] for c in cases]
        limit = task['budget']['seconds_per_case']
        if limit is not None:
            for group in groups:
                check(all(r['elapsed_s'] is not None for r in group) and
                      fsum(r['elapsed_s'] for r in group) <= limit, 'case exceeds declared time budget')
        summaries[m] = _method_summary(groups)
        columns[m] = _columns(task, groups, summaries[m])
        # A case is fully measured only when every planned slot completed.
        # Event and threshold endpoints still score failures as zero below.
        completed[m] = [all(r['status'] == 'ok' for r in group) for group in groups]
    coverage = {
        'definition': 'all_planned_slots_ok',
        'methods': {m: sum(completed[m]) for m in methods},
        'all_methods': sum(all(completed[m][i] for m in methods) for i in range(len(cases))),
        'paired_vs_baseline': {m: sum(a and b for a, b in zip(completed[m], completed[baseline], strict=True))
                               for m in methods if m != baseline},
    }
    results, pairs = {}, []
    for name, (direction, unit, aggregation) in endpoints(task).items():
        rows = [{m: columns[m][name][i] for m in methods} for i in range(len(cases))]
        stats = compare_values(rows, methods, signed=task['kind'] == 'scalar')
        denominator = ('planned_cases_failures_zero' if task['kind'] == 'events' or name.startswith('below_')
                       else 'successfully_measured_cases')
        results[name] = dict(stats, direction=direction, unit=unit, aggregation=aggregation,
                             denominator_semantics=denominator)
        if name == task['primary']:
            pairs = [_paired(rows, m, baseline, aggregation, direction) for m in methods if m != baseline]
    return dict(schema='cycle-comparison/v2', task_id=stamp, model_runs=0, evidence=task['evidence'],
                evaluation_scope='diagnostic_only_not_formal_admission',
                scoring='independent_numeric_truth' if task['kind'] == 'prediction' else 'measured_inputs',
                truth_independence='not_verified' if task['kind'] == 'prediction' else 'not_applicable',
                protocol={k: v for k, v in task.items() if k not in ('cases', 'sizes')},
                methods=meta, accounting=summaries, measurement_coverage=coverage,
                endpoints=results, baseline=baseline, paired=pairs,
                inference=dict(unit='case', bootstrap='paired_percentile_nearest_rank', replicates=BOOTSTRAPS,
                               seed=SEED, multiplicity_adjusted=False), n_cases=len(cases))


REPLAYS = {'hf24.rank1': ('hf24', 'confidence-rank1', 'Tables 2 and 4, Rank1', 'AfCycDesign'),
           'hf25.S5_S6': ('hf25', 'as-reported', 'Tables S5 and S6, as displayed', 'HighFold3')}


def highfold_replay(root, dataset='hf24.rank1'):
    """An existing, fixed identity measurement table; no predicted structures are read."""
    from docx import Document
    from evaluation.src.validators.assets import LOCK, local_bytes
    from evaluation.src.reporting.benchmark import _checked
    from evaluation.src.reporting.diagnostic_published import highfold_columns, highfold3_columns
    version, selection, locator, baseline = REPLAYS[dataset]
    spec = _checked(root.resolve(), LOCK)['tables'][version]
    raw = local_bytes(root.resolve(), 'tables', spec)
    doc = Document(BytesIO(raw))
    if version == 'hf24':
        table = {m: {k: v[0] for k, v in column.items()} for m, column in highfold_columns(doc).items()}
    else:
        table, _ = highfold3_columns(doc)
    keys = sorted(table[baseline])
    ids = [f'case{i:03d}' for i in range(1, len(keys) + 1)]
    task = dict(schema='cycle-task/v2', kind='errors', benchmark=dataset, split='monomers-63',
                cases=ids, evidence='published', metric='ca_rmsd', unit='angstrom', primary='mean',
                metric_version=version+'-displayed-v1', below={'1.5A': 1.5}, input_policy='published-only',
                selection=selection, split_sha256=digest(canonical(keys)), reference_sha256=digest(raw),
                budget=dict(count=1, unit='reported_values', seconds_per_case=None))
    subs = []
    for m, measurements in table.items():
        rows = [dict(case=c, status='ok', value=measurements[k], elapsed_s=None)
                for c, k in zip(ids, keys, strict=True)]
        subs.append(dict(schema='cycle-submission/v2', task_id=task_id(task), method=m, version=version,
                         run_sha256=digest(raw), weights_sha256=None, config_sha256=None,
                         exposure='unknown', rows=rows))
    result = compare(task, subs, baseline, _archive=True)
    result['inputs'] = {'source': spec['paper'], 'supplement_sha256': digest(raw),
                        'columns': locator}
    return result


def report_files(result):
    """Create comparable method summaries only. Never include ordered case measurements."""
    protocol = result['protocol']
    primary = protocol['primary']
    csv_text = StringIO(newline='')
    writer = csv.writer(csv_text, lineterminator='\n')
    writer.writerow(['benchmark', 'split', 'selection', 'task_id', 'evidence', 'method', 'version',
                     'measurement', 'endpoint', 'primary', 'direction',
                     'unit', 'aggregation', 'cases', 'completed_slots', 'planned_slots', 'observed_n',
                     'observed_value', 'common_n', 'common_value', 'baseline', 'paired_n',
                     'paired_delta', 'ci95_low', 'ci95_high', 'exposure', 'denominator_semantics',
                     'statistical_n', 'statistical_common_n', 'statistical_paired_n',
                     'fully_measured_cases', 'all_methods_fully_measured_cases',
                     'paired_fully_measured_cases'])
    measurement = protocol.get('metric', protocol['kind'])
    lines = [f"# {protocol['benchmark']} · {result['evidence']}", '',
             '**仅供诊断，不构成正式评测准入；输入来源、隔离和顺序未由本工具核验。**', '',
             f"主指标：{measurement} / {primary} · {result['endpoints'][primary]['unit']} · "
             f"{result['endpoints'][primary]['direction']}。参照：{result['baseline']}。评测器运行模型数：0。", '',
             f"计分方式：{result['scoring']}；划分：{protocol['split']}；选择规则：{protocol['selection']}；每例预算："
             f"{protocol['budget']['count']} {protocol['budget']['unit']}。", '',
             '| 方法 | 完成槽/计划 | 统计例数 | 统计值 | 共同统计例数 | 共同统计值 | 统计配对数 | 全部槽完成例数 | 全方法全部槽完成例数 | 双方全部槽完成配对数 | 相对参照差 [95% 区间] | 训练重叠核查 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    pairs = {p['left']: p for p in result['paired']}
    def fmt(x):
        return '—' if x is None else f'{x:.6g}'
    for key, stats in result['endpoints'].items():
        agg = stats['aggregation']
        coverage = result['measurement_coverage']
        for m, values in stats['methods'].items():
            s, entry = result['accounting'][m], result['methods'][m]
            pair = pairs.get(m, {}) if key == primary else {}
            lo, hi = pair.get('ci95') or (None, None)
            obs, common = values['observed'], values['common']
            writer.writerow([protocol['benchmark'], protocol['split'], protocol['selection'], result['task_id'],
                             result['evidence'], m, entry['version'], measurement, key,
                             int(key == primary), stats['direction'], stats['unit'], agg, result['n_cases'],
                             s['counts']['ok'], s['planned'], obs['n'], obs[agg], common['n'], common[agg],
                             result['baseline'], pair.get('n'), pair.get('estimate'), lo, hi, entry['exposure'],
                             stats['denominator_semantics'], obs['n'], common['n'], pair.get('n'),
                             coverage['methods'][m], coverage['all_methods'],
                             coverage['paired_vs_baseline'].get(m)])
            if key == primary:
                delta = fmt(pair.get('estimate'))
                if lo is not None:
                    delta += f' [{fmt(lo)}, {fmt(hi)}]'
                lines.append(f"| {m} | {s['counts']['ok']}/{s['planned']} | {obs['n']} | {fmt(obs[agg])} | "
                             f"{common['n']} | {fmt(common[agg])} | {pair.get('n', '—')} | "
                             f"{coverage['methods'][m]} | {coverage['all_methods']} | "
                             f"{coverage['paired_vs_baseline'].get(m, '—')} | {delta} | {entry['exposure']} |")
    if result['evidence'] == 'published':
        lines += ['', f"[原文]({result['inputs']['source']}) · {result['inputs']['columns']}。"
                  '预算只表示表内每例用于统计的数值个数，原始推理成本未知。']
    if result['evidence'] == 'synthetic':
        lines += ['', '**仅为合成接口自检，不能作为模型性能证据。**']
    if protocol['kind'] == 'prediction':
        lines += ['', '**真值独立性未核验：单独提供真值不代表真值与预测独立。**']
    if result['endpoints'][primary]['denominator_semantics'] == 'planned_cases_failures_zero':
        for m, pair in pairs.items():
            if pair['n'] and result['measurement_coverage']['paired_vs_baseline'][m] == 0:
                lines += ['', f'**警告：{m} 与参照没有双方全部槽完成的配对案例；上述差值和区间只反映'
                          '失败计零的操作性终点，不能作为已测效果等同的证据。**']
    lines += ['', '差值＝本方法−参照，使用两者共同统计的案例；全方法共同统计集另列。比例用 0–1。',
              '事件与 below 阈值指标以全部计划案例为统计分母，把失败记作未达标；这些统计数不是实际有值数。',
              '多尝试事件按槽计分：每个失败槽记作未达标，再按各事件指标聚合；部分失败的案例仍可能达标。',
              'JSON 各终点 methods 的 coverage 是可统计案例占比，不是实际测量覆盖；事件和阈值指标可在全部失败时为 1。',
              'CSV 旧列 observed_n、common_n、paired_n 保持兼容，与新增 statistical_* 列相同；应结合 denominator_semantics 解读。',
              '全部槽完成例数要求该案例所有计划槽状态均为 ok；双方全部槽完成配对数仅表示测量覆盖，不改变主指标配对差。',
              '全部测量失败时，失败计零的配对差和区间即使均为零，也不能说明已测量表现相同。',
              '连续误差缺失不补零。按案例配对重采样，未校正多重比较。',
              '这是离线统计，不核实声明的训练暴露、输入或成本，不自动裁定 SOTA。', '',
              f"任务指纹：`{result['task_id']}`", '']
    return {'comparison.csv': csv_text.getvalue().encode('utf-8-sig'),
            'report.md': '\n'.join(lines).encode('utf-8')}
