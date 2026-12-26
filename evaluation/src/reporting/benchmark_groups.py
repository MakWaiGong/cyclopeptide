"""Per-group offline registry and reconciliation of the frozen public scorecard.

The old archive_benchmark_tables/check_observation_math scripts used site-local
run receipts. Use the same ten protocol labels and the reviewed scorecard here,
but recompute supported cells directly from the server's pinned supplements.
Neither an input format for self-reported scores nor a model runner.
"""
import csv
from io import StringIO
from math import isclose
from pathlib import Path

from evaluation.src.aggregation.diagnostic_comparison import digest
from evaluation.src.reporting.evidence_audit import SUPPLEMENTS, _collect_evidence
from evaluation.src.metrics.metrics import check
from evaluation.src.metrics.observation_math import paired_binary


SCORECARD = Path('docs/results/public-benchmarks-20261219.csv')
SCORECARD_SHA = '99fe813c9c549dbc5ad865bba29ea971cc7f7a516eb21d44b6109afbadef287c'
# No implicit pooling of B1/B2, F1/F2 or the K columns of H.
PROTOCOLS = {'A': ('A',), 'B': ('B1', 'B2'), 'C': ('C',), 'D': ('D',),
             'E': ('E',), 'F': ('F1', 'F2'), 'G': ('G',), 'H': ('H',)}
SUMMARY_NAMES = dict(A='LNR 分拓扑', B='LNR-56', C='LNR-93 direct', D='CREMP', E='PRETZEL-SET')


def catalog():
    """Static capabilities only: listing reads neither raw data nor model files."""
    result = {}
    for key, protocols in PROTOCOLS.items():
        name, tables = SUPPLEMENTS.get(key, (SUMMARY_NAMES.get(key), ()))
        result[key] = dict(name=name, protocols=list(protocols), supplements=list(tables),
                           scope='published_rows' if tables else 'summary_only')
    return result


def _scorecard(root):
    path = root / SCORECARD
    check(path.resolve() == path, 'unexpected link in public scorecard')
    data = path.read_bytes().replace(b'\r\n', b'\n')
    check(digest(data) == SCORECARD_SHA, 'public scorecard digest mismatch')
    reader = csv.reader(StringIO(data.decode('utf-8-sig')))
    header = next(reader)
    rows = list(reader)
    check(len(header) == 10 and len(rows) == 175 and all(len(r) == 10 for r in rows),
          'invalid public scorecard layout')
    check(tuple(dict.fromkeys(r[0] for r in rows)) == sum(PROTOCOLS.values(), ()),
          'unexpected public protocol order')
    check(len({(r[0], r[2], r[4]) for r in rows}) == len(rows), 'duplicate public score')
    check(all(r[8:] == ['未测', '不可计算'] for r in rows), 'unexpected project score')
    return rows


def _recomputed(key, detail):
    """Match protocol, metric AND method, never just row position or rank."""
    cells = {}
    if key == 'F':
        for protocol, name in [('F1', 'hf24.rank1'), ('F2', 'hf25.S5_S6')]:
            stats = detail['tables'][name]
            for label, field in [('平均 Cα RMSD / Å', 'means'), ('中位 Cα RMSD / Å', 'medians'),
                                 ('误差 < 1.5 Å · 例数', 'below')]:
                for method, value in stats[field].items():
                    cells[protocol, label, method] = value
    elif key == 'G':
        for name, label in [('S11', 'S11'), ('S12', 'S12'), ('S12_unflagged', 'S12 未标记')]:
            stats = detail['tables'][name]
            metric = f"{label} · {stats['n']}/{stats['eligible']} · RMSD / Å"
            for method, value in stats['means'].items():
                cells['G', metric, method] = value
    elif key == 'H':
        stats = detail['S3']
        for k in (10, 100):
            cells['H', f'Best-of-{k} · Cα RMSD / Å', 'MODPEP2.0'] = stats['means'][f'Top{k}']
        cells['H', '100 次预算达标率', 'MODPEP2.0'] = stats['top100'] / stats['joint']['planned']
    return cells


def benchmark(root, selected):
    """Check selected public groups, leaving missing observations explicitly null."""
    root = Path(root).resolve()
    selected = tuple(selected)
    check(selected and all(k in PROTOCOLS for k in selected) and len(set(selected)) == len(selected),
          'expected unique A-H group IDs')
    rows = _scorecard(root)
    keys = [k for k in PROTOCOLS if k in selected]
    registry = catalog()
    report = _collect_evidence(root, selected=keys)
    check(list(report['groups']) == keys, 'evidence group coverage mismatch')
    report.update(schema='cycle-benchmark-public/v1', evaluation_scope='public_evidence_only',
                  selected=keys, project_score=None, formal_evaluation=False)
    report['inputs'][SCORECARD.as_posix()] = SCORECARD_SHA
    for key, item in report['groups'].items():
        check(item['name'] == registry[key]['name'], 'benchmark catalog mismatch')
        detail = item['detail']
        if key == 'F' and detail is not None:
            joint = detail['rank1_joint']
            below = detail['tables']['hf24.rank1']['below']
            detail['rank1_binary'] = paired_binary(joint['planned'], joint['completed'],
                below['HighFold'], below['AfCycDesign'], joint['joint_observed'])
        values = {} if detail is None else _recomputed(key, detail)
        item.update(protocols=list(PROTOCOLS[key]), scores=[], project_score=None,
                    counts=dict(aggregate=0, rechecked=0, not_reported=0, unavailable=0))
        for protocol, _, metric, direction, method, value, display, source, _, _ in rows:
            if protocol not in item['protocols']:
                continue
            measured = None
            if source == '未报告':
                check(not value and display == '—', 'missing public score must be blank')
                state = 'not_reported'
            elif source == '论文汇总':
                state = 'aggregate'
            else:
                check(source == '公开复算' and key in SUPPLEMENTS, 'invalid evidence label')
                state = 'unavailable' if detail is None else 'rechecked'
                if state == 'rechecked':
                    cell = (protocol, metric, method)
                    check(cell in values, f'unmapped public score: {cell}')
                    measured = values.pop(cell)
                    check(isclose(measured, float(value), rel_tol=0, abs_tol=1e-12),
                          f'public score replay mismatch: {cell}')
            item['counts'][state] += 1
            item['scores'].append(dict(protocol=protocol, metric=metric, direction=direction,
                                       method=method, evidence=state, snapshot=float(value) if value else None,
                                       display=display, recomputed=measured))
        check(not values and item['scores'], 'unmatched measurements or empty group')
    report['counts'] = {label: sum(entry['counts'][label] for entry in report['groups'].values())
                        for label in ('aggregate', 'rechecked', 'not_reported', 'unavailable')}
    return report


def _csv(rows):
    stream = StringIO(newline='')
    csv.writer(stream, lineterminator='\n').writerows(rows)
    return stream.getvalue().encode('utf-8-sig')


def benchmark_files(report):
    """Flat names work with the existing no-overwrite writer and byte replay."""
    files = {}
    index = [['group', 'benchmark', 'protocols', 'level', 'aggregate', 'rechecked',
              'not_reported', 'unavailable', 'project_score', 'note']]
    lines = ['# Benchmark 分组核查｜公开证据', '',
             '**本次只核对公开数字，没有运行或评价自研模型。** 自研列为空表示未测，不是零分。',
             '汇总指原表摘录，不是逐例重算。计数单位为指标单元格，不是独立案例。', '',
             '| 组 | 协议 | 汇总 | 已复算 | 未报告 | 无法复算 | 自研 |',
             '|---|---|---:|---:|---:|---:|---|']
    sections = []
    for key, entry in report['groups'].items():
        counts = [entry['counts'][k] for k in ('aggregate', 'rechecked', 'not_reported', 'unavailable')]
        protocols = ' / '.join(entry['protocols'])
        index.append([key, entry['name'], protocols, entry['level'], *counts, None, entry['note']])
        lines.append(f"| [{key} · {entry['name']}]({key}.csv) | {protocols} | " +
                     ' | '.join(map(str, counts)) + ' | 未测 |')
        sections.extend(['', f"## {key} · {entry['name']}", '', entry['note'], ''])
        if key == 'D':
            sections.extend(['RINGER 的 S.7 含拒绝过滤；没有原始距离矩阵，不声称复现。', ''])
        if key == 'H':
            sections.extend(['仅 MODPEP2.0 有补表来源，其他方法为论文摘录。不同预算不作不同方法。', ''])
        if key == 'F' and entry['detail'] is not None:
            paired = entry['detail']['rank1_binary']
            sections.extend([f"2024 首位误差 < 1.5 Å：仅 HighFold 达标 {paired['only_a']} 例，"
                             f"仅 AfCycDesign 达标 {paired['only_b']} 例，皆未达标 {paired['neither']} 例。", ''])
        table = [['protocol', 'metric', 'direction', 'method', 'evidence', 'snapshot',
                  'display', 'recomputed', 'project_score', 'project_delta']]
        for protocol in entry['protocols']:
            scores = [s for s in entry['scores'] if s['protocol'] == protocol]
            methods = list(dict.fromkeys(s['method'] for s in scores))
            sections.extend([f'### {protocol}', '', '| 指标 | ' + ' | '.join(methods) + ' | 自研 |',
                             '|---|' + '---:|' * len(methods) + '---|'])
            cells = {}
            for s in scores:
                table.append([s[field] for field in table[0][:8]] + [None, None])
                row = cells.setdefault(s['metric'] + ' ' + s['direction'], {})
                row[s['method']] = ('待复核' if s['evidence'] == 'unavailable' else s['display'])
            for metric, row in cells.items():
                sections.append('| ' + ' | '.join([metric, *(row[m] for m in methods), '未测']) + ' |')
            sections.append('')
        files[key + '.csv'] = _csv(table)
    total = report['counts']
    lines.extend([f"| 合计 | 分列 | {total['aggregate']} | {total['rechecked']} | {total['not_reported']} | "
                  f"{total['unavailable']} | 未测 |", '',
                  '不同协议不合并排名；— 是原表未报告，待复核指缺少可验证补表。',
                  '分组 CSV 的 snapshot/display 为历史摘录，只有 rechecked 行有本次复算值。',
                  '原表比例在 CSV 中用 0–1 表示；显示值按来源精度保留。',
                  '[核查汇总](coverage.csv) · [完整结果](result.json) · [指标长表](metrics.csv)'])
    files['report.md'] = ('\n'.join(lines + sections).rstrip() + '\n').encode('utf-8')
    files['coverage.csv'] = _csv(index)
    return files

