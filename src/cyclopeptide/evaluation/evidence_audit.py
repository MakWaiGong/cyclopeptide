"""Run only the numerical checks supported by the frozen A-H evidence snapshot."""
import csv
from fractions import Fraction
from io import BytesIO, StringIO
from statistics import mean

from .assets import LOCK, local_bytes
from .attribution import decompose, joint_counts, paired_factorial
from .benchmark import PINS, REPORTED, _checked, _table_state
from .diagnostic_comparison import digest, highfold_replay
from .metrics import check
from .diagnostic_published import (cabs_columns, highfold_columns, highfold3_columns,
                        highfold_errors, tao_measurements)
from .reported import check_tables


TARGETS = 'docs/benchmark-targets.md'
TARGETS_SHA = 'a7fbffd0a8a32e114ebf3dd8407b3b4a820970ece2a713c115e7418c6066019a'


def _table(text, key):
    section = text.split(f'## {key}｜', 1)[1].split('\n## ', 1)[0]
    rows = [list(map(str.strip, s.strip('|').split('|'))) for s in section.splitlines() if s.startswith('|')]
    check(len(rows) > 2 and all(len(row) == len(rows[0]) for row in rows), 'bad reference table')
    return rows[2:]


def _rate(text):
    check(text.endswith('%'), 'expected percent')
    p = Fraction(text[:-1])/100
    check(0 <= p <= 1, 'invalid percent')
    return p


def _summary_checks(text, reported):
    # One table may use a different unit of observation than another. In particular
    # target-level marginal events need not correspond to the same attempt.
    checks = check_tables(reported)
    topologies = _table(text, 'A')
    check(len(topologies) == 4, 'expected four topology rows')
    for row in topologies:
        for field in row[3:5]:
            first, five = map(_rate, field.split(' / '))
            check(first <= five, 'pass@1 exceeds pass@5')
    a = dict(topologies=len(topologies), ordered_rate_pairs=2*len(topologies),
             secondary_rows=len(reported['GeoCycler']['rows']), eligible_by_topology=None)

    b = {}
    for index, name in enumerate(('CPSea', 'FAR-DPO'), 1):
        rates = {row[0]: float(_rate(row[index])*100) for row in _table(text, 'B') if row[index] != '—'}
        check(rates == reported[name]['final_pct'], 'Final transcription mismatch')
        b[name] = dict(methods=len(rates), nominal_n=checks['nominal_raw_per_method_not_pooled'][name])

    # Use the publication's strata rather than treating mean percentages as counts.
    direct = reported['DC-Flow']['direct']
    gaps = checks['DC-Flow']['split_discrepancy_pp']
    source = {m: (overall, outside, inside) for m, overall, outside, inside in direct['rows']}
    local = {r[0]: tuple(float(_rate(p)*100) for p in r[1:4]) for r in _table(text, 'C')}
    check(local == source, 'All/OOD/ID transcription mismatch')
    c = dict(rows=len(gaps), n=direct['targets'], max_rounding_gap_pp=max(map(abs, gaps.values())))

    # For nonnegative distances T and threshold t, E[T] >= t * P(T > t).
    # Allow for rounding in displayed percentages and three-decimal means.
    distances = _table(text, 'D')
    for _, cr, mr, cp, mp in distances:
        for cov, mat in [(cr, mr), (cp, mp)]:
            p, m = _rate(cov), Fraction(mat)
            check(m >= 0 and m+Fraction(1,2000) >= Fraction(3,4)*(1-p-Fraction(1,2000)),
                  'displayed MAT below coverage bound')
    d = dict(rows=len(distances), necessary_inequalities=2*len(distances), threshold=0.75)

    # Check consistency with displayed one-decimal percentages, not per-case reconstruction.
    poses = _table(text, 'E')
    for _, med, avg, t2, t5 in poses:
        p, q = _rate(t2), _rate(t5)
        check(p <= q and Fraction(avg) >= 0 and Fraction(med) >= 0, 'invalid summary')
        for rate in (p, q):
            check(any(abs(Fraction(i, 285)-rate) <= Fraction(1, 2000) for i in range(286)),
                  'rounded percent incompatible with 285 measurements')
    e = dict(rows=len(poses), declared_returned_per_method=285, rounded_percent_checks=2*len(poses))
    return [
        ('A', 'LNR 分拓扑', a, f"{a['ordered_rate_pairs']} 对首条/前五比例满足次序；附表另核算 {a['secondary_rows']} 行。各拓扑分母未知。"),
        ('B', 'LNR-56', b, '两表分别核对 3、6 个 Final 值，每法名义 5,600 条。无逐条联合记录。'),
        ('C', 'LNR-93 direct', c, f"{c['rows']} 行按 37/56 分层加权，最大舍入差 {c['max_rounding_gap_pp']:.5f} 个百分点。"),
        ('D', 'CREMP', d, f"{d['necessary_inequalities']} 项 COV 与 MAT 必要不等式成立。无距离矩阵，不能重新计分。"),
        ('E', 'PRETZEL-SET', e, f"{e['rounded_percent_checks']} 项百分比与 285 例的舍入相容，且两档比例有序。无逐例误差。"),
    ]


def _joint(x, y):
    check(len(x) == len(y) > 0 and all(type(v) is bool for v in x+y), 'invalid aligned events')
    return joint_counts(len(x), len(x), sum(x), sum(y), sum(a and b for a, b in zip(x, y)))


def _monomers(root, read):
    from docx import Document
    scores = highfold_columns(Document(read('hf24')))
    newer, _ = highfold3_columns(Document(read('hf25')))
    keys = sorted(scores['HighFold'])
    check(set(keys) == set(newer['HighFold3']), 'unexpected overlap between 63-case tables')
    columns = highfold_errors(scores)
    a, b = ([columns['rank1'][k][m] < 1.5 for k in keys] for m in ('HighFold', 'AfCycDesign'))
    joint = _joint(a, b)
    # A changes published method, B changes the historical summary definition.
    # This describes metric sensitivity, not a controlled model ablation.
    cells = {'00': ('rank1', 'AfCycDesign'), '10': ('rank1', 'HighFold'),
             '01': ('oracle5', 'AfCycDesign'), '11': ('oracle5', 'HighFold')}
    quartets = {f'row{i}': {label: columns[col][key][method] for label, (col, method) in cells.items()}
                for i, key in enumerate(keys)}
    sensitivity = paired_factorial(quartets)
    sensitivity.update(cells=cells, unit='angstrom', interpretation='descriptive_measurement_sensitivity')
    summaries = {}
    for dataset in ('hf24.rank1', 'hf25.S5_S6'):
        result = highfold_replay(root, dataset)
        check(result['n_cases'] == len(keys), 'cohort size drift')
        summaries[dataset] = dict(means={m: row['common']['mean'] for m, row in
                                        result['endpoints']['mean']['methods'].items()},
                                  paired=result['paired'], below={m: v['cutoffs']['1.5A']['hits']
                                      for m, v in result['accounting'].items()})
    check([summaries['hf24.rank1']['below'][m] for m in ('HighFold', 'AfCycDesign')] ==
          [sum(a), sum(b)], 'rank-1 tally mismatch')
    return dict(shared_ids=len(keys), rank1_joint=joint, tables=summaries, hf24_sensitivity=sensitivity), (
        f"两套表同为 {len(keys)} 个标识。2024 首位误差 <1.5 Å：HighFold {sum(a)}，AfCycDesign {sum(b)}，"
        f"两法同例均达标 {joint['joint_observed']}。2025 另表，未并榜。")


def _cabs(read):
    from docx import Document
    data, flagged, _, _ = cabs_columns(Document(read('cabs')))
    methods = list(next(iter(data[11].values())))
    complete = {str(i): sum(all(r[m] is not None for m in methods) for r in data[i].values())
                for i in (11, 12)}
    table = data[12]
    check(complete['12'] == len(table) and 0 < len(flagged) < len(table), 'S12 groups incomplete')
    # The filters change composition, not the error of an already measured case.
    # No prediction or causal re-interpretation of missing strata is introduced.
    changes = {}
    for method in ('APPTEST', 'AlphaFold'):
        groups = {}
        for label, keys in [('flagged', flagged), ('other', table.keys()-flagged)]:
            groups[label] = dict(n=len(keys), mean=mean(table[k][method] for k in keys))
        changes[method] = decompose(groups, {'other': groups['other']}, None)
        check(changes[method]['within_common'] == 0, 'unexpected within-group change')
    diff = changes['APPTEST']
    return dict(common_n=complete, flagged=len(flagged), filtering=changes), (
        f"S11 共同有值 {complete['11']}/{len(data[11])}；S12 去掉 {len(flagged)} 个已标记重叠后，"
        f"APPTEST 均值 {diff['mean_before']:.5f} → {diff['mean_after']:.5f} Å。是样本变化，非模型变化。")


def _budget(read):
    from openpyxl import load_workbook
    book = load_workbook(read('tao'), read_only=True, data_only=True, keep_links=False)
    stats = {}
    try:
        for label, n in [('S3', 193), ('S4', 9)]:
            rows, cuts, _ = tao_measurements(book, label, n)
            x, y = ([row[key] <= cut for row, cut in zip(rows, cuts, strict=True)]
                    for key in ('Top10', 'Top100'))
            joint = _joint(x, y)
            hits = joint['joint_observed']
            stats[label] = dict(top10=sum(x), top100=sum(y), joint=joint, only10=sum(x)-hits,
                                only100=sum(y)-hits, neither=n-sum(x)-sum(y)+hits,
                                error_increases=sum(row['Top100'] > row['Top10'] for row in rows))
    finally:
        book.close()
    a, b = stats['S3'], stats['S4']
    return stats, (f"S3：Top10 {a['top10']}/193，Top100 {a['top100']}/193，共同达标 "
                   f"{a['joint']['joint_observed']}，仅 Top100 达标 {a['only100']}。"
                   f"S4：Top100 {b['top100']}/9。为同一方法的事后最佳误差。")


def evidence(root):
    root = root.resolve()
    path = root / TARGETS
    check(path.resolve() == path, 'unexpected link in benchmark notes')
    data = path.read_bytes().replace(b'\r\n', b'\n')
    check(digest(data) == TARGETS_SHA, 'benchmark table snapshot changed; review it before reuse')
    specs = _checked(root, LOCK)['tables']
    rows = _summary_checks(data.decode('utf-8'), _checked(root, REPORTED))
    groups = {k: dict(name=name, level='summary_only', detail=info, note=note)
              for k, name, info, note in rows}
    states = {k: _table_state(root, v) for k, v in specs.items()}

    def read(key):
        return BytesIO(local_bytes(root, 'tables', specs[key]))

    for k, name, tables, fn in [('F', 'HighFold / HighFold3', ['hf24', 'hf25'], lambda: _monomers(root, read)),
                                ('G', 'CABS-flex', ['cabs'], lambda: _cabs(read)),
                                ('H', 'MODPEP2.0', ['tao'], lambda: _budget(read))]:
        missing = [t for t in tables if states[t] != 'verified']
        if missing:
            groups[k] = dict(name=name, level='unavailable', detail=None, note='补表未通过验证：'+', '.join(missing))
        else:
            info, note = fn()
            groups[k] = dict(name=name, level='published_rows', detail=info, note=note)
    return dict(schema='cycle-evidence/v1', evidence='published_audit', model_runs=0,
                project_model_evaluated=False, state='completed' if all(s == 'verified' for s in states.values())
                else 'incomplete', groups=groups, table_status=states,
                inputs={TARGETS: TARGETS_SHA, **{k.as_posix(): h for k, h in PINS.items()},
                        **{k: v['sha256'] for k, v in specs.items() if states[k] == 'verified'}})


def summaries(result):
    labels = {'summary_only': '仅汇总一致性', 'published_rows': '公开逐例复算', 'unavailable': '缺失或损坏'}
    lines = ['# A–H 公开证据核验', '', '**自研模型实测 0/8，模型运行 0 次。** 下表只记录已有资料支持的数值检查。', '',
             '| 基准 | 证据 | 本次结果 |', '|---|---|---|']
    csv_text = StringIO(newline='')
    writer = csv.writer(csv_text, lineterminator='\n')
    writer.writerow(['group', 'benchmark', 'evidence', 'project_model_evaluated', 'note'])
    for k, entry in result['groups'].items():
        writer.writerow([k, entry['name'], entry['level'], False, entry['note']])
        lines.append(f"| {k} · {entry['name']} | {labels[entry['level']]} | {entry['note']} |")
    if result['groups']['F']['detail']:
        contrast = result['groups']['F']['detail']['hf24_sensitivity']
        d = contrast['effects']
        lines += ['', '## 公开误差表的四格复核', '',
                  f"只使用 2024 年的 {contrast['paired']} 个配对案例。差值均为 HighFold 减 AfCycDesign："
                  f"置信度首位 {d['simple_a']:+.6f} Å；事后五个中取最小误差 "
                  f"{d['simple_a']+d['interaction']:+.6f} Å；差中差 {d['interaction']:+.6f} Å。",
                  f"按案例独立假设计算的差中差标准误为 {contrast['interaction_se']:.6f} Å。"
                  '第二种口径用到了参考答案，只说明统计口径的影响，不是盲测结果，也不是本项目的模型消融。']
    lines += ['', '## 如何解释', '', 'A–E 无逐例输入：一致性检查不是对主指标的复现，不从边际率反推共同命中。',
              'F 的联合数是两个方法同时低于描述线的例数，不是单个方法的联合性质；两份 63 例不相加。',
              'G 的组内与构成项保留原分母，另列失去支持的部分。H 的列是预算，不是不同模型。',
              '没有本项目的四格配对观测，因此没有真实交互效应、模型排名或泛化结论。', '',
              '[分组 CSV](coverage.csv) · [详细数字及摘要](result.json) · [指标长表](metrics.csv)', '']
    return {'report.md': '\n'.join(lines).encode('utf8'), 'coverage.csv': csv_text.getvalue().encode('utf-8-sig')}
