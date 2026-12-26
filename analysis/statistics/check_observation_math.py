"""Reproduce descriptive checks on the December 2026 public snapshot; never run a model."""
import argparse
import csv
import io
import json
from math import isclose
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analysis.tables.archive_benchmark_tables import CSV, PINS, REPORT, STATS, checked, sha
from evaluation.src.metrics.metrics import check
from evaluation.src.metrics.observation_math import paired_binary, symmetric_bounds, vector_risk


def checked_replays(run):
    receipt = json.loads(checked(ROOT, STATS + '/run-receipt.json', PINS[STATS + '/run-receipt.json']))
    records = []
    for folder, key in [('example', 'math'), ('evidence', 'evidence')]:
        record = json.loads(checked(run / folder, 'result.json', receipt['replays'][key]))
        for name, pin in record['outputs'].items():
            checked(run / folder, name, pin)
        check(record['model_runs'] == 0 and record['project_model_evaluated'] is False,
              'only the reviewed offline data are accepted')
        records.append(record)
    return records


def crosscheck(run, groups):
    """Check every recalculated main-table cell against the numerical rerun."""
    series = checked(run, 'archive/series.csv', '1ea9b6f89b4f1bafdc86ace7a4ee8042912b7e4d1955f812b0092e6468072485')
    by_method = {(r['series'], r['column']): r for r in csv.DictReader(io.StringIO(series.decode('utf-8-sig')))}
    data = checked(ROOT, CSV, PINS[CSV]).decode('utf-8-sig')
    _, *rows = csv.reader(io.StringIO(data))
    n = 0
    for code, _, metric, _, method, raw, _, source, ours, delta in rows:
        check(ours == '未测' and delta == '不可计算', 'unexpected self score')
        if source != '公开复算':
            continue
        if code in ('F1', 'F2'):
            key = 'hf24.rank1' if code == 'F1' else 'hf25.S5_S6'
            if metric.startswith('误差'):
                value = groups['F']['detail']['tables'][key]['below'][method]
            else:
                value = by_method[key, method]['common_mean' if metric.startswith('平均') else 'common_median']
        elif code == 'G':
            key = 'cabs.S12_unflagged' if '未标记' in metric else 'cabs.' + metric.split()[0]
            value = by_method[key, method]['common_mean']
        else:
            check(code == 'H' and method == 'MODPEP2.0', 'unknown public table')
            row = by_method['tao.S3', 'Top10' if 'Best-of-10 ' in metric else 'Top100']
            value = int(row['n_within']) / int(row['common']) if '达标率' in metric else row['common_mean']
        check(isclose(float(raw), float(value), rel_tol=0, abs_tol=1e-12), 'replay mismatch: ' + metric)
        n += 1
    check(n == 33, 'missing public rows')
    return n


def calculate(run):
    example, evidence = checked_replays(run)
    groups = evidence['groups']
    n = crosscheck(run, groups)
    inputs = json.loads(checked(ROOT, 'evaluation/tests/fixtures/attribution.example.json', example['input_sha256']))
    common = symmetric_bounds(**inputs['analyses']['decompose'])
    check(common['summary'] == example['analyses']['decompose'], 'inconsistent decomposition')
    disjoint = symmetric_bounds({'x': dict(n=1, mean=.2)}, {'y': dict(n=1, mean=.8)}, [0, 1])
    risk = vector_risk({'a': dict(values=[[-1, 2], [1, 4]], prediction=[0, 4]),
                        'b': dict(values=[[0, 0]], prediction=[3, 4])})
    f = groups['F']['detail']
    table = f['tables']['hf24.rank1']
    joint = f['rank1_joint']
    pair = paired_binary(joint['planned'], joint['completed'], table['below']['HighFold'],
                         table['below']['AfCycDesign'], joint['joint_observed'])
    check(pair['joint'] == joint, 'inconsistent joint counts')
    return dict(schema='observation-math/v1', model_runs=0, project_model_evaluated=False,
                synthetic=dict(vector_risk=risk, common=common, disjoint=disjoint,
                               original=example['analyses']),
                public=dict(verified_cells=n, rank1_counts=pair, rank1_error=table['paired'][0],
                            overlap=groups['G']['detail']['filtering']['APPTEST'],
                            s3=groups['H']['detail']['S3']))


def markdown(result):
    s, p = result['synthetic'], result['public']
    r, a, d = s['vector_risk'], s['original'], s['disjoint']
    b, err, g, h = (p[k] for k in ('rank1_counts', 'rank1_error', 'overlap', 's3'))
    j = b['joint']['joint_observed']
    lines = ['# 八组基准｜公开方法与自研实测状态', '',
             '**自研正式成绩：0/8 组。** 没有运行生成模型。以下是匿名统计代码的运行结果和外部方法数据，不是自研预测。', '',
             '## 同一批案例，两个不同结论', '',
             f"HighFold 与 AfCycDesign 的 2024 年置信度首位表有 {err['n']} 个共同案例。前者减后者的平均误差为 "
             f"{err['estimate']:+.5f} Å，配对重采样 95% 区间 [{err['ci95'][0]:.5f}, {err['ci95'][1]:.5f}] Å。",
             '', '| 误差 < 1.5 Å | AfCycDesign 达标 | AfCycDesign 未达标 |', '|---|---:|---:|',
             f"| HighFold 达标 | {j} | {b['only_a']} |", f"| HighFold 未达标 | {b['only_b']} | {b['neither']} |", '',
             f"达标数为 {j+b['only_a']} 对 {j+b['only_b']}，相差 {100*b['difference_a_minus_b']:+.2f} 个百分点。"
             f"只有 {b['discordant']} 个案例的达标状态不同，双侧精确 McNemar 检验 p={b['exact_two_sided_p']:.3f}。"
             '该阈值仅供描述，未做多重校正。均值差不等于达标率差；未检出差异也不证明等效。', '',
             f"CABS-flex S12：移除有重叠标记的案例后，APPTEST 均值由 {g['mean_before']:.5f} 变为 {g['mean_after']:.5f} Å。"
             f"共同组内变化 {g['within_common']:.3f} Å。样本集合改变，不能据此认定模型改变。", '',
             f"MODPEP2.0 S3：两列均达标 {h['joint']['joint_observed']} 例，仅第一列达标 {h['only10']} 例，"
             f"仅第二列达标 {h['only100']} 例，均未达标 {h['neither']} 例。两列是同一方法的事后最佳记录。", '',
             '## 原稿数学算例（不计为模型成绩）', '',
             f"- §4：额外的二维例子，按记录平均的平方范数误差 {r['mse']:.6f} = 组内项 {r['within_variance']:.6f} + 组均值偏差项 {r['mean_deviation']:.6f}。",
             f"- §8：总体差 {a['decompose']['delta']:+.2f} = 组内变化 {a['decompose']['within_common']:+.2f} + 构成变化 {a['decompose']['mix_common']:+.2f}。没有抽样不确定性信息，不称为统计显著。",
             f"- §8 扩展：两期分别只观察到不同组，均值 0.2 和 0.8，结果限于 [0,1]。组内项范围 {d['within']}，构成项范围 {d['mix']}。两项之和固定为 0.6，端点须反向配对；这是识别范围，不是置信区间。",
             f"- §9：交互项 {a['factorial']['interaction']:+.2f}。联合条件均值最高不代表正交互。",
             f"- §10：两边际各为 0.6，联合率只能界定在 {a['frechet']}，不能由边际唯一确定。", '',
             '## 八组分表', '',
             f"表中 {p['verified_cells']} 个公开复算值已与本次数值回放逐项核对；其余有值项是论文汇总。"
             '↑ 越高越好，↓ 越低越好，— 为原表未列，未测不是零分。不同协议不合并排名。', '']
    sections = checked(ROOT, REPORT, PINS[REPORT]).decode().split('\n## ')[2:-1]
    lines.extend('### ' + text.strip() + '\n' for text in sections)
    return '\n'.join(lines).encode('utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Folder under runs/ with example, evidence and archive replays')
    args = parser.parse_args()
    run = args.run.resolve()
    check(run.parent == ROOT / 'runs', 'expected a single run directory')
    result = calculate(run)
    out = run / 'statistics'
    doc = markdown(result)
    result['inputs'] = {p: sha((ROOT / p).read_bytes()) for p in [CSV, REPORT, 'analysis/statistics/check_observation_math.py',
                        'evaluation/src/metrics/observation_math.py', 'analysis/tables/archive_benchmark_tables.py',
                        *[(run / k).relative_to(ROOT).as_posix() for k in
                          ('example/result.json', 'evidence/result.json', 'archive/series.csv')]]}
    result['outputs'] = {'report.md': sha(doc)}
    raw = json.dumps(result, allow_nan=False, indent=2, ensure_ascii=False).encode('utf-8')
    out.mkdir(exist_ok=False)
    for name, data in [('report.md', doc), ('result.json', raw)]:
        with (out / name).open('xb') as f:
            f.write(data)
    print('Public-only analysis; result SHA256:', sha(raw))


if __name__ == '__main__':
    main()
