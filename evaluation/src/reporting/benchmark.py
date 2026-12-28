"""Offline audit of the frozen v1 numerical evidence. No model or structure input."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

from evaluation.src.reporting.monitoring import progress_bar, write_json
from evaluation.src.validators.assets import LOCK, inventory, inventory_snapshot, local_bytes, path_for
from evaluation.src.cli import _emit, _source_hashes
from evaluation.src.metrics.metrics import check
from .diagnostic_published import _published_snapshot, published
from .reported import _reported_snapshot, reported


# These anchors are independent of the contents of an externally supplied --root.
REPORTED = Path('data/manifests/reported-v1.json')
PINS = {
    LOCK: '15bbcace7805c03582eb3bc6e8570d28780b15aa764030aa72af90803270cc76',
    REPORTED: 'd47b64f3510fad81897738375097dee9c4faa338a909acad7296548cc91d44b3',
}


def _checked_snapshot(root, key):
    path = root / key
    check(path.resolve() == path, f'unexpected symlink: {key}')
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == PINS[key], f'manifest digest mismatch: {key}')
    return raw, json.loads(raw)


def _checked(root, key):
    return _checked_snapshot(root, key)[1]


def _table_snapshot(root, spec):
    path = path_for(root, 'tables', spec)
    check(path == root / spec['path'], 'symlink in archive path')
    try:
        raw = local_bytes(root, 'tables', spec)
    except FileNotFoundError:
        return 'missing', None
    except ValueError:
        return 'invalid', None
    return 'verified', raw


def _table_state(root, spec):
    return _table_snapshot(root, spec)[0]


def _write_series(path, series):
    # Never combine studies or count the alternative budgets as distinct entities.
    with path.open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['series', 'selection', 'metric', 'unit', 'column', 'eligible',
                         'observed', 'common', 'common_mean', 'common_median', 'n_within'])
        for key, group in series.items():
            for label, row in group['methods'].items():
                stat = row['common']
                writer.writerow([key, group['selection'], group['metric'], group['unit'],
                                 label, group['n_eligible'], row['observed']['n'], stat['n'],
                                 stat['mean'], stat['median'], row.get('n_within')])


def _markdown(status, archive):
    lines = ['# 离线数值 Benchmark｜公开结果复核', '',
             '**本次模型运行数：0。** 以下为论文汇总核算和公开补表复算，不是自研模型成绩。', '',
             '## 论文汇总核算', '',
             '| 研究 | 原表位置 | 证据 |', '| --- | --- | --- |']
    for name, source in status['studies'].items():
        lines.append(f"| [{name}]({source['source']}) | {source['locator']} | 已核对所收录的统计量 |")
    lines += ['', '原文数值和分母见 [汇总摘录](reported-input.json)，算术复核见 [检查结果](reported/result.json)。',
              '各研究的测试对象、预算和选择规则独立，不汇总为统一排名。', '',
              '## 公开逐例数值表', '', '| 来源 | 状态 | 许可 |', '| --- | --- | --- |']
    for key, item in status['tables'].items():
        lines.append(f"| [{key}]({item['paper']}) | {item['status']} | {item['license']} |")
    if archive is not None:
        lines += ['', '| 分组 | 选择规则 | 全方法共同有值 / 合格 |', '| --- | --- | ---: |']
        for key, group in archive['series'].items():
            lines.append(f"| {key} | {group['selection']} | {group['n_common']} / {group['n_eligible']} |")
        audit = archive['audit']
        lines += ['', f"两份 HighFold 表中有 {audit['highfold']['same_ids_2024_2025']} 个相同标识，不能相加。"
                  f"CABS S12 有 {audit['cabs']['S12_APPTEST_training_flags']} 个已知训练重叠标记。",
                  '首选与事后最优分列；S4_diagnostic 仅用于诊断，不能排名。', '',
                  '[逐组统计 CSV](series.csv) · [完整复算与重叠审计](published/result.json)']
    else:
        lines += ['', '**逐例复算未完成**：' + status['reason'] + '。未补零、未发布残缺的分组结果。']
    lines += ['', '## 尚无证据的部分', '',
              '上述复算不包含自研模型、统一协议下的实测排名或真实消融。'
              '未纳入的任务和数据均为未评估，不能从论文汇总反推逐例联合成功率。']
    return '\n'.join(lines) + '\n'


def audit(root, out, progress='auto'):
    root, out = Path(root).resolve(), Path(out)
    check(not out.resolve().is_relative_to(root / 'data'), 'results cannot go in data/')
    out.mkdir(parents=True, exist_ok=False)
    status = dict(schema='offline-audit/v1', state='running', model_runs=0,
                  project_model_evaluated=False, aggregate_studies=0, numeric_series=0,
                  tables={}, studies={}, input_hashes={str(k): h for k, h in PINS.items()},
                  evaluator_sha256=_source_hashes(('benchmark.py', 'diagnostic_published.py', '../monitoring.py')))
    write_json(out / 'status.json', status)
    bar = None
    try:
        bar = progress_bar(progress, total=7, desc='Numerical audit', unit='stage')
        manifest_raw, _ = _checked_snapshot(root, LOCK)
        reported_raw, original = _checked_snapshot(root, REPORTED)
        specs = inventory_snapshot(manifest_raw)['tables']
        if bar is not None:
            bar.update(1)
        aggregates = _reported_snapshot(reported_raw)
        check(aggregates['inputs']['reported'] == PINS[REPORTED], 'aggregate changed during audit')
        status['studies'] = {k: {field: v[field] for field in ('source', 'locator')}
                             for k, v in original.items() if k != 'scope'}
        status['aggregate_studies'] = len(status['studies'])
        _emit(aggregates, out / 'reported')
        (out / 'reported-input.json').write_bytes(reported_raw)
        check(sha256((out / 'reported-input.json').read_bytes()).hexdigest() == PINS[REPORTED],
              'recorded aggregate digest mismatch')
        if bar is not None:
            bar.update(1)
        table_bytes = {}
        for key, spec in specs.items():
            state, raw = _table_snapshot(root, spec)
            if raw is not None:
                table_bytes[key] = raw
            status['tables'][key] = dict(status=state, paper=spec['paper'], license=spec['license'],
                                         expected_sha256=spec['sha256'], expected_bytes=spec['bytes'])
            if bar is not None:
                bar.update(1)
        bad = [k for k, row in status['tables'].items() if row['status'] != 'verified']
        archive = None
        if bad:
            status.update(state='incomplete', reason='未通过文件核验：' + ', '.join(bad))
        else:
            archive = _published_snapshot(specs, table_bytes, sha256(manifest_raw).hexdigest())
            check(archive['inputs'] == {'manifest': PINS[LOCK], **{
                k: s['sha256'] for k, s in specs.items()}}, 'input changed during reanalysis')
            _emit(archive, out / 'published')
            _write_series(out / 'series.csv', archive['series'])
            status.update(state='completed', numeric_series=len(archive['series']))
        (out / 'report.md').write_text(_markdown(status, archive), encoding='utf-8')
        status['outputs'] = {p.relative_to(out).as_posix(): sha256(p.read_bytes()).hexdigest()
                             for p in sorted(out.rglob('*')) if p.is_file() and p.name != 'status.json'}
        write_json(out / 'status.json', status)
        if bar is not None:
            bar.update(1)
        return status
    except BaseException as exc:
        status.update(state='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                      error=type(exc).__name__)
        write_json(out / 'status.json', status)
        raise
    finally:
        if bar is not None:
            bar.close()


def run_archive(args):
    try:
        result = audit(args.root, args.out, args.progress)
    except (OSError, ValueError, ImportError) as exc:
        print(f'benchmark: {exc}', file=sys.stderr)
        return 1
    print(f"{result['state']}: {args.out / 'report.md'}; model runs: 0")
    return 0 if result['state'] == 'completed' else 2


def main(argv=None):
    """Compatibility shim: the archive and the other evaluations use one parser."""
    from evaluation.src.cli import main as evaluate_main
    return evaluate_main(['archive', *(sys.argv[1:] if argv is None else argv)])
