"""Package the reviewed 2026-12-19 public tables. No model runs or scoring."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[2]
AUDIT = 'runs/audit-20261218'
ARCHIVE = AUDIT + '/archive'
STATS = 'runs/dialogue-stats-20261219'
CSV = 'runs/benchmark-comparison-20261219/comparison.csv'
REPORT = 'docs/results/benchmark-comparison-20261219.md'
PINS = {
    ARCHIVE + '/status.json': '3b389d7ba9974600a81b2493d2bbdb4dd55405233e5d48fff78028ee47dc09a8',
    AUDIT + '/checks.json': '73d48fbb4e23a76337f81ff91656827f77834a6a54b3a384bf58d9592b1db3b7',
    # Fingerprints observed on lyt1, not corrections to the original monitor manifest.
    AUDIT + '/cpu-pause/status.json': '84b67b27c4a130be983a7b4d03ebda53863c9610a0180f0a510c320bafde0bad',
    AUDIT + '/cpu-resume/status.json': 'a3394fbcabf6dc079a04848d2f472d1cfe3936d1cd84d8203be8d7d20e6212d2',
    STATS + '/run-receipt.json': '5b4b52b71cce058084a87c012dd66b1bb5dfb52be8f5af0bbbcd47c434a01732',
    CSV: '4e99dd21ce37e216436b266f7f965306741572e90160779683f188d7f3469506',
    REPORT: '317bc139a1b802f8de79158d00fae1718bc157ae1a615e1e53e4fa32a835032f',
}
PROTOCOLS = ('A', 'B1', 'B2', 'C', 'D', 'E', 'F1', 'F2', 'G', 'H')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(root, name, expected):
    data = (root / name).read_bytes()
    if sha(data) != expected:
        raise ValueError('Source changed: ' + name)
    return data


def snapshot(root):
    raw = {name: checked(root, name, digest) for name, digest in PINS.items()}
    archive = json.loads(raw[ARCHIVE + '/status.json'])
    receipt = json.loads(raw[STATS + '/run-receipt.json'])
    evidence = json.loads(checked(root, STATS + '/evidence/result.json', receipt['replays']['evidence']))
    for record in (archive, receipt, evidence):
        if record['project_model_evaluated'] is not False or record['model_runs'] != 0:
            raise ValueError('Not the reviewed public-only snapshot')
    for prefix, record in ((ARCHIVE, archive), (STATS + '/evidence', evidence)):
        for filename, digest in record['outputs'].items():
            checked(root, prefix + '/' + filename, digest)
    excluded = {}
    for run, info in json.loads(raw[AUDIT + '/checks.json'])['segments'].items():
        path = AUDIT + '/' + run + '/status.json'
        data = raw[path] if path in raw else checked(root, path, info['status_sha256'])
        status = json.loads(data)
        excluded[run] = dict(task=status['config']['task'], state=status['state'],
                             recorded_state=info['state'], expected=info['status_sha256'],
                             actual=sha(data), matches=sha(data) == info['status_sha256'])
    return raw, evidence['groups'], excluded


def tables(root):
    raw, groups, excluded = snapshot(root)
    header, *records = csv.reader(io.StringIO(raw[CSV].decode('utf-8-sig')))
    parts = raw[REPORT].decode().split('\n## ')[2:-1]
    if tuple(s.split(' ', 1)[0] for s in parts) != PROTOCOLS or tuple(groups) != tuple('ABCDEFGH'):
        raise ValueError('Unexpected table layout')
    result = {}
    states = [['组别', '基准', '协议', '自研状态', '自研已测例数', '自研成绩', '公开数据来源', '分表']]
    summary = ['# 环肽基准｜八组公开参照与实测状态', '',
               '核查时间：2026-12-19 05:47（北京时间）。自研模型未启动，0/8 组有正式成绩。', '',
               '点击基准名称查看分表，点击数字查看公开明细。公开数值按有值的单元格计，不是实测样本数。', '',
               '[自研状态表](status.csv)中成绩留空表示未测，不是零分。', '',
               '| 组 | 基准 | 协议 | 公开数值（项） | 自研正式成绩 |', '|---|---|---|---:|---|']
    for key, group in groups.items():
        codes = [p for p in PROTOCOLS if p.startswith(key)]
        rows = [r for r in records if r[0] in codes]
        n = sum(bool(r[5]) for r in rows)
        sources = '、'.join(sorted({r[7] for r in rows if r[5]}))
        states.append([key, group['name'], ' / '.join(codes), '未启动', 0, None, sources, key + '/report.md'])
        summary.append(f"| {key} | [{group['name']}]({key}/report.md) | {', '.join(codes)} | [{n}]({key}/public.csv) | 未启动 |")
        text = [f"# {key}　{group['name']}", '', '[返回八组索引](../README.md) · [公开数值明细](public.csv)', '',
                '**自研实测：未启动。** 没有可计分的自研记录。下表仅列公开对照，不计算自研差值或排名。', '',
                '↑ 越高越好，↓ 越低越好，— 为未报告。' + group['note'], '']
        text.extend('## ' + part.strip() + '\n' for code, part in zip(PROTOCOLS, parts) if code in codes)
        result[key + '/report.md'] = '\n'.join(text).encode()
        result[key + '/public.csv'] = csv_bytes(r[:8] for r in [header, *rows])
    result['status.csv'] = csv_bytes(states)
    warnings = [key for key, v in excluded.items() if not v['matches']]
    summary.extend(['', '## 证据范围', '',
                    '已核对 lyt1 项目目录（版本 926bd76）及本地快照。服务器归档是公开复算，不是模型运行。',
                    '五个核心模块仅有空的初始化文件，未发现自研权重、正式划分或自研提交。', '',
                    '所有监控记录均已排除。状态文件摘要不符：' + ('、'.join(warnings) or '无') + '。',
                    '原始文件未修改。详见[排除记录](audit/excluded.json)和[来源与文件摘要](manifest.json)。', ''])
    result['README.md'] = '\n'.join(summary).encode()
    result['audit/excluded.json'] = json.dumps(excluded, indent=2, sort_keys=True).encode()
    manifest = dict(scope='public_tables_only', as_of='2026-12-19T05:47:27+08:00',
                    model_runs=0, project_model_evaluated=False, inputs=PINS,
                    outputs={name: sha(data) for name, data in result.items()})
    result['manifest.json'] = json.dumps(manifest, sort_keys=True, indent=2).encode()
    return result


def csv_bytes(rows):
    out = io.StringIO(newline='')
    csv.writer(out, lineterminator='\n').writerows(rows)
    return out.getvalue().encode('utf-8-sig')


def publish(out, files):
    package = out.with_name(out.name + '.zip')
    if package.exists():
        raise FileExistsError(package)
    out.mkdir(exist_ok=False)
    for name, data in files.items():
        dest = out / name
        dest.parent.mkdir(exist_ok=True)
        with dest.open('xb') as f:
            f.write(data)
    with ZipFile(package, 'x', compression=ZIP_DEFLATED) as z:
        for name in files:
            z.write(out / name, name)
    with ZipFile(package) as z:
        if set(z.namelist()) != set(files) or any(z.read(k) != v for k, v in files.items()):
            raise ValueError('Package failed verification')
    return package


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='New directory; parent must exist')
    print(publish(parser.parse_args().out, tables(ROOT)))
