"""Read-only checks for a trusted Cyclopeptide checkout or the standalone rule bundle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[4]
SKILL = Path('.agents/skills/cyclopeptide-platform')
INTAKE_HEADERS = {
    'coverage.tsv': ('scope_id experiment_id item_id source ability class applicable lock_ids inputs_budget '
                     'submission intermediates metric_ids statistics plot_spec api_delta engineering_status '
                     'redraw_status replay_status evidence gap'),
    'metrics.tsv': ('scope_id metric_id paper_ref author_source author_revision entrypoint license environment '
                    'preprocessing parameters definition_denominator reuse_mode adapter_or_fallback fixture '
                    'tolerance n max_error discrepancies status evidence'),
    'transfer.tsv': 'source_path asset_type target bytes sha256 rights action approval readback rollback',
}
RESOURCES = ('SKILL.md', 'CHANGELOG.md', 'references/handoff.md', 'references/research.md',
             'references/delivery.md', 'templates/task.md', 'templates/experiment.md', 'templates/gates.tsv',
             'templates/algorithm-review.md',
             *(f'templates/{name}' for name in INTAKE_HEADERS), 'templates/data-lock.json', 'scripts/preflight.py')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def local_file(relative):
    path = ROOT / relative
    require(path.resolve() == path and path.is_file(), f'缺件或非原位文件：{relative}')
    return path


def check_intake_templates(docs):
    """Only inspect blank templates. Never resolve a dataset or read an active lock."""
    review = docs[SKILL / 'templates/algorithm-review.md']
    require(re.findall(r'^## (\d+)\. ', review, re.M) == ['1', '2', '3', '4'],
            '算法借鉴评审单须依次包含论文证据、模块判断、启发和最小验证四节')
    for name, columns in INTAKE_HEADERS.items():
        text = docs[SKILL / 'templates' / name]
        require(text.splitlines() == ['\t'.join(columns.split())], f'接入表头不符或预填了记录：{name}')
    lock = json.loads(docs[SKILL / 'templates/data-lock.json'])
    blank = ('lock_id scope_id task_key protocol_version product data_version source_and_rights '
             'processing_commit manifest_path manifest_sha256 split_or_eval_ref split_or_eval_sha256 '
             'readback restriction_reason').split()
    expected = {
        **dict.fromkeys(blank),
        'schema': 'cyclopeptide-data-lock/v1', 'binding': 'pending',
        'hf': {'repo_type': 'dataset', 'repo_id': 'MakWaiGong/cyclopeptide', 'private': True, 'revision': None},
    }
    require(lock == expected and lock['hf']['private'] is True, '数据锁模板字段、仓库身份或待核状态不符')


def check_bundle():
    files = [Path('AGENTS.md'), Path('PLATFORM.md'), *(SKILL / name for name in RESOURCES)]
    digest = hashlib.sha256()
    docs = {}
    for relative in files:
        raw = local_file(relative).read_bytes()
        require(raw.strip(), f'空文件：{relative}')
        digest.update(relative.as_posix().encode() + b'\0' + hashlib.sha256(raw).digest())
        docs[relative] = raw.decode('utf-8').replace('\r\n', '\n')

    header = docs[SKILL / 'SKILL.md'].split('\n---\n', 1)
    require(len(header) == 2 and header[0].startswith('---\nname: cyclopeptide-platform\n')
            and re.search(r'^description: \S', header[0], re.M) and header[1].strip(), 'Skill 头部或正文不完整')
    match = re.search(r'^  version: "(\d+\.\d+\.\d+)"$', header[0], re.M)
    require(match, '缺少 Skill 版本')
    version = match[1]
    entry = docs[Path('AGENTS.md')]
    latest = re.search(r'^## (\S+)', docs[SKILL / 'CHANGELOG.md'], re.M)
    require(f'`cyclopeptide-platform v{version}`' in entry and latest and latest[1] == version,
            '接管入口或变更记录版本不一致')
    require(f']({SKILL.as_posix()}/SKILL.md)' in entry, '接管入口未引用本项目 Skill')
    for path, text in docs.items():
        if path.suffix == '.md':
            for link in re.findall(r'\]\(([^)]+)\)', text):
                target = Path(os.path.normpath(path.parent / link.split('#')[0]))
                require(target in docs, f'规范包外或失效引用：{path} → {link}')
    sections = re.findall(r'^## (\d+) ', docs[SKILL / 'templates/task.md'], re.M)
    require(sections == [f'{n:02}' for n in range(1, 14)], '任务模板应按顺序包含 01–13 节')
    gates = [s.split('\t') for s in docs[SKILL / 'templates/gates.tsv'].splitlines()]
    require(gates[0] == ['gate', 'status', 'evidence', 'sha256', 'note']
            and [row[0] for row in gates[1:]] == 'scope data split source metrics figures api docs rehearsal'.split()
            and all(len(row) == 5 and row[1] == '待核' for row in gates[1:]), '九项核验表缺项、列数或初始状态不符')
    check_intake_templates(docs)
    return dict(version=version, files=len(files), bundle_sha256=digest.hexdigest())


def git(*args):
    cmd = ['git', '--no-optional-locks', '-c', 'core.fsmonitor=false', *args]
    return subprocess.check_output(cmd, cwd=ROOT, timeout=20)


def check_lyt1(expected):
    require(expected.is_absolute() and expected.resolve(strict=True) == ROOT, 'LYT1 工程根不符')
    # Read the existing controlled launcher as text. Never execute or source it.
    source = local_file('methods/ringweave/scripts/train_joint.sh').read_text(encoding='utf-8')
    declared = re.findall(r"^EXPECTED_ENV='(/[^']+)'$", source, re.M)
    require(len(declared) == 1, '无法唯一确定 LYT1 受控环境')
    prefix = Path(declared[0])
    require(os.name == 'posix' and os.environ.get('CONDA_PREFIX') == declared[0]
            and Path(sys.prefix).resolve() == prefix.resolve(strict=True)
            and Path(sys.executable).resolve().is_relative_to(prefix.resolve())
            and (prefix / 'conda-meta/history').is_file(), 'LYT1 专用环境未激活或解释器不匹配')


def check_checkout(lyt1_root):
    require((ROOT / '.git').exists(), '缺少独立 Git 根；旧镜像不能代表服务器检出')
    require(not any(k in os.environ for k in ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE')), '存在重定向 Git 工作树的环境变量')
    require(Path(git('rev-parse', '--show-toplevel').decode().strip()).resolve() == ROOT, 'Git 根不符')
    require(not git('ls-files', '--unmerged', '-z'), 'Git 存在未解决冲突')
    if lyt1_root is not None:
        check_lyt1(lyt1_root)
    override = os.environ.get('CYCLOPEPTIDE_ROOT')
    if override is not None:
        path = Path(override).expanduser()
        require(path.is_absolute() and path.resolve() == ROOT, 'CYCLOPEPTIDE_ROOT 与检出不一致')
    for path in ('cyclopeptide.py', 'api/__init__.py', 'methods/registry.yaml',
                 'benchmarks/registry.yaml', 'experiments/registry.csv'):
        local_file(path)
    # Reuse the platform's JSON-subset registries, ID mapping and path rules.
    sys.path.insert(0, str(ROOT))
    from cyclopeptide import lab
    require(lab.paths.root() == ROOT, '目录 API 指向其他根')
    methods, tasks = lab.methods.list(), lab.tasks.list()
    require('ringweave' in methods, '未找到 RingWeave 方法登记')
    for key in methods:
        require(lab.methods.directory(key).is_dir(), f'方法目录缺失：{key}')
    for key, row in tasks.items():
        definition = lab.paths.inside(ROOT, row['definition'])
        require(definition.is_file(), f'任务定义缺失：{key}')
    changes = git('status', '--porcelain=v1', '-z', '--no-renames', '--untracked-files=normal', '--ignore-submodules=all')
    return dict(host=socket.gethostname(), root=str(ROOT), head=git('rev-parse', 'HEAD').decode().strip(),
                branch=git('rev-parse', '--abbrev-ref', 'HEAD').decode().strip(), status_entries=changes.count(b'\0'),
                methods=len(methods), tasks=len(tasks), lyt1_environment_checked=lyt1_root is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--bundle-only', action='store_true', help='仅核规范文件，不检查 Git、目录 API 或运行环境')
    mode.add_argument('--lyt1-root', type=Path, help='已独立确认的 LYT1 工程绝对路径，额外检查激活环境')
    args = parser.parse_args()
    require(sys.version_info >= (3, 10), '需要 Python 3.10+')
    require(Path.cwd().resolve() == ROOT, '请从本脚本所属工程根执行')
    result = check_bundle()
    if not args.bundle_only:
        result.update(check_checkout(args.lyt1_root))
    result.update(scope='bundle' if args.bundle_only else 'checkout', grants_write_access=False)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    try:
        main()
    except (OSError, ValueError, RuntimeError, LookupError, ImportError, TypeError,
            AttributeError, subprocess.SubprocessError) as exc:
        sys.exit(f'预检停止：{exc}')
