"""Offline v1 CLI. Only the explicit fetch command uses the network."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

from .assets import sync
from .metrics import check
from .protocol import evaluate, plan_id
from .published import published
from .reported import reported


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        check(key not in result, 'duplicate JSON field: ' + key)
        result[key] = value
    return result


def _json(raw):
    return json.loads(raw.decode('utf-8-sig'), object_pairs_hook=_pairs)


def _numbers(value, path=''):
    if type(value) is dict:
        for key, item in value.items():
            yield from _numbers(item, path + '/' + key.replace('~', '~0').replace('/', '~1'))
    elif type(value) is list:
        for i, item in enumerate(value):
            yield from _numbers(item, f'{path}/{i}')
    elif type(value) in (int, float) or value is None:
        yield path, value


def _emit(result, out):
    text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
    if out is None:
        print(text)
        return
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'metrics.csv').open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['json_pointer', 'value'])
        writer.writerows(_numbers(result))
    # A complete result.json is the completion marker; never reuse a directory.
    with (out / 'result.json').open('x', encoding='utf-8', newline='\n') as f:
        f.write(text)
    print(f'{out}: offline statistics only; no model invocation')


def main(argv=None):
    parser = argparse.ArgumentParser(prog='cycle-eval', description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('plan-id', help='validate and fingerprint a protocol').add_argument(
        '--plan', type=Path, required=True)
    for name, help_text in [('verify', 'check local asset sizes and digests'),
                            ('fetch', 'opt in to retrieving the locked assets'),
                            ('reported', 'audit five published aggregate tables without downloads'),
                            ('published', 'recalculate published numerical tables'),
                            ('ledger', 'audit a frozen plan and anonymized result ledger')]:
        p = commands.add_parser(name, help=help_text)
        if name in ('fetch', 'verify'):
            p.add_argument('--group', choices=('tables', 'references'), required=True)
        if name == 'ledger':
            p.add_argument('--plan', type=Path, required=True)
            p.add_argument('--records', type=Path, required=True)
        else:
            p.add_argument('--root', type=Path, default=Path.cwd(), help='repository root')
        if name in ('published', 'ledger', 'reported'):
            p.add_argument('--out', type=Path, help='new output directory; default: stdout JSON')
    args = parser.parse_args(argv)
    try:
        if args.command == 'plan-id':
            print(plan_id(_json(args.plan.read_bytes())))
            return 0
        if args.command == 'ledger':
            plan, records = args.plan.read_bytes(), args.records.read_bytes()
            result = evaluate(_json(plan), _json(records))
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
    except (ValueError, OSError, KeyError, IndexError, TypeError) as exc:
        print(f'cycle-eval: {exc}', file=sys.stderr)
        return 2
    return 0
