"""Offline checks of two archived supplements and five published studies.

Reads numerical results, never calls a model or fetches anything. Run from the
project root with Python >=3.10, python-docx and openpyxl. Default: print JSON.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

from docx import Document
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]
VERSION = 'cyclic_evidence_v1'
MANIFEST = ROOT / 'data' / 'manifests' / f'{VERSION}.json'
PUBLISHED = ROOT / 'docs' / 'results' / VERSION / 'published.json'


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_source(spec):
    p = (ROOT / spec['path']).resolve()
    check(p.is_relative_to((ROOT / 'data/raw/published_evaluation').resolve()), 'path outside archive')
    check(p.stat().st_size == spec['bytes'] and digest(p) == spec['sha256'], f'input changed: {p.name}')
    return p


def number(value):
    if value in ('-', 'no contacts predicted'):
        return None
    result = float(str(value).replace(',', '.'))
    check(math.isfinite(result) and result >= 0, 'invalid measurement')
    return result


def paired_rows(doc, table, flags=None):
    # Tables S11 and S12 put full structure before rigid core. In S13 the
    # authors use a single column per method, and a second reference ID column.
    columns = {11: (2, 6, 10, 14, 16), 12: (2, 6, 10, 14, 18, 20), 13: tuple(range(2, 11))}[table]
    grid = [[' '.join(c.text.split()) for c in r.cells] for r in doc.tables[table-1].rows]
    header, last = grid[0], grid[-1]
    check(last[0] == 'AVG', 'expected an aggregate footer')
    if table != 13:
        check(all(grid[1][i] == 'PRIME' for i in columns), 'unexpected selection policy')
    aliases = {'Alpha Fold':'AlphaFold', 'ESM Fold':'ESMFold', 'AfCyc Design':'AfCycDesign',
               'PEPFOLD2':'PEP-FOLD 2', 'CABS-flex + RX':'CABS-flex contacts'}
    names = [aliases.get(header[i], header[i]) for i in columns]
    check(len(names) == len(set(names)), 'duplicate method')
    cases = {}
    for row in grid[1 if table == 13 else 2:-1]:
        key = row[0].rstrip('*').upper()
        check(key not in cases and len(key) == 4, 'nonunique or malformed study ID')
        if table == 13:
            check(key in flags, 'S13 case cannot be linked back to S12')
        overlap = flags[key] if table == 13 else row[0].endswith('*')
        cases[key] = (overlap, table == 13 and row[1] != '-', {name:number(row[i]) for name,i in zip(names, columns)})
    check(len(cases) == {11:34, 12:28, 13:21}[table], 'unexpected table size')
    return cases, {name:number(last[i]) for name,i in zip(names, columns)}


def summarize(cases, methods, condition=lambda entry: True):
    subset = [row for row in cases.values() if condition(row)]
    complete = [row for _, _, row in subset if all(row[m] is not None for m in methods)]
    check(complete, 'no complete cases')
    result = {}
    for m in methods:
        available = [r[m] for _, _, r in subset if r[m] is not None]
        paired = [r[m] for r in complete]
        result[m] = {'n_observed':len(available), 'mean_observed':round(mean(available),6),
                     'mean_common':round(mean(paired),6), 'median_common':round(median(paired),6)}
    return {'n_eligible':len(subset), 'n_common':len(complete), 'methods':result}


def paired_diagnostic(cases, left, right):
    """Descriptive within-case differences, without assuming IID observations."""
    diffs = [round(r[left]-r[right], 8) for _,_,r in cases.values()
             if r[left] is not None and r[right] is not None]
    check(len(diffs) >= 2, 'leave-one-out needs at least two pairs')
    loo = [(sum(diffs)-d)/(len(diffs)-1) for d in diffs]
    return {'left':left,'right':right,'n':len(diffs),'left_lower':sum(d<0 for d in diffs),
            'ties':diffs.count(0),'right_lower':sum(d>0 for d in diffs),
            'mean_difference':round(mean(diffs),6),'median_difference':round(median(diffs),6),
            'delete_one_mean_range':[round(min(loo),6),round(max(loo),6)]}


def cabs_scores(path):
    doc = Document(path)
    a, a_footer = paired_rows(doc, 11)
    b, b_footer = paired_rows(doc, 12)
    c, c_footer = paired_rows(doc, 13, {k:r[0] for k,r in b.items()})
    common = list(a_footer)
    check(not a.keys() & b.keys(), 'S11/S12 overlap')
    check(all(b[k][2][m] == c[k][2][m] for k in c for m in common), 'shared S12/S13 scores changed')
    # No substitutions in our common-case means. Reconstruct the published
    # fallback separately, not as the measured performance of a sixth method.
    rx = 'CABS-flex contacts'
    fallback = [r[rx] if r[rx] is not None else r['CABS-flex de novo'] for _,_,r in b.values()]
    groups = {
        'S11_five':summarize(a,common),
        'S12_five':summarize(b,common),
        'S12_five_not_flagged':summarize(b,common,lambda e:not e[0]),
        'S12_five_flagged':summarize(b,common,lambda e:e[0]),
        'S12_six_no_fallback':summarize(b,list(b_footer)),
        'S13_nine':summarize(c,list(c_footer)),
        'S13_nine_same_reference':summarize(c,list(c_footer),lambda e:not e[1]),
        'S13_nine_same_reference_not_flagged':summarize(c,list(c_footer),lambda e:not e[0] and not e[1])
    }
    deviations = []
    for g,footer in [('S11_five',a_footer), ('S12_six_no_fallback',b_footer), ('S13_nine',c_footer)]:
        for name, reported in footer.items():
            calc = groups[g]['methods'][name]['mean_observed']
            if abs(calc-reported) > 0.005001:
                deviations.append({'group':g,'method':name,'published':reported,'mean_available':calc})
    comparisons = {
        'S11':paired_diagnostic(a,'APPTEST','AlphaFold'),
        'S12':paired_diagnostic(b,'APPTEST','AlphaFold'),
        'S12_not_flagged':paired_diagnostic({k:r for k,r in b.items() if not r[0]},'APPTEST','AlphaFold'),
        'S13_same_reference':paired_diagnostic({k:r for k,r in c.items() if not r[1]},'AfCycDesign','HighFold')}
    return {'groups':groups, 'paired_diagnostics':comparisons, 'footer_differences':deviations,
            'S12_contacts_published_fallback_mean':round(mean(fallback),6),
            'S12_flagged':sum(x[0] for x in b.values()), 'S13_alt':sum(x[1] for x in c.values()),
            'S13_flagged':sum(x[0] for x in c.values()),'S13_overlap_with_S12':len(c.keys() & b.keys())}, set(a) | set(b)


def tao_scores(path, previous):
    book = load_workbook(path, read_only=True, data_only=True, keep_links=False)
    result = {}
    try:
        for tab, n in [('Table S3',193),('Table S4',9)]:
            header, *rows = book[tab].iter_rows(min_row=3,values_only=True)
            check(header[5] == 'Cutoff' and len(rows) == n and len({r[1:3] for r in rows}) == n, 'Tao input mismatch')
            cut = [number(r[5]) for r in rows]
            check(all(v is not None for v in cut), 'missing cutoff')
            data = {}
            for i,key in enumerate(header[6:], 6):
                v = [number(r[i]) for r in rows]
                check(all(x is not None for x in v), 'missing RMSD')
                hits = sum(x <= t for x,t in zip(v,cut))
                data[key] = {'n':n, 'mean_cRMSD':round(mean(v),6), 'median_cRMSD':round(median(v),6),
                             'within_cutoff':hits, 'pct':round(100*hits/n,4), 'on_cutoff':sum(x==t for x,t in zip(v,cut))}
            result[tab] = {'budget_rows':data,
                           'shared_accessions_with_cabs':len(previous & {str(r[1]).upper() for r in rows}),
                           'nonmonotone_rows':sum(any(b>a for a,b in zip(r[6:],r[7:])) for r in rows)}
    finally:
        book.close()
    return result


def table_checks(data):
    parents = data['RF-PepTune']
    counts = parents['target_rows']
    check(all(len(row)==4 and row[0]>0 and all(0<=v<=row[0] for v in row[1:]) for row in counts), 'invalid parent counts')
    check([sum(col) for col in zip(*counts)]==parents['pooled'], 'parent totals disagree')
    n_parents, _, single, paired = parents['pooled']
    dc = data['DC-Flow']
    direct, co = dc['direct'], dc['cofold']
    check(direct['ood']+direct['id'] == direct['targets'], 'split totals differ')
    gaps = {}
    for method, all_rate, ood, inside in direct['rows']:
        check(all(0<=x<=100 for x in (all_rate,ood,inside)), 'bad percent')
        weighted = (ood*direct['ood']+inside*direct['id'])/direct['targets']
        gaps[method] = round(all_rate-weighted,6)
    n = co['targets']*co['final_per_target']
    rates = []
    for m,guide,post,hits,rate in co['rows']:
        check(0<=hits<=n and abs(100*hits/n-rate)<=0.050001, 'strict hit mismatch')
        rates.append([m,guide,post,hits,n,round(100*hits/n,4)])
    g = data['GeoCycler']
    geo = {}
    for topology, method, first, second, joint in g['rows']:
        check(0<=joint<=min(first,second)<=max(first,second)<=100, 'invalid joint event')
        # Target-level A and B can hold for DIFFERENT candidates. The usual
        # lower bound for A∩B need not hold for a same-candidate requirement.
        geo.setdefault(topology,{})[method]=joint
    check(all(set(r)=={'GeoCycler','CP-Composer'} for r in geo.values()), 'missing method')
    cp, far = data['CPSea'],data['FAR-DPO']
    for block in (cp,far):
        check(all(0<=v<=100 for v in block['final_pct'].values()), 'bad Final rate')
    return {'RF_PepTune_parent_weighted_difference_pp':round(100*(paired-single)/n_parents,5),
            'RF_PepTune_target_weighted_difference_pp':round(mean(100*(b-a)/n for n,_,a,b in counts),5),
            'DC_direct_reported_minus_split_weighted_pp':gaps,
            'DC_direct_outside_rounding_envelope':[m for m,x in gaps.items() if abs(x)>0.100001],
            'DC_cofold_recomputed_method_guide_post_hits_denominator_pct':rates,
            'Geo_joint_difference_pp':{t:round(v['GeoCycler']-v['CP-Composer'],2) for t,v in geo.items()},
            'separate_studies_not_pooled':{label:part['targets']*part['raw_per_target'] for label,part in [('CPSea',cp),('FAR-DPO',far)]},
            'JQ_pct_of_raw_from_published_mean_counts':{m:round(h*100/far['raw_per_target'],2) for m,(h,_) in far['jq'].items()}}


def run():
    sources = json.loads(MANIFEST.read_text(encoding='utf-8'))['inputs']
    paths = {k:verify_source(spec) for k,spec in sources.items()}
    cabs, accessions = cabs_scores(paths['cabs'])
    return {'version':VERSION, 'model_runs':0, 'type':'published_scores_only',
            'input_sha256':{f.name:digest(f) for f in [MANIFEST,PUBLISHED,*paths.values(),Path(__file__)]},
            'cabs':cabs, 'tao':tao_scores(paths['tao'],accessions),
            'arithmetic_only':table_checks(json.loads(PUBLISHED.read_text(encoding='utf-8')))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, help='New directory for the audit result. Never overwrites an old run.')
    args=p.parse_args()
    result=run()
    text=json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if not args.out:
        print(text)
        return
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'audit.json').write_text(text,encoding='utf-8',newline='\n')
    with (args.out/'paired_summary.csv').open('x',encoding='utf-8-sig',newline='') as file:
        w=csv.writer(file)
        w.writerow(['table_and_selection','method','n_eligible','n_observed','n_common','available_mean_A','common_mean_A','common_median_A'])
        for g,stats in result['cabs']['groups'].items():
            for m,v in stats['methods'].items():
                w.writerow([g,m,stats['n_eligible'],v['n_observed'],stats['n_common'],v['mean_observed'],v['mean_common'],v['median_common']])
    print('Published tables audited. Model runs: 0.',args.out)


if __name__ == '__main__':
    main()
