"""Diagnostic archive adapters with lyt1 numerical semantics, not legacy v1."""
from hashlib import sha256
from io import BytesIO
from statistics import mean

from evaluation.src.validators.assets import LOCK, inventory, inventory_snapshot, local_bytes
from evaluation.src.metrics.diagnostic_metrics import check, compare_errors, nonnegative, paired_difference


def _number(x):
    if x in ('-', 'no contacts predicted'):
        return None
    return nonnegative(float(str(x).replace(',', '.')), 'reported error')


def _grid(doc, index):
    return [[' '.join(c.text.split()) for c in row.cells] for row in doc.tables[index - 1].rows]


def _keyed(rows, n):
    table = {r[0].rstrip('*').upper(): r for r in rows}
    check(len(table) == len(rows) == n and all(len(k) == 4 for k in table),
          'unexpected or duplicate publication case IDs')
    return table


def _series(rows, metric, selection, pair=None):
    names = list(rows[0])
    stats = compare_errors(rows, names)
    stats.update(metric=metric, unit='angstrom', selection=selection)
    if pair:
        stats['paired'] = paired_difference(rows, *pair)
    return stats


def cabs_columns(doc):
    # Adapted from the local 2026-12 offline audit. S11/12 contain two PRIME
    # columns per method: only the first (full structure) belongs here.
    indices = {11: (2, 6, 10, 14, 16), 12: (2, 6, 10, 14, 18, 20), 13: tuple(range(2, 11))}
    aliases = {'Alpha Fold': 'AlphaFold', 'ESM Fold': 'ESMFold', 'AfCyc Design': 'AfCycDesign',
               'PEPFOLD2': 'PEP-FOLD 2', 'CABS-flex + RX': 'CABS-flex contacts'}
    raw, scores = {}, {}
    for idx, cols in indices.items():
        grid = _grid(doc, idx)
        check(grid[-1][0] == 'AVG', 'CABS footer missing')
        if idx != 13:
            check(all(grid[1][i] == 'PRIME' for i in cols), 'unexpected CABS columns')
        names = [aliases.get(grid[0][i], grid[0][i]) for i in cols]
        check(len(names) == len(set(names)), 'duplicate CABS method')
        raw[idx] = _keyed(grid[1 if idx == 13 else 2:-1], {11: 34, 12: 28, 13: 21}[idx])
        scores[idx] = {k: {m: _number(r[i]) for m, i in zip(names, cols)} for k, r in raw[idx].items()}
    flag = {k for k, r in raw[12].items() if r[0].endswith('*')}
    alt = {k: r[1].upper() for k, r in raw[13].items() if r[1] != '-'}
    return scores, flag, alt, _number(grid[-1][-1])


def _cabs(doc, series, notes):
    scores, flag, alt, footer = cabs_columns(doc)
    a, b, c = (scores[i] for i in (11, 12, 13))
    five = list(next(iter(a.values())))
    check(not a.keys() & b.keys() and c.keys() <= b.keys(), 'CABS subset drift')
    check(all(c[k][m] == b[k][m] for k in c for m in five), 'shared CABS scores changed')
    for name, table, excluded in [('S11', a, set()), ('S12', b, set()), ('S12_unflagged', b, flag)]:
        rows = [{m: row[m] for m in five} for k, row in table.items() if k not in excluded]
        series['cabs.' + name] = _series(rows, 'backbone_rmsd', 'PRIME', ('APPTEST', 'AlphaFold'))
    series['cabs.S12_six'] = _series(list(b.values()), 'backbone_rmsd', 'PRIME_no_imputation')
    for name, excluded in [('all', set()), ('same_reference', set(alt)), ('filtered', set(alt) | flag)]:
        series['cabs.S13_' + name] = _series([r for k, r in c.items() if k not in excluded],
                                              'published_full_structure_rmsd', 'mixed_PRIME')
    rx = 'CABS-flex contacts'
    notes['cabs'] = {
        'S12_APPTEST_training_flags': len(flag), 'S13_subset_of_S12': len(c),
        'S13_alternative_reference': len(alt), 'S13_APPTEST_training_flags': len(flag & c.keys()),
        'S12_contacts_with_author_fallback': mean(r[rx] if r[rx] is not None else r['CABS-flex de novo']
                                                  for r in b.values()),
        'S13_MODPEP_footer': footer,
        'S13_MODPEP_mean_decimal_comma_normalized': mean(r['MODPEP2.0'] for r in c.values())}
    # Crosswalk is used only to flag reused published numbers, not to equate structures.
    return set(a) | set(b), {alt.get(k, k): r[rx] for k, r in c.items()}


def tao_measurements(book, name, n):
    header, *rows = book['Table ' + name].iter_rows(min_row=3, values_only=True)
    check(header[5] == 'Cutoff' and len(rows) == len({r[1:3] for r in rows}) == n,
          'Tao input mismatch')
    check(len(set(header[6:])) == 6 and all(x.startswith('Top') for x in header[6:]),
          'Tao budget labels changed')
    cutoffs = [_number(row[5]) for row in rows]
    measurements = [{key: _number(row[i]) for i, key in enumerate(header[6:], 6)} for row in rows]
    return measurements, cutoffs, {str(r[1]).upper() for r in rows}


def _tao(book, series, notes, previous):
    for name, n in [('S3', 193), ('S4', 9)]:
        measurements, cutoffs, accessions = tao_measurements(book, name, n)
        stats = _series(measurements, 'ca_rmsd', 'retrospective_best_of_K')
        for key, item in stats['methods'].items():
            hits = sum(row[key] <= cut for row, cut in zip(measurements, cutoffs))
            item.update(n_within=hits, within_fraction=hits / n)
        # Each column is a budget of the same method, never a distinct model.
        stats['axis'] = 'MODPEP2.0_budget'
        series['tao.' + name] = stats
        notes['tao.' + name] = {'shared_accessions_with_cabs': len(accessions & previous)}


def highfold_columns(doc24):
    """Read the two published numerical columns in their confidence order."""
    tables = {}
    for name, index in [('HighFold', 2), ('AfCycDesign', 4)]:
        grid = _grid(doc24, index)
        check(grid[1][1:] == ['Rank1', 'Rank2', 'Rank3', 'Rank4', 'Rank5', 'Average'],
              'expected confidence order, not minimum error')
        tables[name] = {k: list(map(_number, r[1:6])) for k, r in _keyed(grid[2:], 63).items()}
    cohort = tables['HighFold'].keys()
    check(cohort == tables['AfCycDesign'].keys(), '2024 cohort mismatch')
    return tables


def highfold_errors(tables):
    """The two *historical* error summaries, keyed only for pairing inside the reader."""
    return {name: {k: {m: reduce(column[k]) for m, column in tables.items()}
                   for k in tables['HighFold']}
            for name, reduce in [('rank1', lambda v: v[0]), ('oracle5', min)]}


def highfold3_columns(doc25):
    # The Word document includes an extra algorithm table before S1.
    pairs = {}
    for index, method, n in [(5, 'CABS-flex', 21), (6, 'ESMFold', 63), (7, 'HelixFold', 63)]:
        grid = _grid(doc25, index)
        check(grid[0] == ['PDB ID', 'HighFold3', method], 'HighFold3 column drift')
        pairs[method] = {k: (_number(r[1]), _number(r[2])) for k, r in _keyed(grid[1:], n).items()}
    subset, esm, helix = (pairs[m] for m in ('CABS-flex', 'ESMFold', 'HelixFold'))
    check(esm.keys() == helix.keys() and subset.keys() <= esm.keys(), '2025 cohort mismatch')
    check(all(esm[k][0] == values[0] for pair in (subset, helix) for k, values in pair.items()),
          'incompatible HighFold3 columns')
    return {'HighFold3': {k: v[0] for k, v in esm.items()},
            'ESMFold': {k: v[1] for k, v in esm.items()},
            'HelixFold': {k: v[1] for k, v in helix.items()}}, subset


def _highfold(doc24, doc25, series, notes, previous, mapped):
    tables = highfold_columns(doc24)
    cohort = tables['HighFold'].keys()
    for selection, grouped in highfold_errors(tables).items():
        rows = list(grouped.values())
        series['hf24.' + selection] = _series(rows, 'ca_rmsd', selection, ('HighFold', 'AfCycDesign'))

    columns, subset = highfold3_columns(doc25)
    ids = columns['HighFold3'].keys()
    rows = [{m: values[k] for m, values in columns.items()} for k in ids]
    series['hf25.S5_S6'] = _series(rows, 'ca_rmsd', 'as_reported')
    # S4 labels its metric as C-alpha, but its second column reproduces older
    # contact-assisted full structure scores. No paired winner is computed here.
    series['hf25.S4_diagnostic'] = _series([{'HighFold3': v[0], 'CABS-flex': v[1]}
                                            for v in subset.values()], 'unresolved_rmsd', 'audit_only')
    notes['highfold'] = {
        'same_ids_2024_2025': len(cohort & ids), 'S4_subset_of_S5': len(subset),
        '2024_shared_ids_with_cabs': len(cohort & previous),
        'S4_equal_cabs_contact_values_after_alias_mapping': sum(mapped.get(k) == v[1] for k, v in subset.items()),
        'S4_metric_compatibility': 'unresolved; exclude from performance comparisons',
        '2024_HighFold_rank1_below_1.5': sum(v[0] < 1.5 for v in tables['HighFold'].values()),
        '2025_HighFold3_S5_below_1.5': sum(v < 1.5 for v in columns['HighFold3'].values())}


def published(root):
    _readers()  # Keep standalone dependency failures ahead of asset I/O.
    # Standalone mode preserves the original unpinned inventory semantics, but
    # reports the digest of the very manifest used to select and verify tables.
    raw = (root / LOCK).read_bytes()
    specs = inventory_snapshot(raw)['tables']
    files = {key: local_bytes(root, 'tables', spec) for key, spec in specs.items()}
    return _published_snapshot(specs, files, sha256(raw).hexdigest())


def _readers():
    try:
        from docx import Document
        from openpyxl import load_workbook
    except ImportError as exc:
        raise ValueError('published requires python-docx and openpyxl (tables extra)') from exc
    return Document, load_workbook


def _published_snapshot(specs, files, manifest_hash):
    """Parse already verified table bytes under the caller's manifest snapshot."""
    Document, load_workbook = _readers()
    files = {key: BytesIO(data) for key, data in files.items()}
    series, notes = {}, {}
    ids, mapped = _cabs(Document(files['cabs']), series, notes)
    _highfold(Document(files['hf24']), Document(files['hf25']), series, notes, ids, mapped)
    book = load_workbook(files['tao'], read_only=True, data_only=True, keep_links=False)
    try:
        _tao(book, series, notes, ids)
    finally:
        book.close()
    hashes = {k: s['sha256'] for k, s in specs.items()}
    hashes['manifest'] = manifest_hash
    return {'schema': 'cycle-result/v1', 'evidence': 'published_numeric_reanalysis',
            'series': series, 'audit': notes, 'inputs': hashes, 'model_runs': 0}
