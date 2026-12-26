"""Bounded fixed-column PDB reader (first MODEL, blank/A alternate locations).

Only coordinates actually present in ATOM/HETATM are returned. Altloc blank is
preferred over A for an atom; other conformers are excluded. No bonds, cyclic
closures, stereochemical labels, or missing atoms are invented. Explicit
CONECT/LINK/SSBOND records and TER boundaries are retained, not inferred from
distances. Unresolvable links affecting selected chains fail closed.
"""
from __future__ import annotations
from collections import Counter
import hashlib
import math
from .records import (AtomRecord, CovalentConnection, DataValidationError, IndexEntry,
                      ParsedChain, ParsedComplex, ResidueIdentity)


def _connections(records, atoms, raw_serials, raw_names, selected_chains):
    """Resolve first-model/global records only against actually selected atoms.

    Repeated CONECT targets on one line explicitly encode order 2/3. A single
    occurrence leaves order unknown, not necessarily single. Conflicting
    explicit orders fail; reciprocal/repeated lines are not added together.
    Distinct sources for the same undirected pair are retained as evidence.
    """
    serials = {}
    names = {}
    for atom in atoms:
        if atom.serial in serials:
            raise DataValidationError(f'duplicate selected atom serial: {atom.serial}')
        serials[atom.serial] = atom
        r = atom.residue
        names[(r.chain, r.number, r.insertion_code, r.name, atom.name)] = atom
    connections = {}

    def add(first, second, record, lineno, order=None):
        if first == second:
            raise DataValidationError(f'self connection in {record} at line {lineno}')
        first, second = sorted((first, second))
        key = (first, second, record)
        previous = connections.get(key)
        if previous is not None:
            if previous.order is not None and order is not None and previous.order != order:
                raise DataValidationError(f'conflicting CONECT bond order at line {lineno}')
            if order is None:
                order = previous.order
        connections[key] = CovalentConnection(first, second, record, order)

    def resolve_serial(serial, lineno):
        rows = raw_serials.get(serial, ())
        if not rows:
            raise DataValidationError(f'dangling CONECT serial {serial} at line {lineno}')
        if len(rows) != 1:
            raise DataValidationError(f'ambiguous CONECT serial {serial} at line {lineno}')
        if rows[0] not in selected_chains:
            raise DataValidationError(f'unsupported external link in CONECT at line {lineno}')
        if serial not in serials:
            raise DataValidationError(f'CONECT endpoint has unselected altloc at line {lineno}')
        return serial

    def resolve_name(endpoint, record, lineno):
        chain, number, insertion, residue, name, altloc = endpoint
        key = (chain, number, insertion, residue, name)
        atom = names.get(key)
        if atom is None:
            raise DataValidationError(f'dangling {record} endpoint {key} at line {lineno}')
        # LINK has an optional conformer selector; SSBOND has none. Do not
        # silently reinterpret an unspecified or discarded alternate endpoint.
        if altloc:
            if atom.altloc != altloc:
                raise DataValidationError(f'{record} endpoint has unselected altloc at line {lineno}')
        elif len(raw_names.get(key, ())) != 1:
            raise DataValidationError(f'ambiguous {record} altloc endpoint at line {lineno}')
        return atom.serial

    for record, line, lineno in records:
        if record == 'CONECT':
            try:
                first = int(line[6:11])
                # Only four covalent-target fields; legacy columns after 31
                # describe hydrogen/salt bridges, not covalent bonds.
                targets = [int(line[i:i + 5]) for i in range(11, 31, 5)
                           if line[i:i + 5].strip()]
            except ValueError as exc:
                raise DataValidationError(f'invalid CONECT serial at line {lineno}') from exc
            for second, count in Counter(targets).items():
                endpoints = (raw_serials.get(first, ()), raw_serials.get(second, ()))
                if all(rows and not any(c in selected_chains for c in rows) for rows in endpoints):
                    continue
                if count > 3:
                    raise DataValidationError(f'unsupported CONECT bond order {count} at line {lineno}')
                add(resolve_serial(first, lineno), resolve_serial(second, lineno), record, lineno,
                    count if count > 1 else None)
            continue
        if record == 'LINK':
            chain_fields, minimum = (line[21:22], line[51:52]), 57
        else:  # SSBOND
            chain_fields, minimum = (line[15:16], line[29:30]), 36
        if all(c and c not in selected_chains for c in chain_fields):
            continue
        if len(line) < minimum:
            raise DataValidationError(f'truncated {record} at line {lineno}')
        if any(c not in selected_chains for c in chain_fields):
            raise DataValidationError(f'unsupported external link in {record} at line {lineno}')
        if any(line[a:b].strip() not in ('', '1555') for a, b in ((59, 65), (66, 72))):
            raise DataValidationError(f'unsupported symmetry in {record} at line {lineno}')
        try:
            if record == 'LINK':
                endpoints = [(line[o + 21], int(line[o + 22:o + 26]), line[o + 26].strip(),
                              line[o + 17:o + 20].strip(), line[o + 12:o + 16].strip(),
                              line[o + 16].strip()) for o in (0, 30)]
            else:
                endpoints = [(line[o + 15], int(line[o + 17:o + 21]), line[o + 21].strip(),
                              line[o + 11:o + 14].strip(), 'SG', '') for o in (0, 14)]
        except ValueError as exc:
            raise DataValidationError(f'invalid {record} residue number at line {lineno}') from exc
        add(*(resolve_name(endpoint, record, lineno) for endpoint in endpoints), record, lineno)
    return tuple(connections.values())


def parse_pdb(data: bytes, entry: IndexEntry, *, source: str, split: str,
              archive_member: str = '', source_md5: str = '',
              max_bytes: int = 32 * 1024 * 1024, max_atoms: int = 300000) -> ParsedComplex:
    if len(data) > max_bytes:
        raise DataValidationError('PDB exceeds max_bytes')
    if entry.receptor_chain == entry.peptide_chain or any(len(c) != 1 for c in
            (entry.receptor_chain, entry.peptide_chain)):
        raise DataValidationError('explicit distinct single-character chains required')
    try:
        text = data.decode('ascii')
    except UnicodeDecodeError as exc:
        raise DataValidationError('PDB must be ASCII fixed-column text') from exc
    chains = {entry.receptor_chain: {}, entry.peptide_chain: {}}
    breaks = {chain: [] for chain in chains}
    segments = {chain: 0 for chain in chains}
    location_segments = {chain: {} for chain in chains}
    last_selected = {chain: None for chain in chains}
    last_atom_chain = None
    connection_records = []
    raw_serials = {}
    raw_names = {}
    model = 1
    model_seen = False
    model_closed = False
    in_model = False
    first_model = False
    atom_lines = 0
    before_model_atoms = False
    all_chains = set()
    for lineno, line in enumerate(text.splitlines(), 1):
        if len(line) > 1024:
            raise DataValidationError(f'PDB line {lineno} exceeds 1024 columns')
        record = line[:6].strip()
        if record == 'MODEL':
            in_model = True
            first_model = not model_seen
            if model_seen:
                model_closed = True
                continue
            if before_model_atoms:
                raise DataValidationError('mixed implicit/explicit PDB models')
            model_seen = True
            try:
                model = int(line[10:14].strip())
            except ValueError as exc:
                raise DataValidationError('invalid MODEL number') from exc
            continue
        if record == 'ENDMDL':
            if not model_seen:
                raise DataValidationError('ENDMDL without MODEL')
            model_closed = True
            in_model = False
            continue
        if record in ('CONECT', 'LINK', 'SSBOND'):
            if not in_model or first_model:
                connection_records.append((record, line, lineno))
            continue
        if record == 'TER' and not model_closed:
            chain = line[21:22].strip() or last_atom_chain
            if chain in chains:
                residue = last_selected[chain]
                if residue is not None:
                    breaks[chain].append(residue)
                segments[chain] += 1
                last_selected[chain] = None
            continue
        if record not in ('ATOM', 'HETATM') or model_closed:
            continue
        if not model_seen:
            before_model_atoms = True
        atom_lines += 1
        if atom_lines > max_atoms:
            raise DataValidationError('PDB exceeds max_atoms')
        if len(line) < 54:
            raise DataValidationError(f'truncated atom at PDB line {lineno}')
        try:
            serial = int(line[6:11])
            number = int(line[22:26])
            xyz = tuple(float(line[a:b]) for a, b in ((30, 38), (38, 46), (46, 54)))
            occ_text = line[54:60].strip()
            occupancy = float(occ_text) if occ_text else None
        except ValueError as exc:
            raise DataValidationError(f'invalid numeric field at PDB line {lineno}') from exc
        if not all(math.isfinite(x) for x in xyz) or (occupancy is not None and
                (not math.isfinite(occupancy) or occupancy < 0 or occupancy > 1)):
            raise DataValidationError(f'nonfinite coordinates or invalid occupancy at line {lineno}')
        chain = line[21]
        last_atom_chain = chain
        all_chains.add(chain)
        raw_serials.setdefault(serial, []).append(chain)
        if chain not in chains:
            continue
        atom_name = line[12:16].strip()
        resname = line[17:20].strip()
        if not atom_name or not resname:
            raise DataValidationError(f'missing atom/residue name at line {lineno}')
        altloc = line[16].strip()
        insertion = line[26].strip()
        location = (number, insertion)
        previous_segment = location_segments[chain].setdefault(location, segments[chain])
        if previous_segment != segments[chain]:
            raise DataValidationError(f'repeated residue location across TER in chain {chain!r} at line {lineno}')
        raw_names.setdefault((chain, number, insertion, resname, atom_name), []).append(altloc)
        if altloc not in ('', 'A'):
            continue
        element = line[76:78].strip().upper() if len(line) >= 78 else ''
        inferred = not element
        if inferred:
            field = line[12:16]
            letters = ''.join(c for c in field if c.isalpha()).upper()
            element = letters[:1] if field[0].isspace() or field[0].isdigit() else letters[:2]
        if not element or not element.isalpha() or len(element) > 2:
            raise DataValidationError(f'invalid element at line {lineno}')
        residue = ResidueIdentity(chain, number, line[26].strip(), resname, record)
        last_selected[chain] = residue
        atom = AtomRecord(serial, atom_name, element, inferred, residue, xyz, altloc, occupancy)
        key = (residue, atom_name)
        previous = chains[chain].get(key)
        if previous is not None:
            if previous.altloc == altloc:
                raise DataValidationError(f'duplicate atom identity at line {lineno}: {key}')
            if previous.altloc == '':
                continue
        chains[chain][key] = atom
    def finish(chain):
        if chain not in all_chains:
            raise DataValidationError(f'configured chain {chain!r} absent from first model')
        atoms = tuple(chains[chain].values())
        if not atoms:
            raise DataValidationError(f'no selected atoms for chain {chain!r} (blank/A altloc policy)')
        residues = tuple(dict.fromkeys(a.residue for a in atoms))
        positions = {r: i for i, r in enumerate(residues)}
        # One residue location cannot ambiguously have multiple chemical identities.
        locations = [(r.number, r.insertion_code) for r in residues]
        if len(set(locations)) != len(locations):
            raise DataValidationError(f'ambiguous residue identity in chain {chain!r}')
        return ParsedChain(chain, atoms, residues, tuple(positions[a.residue] for a in atoms),
                           tuple(breaks[chain]))
    receptor, peptide = finish(entry.receptor_chain), finish(entry.peptide_chain)
    connections = _connections(connection_records, receptor.atoms + peptide.atoms,
                               raw_serials, raw_names, chains)
    return ParsedComplex(entry.sample_id, source, split, archive_member,
                         receptor, peptide, entry.nonstandard, model, source_md5,
                         hashlib.sha256(data).hexdigest(), connections=connections)
