"""Prepare bounded de novo joint data; default is audit, never training."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',nargs='?',choices=('audit','build'),default='audit')
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--ccd-library',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--trust-local-inputs',action='store_true')
    p.add_argument('--export-test-targets',action='store_true',help='audit only: export target-only heldout artifacts without choosing model length bounds')
    p.add_argument('--min-residues',type=int)
    p.add_argument('--max-residues',type=int)
    p.add_argument('--max-records',type=int,default=20)
    p.add_argument('--max-total-bytes',type=int,default=5_000_000)
    p.add_argument('--max-file-bytes',type=int,default=5_000_000)
    p.add_argument('--max-atoms',type=int,default=100000)
    p.add_argument('--wall-seconds',type=int,default=120)
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    from cyclopeptide.data.joint_dataset import safe_path,read_bounded,prepare_dataset
    from cyclopeptide.data.chemical_bridge import load_reference_library,REFERENCE_CODES
    if not args.trust_local_inputs:raise ValueError('--trust-local-inputs is required; immutable trusted local trees only')
    directory=safe_path(args.ccd_library)
    read_bounded(directory/'verification-manifest.json',2_000_000)
    for code in REFERENCE_CODES:
        p=directory/(code+'.cif')
        if p.exists() or p.is_symlink():read_bounded(p,2_000_000)
    library=load_reference_library(directory)
    receipt=prepare_dataset(args.manifest,library,args.output_dir,mode=args.mode,
        min_residues=args.min_residues,max_residues=args.max_residues,trust_local_inputs=True,
        max_records=args.max_records,max_total_bytes=args.max_total_bytes,max_file_bytes=args.max_file_bytes,
        max_atoms=args.max_atoms,wall_seconds=args.wall_seconds,export_test_targets=args.export_test_targets)
    print(json.dumps(receipt,ensure_ascii=False,allow_nan=False))
    return 0


def entrypoint(argv=None):
    try:return main(argv)
    except (ValueError,TypeError,OSError,RuntimeError,ImportError,KeyError) as e:
        print(json.dumps(dict(status='failed',error_type=type(e).__name__,error=str(e))),file=sys.stderr)
        return 2


if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    raise SystemExit(entrypoint())
