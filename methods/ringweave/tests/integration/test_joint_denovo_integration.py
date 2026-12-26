"""Optional full builder -> admission -> model preflight; SYNTHETIC data only.

The real CCD templates do not make the constructed coordinates experimental.
No SGD, trained checkpoint, scientific length range or binding claim is made.
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from unit import test_joint_sources as fixture
from ringweave.data.chemical_bridge import load_reference_library
from ringweave.data.joint_dataset import prepare_dataset


class BuilderTrainerIntegration(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('JOINT_TEST_CCD_LIBRARY'), 'requires trusted local CCD test library')
    def test_synthetic_sources_to_real_zero_update_model_preflight(self):
        ccd=Path(os.environ['JOINT_TEST_CCD_LIBRARY']).resolve()
        library=load_reference_library(ccd)
        with tempfile.TemporaryDirectory(prefix='joint-denovo-e2e-') as directory:
            root=Path(directory);rows=[]
            # Actual catalog-generated fixture atoms, never real structures.
            with patch.object(fixture,'synthetic_library',return_value=library):
                raws=[fixture.cif_fixture(),fixture.cif_fixture(receptor_codes=('CYS','ARG'),ligand_shift=10.)]
            for index,(raw,split) in enumerate(zip(raws,('train','val'))):
                p=root/f'synthetic-{index}.cif';p.write_bytes(raw)
                r=fixture.source_row(raw,split=split)
                r.update(source_id=f'synthetic-{index}',parent_id=f'synthetic-parent-{index}',homology_group=f'synthetic-group-{index}')
                r['source'].update(path=p.name,origin='constructed test fixture, NOT an experimental structure')
                rows.append(r)
            evidence=dict(schema='joint-denovo-homology-evidence-v1',method='SYNTHETIC TEST DECLARATION ONLY',
                parameters={},scope={'independent_biological_evidence':False},
                source_bindings=[dict(source_id=r['source_id'],source_sha256=r['source']['sha256'],group_id=r['homology_group']) for r in rows])
            evidence_raw=json.dumps(evidence).encode();(root/'synthetic-evidence.json').write_bytes(evidence_raw)
            sources=dict(schema='joint-denovo-source-manifest-v1',interface_policy='all-receptor-heavy-atoms',
                heldout_registry=dict(source_datasets=[],parent_ids=[],source_ids=[]),
                homology_evidence=dict(status='provided',method=evidence['method'],provenance='synthetic integration fixture only',
                    summary=dict(evidence_path='synthetic-evidence.json',evidence_sha256=hashlib.sha256(evidence_raw).hexdigest())),records=rows)
            manifest=root/'sources.json';manifest.write_text(json.dumps(sources))
            prepared=root/'prepared'
            receipt=prepare_dataset(manifest,library,prepared,mode='build',min_residues=2,max_residues=4,trust_local_inputs=True)
            self.assertTrue(receipt['training_ready'],receipt['readiness_reasons'])
            output=root/'preflight'
            command=[sys.executable,'-B',str(ROOT/'scripts/train_joint_denovo.py'),'preflight',
                '--data-receipt',str(prepared/'receipt.json'),'--ccd-library',str(ccd),
                '--min-residues','2','--max-residues','4','--noise-scale','5',
                '--max-slot-target-pairs','10000','--output-dir',str(output),'--trust-local-inputs',
                '--hidden','4','--batch-size','1','--threads','1','--device','cpu']
            env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
            completed=subprocess.run(command,capture_output=True,text=True,env=env,timeout=90,cwd=ROOT)
            self.assertEqual(completed.returncode,0,completed.stdout+'\n'+completed.stderr)
            probe=json.loads((output/'preflight.json').read_text())
            self.assertEqual(probe['status'],'passed')
            self.assertEqual(probe['optimizer_steps'],0)
            self.assertFalse(probe['training_started'])
            self.assertTrue(probe['parameters_unchanged'])
            self.assertTrue(probe['finite_gradients'])
            admission=json.loads((output/'denovo-admission.json').read_text())
            self.assertEqual(admission['test_records_opened'],0)
            self.assertFalse(admission['training_requested'])
            self.assertFalse((output/'best.pt').exists())


if __name__=='__main__':unittest.main()
