"""CPU fixtures for migration and progress logic. These do not certify a real GPU environment."""
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import json
import subprocess
import sys
import tempfile
import unittest

import torch
import runner
import training_support as s
from core_checks import Tiny, check_core

PROJECT = Path(__file__).resolve().parents[1]
OLD = PROJECT/'fixtures/formal_large_candidate_20261127_01'


class AutoDLTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='macbert_autodl_')
        self.root = Path(self.temp.name)
        digest = s.sha(OLD/'bundle_manifest.json')
        manifest = json.loads((OLD/'bundle_manifest.json').read_text('utf-8'))
        s.write_json(self.root/'source_manifests.json', {digest: manifest})
        self.patch = patch.object(runner, 'ROOT', self.root)
        self.patch.start()
        self.origin = dict(recipe=manifest['recipe'], manifest_sha256=digest, versions={'gpu': 'T4 fixture'})
        self.target = dict(platform='autodl', recipe=s.RECIPE, manifest_sha256='fixture_autodl', versions={'gpu': '4090 fixture'})

    def tearDown(self):
        self.patch.stop()
        self.temp.cleanup()

    def test_recipe_is_500_and_source_training_contract_locked(self):
        self.assertEqual(s.RECIPE['save_every'], 500)
        self.assertEqual(runner.authorize_source(self.origin, self.target), 'explicit_colab_to_autodl_migration')
        self.assertEqual(runner.authorize_source(self.target, self.target), 'same_autodl_environment')
        for altered in [dict(self.origin, manifest_sha256='unknown'),
                        dict(self.origin, recipe=dict(self.origin['recipe'], lr=1e-5)),
                        dict(self.target, versions={'gpu': 'other new AutoDL environment'})]:
            with self.assertRaises(ValueError):
                runner.authorize_source(altered, self.target)

    def test_restore_old_process_then_save1000_and_restore_has_identical_state(self):
        torch.set_num_threads(1)
        source = self.root/'source'
        code = r'''
from pathlib import Path
import random,sys,torch
old=Path(sys.argv[1]); run=Path(sys.argv[2]); sys.path.insert(0,str(old))
import formal_large as s
from formal_checks import Tiny
from student_step import train_one_update
torch.set_num_threads(1); random.seed(123); torch.manual_seed(123)
m=Tiny(); o,sch=s.optimizer_schedule(m)
identity=dict(recipe=s.RECIPE,manifest_sha256=s.sha(old/'bundle_manifest.json'),versions={'gpu':'T4 fixture'})
run.mkdir(); p=dict(epoch=0,next_group=0,global_step=0,samples=0,best=None,history=[])
for step in range(1,1003):
    b=dict(input_ids=torch.randn(2,3),labels=torch.tensor([step%2,1]))
    train_one_update(m,[b,b],o); sch.step(); p.update(next_group=step,global_step=step,samples=step*64)
    if step==500:s.save_checkpoint(run,m,o,sch,p,identity)
torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),scheduler=sch.state_dict(),progress=p,rng=s.rng_state(),next=torch.randn(2,3)),run/'reference.pt')
'''
        script = self.root/'old_worker.py'
        script.write_text(code, 'utf-8')
        subprocess.run([sys.executable, str(script), str(OLD), str(source)], check=True)
        old_path = s.latest_folder(source)
        original_hash = s.sha(old_path/'state.pt')
        run = self.root/'run'
        runner.import_colab(source, run)
        checkpoint = s.latest_folder(run)
        self.assertEqual(s.sha(checkpoint/'state.pt'), original_hash)
        model = Tiny()
        optimizer, scheduler = s.optimizer_schedule(model)
        progress, origin = runner.restore(checkpoint, model, optimizer, scheduler, self.target)
        self.assertEqual(progress['global_step'], 500)
        sys.path.insert(0, str(PROJECT))
        from student_step import train_one_update
        for step in range(501, 1003):
            batch = dict(input_ids=torch.randn(2,3), labels=torch.tensor([step%2,1]))
            train_one_update(model, [batch,batch], optimizer)
            scheduler.step()
            progress.update(next_group=step, global_step=step, samples=step*64)
            if step == 1000:
                s.save_checkpoint(run, model, optimizer, scheduler, progress, self.target)
                model = Tiny()
                optimizer, scheduler = s.optimizer_schedule(model)
                progress, _ = runner.restore(s.latest_folder(run), model, optimizer, scheduler, self.target)
        actual = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                      progress=progress, rng=s.rng_state(), next=torch.randn(2,3))
        expected = torch.load(source/'reference.pt', weights_only=False)
        runner.tree_equal(expected, actual)
        self.assertEqual(s.sha(old_path/'state.pt'), original_hash)
        latest_before = read_pointer = (run/'latest.json').read_bytes()
        runner.import_colab(source, run)
        self.assertEqual((run/'latest.json').read_bytes(), latest_before)
        (s.latest_folder(run)/'state.pt').write_bytes(b'corrupt')
        with self.assertRaises(ValueError):
            runner.load_payload(s.latest_folder(run))

    def test_boundary_checkpoint_evaluates_without_retraining_and_preserves_best(self):
        run = self.root/'run'
        run.mkdir()
        model = Tiny()
        optimizer, scheduler = s.optimizer_schedule(model)
        progress = dict(epoch=0,next_group=3731,global_step=3731,samples=238766,best=None,history=[])
        sys.path.insert(0, str(PROJECT))
        with patch.object(s, 'read_rows', return_value=[(1,'a','b',0)]), \
             patch.object(s, 'export_epoch', return_value={'accuracy':0.75,'macro_f1':0.7,'rows':8802}), \
             patch('student_step.train_one_update', side_effect=AssertionError('must not retrain')):
            count = runner.update_loop(run, model, None, optimizer, scheduler, progress, self.target, until_epoch=1)
        self.assertEqual(count, 0)
        self.assertEqual(progress['epoch'], 1)
        self.assertEqual(progress['global_step'], 3731)
        self.assertEqual(progress['best']['epoch'], 1)
        runner.validate_progress(progress)

    def test_progress_and_serialization_core_checks(self):
        p = dict(epoch=0,next_group=500,global_step=500,samples=32000,best=None,history=[])
        runner.validate_progress(p)
        with self.assertRaises(ValueError):
            runner.validate_progress(dict(p, samples=1))
        s.write_json(self.root/'loading.json', {'missing_keys': {'classifier.bias','classifier.weight'}})
        self.assertEqual(json.loads((self.root/'loading.json').read_text())['missing_keys'], ['classifier.bias','classifier.weight'])
        sys.path.insert(0, str(PROJECT))
        from student_step import train_one_update
        self.assertEqual(check_core(train_one_update)['status'], 'CORE_CLIP_OK')


if __name__ == '__main__':
    unittest.main(verbosity=2)
