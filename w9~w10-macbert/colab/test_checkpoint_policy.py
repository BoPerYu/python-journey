"""Save interval boundaries and a fresh-process migration from the actual old runner."""
from copy import deepcopy
from pathlib import Path
import json
import random
import subprocess
import sys
import tempfile
import unittest

import torch
from formal_checks import Tiny, assert_equal
from formal_large import (RECIPE, LEGACY_500_MANIFEST_SHA256, PREVIOUS_200_MANIFEST_SHA256,
                          check_resume_identity, check_drive_quota,
                          should_checkpoint, optimizer_schedule, latest_folder,
                          load_checkpoint, save_checkpoint, rng_state)

ROOT = Path(__file__).resolve().parents[1]
OLD_BUNDLE = ROOT/'fixtures/formal_large_candidate_20261127_01'
PREVIOUS_BUNDLE = ROOT/'fixtures/formal_large_save200_20261128_01'


class CheckpointPolicyTests(unittest.TestCase):
    def identities(self, interval=500):
        target = dict(recipe=deepcopy(RECIPE), manifest_sha256='new_verified_fixture',
                      versions={'fixture': 'CPU; no GPU acceptance claimed'})
        digest = LEGACY_500_MANIFEST_SHA256 if interval == 500 else PREVIOUS_200_MANIFEST_SHA256
        source = dict(target, recipe=dict(RECIPE, save_every=interval), manifest_sha256=digest)
        return source, target

    def test_200_boundaries_and_explicit_stops(self):
        self.assertEqual(RECIPE['save_every'], 200)
        for step in [1, 199, 201, 399, 499, 500, 599, 3731]:
            self.assertFalse(should_checkpoint(step), step)
        for step in [200, 400, 600, 800, 1000, 3600]:
            self.assertTrue(should_checkpoint(step), step)
        self.assertTrue(should_checkpoint(3731, epoch_end=True))
        self.assertTrue(should_checkpoint(2, stop=True))
        self.assertTrue(should_checkpoint(3, stop=True))
        self.assertFalse(should_checkpoint(0))

    def test_known_legacy_identity_and_its_gpu_proof_accepted(self):
        source, target = self.identities()
        self.assertTrue(check_resume_identity(source, target))
        proof = dict(status='GPU_RESUME_OK', identity=source)
        self.assertTrue(check_resume_identity(proof['identity'], target))
        self.assertFalse(check_resume_identity(target, target))
        previous, target = self.identities(200)
        self.assertTrue(check_resume_identity(previous, target))

    def test_manual_account_quota_not_mounted_disk_usage(self):
        from unittest.mock import patch
        with patch('shutil.disk_usage', side_effect=AssertionError('Drive FUSE value must not be used')):
            self.assertEqual(check_drive_quota(13, resume=True), 5)
            self.assertEqual(check_drive_quota(5, resume=True), 5)
            self.assertEqual(check_drive_quota(13, resume=False), 12)
            for bad in [None, 4.9, -1, float('nan'), float('inf')]:
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    check_drive_quota(bad, resume=True)
            with self.assertRaises(ValueError):
                check_drive_quota(11.9, resume=False)

    def test_other_recipe_or_environment_or_source_changes_rejected(self):
        source, target = self.identities()
        variants = []
        for key, value in [('seed', 43), ('lr', 1e-5), ('micro', 4), ('save_every', 100)]:
            altered = deepcopy(source)
            altered['recipe'][key] = value
            variants.append(altered)
        changed = deepcopy(source)
        changed['versions']['gpu'] = 'other'
        variants.append(changed)
        variants.append(dict(source, manifest_sha256='unknown_source'))
        for altered in variants:
            with self.subTest(altered=altered), self.assertRaises(ValueError):
                check_resume_identity(altered, target)

    def test_old500_fresh_process_then200_resume_preserves_all_training_state(self):
        self.verify_migration(OLD_BUNDLE, 500)

    def test_previous200_fresh_process_quota_change_preserves_all_training_state(self):
        self.verify_migration(PREVIOUS_BUNDLE, 600)

    def verify_migration(self, old_bundle, save_step):
        source, target = self.identities(500 if save_step == 500 else 200)
        torch.set_num_threads(1)
        # Exercise the immutable old package, not a current runner pretending to be old.
        worker = r'''
from pathlib import Path
import json,random,sys,torch
old=Path(sys.argv[1]); out=Path(sys.argv[2]); sys.path.insert(0,str(old))
import formal_large as old_runner
from formal_checks import Tiny
from student_step import train_one_update
torch.set_num_threads(1); random.seed(123); torch.manual_seed(123)
model=Tiny(); opt,sched=old_runner.optimizer_schedule(model)
identity=dict(recipe=old_runner.RECIPE,manifest_sha256=old_runner.sha(old/'bundle_manifest.json'),versions={'fixture':'CPU; no GPU acceptance claimed'})
out.mkdir(); progress=dict(epoch=0,next_group=0,global_step=0,samples=0)
for step in range(1,603):
    batch=dict(input_ids=torch.randn(2,3),labels=torch.tensor([step%2,1]))
    train_one_update(model,[batch,batch],opt); sched.step()
    progress.update(next_group=step,global_step=step,samples=step*64)
    if step==int(sys.argv[3]): old_runner.save_checkpoint(out,model,opt,sched,progress,identity)
torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),progress=progress,rng=old_runner.rng_state(),next_tensor=torch.randn(2,3)),out/'reference602.pt')
'''
        with tempfile.TemporaryDirectory(prefix='macbert_save200_') as tmp:
            tmp = Path(tmp)
            script = tmp/'legacy_worker.py'
            script.write_text(worker, encoding='utf-8')
            run = tmp/'run'
            subprocess.run([sys.executable, str(script), str(old_bundle), str(run), str(save_step)], check=True)
            reference = torch.load(run/'reference602.pt', weights_only=False)
            checkpoint = latest_folder(run)
            raw = torch.load(checkpoint/'state.pt', weights_only=False)
            assert_equal(raw['identity'], source)
            model = Tiny()
            opt, sched = optimizer_schedule(model)
            progress, loaded_identity = load_checkpoint(checkpoint, model, opt, sched, target, return_source_identity=True)
            assert_equal(loaded_identity, source)
            assert_equal(raw['model'], model.state_dict())
            assert_equal(raw['optimizer'], opt.state_dict())
            self.assertEqual(progress['global_step'], save_step)
            self.assertEqual(sched.last_epoch, save_step)
            sys.path.insert(0, str(ROOT))
            from student_step import train_one_update
            saved = []
            for step in range(save_step+1, 603):
                batch = dict(input_ids=torch.randn(2, 3), labels=torch.tensor([step % 2, 1]))
                train_one_update(model, [batch, batch], opt)
                sched.step()
                progress.update(next_group=step, global_step=step, samples=step*64)
                if should_checkpoint(step):
                    save_checkpoint(run, model, opt, sched, progress, target)
                    saved.append(step)
                    model = Tiny()
                    opt, sched = optimizer_schedule(model)
                    progress = load_checkpoint(latest_folder(run), model, opt, sched, target)
            actual = dict(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                          progress=progress, rng=rng_state(), next_tensor=torch.randn(2, 3))
            assert_equal(reference, actual)
            self.assertEqual(saved, [600] if save_step == 500 else [])
            self.assertEqual(sched.last_epoch, 602)
            if saved:
                self.assertEqual(torch.load(latest_folder(run)/'state.pt', weights_only=False)['identity'], target)
            print(f'LEGACY{save_step}_TO_CURRENT_FRESH_PROCESS_OK model/Adam/LR/RNG/progress/next_input bitwise equal')


if __name__ == '__main__':
    unittest.main(verbosity=2)
