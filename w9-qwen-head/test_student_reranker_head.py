"""Synthetic acceptance of student core; does not encode Qwen or use real dev outcomes."""
import contextlib
import io
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from student_reranker_head import PairHead, train_one_epoch
import reranker_support as r


class StudentRerankerChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(4)
        torch.manual_seed(29)
        self.w = torch.randn(2,1024)*0.01
        self.x = torch.randn(19,1024)*0.1
        self.y = torch.arange(19,dtype=torch.long)%2

    def test_independent_trainable_copy(self):
        before = self.w.clone()
        head = PairHead(self.w)
        params = list(head.parameters())
        self.assertEqual(len(params),1)
        self.assertEqual(params[0].shape,(2,1024))
        self.assertTrue(params[0].requires_grad)
        self.assertNotEqual(params[0].data_ptr(),self.w.data_ptr())
        torch.testing.assert_close(params[0],before)
        with torch.no_grad():
            params[0].add_(1)
        torch.testing.assert_close(self.w,before)

    def test_forward_is_native_projection_not_softmax(self):
        head = PairHead(self.w)
        for count in (1,8,16,19):
            actual = head(self.x[:count])
            self.assertEqual(actual.shape,(count,2))
            self.assertEqual(actual.dtype,torch.float32)
            torch.testing.assert_close(actual,nn.functional.linear(self.x[:count],self.w))

    def test_epoch_matches_independent_sgd_updates_and_clears_old_gradients(self):
        head = PairHead(self.w)
        reference = nn.Linear(1024,2,bias=False)
        with torch.no_grad():
            reference.weight.copy_(self.w)
        loader = DataLoader(TensorDataset(self.x,self.y),batch_size=8,shuffle=False)
        optimizer = torch.optim.SGD(head.parameters(),lr=0.07)
        for param in head.parameters():
            param.grad = torch.ones_like(param)*100  # Must be cleared before first batch.
        total = 0.0
        for x,y in loader:
            loss = nn.functional.cross_entropy(reference(x),y)
            grad, = torch.autograd.grad(loss,reference.weight)
            total += float(loss.detach())*len(y)
            with torch.no_grad():
                reference.weight.add_(grad,alpha=-0.07)
        actual = train_one_epoch(head,loader,optimizer)
        self.assertIsInstance(actual,float)
        self.assertAlmostEqual(actual,total/19,places=7)
        torch.testing.assert_close(next(head.parameters()),reference.weight)
        self.assertFalse(torch.equal(next(head.parameters()),self.w))

    def test_unequal_batch_mean_and_inputs_unchanged(self):
        head = PairHead(self.w)
        x,y,w = self.x.clone(),self.y.clone(),self.w.clone()
        loader = DataLoader(TensorDataset(self.x,self.y),batch_size=16,shuffle=False)
        expected = float(nn.functional.cross_entropy(head(self.x),self.y).detach())
        loss = train_one_epoch(head,loader,torch.optim.SGD(head.parameters(),lr=0))
        self.assertAlmostEqual(loss,expected,places=6)
        torch.testing.assert_close(self.x,x)
        torch.testing.assert_close(self.y,y)
        torch.testing.assert_close(self.w,w)

    def test_one_sample_and_train_mode(self):
        head = PairHead(self.w)
        head.eval()
        loader = DataLoader(TensorDataset(self.x[:1],self.y[:1]),batch_size=16)
        loss = train_one_epoch(head,loader,torch.optim.AdamW(head.parameters(),lr=1e-4))
        self.assertTrue(head.training)
        self.assertTrue(np.isfinite(loss))

    def test_outer_runner_with_synthetic_700_rows_and_no_dev_updates(self):
        obj,_,manifest = r.candidate()
        rows = obj['train']+obj['dev_diagnostic']
        generator = np.random.default_rng(29)
        x = generator.normal(0,0.1,(700,1024)).astype(np.float32)
        w = self.w.numpy().copy()
        native = x @ w.T
        with tempfile.TemporaryDirectory(prefix='qwen_reranker_synthetic_') as tmp:
            out = Path(tmp)
            for name,value in [('pair_features.npy',x),('native_logits.npy',native),('initial_weight.npy',w)]:
                np.save(out/name,value,allow_pickle=False)
            r.save(out/'preparation.json',{'manifest_sha256':r.sha(manifest)})
            r.save(out/'cache.json',{'status':'FROZEN_JOINT_CACHE_READY',
                   'all_grad_none':True,'all_requires_grad_false':True,
                   'frozen_before':'a'*64,'frozen_after':'a'*64,
                   'preparation_sha256':r.sha(out/'preparation.json'),
                   'rows':[{'pair_id':a['pair_id'],'split':a['split'],'label':a['label']} for a in rows],
                   'cache_hashes':{n:r.sha(out/n) for n in ('pair_features.npy','native_logits.npy','initial_weight.npy')},
                   'environment':{'fixture':'SYNTHETIC_NOT_QWEN_ENCODING'}})
            seen = []
            def checked_epoch(head,batches,optimizer):
                features,labels = batches.dataset.tensors
                self.assertEqual(features.shape,(200,1024))
                torch.testing.assert_close(features,torch.from_numpy(x[:200]))
                self.assertEqual(labels.tolist(),[a['label'] for a in obj['train']])
                seen.append(len(labels))
                return train_one_epoch(head,batches,optimizer)
            with patch('student_reranker_head.train_one_epoch',new=checked_epoch), contextlib.redirect_stdout(io.StringIO()):
                r.fit(out)
            report = r.read(out/'head_run/head_report.json')
            self.assertEqual(seen,[200]*20)
            self.assertEqual(len(report['losses']),20)
            self.assertIn('train_accuracy',report)
            self.assertEqual(len(r.read(out/'head_run/dev_predictions.json')),500)
            self.assertFalse(report['test_opened'])
            with self.assertRaisesRegex(ValueError,'output exists'):
                r.fit(out)


if __name__ == '__main__':
    unittest.main()
