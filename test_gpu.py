import unittest
from unittest.mock import patch
from app import app
from gpu import validate

class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.cfg=dict(dataset='MNIST',arch='CNN',optimizer='Adam',lr='0.001',seed='42',batch='128',epochs='5')
        self.client=app.test_client()

    def test_settings(self):
        self.assertEqual(validate(self.cfg)['lr'],.001)
        for invalid in (dict(dataset='url'),dict(arch='draft.py'),dict(optimizer='unknown'),dict(epochs=51),dict(seed=-1),dict(batch=0),dict(lr='nan'),dict(code='pass')):
            with self.assertRaises(ValueError):
                validate(dict(self.cfg,**invalid))

    def test_access(self):
        self.assertEqual(self.client.post('/gpu/start',json=self.cfg).status_code,403)
        self.assertEqual(self.client.get('/gpu/invalid/download').status_code,404)
        with patch('gpu.active','some-run'):
            response=self.client.post('/gpu/start',json=self.cfg,headers={'X-Replica':'1'})
            self.assertEqual(response.status_code,409)

    def test_shapes(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Install PyTorch to test model shapes')
        from train_gpu import network
        for size in [8,28]:
            for arch in ['CNN','MLP']:
                model=network(torch.nn,arch,size)
                self.assertEqual(list(model(torch.zeros(2,1,size,size)).shape),[2,10])
