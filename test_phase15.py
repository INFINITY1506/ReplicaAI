import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep_runner as deep


class DeepJobs(unittest.TestCase):
    def setUp(self):
        self.c=dict(dataset='ylecun/mnist',framework='PyTorch',architecture='CNN',
                    device='GPU required',epochs=2,seed=42,batch=64,lr=.001,
                    optimizer='Adam',size='Pilot',reference=None)

    def test_validation(self):
        for change in [dict(dataset='private/model'),dict(epochs=True),dict(epochs=0),
                       dict(lr=float('nan')),dict(architecture='TextCNN'),dict(script='run'),
                       dict(reference=95),dict(device='unrecognized')]:
            with self.subTest(change=change),self.assertRaises(ValueError):
                deep.validate(dict(self.c,**change))
        for repo,(rev,_,_,_,side) in deep.SOURCES.items():
            self.assertRegex(rev,'^[0-9a-f]{40}$')
            deep.validate(dict(self.c,dataset=repo,architecture='MLP' if side else 'Mean pooling'))

    @patch('subprocess.run')
    def test_remote(self,call):
        for host in ['-oProxy','name with space','host;exit']:
            with self.assertRaises(ValueError):
                deep.remote(host,self.c)
        call.assert_not_called()
        call.return_value=SimpleNamespace(stdout=b'REPLICA_RESULT='+json.dumps({'config':self.c}).encode())
        self.assertEqual(deep.remote('gpu-host',self.c)['config'],self.c)
        self.assertIn('StrictHostKeyChecking=yes',call.call_args.args[0])
        code=call.call_args.kwargs['input']
        compile(code,'remote','exec')
        self.assertNotIn(b'parser=argparse',code)

    def test_training_protocol(self):
        import numpy as np
        seen=[]
        def step(x,y,training):
            seen.append(training)
            return .25,y.copy()
        def prepare(c):
            return [(np.ones((15,1)),np.zeros(15,dtype=int))]*2,{}
        with patch.object(deep,'prepare',prepare),patch.object(deep,'pytorch',return_value=(step,{})):
            result=deep.run(dict(self.c,batch=8,reference=.9))
        self.assertEqual(seen,[True]*4+[False]*2)
        self.assertAlmostEqual(result['difference'],.1)
        self.assertEqual(result['confusion'][0][0],15)
