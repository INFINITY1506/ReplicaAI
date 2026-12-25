import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import llm_runner as llm


class GenerativeJobs(unittest.TestCase):
    def setUp(self):
        self.report=json.loads(Path(__file__).with_name('llm_example.json').read_text())
        self.c=self.report['config']

    def test_validation(self):
        llm.validate(self.c)
        for change in [dict(batch=True),dict(epochs=0),dict(benchmark='private'),
                       dict(lr=float('nan')),dict(model='custom'),dict(rank=100),
                       dict(mode='FP4'),dict(script='test')]:
            with self.subTest(change=change),self.assertRaises(ValueError):
                llm.validate(dict(self.c,**change))

    def test_mask(self):
        ids,targets=llm.masked([8,9],[5,6],7)
        self.assertEqual(ids,[8,9,5,6,7])
        self.assertEqual(targets,[-100,-100,5,6,7])
        with self.assertRaises(ValueError):
            llm.masked([1]*1024,[2],3)

    def test_eval(self):
        self.assertEqual(llm.score('A.', ['A'], True),(1.,1.))
        self.assertEqual(llm.score('Answer: C', ['C'], True),(0.,0.))
        self.assertEqual(llm.score('The Red fox!', ['red fox','fox'], False),(1.,1.))
        self.assertAlmostEqual(llm.score('red fox', ['fox'], False)[1],2/3)

    def test_winner(self):
        self.assertEqual(llm.winner(self.report['candidates'],'OpenBookQA'),self.report['selected'])
        choices=[{'validation':dict(exact=e,f1=f)} for e,f in [(.4,.4),(.3,.9),(.3,.9)]]
        self.assertEqual(llm.winner(choices,'SQuAD'),1)
        self.assertEqual(llm.winner(choices,'OpenBookQA'),0)

    def test_heldout(self):
        preds=self.report['predictions']
        self.assertEqual(len({p['id'] for p in preds}),64)
        self.assertEqual(sum(p['exact'] for p in preds)/64,self.report['test']['exact'])

    @patch('llm_runner.subprocess.run')
    def test_remote(self,call):
        with self.assertRaises(ValueError):
            llm.remote('-bad',self.c)
        call.assert_not_called()
        call.return_value=SimpleNamespace(stdout=b'REPLICA_RESULT='+json.dumps(self.report).encode())
        self.assertEqual(llm.remote('gpu',self.c),self.report)
        self.assertIn('StrictHostKeyChecking=yes',call.call_args.args[0])
        compile(call.call_args.kwargs['input'],'job','exec')
