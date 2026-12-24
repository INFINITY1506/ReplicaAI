import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import deep_runner as runner


class TransformerJobs(unittest.TestCase):
    def setUp(self):
        examples=json.loads(Path(__file__).with_name('deep_examples.json').read_text())
        self.bert=examples[2]['config']
        self.vit=examples[3]['config']

    def test_validation(self):
        for c in [self.bert,self.vit]:
            runner.validate(c)
        for change in [dict(rank=0),dict(rank=65),dict(trials=0),dict(trials=5),
                       dict(checkpoint=self.vit['checkpoint']),dict(architecture='ViT'),
                       dict(dataset='ylecun/mnist'),dict(optimizer='Adam'),dict(framework='TensorFlow'),
                       dict(checkpoint='unknown'),dict(lr=.02),dict(batch=33)]:
            with self.subTest(change=change),self.assertRaises(ValueError):
                runner.validate(dict(self.bert,**change))

    def test_partition(self):
        y=np.repeat(np.arange(6),100)
        a,b=runner.partition(y,42)
        self.assertFalse(set(a)&set(b))
        self.assertEqual(set(a)|set(b),set(range(600)))
        self.assertEqual(np.bincount(y[b]).tolist(),[20]*6)
        self.assertTrue(np.array_equal(b,runner.partition(y,42)[1]))
        self.assertFalse(np.array_equal(b,runner.partition(y,7)[1]))
        with self.assertRaises(ValueError):
            runner.partition(np.array([0,1,1]),1)

    def test_candidates_and_tiebreak(self):
        c=dict(self.bert,trials=4)
        choices=runner.search_space(c)
        self.assertEqual(len(set(tuple(p.items()) for p in choices)),4)
        self.assertEqual(choices,runner.search_space(dict(c,reference=.99)))
        self.assertEqual(runner.choose_trial([dict(accuracy=a,loss=b) for a,b in
                          [(.4,.1),(.6,.5),(.6,.35),(.6,.35)]]),2)

    def test_dispatch(self):
        with patch.object(runner,'transformer_run') as execute:
            runner.run(self.bert)
            execute.assert_called_once_with(self.bert,None)
