import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import benchmark as bench
from app import app
from verify_benchmark import metrics

class BenchmarkTests(unittest.TestCase):
    def test_missing_and_extra(self):
        self.assertTrue(bench.score({'param':3},{'param':'3.0'})['exact'])
        r=bench.score({'seed':4,'target':90},{'seed':3,'scale':'Raw'})
        self.assertFalse(r['exact'])
        self.assertEqual(r['extra'],['scale'])
        self.assertEqual(r['missed'],['seed','target'])

    def test_summary(self):
        data=[dict(model='KNN',dataset=d,accuracy=a,macroF1=a/100) for d,a in
              [('Iris',80),('Iris',90),('Wine',100),('Wine',100)]]
        first=bench.summary(data)[0]
        self.assertEqual(first['accuracy'],92.5)
        self.assertAlmostEqual(first['datasets'][0]['sd'],7.071067812)

    def test_metrics(self):
        self.assertEqual(metrics([0,1],[0,0]),(50,1/3))
        with self.assertRaises(ValueError):
            metrics([1],[])

    def test_cancelled(self):
        with tempfile.TemporaryDirectory() as directory, patch('benchmark.active','example'):
            folder=Path(directory)
            bench.save(folder,'status.json',dict(created='test',done=0))
            (folder/'cancel').touch()
            bench.worker(folder,None,None,None,False)
            self.assertEqual(bench.read(folder/'status.json')['status'],'cancelled')

    def test_routes(self):
        c=app.test_client()
        header={'X-Replica':'1'}
        self.assertEqual(c.post('/bench/start',json={'ai':True}).status_code,403)
        self.assertEqual(c.post('/bench/start',headers=header,json={'ai':'true'}).status_code,400)
        with patch('benchmark.active','example'):
            self.assertEqual(c.post('/bench/start',headers=header,json={'ai':True}).status_code,409)
        self.assertEqual(c.get('/bench/invalid/download').status_code,404)
