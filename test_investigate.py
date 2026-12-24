import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import json
import hashlib
from app import app
import investigate as inv

class InvestigationTests(unittest.TestCase):
    def setUp(self):
        self.client=app.test_client()
        self.cfg=dict(dataset='Iris',model='KNN',protocol='Leave one out',scale='Raw',param=1,seed=42,target=95.33)

    def post(self,**raw):
        return self.client.post('/investigate',headers={'X-Replica':'1'},json=raw)

    def test_ties_and_replay(self):
        r=self.post(kind='CPU',config=self.cfg,previous=dict(accuracy=96,fingerprint='different')).json
        self.assertEqual(r['gap'],.67)
        self.assertEqual(r['ambiguousRows'],[])
        self.assertNotIn('seeds',r)
        self.assertIn('changed',r['evidence'][1]['detail'])
        self.assertEqual(len(r['agents']),4)
        self.assertEqual(r['aiCount'],0)

    def test_sweep(self):
        cfg=dict(self.cfg,protocol='5 folds',seed=4294967295)
        with patch('paper_ai.ready',return_value=False):
            r=self.post(kind='CPU',config=cfg,ai=True,suggested={'param':'3'}).json
        self.assertEqual([v['seed'] for v in r['seeds']],[4294967295,0,1])
        self.assertIn('param',r['evidence'][1]['detail'])
        self.assertEqual(r['aiCount'],0)

    def test_unrecognized_citation(self):
        with patch('paper_ai.ready',return_value=True),patch('paper_ai.call',return_value={'message':{'content':'{"evidence":"E99","question":"Why?"}'}}):
            r=self.post(kind='CPU',config=self.cfg,ai=True).json
        self.assertEqual(r['aiCount'],0)
        self.assertNotIn('E99',str(r))

    def test_gpu_without_reference(self):
        with tempfile.TemporaryDirectory() as folder,patch('gpu.RUNS',Path(folder)):
            key='b'*32
            root=Path(folder)/key
            root.mkdir()
            weights=b'example'
            (root/'best.pt').write_bytes(weights)
            (root/'config.json').write_text('{"dataset":"MNIST","arch":"CNN"}')
            matrix=[[int(i==j) for j in range(10)] for i in range(10)]
            result=dict(accuracy=100,tested=10,correct=10,macroF1=1,confusion=matrix,checkpoint=hashlib.sha256(weights).hexdigest())
            data=dict(status='completed',sizes=[90,10,10],result=result,bestEpoch=1,history=[dict(epoch=1,valLoss=.02,valAccuracy=99)])
            data.update(dict.fromkeys(['torch','cuda','numpy','sklearn','device'],'test'))
            (root/'status.json').write_text(json.dumps(data))
            r=self.post(kind='GPU',id=key).json
            self.assertIsNone(r['gap'])
            self.assertIn('match',r['evidence'][0]['detail'])
            (root/'best.pt').write_bytes(b'changed')
            r=self.post(kind='GPU',id=key,target=99).json
            self.assertEqual(r['gap'],1)
            self.assertIn('Warning',r['evidence'][0]['detail'])

    def test_invalid(self):
        self.assertEqual(self.post(kind='CPU',config=dict(self.cfg,target='NaN')).status_code,400)
        self.assertEqual(self.post(kind='GPU',id='fake').status_code,404)
        self.assertEqual(self.client.post('/investigate',json={}).status_code,403)
