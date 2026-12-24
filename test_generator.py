import base64
import io
import json
import unittest
import zipfile
from unittest.mock import patch
from app import app, experiment
import generator

class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.cfg=dict(dataset='Iris',model='KNN',protocol='Leave one out',scale='Raw',seed=42,param=1,target=95.33)

    def test_independent_programs(self):
        cases=[('Iris','KNN','Leave one out'),('Wine','Logistic regression','5 folds'),
               ('Breast cancer (WDBC)','Gaussian NB','10 folds'),('Digits','Decision tree','80/20 split')]
        for i,(data,model,split) in enumerate(cases):
            with self.subTest(model=model):
                raw=dict(self.cfg,dataset=data,model=model,protocol=split,scale='Standardized' if i else 'Raw')
                verified=generator.verify(raw,experiment)
                self.assertTrue(verified['passed'],verified['mismatch'])

    def test_archive(self):
        item=generator.package(dict(self.cfg,title='NEVER_EMBED',code='NEVER_EMBED'))
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(item['archive']))) as z:
            self.assertEqual(item['code'],z.read('experiment.py').decode())
            self.assertNotIn('NEVER_EMBED',item['code'])
            self.assertEqual(json.loads(z.read('manifest.json'))['sha256'],item['digest'])

    def test_bad_inputs(self):
        for change in [dict(target='nan'),dict(seed='1+2'),dict(param='1.2'),dict(model='x'),dict(dataset='Digits')]:
            with self.assertRaises(ValueError):
                generator.generate(dict(self.cfg,**change))
        client=app.test_client()
        self.assertEqual(client.post('/code/verify',json=self.cfg).status_code,403)
        self.assertEqual(client.post('/code/verify',json={'code':'pass'},headers={'X-Replica':'1'}).status_code,400)

    def test_draft_repaired_without_execution(self):
        with patch('paper_ai.ready',return_value=True),patch('paper_ai.call',side_effect=[
            {'message':{'content':'def bad('}},
            {'message':{'content':'def demo(): pass\nraise AssertionError()'}}]):
            self.assertEqual(generator.draft({'model':'demo'})['attempts'],2)
