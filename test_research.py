import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from app import app
import research
import research_worker as w

class AgentTests(TestCase):
    def setUp(self):
        self.cfg=dict(dataset='Wine',model='KNN',scale='Raw',param=1,seed=42)
        self.payload=dict(kind='CPU',config=self.cfg,budget=8,memory=True)
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.status=self.root/'status.json'
        w.write(self.status,dict(config=self.cfg,budget=8,trials=[],created='test',protocol='Validation only'))

    def test_holdout_excluded(self):
        X,y,tr,te=w.split(self.cfg)
        self.assertFalse(set(tr)&set(te))
        self.assertEqual(len(te),36)
        def val(cfg,x,labels):
            np.testing.assert_array_equal(x,X[tr])
            return dict(score=90,sd=1,train=92)
        with patch.object(w,'cpu_validation',side_effect=val),patch.object(w,'cpu_final',return_value={'accuracy':85,'tested':36}) as final:
            w.run(self.root)
            self.assertEqual(final.call_count,1)
        s=w.read(self.status)
        self.assertEqual(s['winner'],0)
        self.assertEqual(len(s['trials']),5)
        self.assertEqual(len({str(t['config']) for t in s['trials']}),5)

    def test_frozen_selection_survives_lower_test_result(self):
        calls=[]
        def final(cfg):
            self.assertEqual(w.read(self.root/'selection.json')['number'],2)
            calls.append(cfg)
            return dict(accuracy=92 if len(calls)==1 else 87,tested=36)
        def val(cfg,x,y):
            return dict(score=91 if cfg['scale']=='Standardized' else 90,train=91,sd=2)
        with patch.object(w,'cpu_validation',side_effect=val),patch.object(w,'cpu_final',side_effect=final):
            w.run(self.root)
        s=w.read(self.status)
        self.assertEqual(s['winner'],1)
        self.assertEqual(s['testDelta'],-5)
        self.assertIn('did not transfer',s['interpretation'])
        self.assertEqual(len(calls),2)

    def test_memory(self):
        row=dict(config=self.cfg,trials=[dict(config=dict(self.cfg,param=5),score=94)],status='completed',id='test')
        self.assertIsNone(research.match(dict(self.cfg,seed=11),[row]))
        self.assertIsNone(research.match(self.cfg,[dict(row,exploratory='flagged')]))
        self.assertEqual(research.match(self.cfg,[row])['config']['param'],5)

    def test_stop(self):
        (self.root/'cancel').touch()
        with patch.object(w,'cpu_final') as final:
            w.run(self.root)
            final.assert_not_called()
        self.assertEqual(w.read(self.status)['status'],'cancelled')

    def test_invalid_config(self):
        c=app.test_client()
        self.assertEqual(c.post('/research/start',json=self.payload).status_code,403)
        for extra in [dict(budget=17),dict(config=dict(self.cfg,target=98)),dict(memory=1),dict(code='pass')]:
            self.assertEqual(c.post('/research/start',json=dict(self.payload,**extra),headers={'X-Replica':'1'}).status_code,400)
        self.assertEqual(c.get('/research/invalid/download').status_code,404)

    def test_recovery_after_failed_trial(self):
        values=iter([80,None,90,80,80,80,80,80])
        def val(*args):
            score=next(values)
            if score is None:raise ValueError('invalid candidate')
            return dict(score=score,train=95,sd=3)
        with patch.object(w,'cpu_validation',side_effect=val),patch.object(w,'cpu_final',return_value=dict(accuracy=85,tested=36)):
            w.run(self.root)
        s=w.read(self.status)
        self.assertIn('error',s['trials'][1])
        self.assertEqual(s['winner'],2)
        self.assertEqual(s['status'],'completed')
