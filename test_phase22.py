import json
from pathlib import Path
import unittest
import numpy as np
import forecast_runner as f


class ForecastTests(unittest.TestCase):
    def test_splits(self):
        for h in (1,24,96,192,336,720):
            groups=f.origins(dict(context=168,horizon=h))
            for indices,lo,hi in zip(groups,(168,8640,11520),f.CUTS):
                self.assertEqual(indices[0],lo)
                self.assertLessEqual(indices[-1]+h,hi)
                self.assertGreaterEqual(indices[0]-168,0)
            self.assertEqual(f.horizons(h)[-1],h)

    def test_future_changes(self):
        y=np.arange(14400,dtype=float)
        z=y.copy()
        z[11520:]=-99.
        self.assertEqual(f.normalize(y)[1:],f.normalize(z)[1:])
        for name,row in f.baselines(z,[11520],96).items():
            np.testing.assert_array_equal(row,f.baselines(y,[11520],96)[name])
        daily=f.baselines(y,[11520],96)['daily']
        np.testing.assert_array_equal(daily[0],np.tile(y[11496:11520],4))

    def test_scores(self):
        y=np.zeros((2,24))
        p=np.ones_like(y)
        p[:,0]=0
        scores=f.metrics(y,p)
        self.assertEqual(scores['1']['mae'],0)
        self.assertAlmostEqual(scores['24']['mse'],23/24)
        self.assertAlmostEqual(scores['24']['rmse'],(23/24)**.5)

    def test_archive(self):
        for dataset in f.HASH:
            ref=None
            for model in f.MODELS:
                r=json.loads((Path(__file__).parent/'forecast_pilots'/f'{dataset}-{model}.json').read_bytes())
                c=f.validate(r['config'])
                self.assertEqual((c['model'],c['dataset']),(model,dataset))
                self.assertEqual(r['sha256'],f.HASH[dataset])
                self.assertEqual(f.origins(c)[2],r['origins'])
                self.assertEqual([t['seed'] for t in r['trials']],[42,43,44])
                if ref is None:
                    ref=r
                for key in ['truth','history','origins','baseline']:
                    self.assertEqual(r[key],ref[key])
                for t in r['trials']:
                    self.assertEqual(t['epoch'],1+t['validation'].index(min(t['validation'])))
                    for k,v in f.metrics(r['truth'],t['predictions']).items():
                        for metric,x in v.items():
                            self.assertAlmostEqual(t['metrics'][k][metric],x)
                for change in [dict(horizon=0),dict(batch=True),dict(hidden=9),dict(lr=float('nan')),dict(url='bad')]:
                    with self.assertRaises(ValueError):
                        f.validate(dict(c,**change))
