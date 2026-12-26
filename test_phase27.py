import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import robotics_runner as r


class Robotics(unittest.TestCase):
    def setUp(self):
        self.config=dict(environment=r.TASKS[0],algorithm='Compare',demos=32,episodes=16,seed=42)

    def test_protocol(self):
        for change in [dict(environment='other'),dict(demos=500),dict(seed=True),dict(episodes=32),
                       dict(algorithm='PPO'),dict(seed=-1),dict(file='unsafe')]:
            self.assertRaises(ValueError,r.validate,{**self.config,**change})
        for demos in (32,96,192):
            for algo in ('BC','DAgger','Compare'):
                c=r.validate({**self.config,'demos':demos,'algorithm':algo,'episodes':128})
                parts=r.splits(c)
                all_ids=sum(parts.values(),[])
                self.assertEqual(len(set(all_ids)),len(all_ids))
                self.assertEqual(len(parts['aggregate']),0 if algo=='BC' else demos//2)

    def test_goal_boundary_and_transient_success(self):
        def episode(ds):
            return dict(goal=[0,0,0],initial=[ds[0],0,0],traces={'BC':[[d,0,0] for d in ds]})
        transient=episode([.3,.01]+[.2]*49)
        starts_inside=episode([.01]*51)
        boundary=episode([.05]*51)
        m=r.summarize([transient,starts_inside,boundary],'BC')
        self.assertEqual(m['success'],1/3)
        self.assertEqual(m['ever'],2/3)
        self.assertEqual(m['meanReturn'],-49/3)
        self.assertEqual((m['winsOutside'],m['outside']),(0,2))
        self.assertRaises(ValueError,r.summarize,[episode([0]*50)],'BC')

    def test_archived_trials(self):
        folder=Path(__file__).parent/'robotics_pilots'
        for task in r.TASKS:
            seen=set()
            for seed in [42,5042,10042]:
                suffix='' if seed==42 else '-'+str(seed)
                report=json.loads((folder/(task+suffix+'.json')).read_bytes())
                c=r.validate(report['config'])
                self.assertEqual(c,{**self.config,'seed':seed,'environment':task,'demos':96,'episodes':64})
                parts=r.splits(c)
                self.assertEqual(report['seeds'],parts)
                self.assertFalse(seen.intersection(sum(parts.values(),[])))
                seen.update(sum(parts.values(),[]))
                rows=report['rows']
                self.assertEqual([x['seed'] for x in rows],parts['test'])
                for name in r.POLICIES:
                    for x in rows:
                        self.assertEqual(x['traces'][name][0],x['traces']['Random'][0])
                    for key,v in r.summarize(rows,name).items():
                        self.assertAlmostEqual(v,report['metrics'][name][key])

    def test_phase_and_action(self):
        import numpy as np
        self.assertEqual([r.phase(True,t) for t in (9,10,16,21,29)],[0,1,2,3,4])
        o={'achieved_goal':np.array([1.3,.7,.425]),'desired_goal':np.array([1.3,.7,.425]),'observation':np.zeros(25)}
        for pick in [False,True]:
            for t in range(50):
                x=r.features(pick,t,o,o['achieved_goal'])
                y=r.expert(pick,t,o,o['achieved_goal'])
                self.assertEqual(x.shape,(20,))
                self.assertTrue(np.isfinite(x).all() and (np.abs(y)<=1).all())

    @unittest.skipUnless(importlib.util.find_spec('gymnasium_robotics'),'Run in the robotics environment')
    def test_simulator(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            for task in r.TASKS:
                dest=Path(d)/task
                report=r.run({**self.config,'environment':task},dest)
                self.assertEqual(len(report['rows']),16)
                for name in ['BC','DAgger']:
                    self.assertEqual(len(r.load_policy(dest/(name+'.npz'))),6)
                with np.load(dest/'aggregate.npz',allow_pickle=False) as data:
                    self.assertEqual(data['observations'].shape,(48*50,20))
                    self.assertEqual(data['actions'].shape,(48*50,4))
                    self.assertFalse(set(data['seeds']).intersection(report['seeds']['test']))
