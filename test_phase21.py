import json
from pathlib import Path
import unittest
import graph_runner as g


class GraphTests(unittest.TestCase):
    def test_node_split(self):
        y = [i%6 for i in range(2300)]
        groups = g.nodes(y)
        self.assertEqual(groups,g.nodes(y))
        self.assertEqual(len(set(sum(groups,[]))),1620)
        for k in range(6):
            self.assertEqual(sum(y[i]==k for i in groups[0]),20)

    def test_link_isolation(self):
        edges = [(i,i+1) for i in range(100)]
        pos, neg = g.links(edges+[(0,0),(1,0)],101)
        self.assertEqual((pos,neg),g.links(edges,101))
        self.assertEqual(set(sum(pos,[])),set(edges))
        self.assertEqual(list(map(len,pos)),[80,10,10])
        self.assertEqual(list(map(len,neg)),[80,10,10])
        flat = sum(pos+neg,[])
        self.assertTrue(all(a<b for a,b in flat))
        self.assertEqual(len(set(flat)),200)

    def test_config(self):
        c = dict(model='GAT', dataset='Cora', task='Link prediction', epochs=80,
                 lr=.01, dropout=.3, decay=.0005, seed=42, runs=3, hidden=32, heads=4,target=None)
        self.assertEqual(g.validate(c),c)
        for patch in [dict(heads=3),dict(model='GCN'),dict(dataset='other'),dict(epochs=True),
                      dict(runs=10),dict(lr=float('nan')),dict(url='extra')]:
            with self.assertRaises(ValueError):
                g.validate(dict(c,**patch))

    def test_paired_reports(self):
        root = Path(__file__).parent/'graph_pilots'
        for dataset in g.SHA:
            for task in ('Node','Link'):
                reports=[json.loads((root/f'{dataset}-{name}-{task}.json').read_bytes())
                         for name in ('GCN','GAT','GraphSAGE')]
                for r in reports:
                    g.validate(r['config'])
                    self.assertEqual(r['graph']['sha256'],g.SHA[dataset])
                    self.assertEqual(r['graph'],reports[0]['graph'])
                    self.assertEqual(r['truth'],reports[0]['truth'])
                    self.assertEqual(r['testIds'],reports[0]['testIds'])
                    self.assertEqual([t['seed'] for t in r['trials']],[42,43,44])
                    self.assertEqual(r['config']['epochs'],80)
