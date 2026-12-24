import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import json
from app import app
import discovery
import discovery_engine as e
import verify_discovery

class DiscoveryTests(unittest.TestCase):
    def test_rules_have_no_access_to_gold(self):
        ranking={'Section-aware':[0,1],'Dense':[0,1],'Hybrid':[0,1],'Reranked':[1,0]}
        features=e.features('How many examples?', ['100 examples','another'],['A','B'],ranking)
        self.assertEqual(features[1]['numbers'],1)
        self.assertEqual(e.apply_rule([1,0],features,dict(strength='strong',signals=['numbers','agreement'])),[0,1])
        self.assertEqual(e.apply_rule([1,0],features,dict(strength='light',signals=['heading','methods'])),[1,0])

    def test_failover(self):
        with patch('paper_ai.ready',return_value=False):
            rules,error=e.proposals(dict(meanFeatureDifference=dict.fromkeys(e.FEATURES,0)), 'numerical evidence',True)
        self.assertIn('unavailable',error)
        self.assertEqual(len({tuple(r['signals']) for r in rules}),3)

    def test_exact(self):
        def row(i,hit):
            return dict(paper=str(i),gold=[0],rankings={'Candidate':[0,1] if hit else [1,0],'Reranked':[1,0]})
        tied=e.compare([row(i,False) for i in range(6)])
        self.assertEqual(tied['p'],1)
        winner=e.compare([row(i,True) for i in range(6)])
        self.assertAlmostEqual(winner['p'],.03125)
        self.assertEqual(winner['outcome'],'Improved')
        with self.assertRaises(ValueError):e.compare([row(1,True),row(1,False)])

    def test_single_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch.object(e,'LOCK',root/'reserved'):
                for key in ['first','second']:(root/key).mkdir()
                e.seal(root/'first',dict(id='first',test=True))
                with self.assertRaises(FileExistsError):e.seal(root/'second',dict(id='second',test=True))
                with self.assertRaises(RuntimeError):e.test_data(root/'second')

    def test_archive_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            src=e.STORE/'e1000000000000000000000000000001'
            for name in ['design.json','plan.json','results.json']:
                (root/name).write_bytes((src/name).read_bytes())
            self.assertEqual(verify_discovery.verify(root),408)
            doc=e.c.read(root/'results.json')
            doc['rows'][0]['rankings']['Candidate'].reverse()
            e.c.save(root/'results.json',doc)
            with self.assertRaises(ValueError):verify_discovery.verify(root)

    def test_library(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(e,'STORE',Path(tmp)):
            client=app.test_client()
            r=client.post('/discovery/library',json=dict(title='Specific note',body='A relevant phrase'),headers={'X-Replica':'1'})
            self.assertEqual(r.status_code,200)
            discovery.rebuild()
            self.assertEqual(discovery.search('specif','Note',0)['count'],1)
            self.assertEqual(client.post('/discovery/start',json={}).status_code,403)

    def test_test_split_blocked(self):
        client=app.test_client()
        r=client.post('/discovery/start',json=dict(focus=discovery.FOCI[0],ai=False,test=True),headers={'X-Replica':'1'})
        self.assertEqual(r.status_code,409)
