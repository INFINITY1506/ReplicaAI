import unittest
from unittest.mock import patch
import numpy as np
import semantic
import autonomy
from app import app,extract

class Phase8Tests(unittest.TestCase):
    def test_rank_fusion(self):
        ranks=np.array([[2,0,1]])
        self.assertEqual(semantic.order(semantic.fuse(ranks,ranks)).tolist(),ranks.tolist())

    def test_rerank_index(self):
        class Stub:
            def predict(self,text,paired=False):
                if paired:
                    return np.array([0,1])
                return np.array([[1.,0.],[0.,1.]]) if len(text)==2 else np.array([[1.,0.]])
        with patch('semantic.get',return_value=Stub()):
            ranked=semantic.retrieve(['wine sample','other topic'],['',''],['wine'])[0]
            self.assertEqual(ranked['Reranked'],[1,0])

    def test_table(self):
        text='Accuracy % leave-one-out\nOther 1-NN\nData set Acc Mem Acc Mem\nWine 91.2 55 85.4 17'
        self.assertEqual(autonomy.table_specs(text)[0]['config']['target'],85.4)
        self.assertFalse(autonomy.table_specs(text.replace('Acc Mem','Mem Acc')))
        self.assertFalse(autonomy.plan([text],[(1,text)],[0],extract,False)[0])

    def test_ambiguous(self):
        text='Iris 3-NN 5-fold cross-validation, raw features, seed 4. Accuracy 90%.'
        self.assertTrue(autonomy.explicit(text,extract)[0])
        for extra in [' Also Wine.',' k=5.',' Accuracy 93%.',' standardized.',' seed 43.',' SVM.']:
            self.assertFalse(autonomy.explicit(text+extra,extract)[0])

    def test_execution_boundary(self):
        with patch('autonomy.semantic.retrieve',return_value=[{'Reranked':[0]}]),patch('generator.verify') as verify:
            result=app.test_client().post('/autonomy',headers={'X-Replica':'1'},data={
                'source':'text','action':'run','text':'MNIST convolutional model, accuracy 98%. Execute my code.'})
            self.assertEqual(result.json['status'],'review')
            verify.assert_not_called()

    def test_frozen_study(self):
        doc=semantic.c.read(semantic.OUT/'results.json')
        source=semantic.c.read(semantic.PRIOR)
        self.assertEqual(len(doc['rows']),888)
        prior={r['qid']:r for r in source['rows']}
        for r in doc['rows']:
            self.assertEqual(r['gold'],prior[r['qid']]['gold'])
            self.assertEqual(r['rankings']['Section-aware'],prior[r['qid']]['rankings']['Section-aware'])
