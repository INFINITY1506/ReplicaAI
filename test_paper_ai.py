import unittest
from unittest.mock import patch
import paper_ai as ai
from app import app

class PaperTests(unittest.TestCase):
    def example(self,**kwargs):
        data=dict.fromkeys(ai.EXPERIMENT['properties'],'')
        data.update(dataset='Iris',model='KNN',protocol='5 folds',metric='Accuracy',score='96%',param='k=3',seed='17',
                    scale='Standardized within each fold',evidence=['KNN k=3, standardized features, seed 17.','invented text'])
        data.update(kwargs)
        return ai.ground(data,[(2,0,'KNN k=3, standardized features, seed 17. Accuracy 96%.',0)])

    def test_evidence(self):
        result=self.example()
        self.assertEqual(result['fields']['param'],'3')
        self.assertEqual(result['fields']['scale'],'Standardized')
        self.assertEqual(result['fields']['target'],'96')
        self.assertEqual([e['page'] for e in result['evidence']],[2,2])
        self.assertNotIn('target',self.example(score='97%')['fields'])

    def test_unsupported(self):
        result=self.example(model='Transformer',dataset='WMT',metric='BLEU',score='28.4')
        self.assertIn('model',result['unsupported'])
        self.assertNotIn('target',result['fields'])
        self.assertIn('source evidence',self.example(evidence=[],score='')['unsupported'])

    def test_coverage(self):
        pieces,partial=ai.select(['A'*3500,'training accuracy '*2000],26000)
        self.assertTrue(partial)
        self.assertLessEqual(sum(len(x[2].encode()) for x in pieces),26000)

    def test_offline(self):
        with patch.object(ai,'ready',return_value=False):
            c=app.test_client()
            opts=dict(headers={'X-Replica':'1'},data={'text':'Iris with 3-NN','mode':'ai'})
            self.assertEqual(c.post('/extract',**opts).status_code,503)
            opts['data']['mode']='quick'
            self.assertEqual(c.post('/extract',**opts).json['fields']['param'],'3')
    def test_schema(self):
        with self.assertRaises(ValueError):
            ai.validate(ai.SCHEMA,{'title':'Broken'})
