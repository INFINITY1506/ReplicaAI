import unittest
from app import experiment, extract, app

class ReplicaTests(unittest.TestCase):
    def setUp(self):
        self.config=dict(model='KNN',param=1,dataset='Iris',scale='Raw',protocol='Leave one out',seed=42,target=95.33)

    def test_published_baseline(self):
        result=experiment(self.config)
        self.assertEqual(result['correct'],144)
        self.assertAlmostEqual(result['gap'],.67)
        self.assertAlmostEqual(result['alternative'],100*142/150)

    def test_extraction(self):
        f=extract('Wine. 5-fold, 3-NN accuracy of 94%.')['fields']
        self.assertEqual(f,dict(dataset='Wine',protocol='5 folds',model='KNN',param='3',target='94'))
        self.assertNotIn('dataset',extract('Iris and Wine')['fields'])

    def test_other_methods(self):
        for dataset,model,protocol in [('Wine','Logistic regression','5 folds'),('Digits','Decision tree','80/20 split'),('Breast cancer (WDBC)','Gaussian NB','10 folds')]:
            result=experiment(dict(self.config,dataset=dataset,model=model,protocol=protocol,scale='Standardized'))
            self.assertEqual(result['tested'],result['correct']+len(result['errors']))

    def test_invalid(self):
        for key,value in [('dataset','unknown'),('target',101),('param',-1)]:
            response=app.test_client().post('/run',json={**self.config,key:value},headers={'X-Replica':'1'})
            self.assertEqual(response.status_code,400)
