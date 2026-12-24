import unittest
from unittest.mock import patch
import tempfile
from pathlib import Path
import json
from app import app
import corpus as c
import verify_study

def fixture():
    return dict(title='A paper',full_text=[dict(section_name='Experiments',paragraphs=[
        'the results on a sample dataset','test accuracy is high','test accuracy is high',
        'different repeatable results'])],qas=[
        dict(question_id='q',question='Which test accuracy?',answers=[
          dict(answer=dict(unanswerable=False,evidence=['test accuracy  is high'])),
          dict(answer=dict(unanswerable=True,evidence=['the results on a sample dataset']))]),
        dict(question_id='q2',question='Caption?',answers=[
          dict(answer=dict(unanswerable=False,evidence=['FLOAT SELECTED']))])])

class StudyTests(unittest.TestCase):
    def test_eligibility(self):
        rows,info=c.lexical('p',fixture())
        self.assertEqual(info['paragraphs'],3)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['gold'],[1])
        self.assertEqual(c.hits(rows[0],'Unigrams'),1)

    def test_cohort(self):
        items=[dict(qid=str(i),paper=str(i//2)) for i in range(200)]
        a=c.sample(items,60)
        self.assertEqual(a,c.sample(items[::-1],60))
        self.assertEqual(len({r['paper'] for r in a}),60)

    def test_blind_reranking(self):
        row=dict(qid='q',paper='p',gold=[2],rankings={'Section-aware':[0,1,2]})
        with patch('corpus.catalog',return_value={'p':fixture()}),patch('paper_ai.call',return_value={'message':{'content':'{"pick":2}'}}) as call:
            self.assertEqual(c.rerank(row,c.MODELS[0]),[1,0,2])
            data=json.loads(call.call_args.args[1]['messages'][1]['content'])
            self.assertEqual(set(data),{'question','passages'})
            self.assertTrue(all(set(p)=={'passage','section','number'} for p in data['passages']))

    def test_bootstrap_and_failures(self):
        rows=[dict(paper=str(i),gold=[1],rankings={'a':[0,1],'b':[]},errors={'b':'failed'}) for i in range(8)]
        x,y=c.summarize(rows,['a','b'],'a')
        self.assertEqual(x['mrr'],.5)
        self.assertEqual(y['failures'],8)
        self.assertEqual(y['ci'],[0,0])

    def test_verification(self):
        with tempfile.TemporaryDirectory() as tmp,patch('corpus.catalog',return_value={'p':fixture()}):
            c.run(Path(tmp),[],60)
            doc=c.read(Path(tmp)/'results.json')
            verify_study.verify(doc)
            doc['rows'][0]['rankings']['Unigrams']=[2,2]
            with self.assertRaises(ValueError):
                verify_study.verify(doc)

    def test_endpoints(self):
        client=app.test_client()
        self.assertEqual(client.post('/studies/start',json={}).status_code,403)
        self.assertEqual(client.post('/studies/start',json={'models':['invalid'],'count':60},headers={'X-Replica':'1'}).status_code,400)
        self.assertEqual(client.get('/studies/fake/results').status_code,404)
