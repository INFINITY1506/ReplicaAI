import json
import unittest

from threadpoolctl import threadpool_limits
import replay


class DataLab(unittest.TestCase):
    def setUp(self):
        self.raw=('x,y,group,split,category,text,label\n'+'\n'.join(
            f'{i},{3*i+2},{i//5},{"train" if i<48 else "test"},{i%2},'
            f'{"green apple" if i%2 else "red orange"},{i%2}' for i in range(60))).encode()
        self.c=dict(format='csv',task='regression',model='Linear regression',metric='RMSE',
                    target='y',scale='Raw',seed=42,split='Chronological',folds=5,testPercent=20,
                    splitColumn='',textColumn='',features=['x'],categorical=[],reference=0,
                    params={},stratify=False,shuffle=False,average='Pooled predictions')
        self.c['sha256']=replay.describe(self.raw,self.c)['sha256']

    def fit(self,**kw):
        with threadpool_limits(1):
            result=replay.run(self.raw,dict(self.c,**kw))
        json.dumps(result,allow_nan=False)
        return result

    def test_protocols(self):
        for split,field,size in [('Chronological','',12),('Predefined','split',12),
                                 ('Group holdout','group',15),('Group folds','group',60),
                                 ('Forward folds','',50),('Leave one out','',60)]:
            with self.subTest(split=split):
                r=self.fit(split=split,splitColumn=field)
                self.assertAlmostEqual(r['score'],0)
                self.assertEqual(len(set(r['testIndices'])),size)
                if split in ('Predefined','Chronological'):
                    self.assertEqual(r['testIndices'],list(range(48,60)))

    def test_text_and_categories(self):
        for features,field,cat in [(['text'],'text',[]),(['x','category'],'',['category'])]:
            r=self.fit(task='classification',model='Random forest',metric='Accuracy',
                       params={'n_estimators':15},target='label',features=features,
                       categorical=cat,textColumn=field,split='Cross-validation',
                       stratify=True,shuffle=True,average='Fold mean')
            self.assertEqual(r['score'],1)
            self.assertEqual(len(r['foldScores']),5)

    def test_clusters(self):
        r=self.fit(task='clustering',model='K-means',metric='Adjusted Rand',
                   features=['category'],target='label',params={'n_clusters':2})
        self.assertEqual(r['score'],1)

    def test_invalid(self):
        for change in [dict(features=['y']),dict(sha256='bad'),dict(params={'eval':'x'}),
                       dict(features=['group'],splitColumn='group'),dict(metric='Accuracy'),
                       dict(params={'n_estimators':501},model='Random forest')]:
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.fit(**change)

    def test_formats(self):
        records=[dict(x=i or None,y=i+1) for i in range(10)]
        for fmt,raw in [('json',json.dumps(records)),('jsonl','\n'.join(map(json.dumps,records))),
                        ('tsv','x\ty\n\t1\n1\t2\n2\t3\n3\t4')]:
            info=replay.describe(raw.encode(),dict(format=fmt))
            self.assertEqual(info['columns'][0]['missing'],1)
            self.assertTrue(info['columns'][0]['numeric'])
