"""Recompute recorded accuracy and macro F1 without app code or third-party modules."""
from pathlib import Path
import json
import math
import statistics

def check(condition,label):
    if not condition:
        raise ValueError('Mismatch: '+label)

def metrics(y,p):
    check(len(y)==len(p)>0,'prediction length')
    labels=set(y)|set(p)
    scores=[]
    for label in labels:
        tp=sum(a==b==label for a,b in zip(y,p))
        scores.append(2*tp/(y.count(label)+p.count(label)))
    return 100*sum(a==b for a,b in zip(y,p))/len(y),statistics.mean(scores)

def verify(root):
    r=json.loads((root/'results.json').read_text(encoding='utf8'))
    preds=json.loads((root/'predictions.json').read_text(encoding='utf8'))
    check(len(preds)==62 and len(r['classification'])==60 and len(r['published'])==2,'suite size')
    def close(a,b):
        return math.isclose(a,b,abs_tol=1e-8)
    seen=set()
    for row in r['classification']+r['published']:
        k=row['key']
        check(k not in seen,k)
        seen.add(k)
        record=preds[k]
        actual=record['actual']
        acc,f1=metrics(actual,record['predicted'])
        check(close(acc,row['accuracy']),k+' accuracy')
        if 'model' in row:
            check(close(f1,row['macroF1']),k+' F1')
            split=r['splits'][row['dataset']+'-'+str(row['seed'])]
            check(len(split)==len(actual) and set(split)==set(range(5)),k+' split')
            if row['model']=='Majority':
                for fold in range(5):
                    train=[a for a,b in zip(actual,split) if b!=fold]
                    mode=max(sorted(set(train)),key=train.count)
                    check(all(a==mode for a,b in zip(record['predicted'],split) if b==fold),k+' baseline')
        else:
            check(close(acc-row['target'],row['gap']),k+' gap')
            check(close(metrics(actual,record['alternate'])[0],row['alternative']),k+' alternate')
    check(len(r['ranking'])==5,'ranking length')
    for model in r['ranking']:
        rows=[x for x in r['classification'] if x['model']==model['model']]
        check(len(rows)==12,'run count')
        check(close(statistics.mean(x['accuracy'] for x in rows),model['accuracy']),'average')
        check(close(statistics.mean(x['macroF1'] for x in rows),model['f1']),'mean F1')
    print('Verified 60 classifier runs, two published comparisons and five mean scores.')

if __name__=='__main__':
    verify(Path(__file__).resolve().parent)
