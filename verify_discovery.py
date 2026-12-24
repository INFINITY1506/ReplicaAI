"""Independent, standard-library checks on the exported plan and recorded rankings."""
import math
import hashlib
import json
from pathlib import Path

def verify(folder):
    def require(ok,label):
        if not ok:raise ValueError('Verification failed: '+label)
    read=lambda name:json.loads((folder/name).read_text(encoding='utf8'))
    r=read('results.json')
    frozen=read('plan.json')
    plan=frozen['plan']
    digest=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    require(digest==frozen['digest']==r['planDigest'],'plan fingerprint')
    require(plan['id']==r['id'] and plan['test']==r['test'],'study identity')
    require(all(plan[k]==v for k,v in read('design.json').items()),'design')
    require(plan['dev']==r['dev'] and [x['rule'] for x in r['dev']]==plan['rules'],'proposals')
    best=max(plan['dev'],key=lambda x:(x['metrics']['correct'],x['metrics']['mrr']))['rule']
    require(best==r['winner']==plan['winner'],'selection')
    rows=r['rows']
    require(len(rows)==len({x['qid'] for x in rows})>0,'unique IDs')
    if r['test']:
        require(len(rows)==len({x['paper'] for x in rows}),'paired papers')
    def rank(row,m):
        return next((n for n,i in enumerate(row['rankings'][m][:5],1) if i in row['gold']),0)
    for row in rows:
        base=row['rankings']['Reranked']
        proposed=row['rankings']['Candidate']
        require(len(set(base))==len(base) and sorted(base)==sorted(proposed),'same five candidates')
        if 'features' in row:
            weight=plan['weights'][best['strength']]
            order=sorted(range(len(base)),key=lambda i:-round(1-.2*i+weight*sum(row['features'][i][s] for s in best['signals']),10))
            require([base[i] for i in order]==proposed,'rule replay')
    for item in r['metrics']:
        ranks=[rank(row,item['method']) for row in rows]
        require(item['correct']==ranks.count(1) and item['n']==len(rows),'counts')
        for k,num in [('hit1',ranks.count(1)),('hit5',sum(bool(i) for i in ranks)),('mrr',sum(1/i for i in ranks if i))]:
            require(math.isclose(num/len(rows),item[k]),k)
    if r['test']:
        delta=[int(rank(row,'Candidate')==1)-int(rank(row,'Reranked')==1) for row in rows]
        w,l=delta.count(1),delta.count(-1)
        n=w+l
        p=min(1.,2*sum(math.comb(n,k) for k in range(min(w,l)+1))/2**n)
        a=r['primary']
        require((a['wins'],a['losses'],a['ties'])==(w,l,len(delta)-n),'discordance counts')
        require(math.isclose(a['delta'],sum(delta)/len(delta)) and math.isclose(a['p'],p),'exact test')
        require(a['outcome']==('Inconclusive' if p>=.05 else 'Improved' if w>l else 'Declined'),'conclusion')
    else:
        require(r['primary'] is None,'development only')
    return len(rows)

if __name__=='__main__':
    print('Verified plan, selection and rankings for',verify(Path(__file__).resolve().parent),'questions.')
