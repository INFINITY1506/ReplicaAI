"""Verify the exported study with Python's standard library. No model calls."""
import hashlib
import json
import math
from pathlib import Path

def require(value,msg):
    if not value:
        raise ValueError('Study check failed: '+msg)

def verify(doc):
    papers=doc['papers']
    rows=doc['rows']
    seen=set()
    counts=dict.fromkeys(papers,0)
    def check_table(sample,table,baseline):
        for entry in table:
            name=entry['method']
            ranks=[next((i for i,j in enumerate(row['rankings'][name],1) if j in row['gold']),0) for row in sample]
            n=len(sample)
            correct=ranks.count(1)
            require(entry['n']==n and entry['papers']==len({r['paper'] for r in sample}),name)
            require(correct==entry['correct'] and math.isclose(correct/n,entry['hit1']),name+' hit1')
            require(math.isclose(sum(i>0 for i in ranks)/n,entry['hit5']),name+' hit5')
            require(math.isclose(sum(1/i for i in ranks if i)/n,entry['mrr']),name+' mrr')
            ref=sum(bool(set(r['rankings'][baseline][:1])&set(r['gold'])) for r in sample)
            require(math.isclose(entry['delta'],(correct-ref)/n,abs_tol=1e-10),name+' difference')
    for r in rows:
        require(r['qid'] not in seen,'duplicate question')
        seen.add(r['qid'])
        counts[r['paper']]+=1
        limit=papers[r['paper']]['paragraphs']
        require(r['gold'] and all(0<=i<limit for i in r['gold']),'gold')
        for k,v in r['rankings'].items():
            require(len(v)==len(set(v)) and all(0<=i<limit for i in v),'indices')
            if k in doc['models']:
                require(set(v)==set(r['rankings']['Section-aware']) or (not v and k in r.get('errors',{})),'shortlist')
    require(all(counts[p]==papers[p]['eligible'] for p in papers),'paper counts')
    chosen=[r for r in rows if r['qid'] in doc['selected']]
    require(len(chosen)==len(doc['selected'])==len({r['paper'] for r in chosen}),'paired cohort')
    def digest(s):
        return hashlib.sha256(('ReplicaAI-7:'+s).encode()).digest()
    one={}
    for row in sorted(rows,key=lambda r:digest(r['qid'])):
        one.setdefault(row['paper'],row['qid'])
    require([one[k] for k in sorted(one,key=digest)[:len(chosen)]]==doc['selected'],'selection')
    check_table(rows,doc['full'],'Unigrams')
    check_table(chosen,doc['paired'],'Section-aware')
    print('Verified',len(rows),'questions across',sum(n>0 for n in counts.values()),'papers and',len(chosen),'paired cases.')

if __name__=='__main__':
    verify(json.loads(Path(__file__).with_name('results.json').read_text(encoding='utf8')))
