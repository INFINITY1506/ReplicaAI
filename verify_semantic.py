"""Recompute retrieval point estimates from exported rankings without dependencies."""
import json
import math
from pathlib import Path

def verify():
    root=Path(__file__).resolve().parent/'semantic_run'
    data=json.loads((root/'results.json').read_text(encoding='utf8'))
    qwen=json.loads((root/'qwen.json').read_text(encoding='utf8'))
    index={r['qid']:r for r in data['rows']}
    chosen=[index[k] for k in data['selected']]
    def check(ok):
        if not ok:
            raise ValueError('Rankings and reported metrics disagree.')
    check(len(index)==len(data['rows'])==888 and len(chosen)==len(qwen['rows'])==276)
    check([r['qid'] for r in qwen['rows']]==data['selected'])
    for old,new in zip(chosen,qwen['rows']):
        check(old['gold']==new['gold'] and old['paper']==new['paper'])
        check(set(old['rankings']['Reranked'])==set(new['rankings']['Phase 8 + Qwen']) or 'errors' in new)
    for rows,table in [(data['rows'],data['full']),(chosen,data['paired']),(qwen['rows'],qwen['metrics'])]:
        for result in table:
            method=result['method']
            ranks=[next((i for i,k in enumerate(r['rankings'][method][:5],1) if k in r['gold']),0) for r in rows]
            check(ranks.count(1)==result['correct'] and result['n']==len(rows))
            for field,total in [('hit1',ranks.count(1)),('hit5',sum(bool(i) for i in ranks)),('mrr',sum(1/i for i in ranks if i))]:
                check(math.isclose(result[field],total/len(rows)))
            print(method,result['correct'],'/',len(rows))
    print('Verified retrieval point estimates.')
if __name__=='__main__':
    verify()
