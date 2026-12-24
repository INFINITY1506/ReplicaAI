"""Hold the Phase 7 Qwen model, question set and selection prompt fixed."""
import time
import corpus as c
import semantic

def compare():
    old=c.read(semantic.PRIOR)
    new=c.read(semantic.OUT/'results.json')
    prior={r['qid']:r for r in old['rows']}
    current={r['qid']:r for r in new['rows']}
    model=c.MODELS[0]
    metadata=next(m for m in c.paper_ai.call('tags')['models'] if m['name']==model)
    if metadata['digest']!=old['modelDigests'][model]:
        raise RuntimeError('Qwen model differs from Phase 7.')
    t=time.monotonic()
    rows=[]
    for qid in old['selected']:
        a,b=prior[qid],current[qid]
        if a['gold']!=b['gold'] or a['paper']!=b['paper']:
            raise ValueError('Source mismatch')
        candidates=b['rankings']['Reranked']
        row=dict(paper=a['paper'],qid=qid,gold=a['gold'],rankings={
            'Phase 7 + Qwen':a['rankings'][model],'Phase 8 + Qwen':[],'MiniLM':candidates})
        try:
            row['rankings']['Phase 8 + Qwen']=c.rerank(dict(paper=a['paper'],qid=qid,rankings={'Section-aware':candidates}),model)
        except (KeyError,ValueError,RuntimeError,TypeError) as e:
            row['errors']={'Phase 8 + Qwen':str(e)[:150]}
        rows.append(row)
        if len(rows)%50==0:print(len(rows),flush=True)
    out=dict(model=model,digest=metadata['digest'],seconds=time.monotonic()-t,rows=rows,
             metrics=c.summarize(rows,list(rows[0]['rankings']),'Phase 7 + Qwen'))
    c.save(semantic.OUT/'qwen.json',out)
    print(out['metrics'])
if __name__=='__main__':
    compare()
