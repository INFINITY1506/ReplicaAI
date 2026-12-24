import csv
import io
import re
import threading
import uuid
import zipfile

from flask import Blueprint, abort, jsonify, request, send_file
import corpus as c

study=Blueprint('study',__name__)
lock=threading.Lock()
active=None

GUIDE="""# ReplicaAI | Research evidence benchmark

Source: Dasigi et al., QASPER v0.3 development set
https://aclanthology.org/2021.naacl-main.365/
https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz

Use python verify_study.py to recompute point estimates, paired selection and rank
checks from results.json without an API, models or other dependencies. It does
not verify the input annotations or bootstrap intervals independently. For a fresh
study, use the Papers tab in the supplied ReplicaAI source. The data archive is
checksum-checked and cached on first use. Input documents are not in this export.

Candidates are distinct body paragraphs in original order after whitespace
normalization. Abstracts, captions and images are excluded. Gold is the union
of exact matched paragraphs across answerable annotations. Questions without
such a match are excluded. Position ranks paragraphs in document order. Unigrams
uses per-paper TF-IDF cosine similarity. Bigrams adds word pairs. Section-aware
prepends the section heading before the same unigram and bigram transform.
Ties retain document order. All rankings stop at five paragraphs.

Each paper contributes the question with the smallest SHA-256 of ReplicaAI-7:
followed by question ID. Papers are ordered by the same rule on the arXiv ID.
The first N distinct papers form the paired cohort. Both models see only the
question (600 characters) and the same ordered top five Section-aware candidates
(100 heading and 700 body characters per passage). A selected passage moves to
first place. Remaining order is unchanged. No reference labels enter the prompt.
Failures receive zero credit. Hit@1 and Hit@5 count questions with any matched
gold passage. MRR@5 is mean reciprocal rank of the first match, zero if absent.
Reranking cannot recover evidence outside the shortlist. The full comparison uses
Unigrams as baseline, the paired comparison uses Section-aware. Intervals use
2,000 paired percentile bootstrap resamples of whole papers, seed 42.
These are descriptive results on one NLP corpus, not answer accuracy, retrieval
of figures, independent model training, or successful experimental reproductions.
"""
def bundle(doc):
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        def table(name,rows):
            b=io.StringIO()
            w=csv.DictWriter(b,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
            z.writestr(name,b.getvalue())
        z.write(c.STORE/doc['id']/'results.json','results.json')
        z.write(c.ROOT/'verify_study.py','verify_study.py')
        z.writestr('README.md',GUIDE)
        z.writestr('prompt.txt',c.PROMPT)
        table('metrics.csv',[dict(cohort=key,**item) for key in ['full','paired'] for item in doc[key]])
        table('papers.csv',[dict(arxiv=key,url='https://arxiv.org/abs/'+key,
              title=("'" if p['title'].startswith(('=','+','-','@')) else '')+p['title'],
              paragraphs=p['paragraphs'],eligible=p['eligible']) for key,p in doc['papers'].items()])
        table('ranks.csv',[dict(paper=r['paper'],qid=r['qid'],method=m,first_match=c.hits(r,m),
              selected=r['qid'] in doc['selected'],failed=m in r.get('errors',{}))
              for r in doc['rows'] for m in r['rankings']])
    out.seek(0)
    return out

def folder(key):
    if not re.fullmatch('qasper60|[0-9a-f]{32}',key) or not (c.STORE/key/'status.json').is_file():
        abort(404)
    return c.STORE/key

@study.get('/study.js')
def script():
    return send_file(c.ROOT/'study.js')

@study.get('/studies')
def history():
    items=[]
    for path in sorted(c.STORE.glob('*/status.json'),key=lambda p:p.stat().st_mtime,reverse=True)[:20]:
        status=c.read(path)
        if status['status']=='running' and active!=status['id']:
            status.update(status='interrupted',stage='Interrupted run. Start a new study.')
        items.append(status)
    return jsonify(items)

@study.post('/studies/start')
def start():
    global active
    raw=request.get_json()
    if not isinstance(raw,dict) or raw.get('models') not in [[],c.MODELS,[c.MODELS[0]],[c.MODELS[1]]] or raw.get('count') not in [60,120,281] or type(raw.get('count'))!=int:
        return jsonify(error='Choose a supported study configuration.'),400
    with lock:
        if active:
            return jsonify(error='A study is running.'),409
        key=uuid.uuid4().hex
        path=c.STORE/key
        path.mkdir(parents=True)
        c.save(path/'status.json',dict(id=key,status='running',stage='Starting',done=0,total=281,seconds=0,created=c.datetime.now(c.timezone.utc).isoformat()))
        active=key
        def job():
            global active
            try:
                c.run(path,raw['models'],raw['count'])
            finally:
                with lock:
                    active=None
        threading.Thread(target=job,daemon=True).start()
    return jsonify(id=key),202

@study.post('/studies/<key>/cancel')
def cancel(key):
    if active!=key:
        return jsonify(error='Run has already ended.'),409
    (folder(key)/'cancel').touch()
    return jsonify(ok=True)

@study.get('/studies/<key>/<action>')
def view(key,action):
    path=folder(key)
    if not (path/'results.json').exists():
        abort(409)
    doc=c.read(path/'results.json')
    if action=='results':
        return jsonify(doc)
    if action=='export':
        return send_file(bundle(doc),as_attachment=True,download_name='ReplicaAI-study-'+key[:8]+'.zip',mimetype='application/zip')
    if action=='evidence':
        row=next((r for r in doc['rows'] if r['qid']==request.args.get('qid')),None)
        if not row:
            abort(404)
        question,body,sections=c.context(row)
        extra={}
        for filename in ['results.json','qwen.json']:
            results=c.ROOT/'semantic_run'/filename
            if results.exists():
                match=next((r for r in c.read(results)['rows'] if r['qid']==row['qid']),None)
                if match:
                    extra.update({k:v for k,v in match['rankings'].items() if k in
                                  ['Dense','Hybrid','Reranked','Phase 8 + Qwen']})
        ids=sorted(set(row['gold']+sum(row['rankings'].values(),[])+sum(extra.values(),[])))
        return jsonify(question=question,phase8=extra,passages={i:dict(text=body[i],section=sections[i]) for i in ids})
    abort(404)
