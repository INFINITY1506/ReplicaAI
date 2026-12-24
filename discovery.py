import csv
import io
import json
import re
import sqlite3
import threading
import uuid
import zipfile
from flask import Blueprint,request,send_file,abort,jsonify
import corpus as c
import discovery_engine as engine
from discovery_paper import article
from verify_discovery import verify

lab=Blueprint('discovery',__name__)
guard=threading.Lock()
active=None
FOCI=['general evidence retrieval','methods and sections','numerical evidence']

def studies():
    result=[]
    for file in engine.STORE.glob('*/status.json'):
        s=c.read(file)
        if s['status']=='running' and s['id']!=active:
            s.update(status='interrupted',stage='Server stopped before completion')
        result.append(s)
    return sorted(result,key=lambda s:s['created'],reverse=True)

def path(key):
    if not re.fullmatch('[0-9a-f]{32}',key) or not (engine.STORE/key/'status.json').exists():
        abort(404)
    return engine.STORE/key

def database():
    engine.STORE.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(engine.STORE/'knowledge.sqlite',timeout=10)
    db.execute('CREATE VIRTUAL TABLE IF NOT EXISTS kb USING fts5(kind,title,body,ref UNINDEXED)')
    return db

def rebuild():
    db=database()
    try:
        with db:
            db.execute("DELETE FROM kb WHERE kind != 'Note'")
            insert=lambda *row:db.execute('INSERT INTO kb VALUES (?,?,?,?)',row)
            phase8=c.read(c.ROOT/'semantic_run'/'results.json')
            for key,metadata in phase8['papers'].items():
                insert('Paper',metadata['title'],f"QASPER development · {key} · {metadata['eligible']} eligible questions",key)
            for info in studies():
                if info['status']!='completed': continue
                doc=c.read(path(info['id'])/'results.json')
                kind='Test' if doc['test'] else 'Development'
                if doc['test']:
                    for row in doc['rows']:
                        insert('Paper',row['title'],'QASPER held-out · '+row['paper'],row['paper'])
                for proposal in doc['dev']:
                    rule=proposal['rule']
                    summary=f"{rule['id']} · {' + '.join(rule['signals'])} · {rule['strength']}"
                    score=proposal['metrics']['hit1']
                    body=f"{kind} study · {doc['focus']} · {rule['reason']} Development Hit@1 {score:.2%}."
                    if rule==doc['winner']:
                        body+=' Selected.'
                        if doc['test']:
                            body+=f" {doc['primary']['outcome']} · p = {doc['primary']['p']:.4f}."
                    insert('Hypothesis',summary,body,doc['id'])
            for file in (c.ROOT/'research_runs').glob('*/status.json'):
                item=c.read(file)
                if item['status']=='completed' and not item.get('exploratory'):
                    cfg=item['config']
                    insert('Experiment',cfg['dataset']+' · '+cfg.get('arch',cfg.get('model','')),
                        f"Seed {cfg['seed']} · {item['decision']} {item['interpretation']} Test change {item['testDelta']:+.2f} pp.",item['id'])
    finally:
        db.close()

def search(query,kind,offset):
    db=database()
    try:
        if not db.execute("SELECT 1 FROM kb WHERE kind='Hypothesis' LIMIT 1").fetchone():
            rebuild()
        terms=re.findall(r'\w+',query.lower())[:8]
        where=[]
        args=[]
        if terms:
            where.append('kb MATCH ?')
            args.append(' AND '.join('"'+t+'"*' for t in terms))
        if kind:
            where.append('kind=?')
            args.append(kind)
        sql=' FROM kb'+(' WHERE '+' AND '.join(where) if where else '')
        count=db.execute('SELECT COUNT(*)'+sql,args).fetchone()[0]
        rows=db.execute('SELECT kind,title,body,ref'+sql+(' ORDER BY rank' if terms else ' ORDER BY rowid DESC')+' LIMIT 12 OFFSET ?',args+[offset]).fetchall()
        return dict(count=count,items=[dict(zip(['kind','title','body','ref'],r)) for r in rows])
    finally:db.close()

def run(folder,focus,ai,test):
    global active
    try:
        previous=[]
        for info in studies():
            if info['status']=='completed':
                entry=c.read(path(info['id'])/'results.json')
                previous.extend([dict(signals=x['rule']['signals'],strength=x['rule']['strength'],
                                      devHits=x['metrics']['correct']) for x in entry['dev']])
                if len(previous)>=9:break
        engine.run(folder,focus,ai,test,previous)
        if c.read(folder/'status.json')['status']=='completed':
            rebuild()
    except Exception as exc:
        s=c.read(folder/'status.json')
        if s['status']=='running':
            s.update(status='failed',stage=str(exc)[:180])
            c.save(folder/'status.json',s)
    finally:
        with guard:active=None

@lab.get('/discovery.js')
def js():
    return send_file(c.ROOT/'discovery.js')

@lab.get('/discovery')
def index():
    return jsonify(studies=studies(),locked=engine.LOCK.exists(),focus=FOCI)

@lab.post('/discovery/start')
def start():
    global active
    data=request.get_json()
    if not isinstance(data,dict) or data.get('focus') not in FOCI or type(data.get('ai'))!=bool or type(data.get('test'))!=bool:
        return jsonify(error='Choose a supported study design.'),400
    with guard:
        if active:return jsonify(error='Another discovery study is running.'),409
        if data['test'] and engine.LOCK.exists():
            return jsonify(error='The held-out split has already been reserved. Use development mode.'),409
        key=uuid.uuid4().hex
        folder=engine.STORE/key
        folder.mkdir(parents=True)
        c.save(folder/'status.json',dict(id=key,focus=data['focus'],created=engine.now(),status='running',
            test=data['test'],stage='Preparing study',done=0,total=0))
        active=key
        threading.Thread(target=run,args=(folder,data['focus'],data['ai'],data['test']),daemon=True).start()
    return jsonify(id=key),202

@lab.post('/discovery/<key>/cancel')
def cancel(key):
    if key!=active:return jsonify(error='Study already finished.'),409
    (path(key)/'cancel').touch()
    return jsonify(ok=True)

@lab.get('/discovery/library')
def library():
    return jsonify(search(request.args.get('q','')[:120],request.args.get('kind',''),max(0,min(50000,request.args.get('offset',0,type=int)))))

@lab.post('/discovery/library')
def note():
    raw=request.get_json()
    if not isinstance(raw,dict) or not all(isinstance(raw.get(k),str) and 0<len(raw[k].strip())<=limit for k,limit in [('title',150),('body',3000)]):
        return jsonify(error='Enter a note title and text.'),400
    db=database()
    try:
        with db:db.execute('INSERT INTO kb VALUES (?,?,?,?)',('Note',raw['title'],raw['body'],uuid.uuid4().hex))
    finally:db.close()
    return jsonify(ok=True)

@lab.post('/discovery/reindex')
def reindex():
    rebuild()
    return jsonify(ok=True)

@lab.get('/discovery/<key>/<action>')
def report(key,action):
    folder=path(key)
    if c.read(folder/'status.json')['status']!='completed':abort(409)
    result=c.read(folder/'results.json')
    if action=='summary':
        doc={k:v for k,v in result.items() if k!='rows'}
        doc['plan']=c.read(folder/'plan.json')['plan']
        return jsonify(doc)
    html=article(folder)
    if action=='paper':
        return send_file(io.BytesIO(html.encode()),mimetype='text/html',download_name='ReplicaAI-paper.html',
                         as_attachment=request.args.get('download')=='1')
    if action!='archive':abort(404)
    verify(folder)
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ('results.json','plan.json','design.json'):
            z.write(folder/name,name)
        z.write(c.ROOT/'verify_discovery.py','verify_discovery.py')
        z.writestr('paper.html',html)
        b=io.StringIO()
        writer=csv.writer(b)
        writer.writerow(['arxiv','question','baseline_rank','candidate_rank','outcome'])
        for r in result['rows']:
            a=c.hits(r,engine.BASE)
            v=c.hits(r,engine.PROPOSAL)
            writer.writerow([r['paper'],r['qid'],a,v,'tie' if (a==1)==(v==1) else 'win' if v==1 else 'loss'])
        z.writestr('pairs.csv',b.getvalue())
        z.writestr('README.md','''# ReplicaAI discovery export

Extract all files and run python verify_discovery.py with Python 3.12.
The standard-library verifier checks internal consistency of the saved design,
selection, ranking metrics, and, where applicable, feature-based reordering
and exact two-sided test. It does not rerun neural inference, confirm source
annotations, verify timestamps externally or recompute bootstrap intervals.
In pairs.csv rank 0 means no reference match in the shortlist. The outcome
refers to a change in top-rank correctness. Read paper.html for methods.
''')
    buf.seek(0)
    return send_file(buf,mimetype='application/zip',as_attachment=True,download_name='Discovery-'+key[:8]+'.zip')
