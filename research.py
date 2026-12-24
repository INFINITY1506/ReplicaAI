"""Local, serialized research queue. Only validated settings reach the worker."""
from datetime import datetime, timezone
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from flask import Blueprint,abort,jsonify,request,send_file
import corpus
import generator
import gpu

agent=Blueprint('agent',__name__)
ROOT=corpus.ROOT
STORE=ROOT/'research_runs'
guard=threading.Lock()
runner=None
workers={}

def validate(raw):
    if not isinstance(raw,dict) or not isinstance(raw.get('config'),dict): raise ValueError()
    if set(raw)-{'config','budget','memory','kind','source'}: raise ValueError()
    cfg=raw['config']
    budget=int(str(raw['budget']))
    if not 2<=budget<=16 or type(raw.get('memory')) is not bool: raise ValueError()
    if raw['kind']=='GPU':
        cfg=gpu.validate(cfg)
        if cfg['epochs']>10 or budget>8: raise ValueError()
        protocol='Fixed train/validation/test split. Select the checkpoint by validation loss within each trial, then the trial by validation accuracy.'
    elif raw['kind']=='CPU':
        if set(cfg)-{'dataset','model','param','scale','seed'}: raise ValueError()
        cfg=generator.settings(dict(cfg,target=0,protocol='5 folds'))
        cfg.pop('target')
        cfg.pop('protocol')
        if cfg['model']=='Gaussian NB':cfg['param']=1e-9
        protocol='Stratified 80/20 split. Five-fold validation on the training portion. Refit frozen settings on the training portion before test evaluation.'
    else: raise ValueError()
    return cfg,budget,protocol

def records():
    files=list(STORE.glob('*/status.json'))
    return sorted([corpus.read(f) for f in files],key=lambda r:r['created'],reverse=True)

def match(cfg,history):
    for r in history:
        before=r['config']
        if r['status']!='completed' or r.get('exploratory'):continue
        if any(before.get(k)!=cfg.get(k) for k in ('model','arch','dataset','epochs','optimizer','seed')):continue
        for t in sorted(r['trials'],key=lambda row:-row.get('score',-1)):
            if 'error' in t: continue
            proposal=dict(cfg,**{k:t['config'][k] for k in ('param','scale','lr','batch') if k in cfg})
            if proposal!=cfg:
                return dict(id=r['id'],config=proposal,score=t['score'])
    return None

def folder(key):
    if not re.fullmatch('[0-9a-f]{32}',key) or not (STORE/key/'status.json').exists():abort(404)
    return STORE/key

def dispatch():
    global runner
    while True:
        with guard:
            jobs=[r for r in records()[::-1] if r['status']=='queued']
            if not jobs:
                runner=None
                return
            s=jobs[0]
            key=s['id']
            path=STORE/key
            using_gpu=s['kind']=='GPU'
            if using_gpu:
                with gpu.lock:
                    if gpu.active is None:gpu.active='agent-'+key
                    else:key=None
            if key:
                s.update(status='running',stage='Starting local worker')
                if s['reuse']:s['memory']=match(s['config'],records())
                corpus.save(path/'status.json',s)
        if not key:
            time.sleep(.8)
            continue
        try:
            with (path/'worker.log').open('w') as log:
                proc=subprocess.Popen([sys.executable,str(ROOT/'research_worker.py'),str(path)],
                      stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,env=dict(os.environ,REPLICA_CACHE=str(ROOT/'.mnist')),
                      creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                workers[key]=proc
                proc.wait()
        finally:
            workers.pop(key,None)
            if using_gpu:
                with gpu.lock:
                    if gpu.active=='agent-'+key: gpu.active=None
            snapshot=corpus.read(path/'status.json')
            if snapshot['status']=='running':
                snapshot.update(status='failed',stage='Worker stopped. Check Optuna and the Python environment in worker.log.')
                corpus.save(path/'status.json',snapshot)

def wake():
    global runner
    if runner is None or not runner.is_alive():
        runner=threading.Thread(target=dispatch,daemon=True)
        runner.start()

def recover():
    with guard:
        for s in records():
            if s['status']=='running':
                # An orphaned worker may still be writing. Do not run the job twice.
                continue
            if s['status']=='queued':
                wake()
                break

@agent.get('/research.js')
def script():
    return send_file(ROOT/'research.js')

@agent.get('/research')
def history():
    with guard:
        items=records()
        for item in items:
            if item['status']=='running' and item['kind']=='GPU':
                path=STORE/item['id']/f"trial-{len(item['trials'])+1}"/'status.json'
                if path.exists():
                    item['live']=corpus.read(path).get('stage','')
        return jsonify(items[:60])

@agent.post('/research/start')
def start():
    body=request.get_json()
    try:
        cfg,budget,protocol=validate(body)
    except (KeyError,ValueError,TypeError,OverflowError):
        return jsonify(error='Invalid settings. Use 2–16 CPU trials or 2–8 GPU trials with at most 10 epochs each.'),400
    with guard:
        if sum(r['status'] in ('queued','running') for r in records())>=6:
            return jsonify(error='Queue is full. Wait for a job to finish.'),409
        uid=uuid.uuid4().hex
        path=STORE/uid
        path.mkdir(parents=True)
        state=dict(id=uid,kind=body['kind'],config=cfg,budget=budget,protocol=protocol,
                   created=datetime.now(timezone.utc).isoformat(),status='queued',stage='Waiting for worker',
                   reuse=body['memory'],trials=[],seconds=0,source=str(body.get('source',''))[:120])
        for filename in ['research_worker.py','train_gpu.py']:
            shutil.copyfile(ROOT/filename,path/filename)
        corpus.save(path/'status.json',state)
        wake()
    return jsonify(id=uid),202

@agent.post('/research/<key>/cancel')
def cancel(key):
    with guard:
        path=folder(key)
        s=corpus.read(path/'status.json')
        if s['status']=='queued':
            s.update(status='cancelled',stage='Removed from queue')
            corpus.save(path/'status.json',s)
        elif s['status']=='running' and not (path/'selection.json').exists():
            (path/'cancel').touch()
        else:
            return jsonify(error='Selection is frozen or the job has ended.'),409
    return jsonify(ok=True)

@agent.get('/research/<key>/download')
def download(key):
    path=folder(key)
    s=corpus.read(path/'status.json')
    if s['status']!='completed':abort(409)
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as out:
        files=['status.json','selection.json','report.md','research_worker.py']
        if s['kind']=='GPU':
            files+=['train_gpu.py']
            for num in sorted({1,s['winner']+1}):
                files.extend(f'trial-{num}/{name}' for name in ['best.pt','config.json'])
        for name in files:out.write(path/name,name)
        deps={'optuna':'optuna','numpy':'numpy','sklearn':'scikit-learn'}
        out.writestr('requirements.txt',''.join(f"{v}=={s['versions'][k]}\n" for k,v in deps.items())+'threadpoolctl\n')
        out.writestr('README.md','''# ReplicaAI research export

Install requirements.txt in a Python environment matching status.json. GPU runs
also require CUDA-enabled PyTorch. Use python research_worker.py --evaluate
to check the selected result. GPU evaluation uses the saved checkpoint. CPU
evaluation refits the selected model on the same training rows. MNIST is
downloaded from the OSSCI mirror if missing. Inspect report.md for the decision,
selection.json for the frozen settings, and status.json for evaluation details.
''')
    buf.seek(0)
    return send_file(buf,mimetype='application/zip',as_attachment=True,download_name='ReplicaAI-research-'+key[:8]+'.zip')
