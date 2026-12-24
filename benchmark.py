"""Fixed, versioned benchmark. Never use a reported score to pick a configuration."""
import csv
import hashlib
import io
import json
import platform
import re
import statistics
import threading
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
from flask import abort, jsonify, request, send_file
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import generator
import paper_ai

ROOT=Path(__file__).resolve().parent
STORE=ROOT/'benchmarks'
SOURCE='https://www.cs.bilkent.edu.tr/~guvenir/publications/CSAIJ_29_3_263.pdf#page=16'
REFERENCES={'Iris':95.33,'Wine':94.94}
MODELS={'KNN':5,'Logistic regression':1,'Decision tree':5,'Gaussian NB':None,'Majority':None}
SEEDS=[17,42,73]
CASES=[
    ('Iris, 3-NN, standardized features, 5-fold cross-validation, seed 19. Accuracy 94%.',
     dict(dataset='Iris',model='KNN',scale='Standardized',param=3,protocol='5 folds',seed=19,target=94)),
    ('We classified Wine with a decision tree (max_depth=6). Raw features, 80/20 split, seed 8. Accuracy was 91.5%.',
     dict(dataset='Wine',model='Decision tree',param=6,scale='Raw',protocol='80/20 split',seed=8,target=91.5)),
    ('On the WDBC dataset, logistic regression with C=0.5 obtained 96.1% accuracy under 10-fold cross-validation. Features were standardized, seed 31.',
     dict(dataset='Breast cancer (WDBC)',model='Logistic regression',param=.5,scale='Standardized',protocol='10 folds',seed=31,target=96.1)),
    ('Using Gaussian naive Bayes on the sklearn Digits 8x8 dataset with raw features, 5-fold cross-validation and seed 12 gave 81% accuracy.',
     dict(dataset='Digits',model='Gaussian NB',scale='Raw',protocol='5 folds',seed=12,target=81)),
    ('Each Iris flower was held out in turn. A single nearest neighbor assigned its label. The fraction classified correctly was 96%.',
     dict(dataset='Iris',model='KNN',protocol='Leave one out',param=1,target=96)),
    ('For Wine classification, we trained a logistic regression model. The authors did not report accuracy or a random seed.',
     dict(dataset='Wine',model='Logistic regression')),
]
guard=threading.Lock()
active=None

def score(expected,fields):
    correct=[]
    for key,value in expected.items():
        candidate=fields.get(key)
        if isinstance(value,(int,float)):
            try:
                candidate=float(candidate)
            except (TypeError,ValueError):
                continue
        if candidate==value:
            correct.append(key)
    return dict(correct=len(correct),total=len(expected),missed=sorted(set(expected)-set(correct)),
                extra=sorted(set(fields)-set(expected)),exact=len(correct)==len(expected)==len(fields))

def summary(rows):
    groups=[]
    for name in MODELS:
        items=[r for r in rows if r['model']==name]
        if not items:
            continue
        detail=[]
        for dataset in generator.LOADERS:
            part=[r for r in items if r['dataset']==dataset]
            values=[r['accuracy'] for r in part]
            if not values:
                continue
            detail.append(dict(dataset=dataset,mean=statistics.mean(values),
                               sd=statistics.stdev(values) if len(values)>1 else None,
                               f1=statistics.mean(r['macroF1'] for r in part)))
        groups.append(dict(model=name,accuracy=statistics.mean(d['mean'] for d in detail),
                           f1=statistics.mean(d['f1'] for d in detail),datasets=detail))
    return sorted(groups,key=lambda g:-g['accuracy'])

def extraction_summary(rows):
    result=[]
    for engine in dict.fromkeys(row['engine'] for row in rows):
        part=[r for r in rows if r['engine']==engine]
        result.append(dict(engine=engine,correct=sum(r['correct'] for r in part),total=sum(r['total'] for r in part),
            extras=sum(len(r['extra']) for r in part),exact=sum(r['exact'] for r in part),cases=len(part),
            failures=sum(bool(r.get('error')) for r in part),seconds=sum(r['seconds'] for r in part)))
    return result

def save(folder,name,data):
    temp=folder/(name+'.tmp')
    temp.write_text(json.dumps(data,allow_nan=False,indent=2),encoding='utf8')
    for i in range(30):
        try:
            temp.replace(folder/name)
            return
        except PermissionError:
            time.sleep(.03)
    raise RuntimeError('Cannot write benchmark file.')

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def worker(folder,experiment,extract,cpu_lock,ai):
    global active
    t=time.monotonic()
    state=read(folder/'status.json')
    predictions={}
    report=dict(version='1.0',id=folder.name,created=state['created'],seeds=SEEDS,models=MODELS,
                source=SOURCE,python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,
                aiRequested=ai,classification=[],published=[],extraction=[],verification=[],splits={},
                code={file:hashlib.sha256((ROOT/file).read_bytes()).hexdigest() for file in
                      ['benchmark.py','app.py','paper_ai.py','generator.py','verify_benchmark.py']})
    def tick(text):
        if (folder/'cancel').exists():
            raise InterruptedError()
        state.update(stage=text,seconds=round(time.monotonic()-t,2))
        save(folder,'status.json',state)
        state['done']+=1
    try:
        for dataset,target in REFERENCES.items():
            tick('Published comparison · '+dataset)
            p=dict(dataset=dataset,model='KNN',protocol='Leave one out',scale='Raw',param=1,seed=42,target=target)
            pred={}
            with cpu_lock:
                r=experiment(p,pred)
            key='paper-'+dataset
            predictions[key]=pred
            report['published'].append(dict(key=key,dataset=dataset,target=target,accuracy=r['accuracy'],
                gap=r['gap'],alternative=r['alternative'],tested=r['tested'],fingerprint=r['fingerprint']))
        for dataset,loader in generator.LOADERS.items():
            X,y=getattr(sklearn.datasets,loader)(return_X_y=True)
            for seed in SEEDS:
                split_key=dataset+'-'+str(seed)
                cv=StratifiedKFold(5,shuffle=True,random_state=seed)
                folds=np.zeros(len(y),dtype=int)
                for i,(_,test) in enumerate(cv.split(X,y)):
                    folds[test]=i
                report['splits'][split_key]=folds.tolist()
                for model,param in MODELS.items():
                    tick(f'{dataset} · {model} · seed {seed}')
                    key=split_key+'-'+model
                    pred={}
                    p=dict(dataset=dataset,model=model,protocol='5 folds',seed=seed,scale='Standardized',param=param,target=0)
                    with cpu_lock:
                        start=time.monotonic()
                        if model=='Majority':
                            out=cross_val_predict(DummyClassifier(strategy='most_frequent'),X,y,cv=cv)
                            pred=dict(actual=y.tolist(),predicted=out.tolist())
                            r=dict(accuracy=100*accuracy_score(y,out),macroF1=f1_score(y,out,average='macro'),
                                   fingerprint=hashlib.sha256(X.tobytes()+y.tobytes()).hexdigest())
                        else:
                            r=experiment(p,pred)
                        elapsed=time.monotonic()-start
                    predictions[key]=pred
                    report['classification'].append(dict(key=key,dataset=dataset,model=model,seed=seed,
                        accuracy=r['accuracy'],macroF1=r['macroF1'],seconds=elapsed,fingerprint=r['fingerprint']))
        for dataset,model in zip(generator.LOADERS,MODELS):
            tick('Verifying generated Python · '+dataset)
            p=dict(dataset=dataset,model=model,protocol='5 folds',seed=42,scale='Standardized',param=MODELS[model],target=0)
            with cpu_lock:
                result=generator.verify(p,experiment)
            report['verification'].append(dict(config=p,**result))
        for engine in (['Rules',paper_ai.MODEL] if ai else ['Rules']):
            for i,(text,expected) in enumerate(CASES,1):
                tick(f'{engine} · extraction case {i}/{len(CASES)}')
                start=time.monotonic()
                error=None
                try:
                    if engine=='Rules':
                        fields=extract(text)['fields']
                    else:
                        items=paper_ai.analyze([text])['experiments']
                        fields=items[0]['fields'] if items else {}
                except (RuntimeError,ValueError,KeyError,TypeError) as exc:
                    error=str(exc)[:160]
                    fields={}
                report['extraction'].append(dict(case=i,engine=engine,text=text,expected=expected,fields=fields,
                    error=error,seconds=time.monotonic()-start,**score(expected,fields)))
        report['ranking']=summary(report['classification'])
        report['extractionSummary']=extraction_summary(report['extraction'])
        report['seconds']=round(time.monotonic()-t,2)
        save(folder,'predictions.json',predictions)
        save(folder,'results.json',report)
        shutil_files=['verify_benchmark.py']
        for filename in shutil_files:
            (folder/filename).write_bytes((ROOT/filename).read_bytes())
        state.update(status='completed',stage='Benchmark complete')
    except InterruptedError:
        state.update(status='cancelled',stage='Benchmark cancelled')
    except Exception as e:
        state.update(status='failed',stage=str(e)[:240] or type(e).__name__)
    finally:
        state['seconds']=round(time.monotonic()-t,2)
        save(folder,'status.json',state)
        with guard:
            active=None

def folder_for(key):
    if not re.fullmatch('[0-9a-f]{32}',key) or not (STORE/key/'status.json').is_file():
        abort(404)
    return STORE/key

def bundle(folder):
    out=io.BytesIO()
    result=read(folder/'results.json')
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        for filename in ('results.json','predictions.json','verify_benchmark.py'):
            z.write(folder/filename,filename)
        for name in ('published','classification','extractionSummary'):
            buffer=io.StringIO()
            rows=result[name]
            writer=csv.DictWriter(buffer,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            z.writestr(name+'.csv',buffer.getvalue())
        z.writestr('README.md',GUIDE)
    out.seek(0)
    return out

GUIDE="""# ReplicaAI benchmark v1.0

Run python verify_benchmark.py in the extracted directory. It recomputes metrics from
saved predictions without training or importing the application. This is an internal
consistency check. Rerun the suite in ReplicaAI to repeat training.

Published targets come from Table 1 of the COFI study at """+SOURCE+"""
The 1-NN leave-one-out comparison assumes raw scikit-learn inputs and Euclidean distance.
Standardization is a separate diagnostic. Dataset revisions and unknown preprocessing
can change the result. Two rows from one paper do not estimate general reproduction success.

The classifier suite uses fixed, untuned settings and stratified five-fold splits shared
by all five methods for seeds 17, 42 and 73. Each score pools out-of-fold predictions.
Scaling is fitted only to training rows. The baseline predicts each training fold's modal class.
Model rankings average each dataset equally. Standard deviations across seeds describe
split sensitivity, not independent uncertainty. F1 is macro-averaged. Timings include the
runner's separate alternate-scaling check for non-dummy models. Do not compare speed.
For regression checks without a reference, target=0 is a placeholder and the gap is ignored.

Six synthetic cases use only the first extracted experiment. Missing or wrong fields
count as misses. Extra fields prevent exact match. Model failures receive zero credit.
This small development set cannot estimate accuracy on real papers. Verification uses
one generated program per classifier, compared against the same sklearn library.
See results.json for settings, raw responses as extracted fields, versions and source digests.
"""

def install(app,experiment,extract,cpu_lock):
    @app.get('/benchmark.js')
    def bench_ui():
        return send_file(ROOT/'benchmark.js')

    @app.post('/bench/start')
    def bench_start():
        global active
        payload=request.get_json()
        if not isinstance(payload,dict) or type(payload.get('ai')) is not bool:
            return jsonify(error='Select a benchmark mode.'),400
        ai=payload['ai']
        with guard:
            if active:
                return jsonify(error='A benchmark is already running.'),409
            folder=STORE/uuid.uuid4().hex
            folder.mkdir(parents=True)
            state=dict(id=folder.name,created=datetime.now(timezone.utc).isoformat(),status='running',
                       stage='Starting',done=0,total=78 if ai else 72,seconds=0,ai=ai)
            save(folder,'status.json',state)
            active=folder.name
            threading.Thread(target=worker,args=(folder,experiment,extract,cpu_lock,ai),daemon=True).start()
        return jsonify(state),202

    @app.get('/bench')
    def bench_list():
        files=sorted(STORE.glob('*/status.json'),key=lambda f:f.stat().st_mtime,reverse=True)
        states=[read(f) for f in files[:20]]
        for s in states:
            if s['status']=='running' and s['id']!=active:
                s.update(status='interrupted',stage='Server restarted')
        return jsonify(states)

    @app.post('/bench/<key>/cancel')
    def bench_stop(key):
        with guard:
            if key!=active:
                return jsonify(error='No active run.'),409
            folder_for(key).joinpath('cancel').touch()
        return jsonify(ok=True)

    @app.get('/bench/<key>/<kind>')
    def bench_report(key,kind):
        folder=folder_for(key)
        if read(folder/'status.json')['status']!='completed':
            abort(409)
        if kind=='download':
            return send_file(bundle(folder),mimetype='application/zip',as_attachment=True,
                             download_name='ReplicaAI-benchmark-'+key[:8]+'.zip')
        if kind=='results':
            return jsonify(read(folder/'results.json'))
        abort(404)
