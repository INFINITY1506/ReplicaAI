"""Bounded search on validation data. Only frozen settings reach final evaluation."""
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import warnings

ROOT=Path(__file__).resolve().parent
sys.path.append(str(ROOT/'.agentlibs'))
import numpy as np
import optuna
import sklearn
from sklearn import datasets
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

LOAD={'Iris':datasets.load_iris,'Wine':datasets.load_wine,'Digits':datasets.load_digits,
      'Breast cancer (WDBC)':datasets.load_breast_cancer}

def write(path,obj):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,allow_nan=False,indent=2),encoding='utf8')
    for _ in range(30):
        try:
            temp.replace(path)
            return
        except PermissionError:
            time.sleep(.03)
    raise OSError('Unable to save study state.')

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def pipeline(cfg):
    seed=cfg['seed']
    a=cfg['param']
    model={'KNN':lambda:KNeighborsClassifier(int(a)),
           'Decision tree':lambda:DecisionTreeClassifier(max_depth=int(a),random_state=seed),
           'Logistic regression':lambda:LogisticRegression(C=a,solver='newton-cg',max_iter=500,random_state=seed),
           'Gaussian NB':lambda:GaussianNB(var_smoothing=a)}[cfg['model']]()
    return make_pipeline(StandardScaler() if cfg['scale']=='Standardized' else 'passthrough',model)

def split(cfg):
    X,y=LOAD[cfg['dataset']](return_X_y=True)
    train,test=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=cfg['seed'])
    return X,y,train,test

def cpu_validation(cfg,X,y):
    cv=StratifiedKFold(5,shuffle=True,random_state=cfg['seed'])
    with warnings.catch_warnings(record=True) as ws:
        result=cross_validate(pipeline(cfg),X,y,cv=cv,scoring='accuracy',return_train_score=True,error_score='raise')
    val=result['test_score']*100
    return dict(score=float(val.mean()),sd=float(val.std(ddof=1)),train=float(100*result['train_score'].mean()),
                folds=val.tolist(),warnings=list(dict.fromkeys(str(w.message)[:240] for w in ws)))

def cpu_final(cfg):
    X,y,train,test=split(cfg)
    pred=pipeline(cfg).fit(X[train],y[train]).predict(X[test])
    return dict(correct=int((pred==y[test]).sum()),tested=len(test),accuracy=100*accuracy_score(y[test],pred),
                macroF1=f1_score(y[test],pred,average='macro'),confusion=confusion_matrix(y[test],pred).tolist(),
                testRows=test.tolist(),predictions=pred.tolist())

def space(cfg):
    if 'arch' in cfg:
        return dict(lr=sorted(set([.0001,.0003,.001,.003,.01,.03,cfg['lr']])),
                    batch=sorted(set([32,64,128,256,cfg['batch']])))
    choices={'KNN':[1,3,5,7,9,11,15,21,31],'Decision tree':[1,2,3,4,5,6,8,12,20],
             'Logistic regression':[.001,.01,.1,1.,10.,100.],
             'Gaussian NB':[1e-12,1e-10,1e-9,1e-7,1e-5,.001,.01,.1]}
    result={'param':sorted(set(choices[cfg['model']]+[cfg['param']]))}
    if cfg['model']!='Decision tree':
        result['scale']=['Raw','Standardized']
    return result

def probe(cfg,initial):
    if 'arch' in cfg:
        high=initial['history'][-1]['valLoss']>initial['history'][0]['valLoss'] or cfg['lr']>=.01
        lr=max(.000001,cfg['lr']/3) if high else min(.1,cfg['lr']*3)
        return dict(cfg,lr=lr),('A lower learning rate may stabilize updates.' if high else
                               'Larger updates may improve learning within the same epoch budget.')
    if cfg['model']=='Decision tree':
        over=initial['train']-initial['score']>5 or cfg['param']>=20
        depth=max(1,int(cfg['param'])//2) if over and cfg['param']>1 else min(100,int(cfg['param'])+2)
        return dict(cfg,param=depth),('A shallower tree may reduce the training and validation gap.' if depth<cfg['param']
                                       else 'Allowing extra splits may reduce underfitting.')
    return dict(cfg,scale='Raw' if cfg['scale']=='Standardized' else 'Standardized'),(
        'Check whether changing feature scaling alone improves validation accuracy.')

def diagnosis(trial):
    if 'error' in trial:
        return 'Training failed. Lower the learning rate and retry within budget.'
    if 'history' in trial:
        h=trial['history']
        if h[-1]['valLoss']>min(x['valLoss'] for x in h)*1.1:
            return 'Validation loss rose after its minimum. Retain the earlier checkpoint.'
        if len(h)>1 and h[-1]['valLoss']<h[0]['valLoss']:
            return 'Validation loss decreased across the training window.'
        return 'The learning curve does not establish an improvement.'
    if trial['train']-trial['score']>5:
        return 'Training exceeds validation by over 5 pp. Check model complexity.'
    if trial['sd']>5:
        return 'Fold accuracy varies by more than 5 pp in sample standard deviation.'
    return 'No training–validation gap above 5 pp detected.'

def train(folder,cfg,stop):
    import train_gpu as gpu
    folder.mkdir(exist_ok=True)
    write(folder/'config.json',cfg)
    gpu.ROOT=folder
    gpu.started=time.monotonic()
    gpu.state={'status':'running','history':[]}
    stats=gpu.run(validation_only=True,stop_file=stop)
    if not stats: raise InterruptedError()
    best=stats['history'][stats['bestEpoch']-1]
    return dict(score=best['valAccuracy'],bestEpoch=best['epoch'],history=stats['history'],
                device=stats['device'],sizes=stats['sizes'],cuda=stats['cuda'],torch=stats['torch'])

def gpu_final(path):
    import train_gpu as gpu
    gpu.ROOT=path
    gpu.state={'history':[]}
    original=gpu.update
    gpu.update=lambda **kw:None
    try:
        return gpu.run(evaluate=True)
    finally:
        gpu.update=original

def render(s):
    b,w=s['trials'][0],s['trials'][s['winner']]
    lines=['# ReplicaAI research report',s['created'],s['protocol'],
           'Selection used validation accuracy only. Ties retain the earlier trial.',
           '## Decision',s['decision'],s['stopReason'],
           f"Baseline validation {b['score']:.3f}% · selected {w['score']:.3f}%",
           f"Baseline test {s['baseline']['accuracy']:.3f}% · selected {s['final']['accuracy']:.3f}%",
           f"Test difference {s['testDelta']:+.3f} percentage points. {s['final']['tested']} test examples.",
           s['interpretation'],'## Trials']
    for t in s['trials']:
        lines.extend([f"### Trial {t['number']} · {t['origin']}",t['hypothesis'],
                      json.dumps(t['config'],sort_keys=True),
                      t['error'] if 'error' in t else f"Validation {t['score']:.3f}% · {t['outcome']}",t['diagnosis']])
    lines.extend(['## Limits','Single split and finite search budget. Prior exposure to these datasets and repeated studies can bias conclusions. These results describe a tuning experiment, not an independent replication of a paper.'])
    return '\n\n'.join(lines)+'\n'

def run(folder):
    s=read(folder/'status.json')
    base=s['config']
    gpu='arch' in base
    start=time.monotonic()
    stop=folder/'cancel'
    def save(stage):
        s.update(stage=stage,seconds=round(time.monotonic()-start,2))
        write(folder/'status.json',s)
    def check():
        if stop.exists(): raise InterruptedError()
    try:
        check()
        s.update(status='running',versions=dict(python=platform.python_version(),optuna=optuna.__version__,
                numpy=np.__version__,sklearn=sklearn.__version__))
        save('Preparing validation split')
        if not gpu:
            X,y,tr,te=split(base)
            s.update(sizes=[len(tr),len(te)],fingerprint=hashlib.sha256(X.tobytes()+y.tobytes()).hexdigest())
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=base['seed'],n_startup_trials=3))
        bounds=space(base)
        seen=set()
        best=None
        stale=0
        s['stopReason']='Trial budget reached.'
        for n in range(s['budget']):
            check()
            preset=None
            if n==0:
                preset=base
                origin='Baseline'
                hypothesis='Measure the starting configuration under the same validation protocol as all retries.'
            elif n==1:
                preset,hypothesis=probe(base,s['trials'][0])
                origin='Controlled probe'
            elif gpu and 'error' in s['trials'][-1]:
                failed=s['trials'][-1]['config']
                preset=dict(failed,lr=max(.000001,failed['lr']/10))
                origin='Recovery'
                hypothesis='Retry the failed configuration with smaller updates.'
            elif n==2 and s.get('memory'):
                preset=s['memory']['config']
                origin='Memory'
                hypothesis='Recheck the previous validation winner on this split.'
            if preset is not None:
                token=json.dumps(preset,sort_keys=True)
                if token in seen or any(preset[k] not in v for k,v in bounds.items()):
                    preset=None
            if preset is None:
                origin='Optuna TPE'
                hypothesis='Test a new learning rate and batch combination.' if gpu else 'Test an alternative model setting selected from validation history.'
            else:
                study.enqueue_trial({k:preset[k] for k in bounds})
            for attempt in range(40):
                trial=study.ask()
                cfg=dict(base,**{k:trial.suggest_categorical(k,v) for k,v in bounds.items()})
                token=json.dumps(cfg,sort_keys=True)
                if token not in seen: break
                study.tell(trial,state=optuna.trial.TrialState.PRUNED)
            else:
                s['stopReason']='No new candidate found after 40 duplicate proposals.'
                break
            seen.add(token)
            record=dict(number=n+1,origin=origin,hypothesis=hypothesis,config=cfg)
            save(f"Trial {n+1} of {s['budget']} · {origin}")
            try:
                if gpu:
                    record.update(train(folder/f'trial-{n+1}',cfg,stop))
                else:
                    record.update(cpu_validation(cfg,X[tr],y[tr]))
                if not math.isfinite(record['score']):raise ValueError('Non-finite validation result')
                study.tell(trial,record['score'])
                if best is None or record['score']>best['score']+1e-9:
                    best=record
                    stale=0
                    s['winner']=n
                    record['outcome']='New validation leader' if n else 'Starting point'
                else:
                    stale+=1
                    record['outcome']='Retained previous leader'
            except (ValueError,RuntimeError) as exc:
                study.tell(trial,state=optuna.trial.TrialState.FAIL)
                if n==0: raise
                record.update(error=str(exc)[:250],outcome='Failed')
                stale+=1
            record['diagnosis']=diagnosis(record)
            s['trials'].append(record)
            save('Reviewing validation evidence')
            if stale>=4:
                s['stopReason']='Four consecutive trials without improvement.'
                break
        check()
        # Freeze the decision before any held-out evaluation.
        s['decision']=f"Selected trial {best['number']}." if s['winner'] else 'Retained the baseline. No validation improvement.'
        write(folder/'selection.json',dict(config=best['config'],number=best['number'],validation=best['score'],
                                            trials=s['trials'],versions=s['versions']))
        save('Selection frozen · evaluating held-out data')
        def evaluate(t):
            return gpu_final(folder/f"trial-{t['number']}") if gpu else cpu_final(t['config'])
        s['baseline']=evaluate(s['trials'][0])
        s['final']=evaluate(best) if s['winner'] else s['baseline']
        s['testDelta']=round(s['final']['accuracy']-s['baseline']['accuracy'],8)
        s['interpretation']=('Validation gains did not transfer to this test split.' if s['winner'] and s['testDelta']<=0 else
            'The selected configuration scored higher on this test split.' if s['testDelta']>0 else 'No configuration change was made.')
        (folder/'report.md').write_text(render(s),encoding='utf8')
        s['status']='completed'
        save('Report ready')
    except InterruptedError:
        s['status']='cancelled'
        save('Cancelled')
    except Exception as exc:
        s['status']='failed'
        save(str(exc)[:350] or type(exc).__name__)
        raise

if __name__=='__main__':
    with threadpool_limits(limits=1):
        if sys.argv[1]=='--evaluate':
            frozen=read(ROOT/'selection.json')
            if 'arch' in frozen['config']:
                gpu_final(ROOT/f"trial-{frozen['number']}")
            else:
                print(json.dumps(cpu_final(frozen['config'])))
        else:
            run(Path(sys.argv[1]).resolve())
