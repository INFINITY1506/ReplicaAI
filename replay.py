"""ReplicaAI data replay. Run: python replay.py study.json input.csv
Dependencies: scikit-learn==1.7.0 numpy==2.2.5 scipy==1.14.1
"""
import csv
import hashlib
import io
import json
import math
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import sklearn
from sklearn import metrics as m
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier, GradientBoostingRegressor)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.model_selection import (KFold, StratifiedKFold, GroupKFold, TimeSeriesSplit,
    train_test_split, GroupShuffleSplit, LeaveOneOut)
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.svm import SVC, SVR, LinearSVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

MODELS = {
    'classification': {'Random forest':RandomForestClassifier,'Extra trees':ExtraTreesClassifier,
        'Gradient boosting':GradientBoostingClassifier,'Decision tree':DecisionTreeClassifier,
        'SVM':SVC,'Linear SVM':LinearSVC,'KNN':KNeighborsClassifier,
        'Logistic regression':LogisticRegression,'Gaussian NB':GaussianNB,'Multinomial NB':MultinomialNB},
    'regression': {'Random forest':RandomForestRegressor,'Extra trees':ExtraTreesRegressor,
        'Gradient boosting':GradientBoostingRegressor,'Decision tree':DecisionTreeRegressor,
        'SVM':SVR,'KNN':KNeighborsRegressor,'Linear regression':LinearRegression,
        'Ridge':Ridge,'Lasso':Lasso,'Elastic net':ElasticNet},
    'clustering': {'K-means':KMeans}
}
METRICS = {'classification':['Accuracy','Macro F1','Weighted F1','Balanced accuracy','ROC AUC'],
           'regression':['RMSE','MAE','MSE','R2'], 'clustering':['Silhouette','Adjusted Rand']}
LIMITS = {'n_estimators':(1,500),'max_depth':(1,100),'n_neighbors':(1,500),
          'C':(1e-8,1e6),'alpha':(0,1e6),'learning_rate':(1e-6,5),
          'n_clusters':(2,100),'max_iter':(1,5000),'min_samples_split':(2,500),
          'min_samples_leaf':(1,500),'l1_ratio':(0,1),'n_init':(1,50),'degree':(1,8),
          'epsilon':(0,10000),'var_smoothing':(0,10)}
ENUMS = {'kernel':['linear','rbf','poly','sigmoid'],'weights':['uniform','distance'],
         'gamma':['scale','auto'],'class_weight':['balanced'],'max_features':['sqrt','log2']}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dense_arff(text):
    names,rows,nominal=[],[],[]
    started=False
    for line in text.splitlines():
        line=line.strip()
        if not line or line.startswith('%'):
            continue
        if not started:
            if line.lower()=='@data':
                started=True
                continue
            if line.lower().startswith('@relation '):
                continue
            match=re.fullmatch(r"""@attribute\s+("[^"]+"|'[^']+'|[^\s'"]+)\s+(.+)""",line,re.I)
            require(match and len(names)<200,'Unsupported ARFF header or too many attributes.')
            key,kind=match.groups()
            names.append(key.strip("'\""))
            if kind.startswith('{') and kind.endswith('}'):
                nominal.append(names[-1])
            else:
                require(kind.lower() in ('numeric','integer','real','string'),'Unsupported ARFF attribute type.')
            continue
        require(not line.startswith('{'),'Sparse ARFF is unsupported. Choose dense tabular data.')
        quote="'" if re.search(r"(?:^|,)\s*'",line) and '"' not in line else '"'
        row=next(csv.reader([line],skipinitialspace=True,quotechar=quote,strict=True))
        require(len(row)==len(names) and len(rows)<50000 and (len(rows)+1)*len(names)<=1500000,
                'ARFF row width or dataset size exceeds the supported limits.')
        rows.append(['' if v.strip()=='?' else v for v in row])
    return names,rows,nominal


def read(raw, config):
    require(0 < len(raw) <= 12*1024*1024, 'Choose a nonempty UTF-8 dataset up to 12 MB.')
    text = raw.decode('utf-8-sig')
    fmt = config['format']
    nominal=[]
    if fmt=='arff':
        names,rows,nominal=dense_arff(text)
    elif fmt in ('json','jsonl'):
        records = json.loads(text) if fmt=='json' else [json.loads(s) for s in text.splitlines() if s.strip()]
        require(isinstance(records,list) and records and all(isinstance(x,dict) for x in records),
                'Use a JSON array of records or one JSON object per line.')
        names = list(dict.fromkeys(k for row in records for k in row))
        require(len(names)<=200 and len(names)*len(records)<=1500000,'Too many columns or cells.')
        rows = [[r.get(k) for k in names] for r in records]
    else:
        reader = csv.reader(io.StringIO(text,newline=''),delimiter={'csv':',','tsv':'\t','semicolon':';'}[fmt],strict=True)
        names = next(reader,[])
        rows = []
        for row in reader:
            if not row: continue
            require(len(row)==len(names),f'Row {reader.line_num} has the wrong number of fields.')
            rows.append(row)
            require(len(rows)*len(names)<=1500000,'Limit the file to 1.5 million cells.')
    names = [s.strip() for s in names]
    require(1<=len(names)<=200 and all(names) and len(set(names))==len(names),'Provide unique, nonempty column headers.')
    require(4<=len(rows)<=50000,'Use 4 to 50,000 data rows.')
    require(all(not isinstance(x,(list,dict)) for row in rows for x in row),'Flatten nested JSON fields first.')
    table = np.array([['' if x is None else str(x).strip() for x in row] for row in rows],dtype=object)
    return names, table, nominal


def numeric(column):
    try:
        values = np.array([float(x) for x in column if x!=''])
        return bool(values.size and np.isfinite(values).all())
    except (ValueError, OverflowError):
        return False


def describe(raw, config):
    names,table,nominal=read(raw,config)
    return dict(rows=len(table),sha256=hashlib.sha256(raw).hexdigest(),models={k:list(v) for k,v in MODELS.items()},
        metrics=METRICS,columns=[dict(name=name,numeric=name not in nominal and numeric(col),unique=len(set(col)),missing=int(sum(col=='')))
                               for name,col in zip(names,table.T)])


def estimator(config):
    cls=MODELS[config['task']][config['model']]
    options=cls().get_params()
    args=config['params'].copy()
    for key,v in args.items():
        require(key in options, f'{key} is unavailable for {config["model"]}.')
        if key in LIMITS:
            lo,hi=LIMITS[key]
            require(type(v) in (int,float) and lo<=v<=hi, f'{key} must be between {lo} and {hi}.')
        else:
            require(v in ENUMS.get(key,[]),f'Unsupported setting for {key}.')
    if 'random_state' in options: args['random_state']=config['seed']
    if 'n_jobs' in options: args['n_jobs']=1
    if 'max_iter' in options and cls in (LinearSVC,LogisticRegression,Lasso,ElasticNet):
        args.setdefault('max_iter',1000)
    return cls(**args)


def splits(config, y, table, names):
    idx=np.arange(len(y))
    kind=config['split']
    k=config['folds']
    seed=config['seed']
    size=config['testPercent']/100
    require(0<size<1 and 2<=k<=20, 'Check the number of folds and test fraction.')
    if kind=='Holdout':
        yield train_test_split(idx,test_size=size,random_state=seed,stratify=y if config['stratify'] else None)
    elif kind=='Chronological':
        cut=len(y)-math.ceil(size*len(y))
        yield idx[:cut],idx[cut:]
    elif kind=='Predefined':
        values=np.char.lower(table[:,names.index(config['splitColumn'])].astype(str))
        require(set(values)=={'train','test'},'Split column must contain exactly train and test labels.')
        yield idx[values=='train'],idx[values=='test']
    elif kind in ('Group folds','Group holdout'):
        groups=table[:,names.index(config['splitColumn'])]
        require('' not in groups,'Group identifiers cannot be missing.')
        cv=GroupKFold(n_splits=k) if kind=='Group folds' else GroupShuffleSplit(1,test_size=size,random_state=seed)
        yield from cv.split(idx,y,groups)
    elif kind=='Forward folds':
        yield from TimeSeriesSplit(n_splits=k).split(idx)
    elif kind=='Leave one out':
        require(len(y)<=300,'Leave-one-out is limited to 300 rows.')
        yield from LeaveOneOut().split(idx)
    else:
        require(kind=='Cross-validation','Choose an evaluation protocol.')
        cv=StratifiedKFold if config['stratify'] else KFold
        shuffle=config['shuffle']
        yield from cv(n_splits=k,shuffle=shuffle,random_state=seed if shuffle else None).split(idx,y)


def score(metric,y,pred,prob=None):
    if metric=='ROC AUC':
        require(prob is not None and len(set(y))==2,'ROC AUC requires both binary classes in each evaluation.')
        return float(m.roc_auc_score(y,prob))
    if metric in ('Macro F1','Weighted F1'):
        return float(m.f1_score(y,pred,average=metric.split()[0].lower(),zero_division=0))
    fn={'Accuracy':m.accuracy_score,'Balanced accuracy':m.balanced_accuracy_score,
        'MAE':m.mean_absolute_error,'MSE':m.mean_squared_error,
        'RMSE':m.root_mean_squared_error,'R2':m.r2_score}[metric]
    return float(fn(y,pred))


def run(raw,c):
    digest=hashlib.sha256(raw).hexdigest()
    require(c['sha256']==digest,'Dataset fingerprint differs from the study manifest.')
    names,table,nominal=read(raw,c)
    task,metric=c['task'],c['metric']
    require(metric in METRICS[task],'Metric and task disagree.')
    require(type(c['seed']) is int and 0<=c['seed']<2**32,'Use a valid seed.')
    features=c['features']
    target=c['target']
    require(features and len(set(features))==len(features),'Select one or more distinct features.')
    require(not target or target not in features,'Remove the target from the features.')
    if c.get('splitColumn'):
        require(c['splitColumn'] not in features and target!=c['splitColumn'],'Exclude the split or group column.')
    x=table[:,[names.index(n) for n in features]].copy()
    y=table[:,names.index(target)].astype(str) if target else None
    if task!='clustering' or metric=='Adjusted Rand':
        require(y is not None and '' not in y,'Select a complete target column.')
    if task=='regression':
        y=y.astype(float)
        require(np.isfinite(y).all(),'Targets must be finite numbers.')
    if task=='classification':
        require(2<=len(set(y))<=100,'Classification needs 2 to 100 distinct labels.')
    num=[]; cat=[]; transforms=[]
    for i,name in enumerate(features):
        col=x[:,i]
        if name==c.get('textColumn'):
            transforms.append(('text',TfidfVectorizer(max_features=3000,sublinear_tf=True),i))
        elif name not in nominal and name not in c.get('categorical',[]) and numeric(col):
            num.append(i)
            x[:,i]=[float(v) if v else np.nan for v in col]
        else:
            require(len(set(col))<=200, f'Exclude {name} or mark it as text. Too many categories.')
            cat.append(i)
    if num:
        ops=[SimpleImputer(strategy='median',keep_empty_features=True)]
        if c['scale']=='Standardized':ops.append(StandardScaler())
        if c['scale']=='Min-max':ops.append(MinMaxScaler())
        transforms.append(('numeric',make_pipeline(*ops),num))
    if cat:
        transforms.append(('category',OneHotEncoder(handle_unknown='ignore'),cat))
    require(c['scale'] in ('Raw','Standardized','Min-max'),'Invalid scaling.')
    model=estimator(c)
    if c['model']=='Gaussian NB':
        require(not cat and not c.get('textColumn'),'Gaussian NB requires numeric inputs in this runner.')
    pipe=make_pipeline(ColumnTransformer(transforms,sparse_threshold=1),model)
    pred=[]; actual=[]; prob=[]; indices=[]; folds=[]; notes=[]
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('once')
        if task=='clustering':
            require('n_clusters' in c['params'],'Specify n_clusters.')
            labels=pipe.fit_predict(x)
            require(1<len(set(labels))<len(x),'Clusters must separate the samples.')
            value=float(m.adjusted_rand_score(y,labels) if metric=='Adjusted Rand' else
                        m.silhouette_score(pipe[0].transform(x),labels,sample_size=min(len(x),3000),random_state=c['seed']))
            indices=list(range(len(x))); pred=labels.tolist()
        else:
            for train,test in splits(c,y,table,names):
                require(len(train)>0 and len(test)>0 and not np.intersect1d(train,test).size,'Invalid split.')
                pipe.fit(x[train],y[train])
                out=pipe.predict(x[test])
                probs=None
                if metric=='ROC AUC':
                    require(len(pipe.classes_)==2,'Only binary ROC AUC is supported.')
                    probs=pipe.decision_function(x[test]) if hasattr(pipe,'decision_function') else pipe.predict_proba(x[test])[:,1]
                    prob.extend(probs.tolist())
                indices.extend(test.tolist()); actual.extend(y[test].tolist()); pred.extend(out.tolist())
                if len(test)>1 and not (metric=='ROC AUC' and len(set(y[test]))!=2):
                    folds.append(score(metric,y[test],out,probs))
            require(len(indices)==len(set(indices)),'Duplicate test rows detected.')
            value=score(metric,actual,pred,prob or None)
            if c.get('average')=='Fold mean':
                require(folds and len(folds)==c['folds'] and c['split'] in ('Cross-validation','Group folds','Forward folds'),
                        'Fold mean requires a valid score for every fold.')
                value=float(np.mean(folds))
        notes=list(dict.fromkeys(str(w.message)[:200] for w in captured))[:5]
    require(math.isfinite(value) and all(map(math.isfinite,folds)),'Metric undefined. Check labels and split sizes.')
    reference=c.get('reference')
    result=dict(score=value,metric=metric,reference=reference,gap=None if reference is None else value-reference,
        rows=len(x),tested=len(indices),foldScores=folds,sha256=digest,warnings=notes,
        versions=dict(python=sys.version.split()[0],numpy=np.__version__,sklearn=sklearn.__version__),
        numeric=[features[i] for i in num],categorical=[features[i] for i in cat],
        estimator=str(model),predictions=pred,testIndices=indices)
    if task=='classification':
        classes=sorted(set(y))
        result.update(labels=classes,confusion=m.confusion_matrix(actual,pred,labels=classes).tolist())
        if prob:result.update(positiveClass=classes[1],decisionScores=prob)
    return result


if __name__=='__main__':
    manifest=json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
    result=run(Path(sys.argv[2]).read_bytes(),manifest['config'])
    saved=manifest['result']
    result['comparison']=dict(sameTestRows=result['testIndices']==saved['testIndices'],
                               sameVersions=result['versions']==saved['versions'],
                               scoreMatches=math.isclose(result['score'],saved['score'],abs_tol=1e-8,rel_tol=1e-8))
    print(json.dumps(result,indent=2,allow_nan=False))
