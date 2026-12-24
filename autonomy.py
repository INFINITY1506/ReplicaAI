"""Source-grounded, bounded experiment execution. No uploaded program is executed."""
import hashlib
import io
import re
import subprocess
from flask import request, jsonify, send_file
from pypdf import PdfReader
import generator
import corpus
import semantic
import benchmark
import requests

URL=benchmark.SOURCE.split('#')[0]
DIGEST='ccc312c69cece7b7f2abc0380e58dafbd641fc3b9ca9f6299f622079df07b035'

def document(form,files):
    source=form.get('source','')
    if source=='example':
        cache=corpus.ROOT/'.corpus'/'cofi.pdf'
        cache.parent.mkdir(exist_ok=True)
        raw=cache.read_bytes() if cache.exists() else requests.get(URL,timeout=30).content
        if hashlib.sha256(raw).hexdigest()!=DIGEST:
            raise RuntimeError('The publisher file is unavailable or changed. Upload a trusted PDF instead.')
        if not cache.exists():
            cache.write_bytes(raw)
        name=URL
    elif source=='text':
        text=form.get('text','').strip()
        if not text or len(text)>180000:
            raise ValueError('Paste up to 180,000 characters.')
        return [text],'Pasted text',hashlib.sha256(text.encode()).hexdigest()
    elif source=='pdf' and 'paper' in files:
        raw=files['paper'].read()
        name=files['paper'].filename[:180]
    else:
        raise ValueError('Choose a text PDF or paste the methods and results.')
    try:
        reader=PdfReader(io.BytesIO(raw))
        if len(reader.pages)>60:
            raise ValueError()
        pages=[page.extract_text() or '' for page in reader.pages]
        if not any(p.strip() for p in pages):
            raise ValueError()
    except Exception:
        raise ValueError('Use a searchable PDF of up to 60 pages.')
    return pages,name,hashlib.sha256(raw).hexdigest()

def chunks(pages):
    result=[]
    for i,page in enumerate(pages,1):
        lines=page.splitlines()
        acc=[]
        for line in lines:
            if sum(map(len,acc))+len(line)>1100 and acc:
                result.append((i,'\n'.join(acc)))
                acc=acc[-2:] if sum(map(len,acc[-2:]))<240 else []
            while len(line)>1100:
                result.append((i,line[:1100]))
                line=line[990:]
            if line.strip():
                acc.append(line.strip())
        if acc:
            result.append((i,'\n'.join(acc)))
    if not result or len(result)>350:
        raise ValueError('Use a shorter text selection with the relevant methods and results.')
    return result

def table_specs(page):
    """Parse a labeled 1-NN column from paired accuracy/memory tables."""
    lines=[corpus.norm(x) for x in page.splitlines() if x.strip()]
    out=[]
    for i,line in enumerate(lines):
        header=line.upper().split()
        if header.count('1-NN')!=1 or i+1>=len(lines):
            continue
        context=' '.join(lines[max(0,i-5):i]).lower()
        if not all(k in context for k in ('leave-one-out','accuracy','%')):
            continue
        if len(re.findall(r'(?i)\bAcc\s+Mem\b',lines[i+1]))!=len(header):
            continue
        col=header.index('1-NN')
        for row in lines[i+2:]:
            values=row.split()
            if len(values)<1+2*len(header) or not all(re.fullmatch(r'\d+(?:\.\d+)?',s) for s in values[1:]):
                break
            if values[0] not in ('Iris','Wine'):
                continue
            out.append(dict(config=dict(dataset=values[0],model='KNN',param=1,scale='Raw',seed=42,
                protocol='Leave one out',target=float(values[1+2*col])),
                evidence=[line,lines[i+1],row],assumptions=['Raw features and Euclidean distance are baseline assumptions. Scaling is tested separately. Seed unused.']))
    return out

def explicit(text,extract):
    # Require a single protocol, score, model, parameter and randomization policy.
    t=corpus.norm(text).lower()
    fields=extract(text)['fields']
    issues=[]
    if 'belief function combination' in t or re.search(r'\b(?:cnn|svm|transformer|random forest|mlp|mnist|neural network|pca|manhattan|weighted|oversampl\w*)\b',t):
        issues.append('Other architectures or preprocessing require manual review.')
    protocols=re.findall(r'\b(?:\d+[- ]fold|leave[- ]one[- ]out|loocv|\d+\s*[:/]\s*\d+|80% train)\b',t)
    if len(set(protocols))!=1:
        issues.append('Need one explicit evaluation protocol.')
    if len(set(re.findall(r'\b\d+(?:\.\d+)?\s*%',t)))!=1:
        issues.append('Need one unambiguous percentage score.')
    if re.search(r'unscaled|without scaling|raw features',t) and re.search(r'standardi[sz]ed|standardscaler|z-score',t):
        issues.append('Conflicting preprocessing descriptions.')
    if len(set(re.findall(r'(?:seed|random_state)\s*[=:]?\s*(\d+)',t)))>1:
        issues.append('Multiple random seeds.')
    if fields.get('protocol')=='Leave one out' and fields.get('model')!='Decision tree':
        fields.setdefault('seed',42)
    for k in ['dataset','model','protocol','scale','seed','target','param']:
        if k not in fields and not (k=='param' and fields.get('model')=='Gaussian NB'):
            issues.append('Missing or ambiguous '+k+'.')
    params={'KNN':r'(?:\bk\s*=\s*|n_neighbors\s*=\s*)(\d+)|\b(\d+)[ -]?nn\b',
            'Decision tree':r'(?:max_depth|depth)\s*=\s*(\d+)',
            'Logistic regression':r'\bc\s*=\s*(\d+(?:\.\d+)?)'}
    if fields.get('model') in params:
        found={next(v for v in m.groups() if v) for m in re.finditer(params[fields['model']],t)}
        if len(found)>1:
            issues.append('Multiple model parameter values.')
    if issues:
        return [],issues
    return [dict(config=fields,evidence=[corpus.norm(text)[:1100]],
                 assumptions=['Uses ReplicaAI scikit-learn defaults. Non-LOO splits are stratified and shuffled. Scaling is fit on training folds.'])],[]

def plan(pages,parts,ranks,extract,allow_raw):
    page_ids=list(dict.fromkeys(parts[i][0] for i in ranks))
    tables=[]
    for i in page_ids:
        for item in table_specs(pages[i-1]):
            item['pages']=[i]
            tables.append(item)
    if tables:
        if not allow_raw:
            return [],['A results table was identified. Enable the raw-feature baseline assumption to compare its 1-NN rows.']
        if len(tables)>2 or len({t['config']['dataset'] for t in tables})!=len(tables):
            return [],['Conflicting table rows. Isolate one table.']
        return tables,[]
    selected='\n'.join(parts[i][1] for i in sorted(set(ranks)))
    specs,issues=explicit(selected,extract)
    if specs:
        all_specs,_=explicit('\n'.join(pages),extract)
        if not all_specs or specs[0]['config']!=all_specs[0]['config']:
            return [],['The retrieved method conflicts with the full document. Paste one isolated experiment.']
        specs[0]['pages']=page_ids
    return specs,issues

def execute(specs,experiment):
    verified=[]
    for spec in specs:
        cfg=generator.settings(spec['config'])
        check=generator.verify(cfg,experiment)
        verified.append(dict(**{k:v for k,v in spec.items() if k!='config'},config=cfg,verification=check))
    return verified

def run_document(pages,name,digest,query,extract,experiment,lock,auto,raw):
    parts=chunks(pages)
    questions=[query] if not auto else ['Which datasets, classification accuracy, evaluation protocol and classifier settings are reported in the experimental results table?',
        'What data preprocessing, split, seed and hyperparameters were used for classification?']
    ranks=semantic.retrieve([p[1] for p in parts],['']*len(parts),questions)
    top=list(dict.fromkeys(i for r in ranks for i in r['Reranked']))
    doc=dict(source=name,sha256=digest,pageCount=len(pages),questions=questions,
             passages=[dict(page=parts[i][0],text=parts[i][1],id=i) for i in top],rankings=ranks,
             runs=[],issues=[],status='search')
    if auto:
        specs,issues=plan(pages,parts,top,extract,raw)
        doc.update(issues=issues,status='review')
        if specs:
            with lock:
                try:
                    doc['runs']=execute(specs,experiment)
                    doc['status']='verified' if all(r['verification']['passed'] for r in doc['runs']) else 'mismatch'
                except (KeyError,ValueError,TypeError,OverflowError):
                    doc['issues']=['The extracted settings exceed the supported runner limits.']
    return doc

def install(app,experiment,extract,lock):
    @app.get('/autonomy.js')
    def ui():
        return send_file(corpus.ROOT/'autonomy.js')

    @app.post('/autonomy')
    def auto_run():
        try:
            pages,name,digest=document(request.form,request.files)
            query=request.form.get('query','').strip()
            auto=request.form.get('action')=='run'
            if not auto and not 1<=len(query)<=500:
                raise ValueError('Enter a research question of at most 500 characters.')
            doc=run_document(pages,name,digest,query,extract,experiment,lock,auto,request.form.get('baseline')=='yes')
            return jsonify(doc)
        except (ValueError,RuntimeError,ImportError,OSError,subprocess.TimeoutExpired) as e:
            return jsonify(error=str(e)[:220] or 'Could not process this source.'),400

    @app.get('/semantic-results')
    def metrics():
        result=corpus.read(semantic.OUT/'results.json')
        if (semantic.OUT/'qwen.json').exists():
            result['comparison']=corpus.read(semantic.OUT/'qwen.json')
        return jsonify(result)
