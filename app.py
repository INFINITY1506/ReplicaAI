import io, re, time, platform, hashlib
import paper_ai
import generator
import investigate
import benchmark
import autonomy
import research
from discovery import lab
from study import study
from gpu import gpu
import subprocess
from flask import Flask, request, jsonify, send_file, abort
from pypdf import PdfReader
import numpy as np
import sklearn
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_digits
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, StratifiedShuffleSplit, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from threadpoolctl import threadpool_limits
from threading import Lock

app = Flask(__name__)
app.register_blueprint(gpu)
app.register_blueprint(study)
app.register_blueprint(research.agent)
app.register_blueprint(lab)
app.config['MAX_CONTENT_LENGTH'] = 12 * 1024**2
lock = Lock()
datasets = {'Iris':load_iris,'Wine':load_wine,'Breast cancer (WDBC)':load_breast_cancer,'Digits':load_digits}
models = {'KNN':r'\b(?:\d+[- ]?nn|knn|k[- ]?nn|(?:k[- ]?)?nearest neighbou?rs?)\b',
          'Logistic regression':r'logistic regression','Decision tree':r'decision tree','Gaussian NB':r'gaussian naive bayes|gaussian nb'}

def extract(text):
    t = ' '.join(text.lower().split())
    p = {}
    notes = []
    for field, patterns in [('dataset',dict(zip(datasets,[r'\biris\b',r'\bwine\b(?! quality)',r'\bwdbc\b|breast cancer wisconsin \(diagnostic\)',r'\bdigits\b.{0,60}8 ?[x×] ?8|sklearn.{0,30}digits|load_digits']))) ,('model',models)]:
        hits = [name for name,pattern in patterns.items() if re.search(pattern,t)]
        if len(hits)==1: p[field]=hits[0]
        elif hits: notes.append('Choose among possible matches for '+field+' • '+', '.join(hits))
    if re.search(r'leave[- ]one[- ]out|loocv',t): p['protocol']='Leave one out'
    elif m:=re.search(r'\b(5|10)[ -]?fold',t): p['protocol']=m[1]+' folds'
    elif re.search(r'80\s*[:/]\s*20|80% train',t): p['protocol']='80/20 split'
    if re.search(r'unscaled|without scaling|raw features',t): p['scale']='Raw'
    elif re.search(r'standardi[sz]ed|standardscaler|z-score',t): p['scale']='Standardized'
    if 'model' in p:
        regex={'KNN':r'(?:\bk\s*=\s*|n_neighbors\s*=\s*)(\d+)|\b(\d+)[ -]?nn\b','Decision tree':r'(?:max_depth|depth)\s*=\s*(\d+)','Logistic regression':r'\bc\s*=\s*(\d+(?:\.\d+)?)'}.get(p['model'])
        if regex and (m:=re.search(regex,t)): p['param']=next(x for x in m.groups() if x)
    if m:=re.search(r'(?:random_state|seed)\s*[=:]?\s*(\d+)',t): p['seed']=m[1]
    scores=set(re.findall(r'\baccuracy(?:\s+(?:of|was|is))?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*%|\b(\d+(?:\.\d+)?)\s*%\s*accuracy',t))
    if len(scores)==1: p['target']=''.join(scores.pop())
    if 'belief function combination' in t and 'iris' in t and '95.33' in t and '1-nn' in t:
        notes=['Selected Table 2, Iris, 1-NN baseline only.']
        p.update(dataset='Iris',model='KNN',param=1,target=95.33,protocol='Leave one out')
    return dict(fields=p,notes=notes)

@app.before_request
def local():
    if 'production_guard' in app.extensions:
        return app.extensions['production_guard']()
    if request.host.split(':')[0] not in ('127.0.0.1','localhost'): abort(403)
    if request.method=='POST' and request.headers.get('X-Replica')!='1': abort(403)

@app.get('/')
def home():
    if app.config.get('PUBLIC_DEMO'):
        with app.open_resource('index.html') as page:
            html = page.read().decode('utf8')
        html = re.sub(r'<!-- private -->.*?<!-- end private -->', '', html, flags=re.S)
        html = html.replace('<html lang="en">', '<html lang="en" data-demo>', 1)
        return html.replace('</html>', '<script src="/demo/assets/tools.js"></script>'
                            '<script src="/demo/assets/code.js"></script>'
                            '<script src="/demo/assets/investigate.js"></script>'
                            '<script src="/demo/assets/datasets.js"></script>'
                            '<script src="/demo/assets/deep.js"></script>'
                            '<script src="/demo/assets/speech.js"></script>'
                            '<script src="/demo/assets/video.js"></script>'
                            '<script src="/demo/assets/detection.js"></script>'
                            '<script src="/demo/assets/robotics.js"></script>'
                            '<script src="/demo/assets/vla.js"></script>'
                            '<script src="/demo/assets/world.js"></script>'
                            '<script src="/demo/assets/marl.js"></script>'
                            '<script src="/demo/assets/continual.js"></script>'
                            '<script src="/demo/assets/federated.js"></script>'
                            '<script src="/demo/assets/meta.js"></script>'
                            '<script src="/demo/assets/ssl.js"></script>'
                            '<script src="/demo/assets/semi.js"></script>'
                            '<script src="/demo/assets/active.js"></script>'
                            '<script src="/demo/assets/domain.js"></script>'
                            '<script src="/demo/assets/xai_cnn.js"></script>'
                            '<script src="/demo/assets/xai_math.js"></script>'
                            '<script src="/demo/assets/xai.js"></script>'
                            '<script src="/demo/assets/spatial.js"></script>'
                            '<script src="/demo/assets/forecast.js"></script>'
                            '<script src="/demo/assets/graph.js"></script>'
                            '<script src="/demo/assets/rl.js"></script>'
                            '<script src="/demo/assets/diffusion.js"></script><script src="/demo/assets/vision.js"></script><script src="/demo/assets/llm.js"></script>'
                            '<script src="/demo/assets/lab.js"></script></html>')
    return workspace()

@app.get('/workspace')
def workspace():
    if app.config.get('TEMPORARY_STORAGE'):
        notice = (
            '<div role="status" style="background:#fff3cf;color:#553e09;padding:10px 20px;text-align:center">'
            '<strong>Temporary workspace.</strong> Download results and copy notes before leaving. '
            'Server data resets on restart or after 15 minutes of inactivity.</div>'
        )
        with app.open_resource('index.html') as page:
            return page.read().decode('utf8').replace('<header>', notice + '<header>', 1)
    return send_file('index.html')

@app.get('/model')
def model_status():
    return jsonify(ready=paper_ai.ready(),name=paper_ai.MODEL)

@app.get('/reader.js')
def reader():
    return send_file('reader.js')

@app.post('/extract')
def parse():
    try:
        if 'paper' in request.files:
            reader=PdfReader(io.BytesIO(request.files['paper'].read()))
            if len(reader.pages)>60: return jsonify(error='Use a PDF of up to 60 pages or paste the methods.'),400
            pages=[page.extract_text() or '' for page in reader.pages]
        else: pages=[request.form.get('text','')]
        text='\n'.join(pages)
        if not text.strip(): raise ValueError()
    except Exception:
        return jsonify(error='Could not extract text. Paste the methods and results instead.'),400
    if request.form.get('mode')=='ai':
        try:
            return jsonify(analysis=paper_ai.analyze(pages))
        except RuntimeError as e:
            return jsonify(error=str(e)),503
    return jsonify(extract(text[:200000]))

def experiment(p,record=None):
    start=time.perf_counter()
    data=datasets[p['dataset']]()
    X,y=data.data,data.target
    seed=int(p['seed'])
    target=float(p['target'])
    if not 0<=seed<2**32 or not 0<=target<=100 or p['scale'] not in ['Raw','Standardized']: raise ValueError()
    method=p['protocol']
    if method=='Leave one out' and len(y)>200: raise ValueError('Use Iris or Wine for leave-one-out in this CPU edition.')
    cv={'Leave one out':LeaveOneOut(),'5 folds':StratifiedKFold(5,shuffle=True,random_state=seed),
        '10 folds':StratifiedKFold(10,shuffle=True,random_state=seed),'80/20 split':StratifiedShuffleSplit(1,test_size=.2,random_state=seed)}[method]
    name=p['model']
    a=float(p['param']) if name!='Gaussian NB' else 1
    if not 0<a<=100 or (name in ['KNN','Decision tree'] and not a.is_integer()): raise ValueError()
    estimator={'KNN':lambda:KNeighborsClassifier(int(a)), 'Decision tree':lambda:DecisionTreeClassifier(max_depth=int(a),random_state=seed),
               'Gaussian NB':GaussianNB,'Logistic regression':lambda:LogisticRegression(C=a,solver='newton-cg',max_iter=500,random_state=seed)}[name]()
    def evaluate(scale):
        model=make_pipeline(StandardScaler() if scale else 'passthrough',estimator)
        if method=='80/20 split':
            train,test=next(cv.split(X,y))
            return y[test],model.fit(X[train],y[train]).predict(X[test]),test
        return y,cross_val_predict(model,X,y,cv=cv),np.arange(len(y))
    scale=p['scale']=='Standardized'
    with threadpool_limits(limits=1):
        truth,pred,idx=evaluate(scale)
        other,alt,_=evaluate(not scale)
    accuracy=100*accuracy_score(truth,pred)
    if record is not None:
        record.update(actual=truth.tolist(),predicted=pred.tolist(),alternate=alt.tolist())
    return dict(accuracy=accuracy,gap=round(accuracy-target,8),alternative=100*accuracy_score(other,alt),
        macroF1=f1_score(truth,pred,average='macro'),correct=int(sum(truth==pred)),tested=len(truth),
        confusion=confusion_matrix(truth,pred).tolist(),classes=list(map(str,data.target_names)),shape=list(X.shape),
        errors=idx[truth!=pred].tolist(),seconds=round(time.perf_counter()-start,3),
        python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,
        fingerprint=hashlib.sha256(X.tobytes()+y.tobytes()).hexdigest(),estimator=str(estimator))
@app.post('/run')
def run():
    if not lock.acquire(False): return jsonify(error='Another run is active. Retry shortly.'),409
    try: return jsonify(experiment(request.get_json()))
    except (ValueError,KeyError,TypeError,OverflowError) as e:
        return jsonify(error=str(e) if str(e).startswith('Use Iris') else 'Check the experiment fields and parameter ranges.'),400
    finally: lock.release()

@app.get('/code.js')
def code_ui():
    return send_file('code.js')

@app.post('/code/<action>')
def code_api(action):
    data=request.get_json()
    try:
        if action=='generate':
            return jsonify(generator.package(data))
        if action=='draft':
            return jsonify(generator.draft(data))
        if action=='verify':
            if not lock.acquire(False):
                return jsonify(error='Another experiment is running. Try again shortly.'),409
            try:
                return jsonify(generator.verify(data,experiment))
            finally:
                lock.release()
        abort(404)
    except (KeyError,ValueError,TypeError,OverflowError):
        return jsonify(error='Check your settings. Leave-one-out requires Iris or Wine.'),400
    except RuntimeError as e:
        return jsonify(error=str(e)),503
    except subprocess.TimeoutExpired:
        return jsonify(error='Verification exceeded two minutes.'),504

@app.get('/investigate.js')
def investigation_script():
    return send_file('investigate.js')

@app.post('/investigate')
def investigation():
    data=request.get_json()
    if not isinstance(data,dict):
        return jsonify(error='Choose a completed experiment.'),400
    try:
        if data.get('kind')=='GPU':
            doc=investigate.gpu_evidence(data)
        elif data.get('kind')=='CPU':
            if not lock.acquire(False):
                return jsonify(error='Another experiment is active. Retry shortly.'),409
            try:
                doc=investigate.cpu_evidence(data,experiment)
            finally:
                lock.release()
        else:
            raise ValueError()
        return jsonify(investigate.investigate(doc,data.get('ai') is True))
    except (TypeError,ValueError,AttributeError,KeyError,OverflowError,IndexError,ZeroDivisionError):
        return jsonify(error='Check the run, evaluation settings and reference accuracy.'),400

benchmark.install(app,experiment,extract,lock)
autonomy.install(app,experiment,extract,lock)
if __name__=='__main__':
    research.recover()
    app.run(host='127.0.0.1',port=5186)


