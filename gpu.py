import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import uuid
import zipfile
from flask import Blueprint, abort, jsonify, request, send_file

gpu=Blueprint('gpu',__name__)
ROOT=Path(__file__).resolve().parent
RUNS=ROOT/'runs'
lock=threading.Lock()
active=None

def validate(raw):
    options={'dataset':('Digits','MNIST'),'arch':('CNN','MLP'),'optimizer':('Adam','AdamW','SGD')}
    if not isinstance(raw,dict) or set(raw)!=set(options)|{'lr','batch','epochs','seed'}:
        raise ValueError()
    if any(raw[k] not in choices for k,choices in options.items()):
        raise ValueError()
    p={k:raw[k] for k in options}
    for key in ['batch','epochs','seed']:
        p[key]=int(str(raw[key]))
    p['lr']=float(str(raw['lr']))
    if (p['batch'] not in [32,64,128,256] or not 1<=p['epochs']<=50 or
        not 0<=p['seed']<2**32 or not .000001<=p['lr']<=.1):
        raise ValueError()
    return p

def report(folder):
    result=json.loads((folder/'status.json').read_text())
    result.update(id=folder.name,config=json.loads((folder/'config.json').read_text()))
    return result

def path(key):
    if not re.fullmatch('[0-9a-f]{32}',key) or not (RUNS/key/'status.json').is_file():
        abort(404)
    return RUNS/key

@gpu.get('/gpu.js')
def script():
    return send_file(ROOT/'gpu.js')

@gpu.get('/gpu')
def status():
    runs=sorted(RUNS.glob('*/status.json'),key=lambda f:f.stat().st_mtime,reverse=True)
    return jsonify([report(f.parent) for f in runs[:20]])

@gpu.get('/gpu/<key>')
def details(key):
    return jsonify(report(path(key)))

def watch(proc,folder):
    global active
    proc.wait()
    with lock:
        if report(folder)['status']=='running':
            temp=folder/'error.tmp'
            temp.write_text(json.dumps(dict(status='failed',stage='Worker stopped. Check worker.log in the run directory.',history=[])))
            temp.replace(folder/'status.json')
        active=None

@gpu.post('/gpu/start')
def start():
    global active
    try:
        cfg=validate(request.get_json())
    except (TypeError,KeyError,ValueError,OverflowError):
        return jsonify(error='Invalid training configuration. Check parameter ranges.'),400
    with lock:
        if active is not None:
            return jsonify(error='A training run is active. Wait for it or cancel it first.'),409
        folder=RUNS/uuid.uuid4().hex
        folder.mkdir(parents=True)
        (folder/'config.json').write_text(json.dumps(cfg,indent=2))
        (folder/'status.json').write_text(json.dumps(dict(status='running',stage='Starting worker',history=[])))
        shutil.copyfile(ROOT/'train_gpu.py',folder/'train_gpu.py')
        with (folder/'worker.log').open('w') as log:
            proc=subprocess.Popen([sys.executable,str(folder/'train_gpu.py')],cwd=folder,
                stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,REPLICA_CACHE=str(ROOT/'.mnist')),
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        active=folder.name
        threading.Thread(target=watch,args=(proc,folder),daemon=True).start()
        return jsonify(report(folder)),202

@gpu.post('/gpu/<key>/cancel')
def cancel(key):
    folder=path(key)
    with lock:
        if key!=active:
            return jsonify(error='Training has already ended.'),409
        (folder/'cancel').touch()
    return jsonify(ok=True)

@gpu.get('/gpu/<key>/download')
def download(key):
    folder=path(key)
    record=report(folder)
    if record['status']!='completed':
        abort(409)
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as archive:
        for name in ('config.json','train_gpu.py','best.pt','status.json'):
            archive.write(folder/name,name)
        archive.writestr('README.md',f"""# ReplicaAI | {record['config']['dataset']} · {record['config']['arch']}

Use CUDA-enabled PyTorch on an NVIDIA GPU with NumPy and scikit-learn.
Tested versions are recorded in status.json. For MNIST, the first run
downloads the official split from the OSSCI mirror and verifies file hashes.

Run python train_gpu.py --evaluate to evaluate best.pt on the test split.
Run python train_gpu.py in a copy to retrain and overwrite best.pt and status.json.
Validation loss selects the checkpoint. Test accuracy is reported after training.
""")
    stream.seek(0)
    return send_file(stream,mimetype='application/zip',as_attachment=True,download_name='ReplicaAI-'+key[:8]+'.zip')
