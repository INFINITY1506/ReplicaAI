"""Run in the exported folder: python train_gpu.py --evaluate"""
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

FILES = {
    'train-images-idx3-ubyte.gz':'440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609',
    'train-labels-idx1-ubyte.gz':'3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c',
    't10k-images-idx3-ubyte.gz':'8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6',
    't10k-labels-idx1-ubyte.gz':'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6'
}
ROOT = Path(__file__).resolve().parent
state = {'status':'running','history':[]}
started = time.monotonic()

def update(**values):
    state.update(values,seconds=round(time.monotonic()-started,2))
    temp=ROOT/'status.tmp'
    temp.write_text(json.dumps(state,allow_nan=False,indent=2))
    for i in range(20):
        try:
            temp.replace(ROOT/'status.json')
            return
        except PermissionError:
            time.sleep(.03)
    raise RuntimeError('Cannot update status file')

def mnist(name):
    cache=Path(os.environ.get('REPLICA_CACHE',ROOT/'mnist'))
    cache.mkdir(exist_ok=True,parents=True)
    path=cache/name
    data=path.read_bytes() if path.exists() else b''
    if hashlib.sha256(data).hexdigest()!=FILES[name]:
        with urllib.request.urlopen('https://ossci-datasets.s3.amazonaws.com/mnist/'+name,timeout=40) as response:
            data=response.read(12000000)
        if hashlib.sha256(data).hexdigest()!=FILES[name]:
            raise ValueError('MNIST download failed integrity check')
        path.write_bytes(data)
    return gzip.decompress(data)

def network(nn,arch,side):
    if arch=='MLP':
        return nn.Sequential(nn.Flatten(),nn.Linear(side*side,128),nn.ReLU(),nn.Linear(128,10))
    return nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                         nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                         nn.Flatten(),nn.Linear(32*(side//4)**2,64),nn.ReLU(),nn.Linear(64,10))

def run(evaluate=False, validation_only=False, stop_file=None):
    import numpy as np
    import torch
    from torch import nn
    import sklearn
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import confusion_matrix, f1_score

    cfg=json.loads((ROOT/'config.json').read_text())
    seed=cfg['seed']
    torch.manual_seed(seed)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Install CUDA-enabled PyTorch and check your GPU driver.')
    device=torch.device('cuda:0')
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    update(stage='Loading '+cfg['dataset'],device=torch.cuda.get_device_name(0),
           torch=str(torch.__version__),cuda=torch.version.cuda,sklearn=sklearn.__version__,numpy=np.__version__)
    if cfg['dataset']=='MNIST':
        side,scale=28,255
        a,b=[mnist(name) for name in list(FILES)[:2]]
        X=np.frombuffer(a,np.uint8,offset=16).reshape(60000,28,28)
        y=np.frombuffer(b,np.uint8,offset=8)
        if not validation_only:
            c,d=[mnist(name) for name in list(FILES)[2:]]
            Xt=np.frombuffer(c,np.uint8,offset=16).reshape(10000,28,28)
            yt=np.frombuffer(d,np.uint8,offset=8)
    else:
        side,scale=8,16
        data=load_digits()
        X,Xt,y,yt=train_test_split(data.images,data.target,test_size=.2,random_state=seed,stratify=data.target)
    X,Xv,y,yv=train_test_split(X,y,test_size=.1,random_state=seed,stratify=y)
    def tensors(x,t):
        return (torch.tensor(x,dtype=torch.float32,device=device).unsqueeze(1)/scale,
                torch.tensor(t,dtype=torch.long,device=device))
    x,y=tensors(X,y)
    vx,vy=tensors(Xv,yv)
    net=network(nn,cfg['arch'],side).to(device)
    criterion=nn.CrossEntropyLoss()
    update(stage='Initializing model',sizes=[len(y),len(vy),10000 if validation_only and cfg['dataset']=='MNIST' else len(yt)],
           parameters=sum(p.numel() for p in net.parameters()))
    @torch.inference_mode()
    def predict(features):
        net.eval()
        return torch.cat([net(batch) for batch in features.split(512)])
    if not evaluate:
        optimizer=getattr(torch.optim,cfg['optimizer'])(net.parameters(),lr=cfg['lr'])
        best=float('inf')
        for epoch in range(1,cfg['epochs']+1):
            update(stage=f'Training epoch {epoch}')
            net.train()
            total=torch.zeros((),device=device)
            for idx in torch.randperm(len(y),device=device).split(cfg['batch']):
                if (ROOT/'cancel').exists() or (stop_file and stop_file.exists()):
                    update(status='cancelled',stage='Training cancelled')
                    return
                optimizer.zero_grad(set_to_none=True)
                loss=criterion(net(x[idx]),y[idx])
                loss.backward()
                optimizer.step()
                total+=loss.detach()*len(idx)
            out=predict(vx)
            val=criterion(out,vy).item()
            acc=100*(out.argmax(1)==vy).sum().item()/len(vy)
            if not np.isfinite(val):
                raise ValueError('Loss became non-finite. Reduce the learning rate.')
            if val<best:
                best=val
                state['bestEpoch']=epoch
                torch.save(net.state_dict(),ROOT/'best.pt')
            state['history'].append(dict(epoch=epoch,loss=total.item()/len(y),valLoss=val,valAccuracy=acc))
            update(stage='Validating')
        if validation_only:
            update(status='validated',stage='Validation complete')
            return state
        update(stage='Reloading best checkpoint')
    net.load_state_dict(torch.load(ROOT/'best.pt',map_location=device,weights_only=True))
    tx,ty=tensors(Xt,yt)
    pred=predict(tx).argmax(1).cpu().numpy()
    result=dict(correct=int((pred==yt).sum()),tested=len(yt),accuracy=float(100*(pred==yt).mean()),
                macroF1=float(f1_score(yt,pred,average='macro')),confusion=confusion_matrix(yt,pred).tolist(),
                checkpoint=hashlib.sha256((ROOT/'best.pt').read_bytes()).hexdigest())
    if evaluate:
        print(json.dumps(result,indent=2))
        return result
    update(status='completed',stage='Test complete',result=result,
           peakMB=round(torch.cuda.max_memory_allocated()/1024**2,1))
    print(json.dumps(result))

if __name__=='__main__':
    evaluate='--evaluate' in sys.argv
    if evaluate:
        def update(**values):
            pass
    try:
        if not evaluate:
            update(stage='Starting PyTorch')
        run(evaluate)
    except Exception as exc:
        if not evaluate:
            update(status='failed',stage=str(exc)[:500])
        raise
