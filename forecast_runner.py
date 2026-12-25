"""ReplicaAI Phase 22. Hourly ETT point forecasting on CPU."""
import argparse
import csv
from datetime import datetime, timedelta
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import tempfile
import urllib.request

JOB = None
HASH = {'ETTh1':'f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066',
        'ETTh2':'a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b'}
MODELS = ('LSTM','GRU','TFT','PatchTST')
CUTS = (8640,11520,14400)
START = datetime(2016,7,1)


def validate(c):
    limits = dict(context=(24,720), horizon=(1,720), epochs=(1,100), hidden=(8,128),
                  lr=(.00001,.05), batch=(8,128), seed=(0,2147483640), runs=(1,5))
    if not isinstance(c,dict) or set(c)!=set(limits)|{'model','dataset'}:
        raise ValueError('Invalid job fields')
    if c['model'] not in MODELS or c['dataset'] not in tuple(HASH):
        raise ValueError('Unknown model or dataset')
    for k,(lo,hi) in limits.items():
        if type(c[k]) not in (int,float) or (k!='lr' and type(c[k]) is not int) or not lo<=c[k]<=hi:
            raise ValueError('Invalid '+k)
    if c['hidden']%4:
        raise ValueError('Hidden width must be a multiple of four')
    return c


def load(name):
    import numpy as np
    cache = Path(os.getenv('REPLICA_ETT_CACHE',str(Path.home()/'.cache'/'replicaai'/'ett')))
    cache.mkdir(parents=True,exist_ok=True)
    file = cache/(name+'.csv')
    if file.exists():
        data = file.read_bytes()
    else:
        url = 'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/'+file.name
        with urllib.request.urlopen(url,timeout=90) as f:
            data = f.read(8000000)
    if hashlib.sha256(data).hexdigest()!=HASH[name]:
        raise ValueError('ETT checksum mismatch: '+str(file))
    if not file.exists():
        file.write_bytes(data)
    y = []
    for i,row in enumerate(csv.DictReader(io.StringIO(data.decode()))):
        if i==CUTS[-1]:
            break
        if datetime.fromisoformat(row['date'])!=START+timedelta(hours=i):
            raise ValueError('Non-hourly timestamps')
        y.append(float(row['OT']))
    if len(y)!=CUTS[-1] or not np.isfinite(y).all():
        raise ValueError('Incomplete OT series')
    return np.asarray(y,dtype=np.float64)


def origins(c):
    # Each index is the first hour to predict. Context may cross an earlier cutoff.
    return [list(range(lo,hi-c['horizon']+1,stride)) for lo,hi,stride in
            zip((c['context'],*CUTS[:2]),CUTS,(12,24,24))]


def horizons(h):
    return sorted({x for x in [1,24,48,72,96,192,336,h] if x<=h})


def normalize(y):
    train = y[:CUTS[0]]
    mean,scale = float(train.mean()),float(train.std())
    if not scale>0:
        raise ValueError('Constant training series')
    return (y-mean)/scale,mean,scale


def baselines(y,starts,h):
    import numpy as np
    t = np.asarray(starts)[:,None]
    return {'last':np.repeat(y[t-1],h,axis=1), 'daily':y[t-24+np.arange(h)%24]}


def metrics(y,p):
    import numpy as np
    err = np.asarray(p,dtype=float)-np.asarray(y,dtype=float)
    if err.ndim!=2 or not np.isfinite(err).all() or np.shape(y)!=np.shape(p):
        raise ValueError('Invalid predictions')
    result = {}
    for k in horizons(err.shape[1]):
        e = err[:,:k]
        mse = float((e**2).mean())
        result[str(k)] = dict(mae=float(np.abs(e).mean()),mse=mse,rmse=mse**.5)
    return result


def build(c):
    import torch
    from torch import nn
    h,L,H = c['hidden'],c['context'],c['horizon']

    class Recurrent(nn.Module):
        def __init__(self):
            super().__init__()
            self.core = getattr(nn,c['model'])(1,h,batch_first=True)
            self.out = nn.Linear(h,H)

        def forward(self,x,cal):
            return self.out(self.core(x.unsqueeze(-1))[0][:,-1])


    class Patch(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Linear(16,h)
            n = 1+(L-16+7)//8
            self.pad = 16+8*(n-1)-L
            self.pos = nn.Parameter(torch.randn(1,n,h)*.02)
            self.layers = nn.Sequential(*(nn.TransformerEncoderLayer(
                h,4,4*h,dropout=.1,activation='gelu',batch_first=True,norm_first=True) for _ in range(2)))
            self.head = nn.Sequential(nn.LayerNorm(h),nn.Flatten(),nn.Linear(n*h,H))

        def forward(self,x,cal):
            z = nn.functional.pad(x[:,None,:],(0,self.pad),mode='replicate')[:,0]
            return self.head(self.layers(self.embed(z.unfold(1,16,8))+self.pos))


    class Gate(nn.Module):
        def __init__(self):
            super().__init__()
            self.glu = nn.Sequential(nn.Linear(h,2*h),nn.GLU())
            self.norm = nn.LayerNorm(h)

        def forward(self,x,skip):
            return self.norm(skip+self.glu(x))


    class GRN(nn.Module):
        def __init__(self,n=h):
            super().__init__()
            self.body = nn.Sequential(nn.Linear(n,h),nn.ELU(),nn.Linear(h,h),nn.Dropout(.1))
            self.skip = nn.Linear(n,h) if n!=h else nn.Identity()
            self.gate = Gate()

        def forward(self,x):
            return self.gate(self.body(x),self.skip(x))


    class Select(nn.Module):
        def __init__(self,n):
            super().__init__()
            self.weights = nn.Sequential(GRN(n),nn.Linear(h,n),nn.Softmax(-1))
            self.features = nn.ModuleList([GRN(1) for _ in range(n)])

        def forward(self,x):
            values = torch.stack([m(x[...,i:i+1]) for i,m in enumerate(self.features)],-2)
            return (values*self.weights(x).unsqueeze(-1)).sum(-2)


    class Fusion(nn.Module):
        # No static covariates for one series. Known future variables are calendar only.
        def __init__(self):
            super().__init__()
            self.history,self.future = Select(5),Select(4)
            self.enc,self.dec = nn.LSTM(h,h,batch_first=True),nn.LSTM(h,h,batch_first=True)
            self.local,self.attn,self.final = Gate(),Gate(),Gate()
            self.enrich,self.feed = GRN(),GRN()
            self.q,self.k,self.v = nn.Linear(h,h),nn.Linear(h,h),nn.Linear(h,h//4)
            self.project = nn.Linear(h//4,h)
            self.out = nn.Linear(h,1)

        def forward(self,x,cal):
            hist = self.history(torch.cat((x.unsqueeze(-1),cal[:,:L]),-1))
            future = self.future(cal[:,L:])
            past,state = self.enc(hist)
            pred,_ = self.dec(future,state)
            z = self.local(torch.cat((past,pred),1),torch.cat((hist,future),1))
            enriched = self.enrich(z)
            def heads(t):
                return t.reshape(len(x),-1,4,h//4).transpose(1,2)
            q,k = heads(self.q(enriched[:,L:])),heads(self.k(enriched))
            mask = torch.arange(L+H)[None,:] <= (L+torch.arange(H))[:,None]
            weights = ((q@k.transpose(-1,-2))/(h//4)**.5).masked_fill(~mask,float('-inf')).softmax(-1)
            # Shared values, averaged head weights and causal decoder queries.
            mixed = self.project(weights.mean(1)@self.v(enriched))
            fused = self.attn(mixed,enriched[:,L:])
            return self.out(self.final(self.feed(fused),z[:,L:])).squeeze(-1)

    return {'LSTM':Recurrent,'GRU':Recurrent,'PatchTST':Patch,'TFT':Fusion}[c['model']]()


def run(c,folder,replay=None):
    validate(c)
    import numpy as np
    import torch
    from safetensors.torch import save_file,load_file
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    folder.mkdir(parents=True,exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError('Use an empty destination')
    y = load(c['dataset'])
    scaled,mean,scale = normalize(y)
    values = torch.tensor(scaled,dtype=torch.float32)
    train,val,test = origins(c)
    L,H,B = c['context'],c['horizon'],c['batch']
    hours = torch.arange(len(y),dtype=torch.float32)
    calendar = torch.stack([f(2*torch.pi*(hours%period)/period)
                            for period in (24,168) for f in (torch.sin,torch.cos)],1)

    def inputs(indices):
        i = torch.as_tensor(indices)[:,None]
        context = values[i+torch.arange(-L,0)]
        mu = context.mean(1,keepdim=True)
        sigma = context.std(1,correction=0,keepdim=True).clamp_min(.0001)
        return (context-mu)/sigma, calendar[i+torch.arange(-L,H)],mu,sigma

    def predict(indices):
        x,cal,mu,sigma = inputs(indices)
        return net(x,cal)*sigma+mu

    def targets(indices):
        return values[torch.as_tensor(indices)[:,None]+torch.arange(H)]

    def forecast(indices):
        net.eval()
        with torch.no_grad():
            return torch.cat([predict(indices[i:i+B]) for i in range(0,len(indices),B)])

    if replay:
        old = json.loads((replay/'forecast-result.json').read_bytes())
        if old['schema']!=22 or old['config']!=c or old['sha256']!=HASH[c['dataset']]:
            raise ValueError('Replay configuration mismatch')
    truth = y[np.array(test)[:,None]+np.arange(H)]
    results = []
    for j in range(c['runs']):
        seed = c['seed']+j
        torch.manual_seed(seed)
        net = build(c)
        name = f'model-{seed}.safetensors'
        path = folder/name
        curve = []
        if replay:
            saved = old['trials'][j]
            raw = (replay/name).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=saved['sha256']:
                raise ValueError('Checkpoint hash mismatch')
            path.write_bytes(raw)
            curve = saved['validation']
        else:
            opt = torch.optim.Adam(net.parameters(),lr=c['lr'])
            for epoch in range(c['epochs']):
                net.train()
                order = torch.tensor(train)[torch.randperm(len(train))]
                for batch in order.split(B):
                    opt.zero_grad()
                    loss = (predict(batch)-targets(batch)).abs().mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                    opt.step()
                error = float((forecast(val)-targets(val)).abs().mean())*scale
                if not np.isfinite(error):
                    raise ValueError('Training diverged')
                if not curve or error<min(curve):
                    save_file(net.state_dict(),str(path))
                curve.append(error)
        net.load_state_dict(load_file(str(path)))
        pred = np.round(forecast(test).numpy().astype(float)*scale+mean,6)
        trial = dict(seed=seed, epoch=curve.index(min(curve))+1, validation=curve,
                     sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     predictions=pred.tolist(),metrics=metrics(truth,pred))
        results.append(trial)
        print(c['dataset'],c['model'],seed,trial['epoch'],trial['metrics'][str(H)],flush=True)
    summary = {k:{m:statistics.mean(t['metrics'][k][m] for t in results)
                  for m in ('mae','mse','rmse')} for k in results[0]['metrics']}
    # The last 24 observations per origin let the viewer recompute both baselines.
    history = y[np.asarray(test)[:,None]+np.arange(-24,0)]
    report = dict(schema=22,config=c,sha256=HASH[c['dataset']],target='OT',start=str(START),
                  cuts=CUTS, counts=list(map(len,(train,val,test))),origins=test,mean=mean,scale=scale,
                  truth=truth.tolist(),history=history.tolist(),trials=results,summary=summary,
                  baseline={k:metrics(truth,v) for k,v in baselines(y,test,H).items()},
                  versions=dict(torch=torch.__version__,numpy=np.__version__),mode='replay' if replay else 'train')
    (folder/'forecast-result.json').write_text(json.dumps(report,allow_nan=False,separators=(',',':')),encoding='utf8')
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('job',type=Path,nargs='?')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--replay',type=Path)
    args = parser.parse_args()
    if args.job and args.replay:
        parser.error('Replay reads its saved configuration')
    job = json.loads(args.job.read_text(encoding='utf8')) if args.job else JOB
    if args.replay:
        job = json.loads((args.replay/'forecast-result.json').read_bytes())['config']
    dest = args.output or Path(tempfile.mkdtemp(prefix='replica22-',dir='.'))
    print(dest,run(job,dest,args.replay)['summary'])
