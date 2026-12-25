"""ReplicaAI Phase 26. Compact 3D vision experiments."""
import argparse
import io
import json
import math
import tempfile
from pathlib import Path

JOB = None
POINT=('jxie/modelnet40-2048','5ae9a4a64ed57c5340517862ab0b0bf5d8a99831')
DEPTH=('train-org/nyu-depth-v2-val','d378b2e020e8c4310c46c9073f4dd5bdccf2dc8e')
MODEL=('depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf','8078d68a9c75a972131914f6afd0c1723be0da7f')
FILES={'test':'data/test-00000-of-00001-baa2ae7c6a5df7e0.parquet','train':'data/train-00000-of-00001-4fece5076596e98a.parquet','validation':'data/validation-00000-of-00003.parquet'}
SCENE='replica-three-spheres-v1'
MODELS=('PointNet','PointNet++','Depth Anything V2','NeRF')
SIZES=((4,12,24),(4,12,24),(4,32,128),(200,1200,3000))


def validate(c):
    if not isinstance(c,dict) or set(c)!={'model','budget','seed'} or c['model'] not in MODELS:
        raise ValueError('Choose one supported 3D model')
    if type(c['budget'])!=int or c['budget'] not in SIZES[MODELS.index(c['model'])]:
        raise ValueError('Unsupported evaluation size, epochs or steps')
    if type(c['seed'])!=int or not 0<=c['seed']<2**31:
        raise ValueError('Invalid seed')
    return c


def batches(key):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    repo,rev=DEPTH if key=='validation' else POINT
    p=hf_hub_download(repo,FILES[key],revision=rev,repo_type='dataset')
    return pq.ParquetFile(p).iter_batches(batch_size=8 if key=='validation' else 256)


def classification(rows):
    acc=[sum(r[0] in r[1:1+k] for r in rows)/len(rows) for k in (1,5)]
    return dict(top1=acc[0],top5=acc[1])


def point(c,dest,device):
    import torch
    import torch.nn as nn
    import numpy as np
    plus=c['model']=='PointNet++'

    def block(*dims):
        layers=[]
        for a,b in zip(dims,dims[1:]):
            layers.extend([nn.Conv1d(a,b,1,bias=False),nn.BatchNorm1d(b),nn.ReLU()])
        return nn.Sequential(*layers)

    def gather(x,index):
        return x[torch.arange(len(x),device=device).view(-1,*([1]*(index.ndim-1))),index]

    def organize(x):
        # Recursive farthest-point samples. First 16 centers also seed level two.
        batches=[]
        for z in x.split(256):
            minimum=torch.full(z.shape[:2],float('inf'),device=device)
            idx=z.square().sum(-1).argmax(1)
            chosen=[]
            for _ in range(64):
                chosen.append(idx)
                diff=z-gather(z,idx)[:,None]
                minimum=minimum.minimum(diff.square().sum(-1))
                idx=minimum.argmax(1)
            centers=torch.stack(chosen,1)
            ordered=gather(z,centers)
            first=groups_cross(ordered,z,.3,32)
            second=groups_cross(ordered[:,:16],ordered,.65,24)
            batches.append((centers,first,second))
        return [torch.cat(p) for p in zip(*batches)]

    def groups_cross(q,x,radius,k):
        d,i=torch.cdist(q,x).topk(k,largest=False)
        return torch.where(d<=radius,i,i[:,:,:1])

    def data(key):
        arrays=[]; targets=[]
        rng=np.random.default_rng(c['seed']+(key=='test'))
        for b in batches(key):
            a=b.column(0).flatten().flatten().to_numpy().reshape(len(b),2048,3)
            idx=rng.random((len(b),2048)).argsort(1)[:,:512]
            arrays.append(a[np.arange(len(b))[:,None],idx])
            targets.append(b.column(1).to_numpy())
        x=torch.tensor(np.concatenate(arrays),device=device)
        x=x-x.mean(1,keepdim=True)
        x=x/x.norm(dim=2).amax(1)[:,None,None].clamp_min(1e-8)
        y=torch.tensor(np.concatenate(targets),device=device,dtype=torch.long)
        return [x,y]+(organize(x) if plus else [])

    class Transform(nn.Module):
        def __init__(self,d):
            super().__init__()
            self.d=d
            self.shared=block(d,32,64,128)
            self.fc=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,d*d))
            nn.init.zeros_(self.fc[-1].weight)
            nn.init.zeros_(self.fc[-1].bias)

        def forward(self,x):
            a=self.fc(self.shared(x).amax(2)).reshape(-1,self.d,self.d)
            return a+torch.eye(self.d,device=x.device)

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            if plus:
                self.local1=block(3,32,32,64)
                self.local2=block(67,64,64,128)
                self.final=block(131,128,256,512)
            else:
                self.align=Transform(3)
                self.first=block(3,64,64)
                self.align_features=Transform(64)
                self.final=block(64,64,128,512)
            self.head=nn.Sequential(nn.Linear(512,256),nn.BatchNorm1d(256),nn.ReLU(),
                                    nn.Dropout(.3),nn.Linear(256,40))

        def forward(self,x,extra):
            penalty=0.
            if plus:
                centers,first,second=extra
                a=gather(x,centers)
                delta=gather(x,first)-a[:,:,None]
                f=self.local1(delta.flatten(0,1).transpose(1,2)).amax(2).reshape(len(x),64,64)
                b=a[:,:16]
                layer=torch.cat([gather(a,second)-b[:,:,None],gather(f,second)],-1)
                g=self.local2(layer.flatten(0,1).transpose(1,2)).amax(2).reshape(len(x),16,128)
                h=torch.cat([b,g],-1).transpose(1,2)
            else:
                h=x.transpose(1,2)
                h=self.first(self.align(h)@h)
                t=self.align_features(h)
                h=t@h
                penalty=.001*(t@t.transpose(1,2)-torch.eye(64,device=device)).square().sum((1,2)).mean()
            return self.head(self.final(h).amax(2)),penalty

    train=data('train')
    net=Network().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,c['budget'])
    history=[]
    for epoch in range(c['budget']):
        net.train()
        loss_sum=torch.zeros((),device=device)
        for ids in torch.randperm(len(train[0]),device=device).split(64):
            x,y,*extra=[v[ids] for v in train]
            x=x*(.9+.2*torch.rand(len(x),1,1,device=device))+.01*torch.randn_like(x)
            opt.zero_grad(set_to_none=True)
            logits,penalty=net(x,extra)
            loss=nn.functional.cross_entropy(logits,y)+penalty
            loss.backward()
            opt.step()
            loss_sum+=loss.detach()*len(ids)
        scheduler.step()
        history.append(float(loss_sum)/len(train[0]))
        print(c['model'],epoch+1,history[-1],flush=True)
    torch.save(net.state_dict(),dest/'model.pt')
    net.eval()
    test=data('test')
    rows=[]
    with torch.inference_mode():
        for start in range(0,len(test[0]),64):
            x,y,*extra=[v[start:start+64] for v in test]
            top=net(x,extra)[0].topk(5,dim=1).indices
            rows.extend(torch.cat([y[:,None],top],1).tolist())
    examples=[]
    for label in range(40):
        index=next(i for i,row in enumerate(rows) if row[0]==label)
        examples.append([index,(test[0][index]*1000).round().int().tolist()])
    return dict(source=POINT,rows=rows,examples=examples,loss=history,metrics=classification(rows))


def depth_stats(rows):
    n=sum(x['pixels'] for x in rows)
    return dict(rmse=math.sqrt(sum(x['squared'] for x in rows)/n),
                absRel=sum(x['relative'] for x in rows)/n,delta1=sum(x['hits'] for x in rows)/n)


def depth(c,dest,device):
    import torch
    import numpy as np
    from PIL import Image
    from transformers import AutoImageProcessor,AutoModelForDepthEstimation
    from huggingface_hub import snapshot_download
    from itertools import islice,chain
    path=snapshot_download(MODEL[0],revision=MODEL[1],allow_patterns=['*.json','model.safetensors'])
    proc=AutoImageProcessor.from_pretrained(path,use_fast=False,local_files_only=True)
    net=AutoModelForDepthEstimation.from_pretrained(path,use_safetensors=True,local_files_only=True).eval().to(device)
    def thumb(z):
        return np.clip(np.rint(z[4::8,4::8]*100),0,2000).astype(int).flatten().tolist()
    rows=[]
    with torch.inference_mode():
        stream=chain.from_iterable(b.to_pylist() for b in batches('validation'))
        for row in islice(stream,c['budget']):
            image=Image.open(io.BytesIO(row['image']['bytes'])).convert('RGB')
            target=np.array(Image.open(io.BytesIO(row['depth_map']['bytes'])),dtype=np.float64)
            if image.size!=(640,480) or target.shape!=(480,640):
                raise ValueError('Unexpected NYU dimensions')
            out=net(**proc(images=image,return_tensors='pt').to(device)).predicted_depth
            pred=torch.nn.functional.interpolate(out[:,None],size=target.shape,mode='bicubic',align_corners=False)
            pred=pred[0,0].cpu().numpy().astype(np.float64).clip(.001,10.)
            valid=(target>.001)&(target<=10)&np.isfinite(target)
            gt=target[valid]
            z=pred[valid]
            rows.append(dict(id=row['image_id'],pixels=len(gt),squared=float(((z-gt)**2).sum()),
                             relative=float((abs(z-gt)/gt).sum()),hits=int((np.maximum(z/gt,gt/z)<1.25).sum()),
                             reference=thumb(target),prediction=thumb(pred)))
    if len(rows)!=c['budget']:
        raise ValueError('Incomplete evaluation')
    return dict(source=DEPTH,checkpoint=MODEL,metrics=depth_stats(rows),rows=rows)


def reconstruction(rows,forward,backward):
    if not forward or not backward:
        raise ValueError('No surface recovered')
    p=sum(d<=.05 for d in forward)/len(forward)
    r=sum(d<=.05 for d in backward)/len(backward)
    mse=sum(x['mse'] for x in rows)/len(rows)
    return dict(psnr=-10*math.log10(max(1e-12,mse)),
                chamfer=.5*(sum(forward)/len(forward)+sum(backward)/len(backward)),
                fscore=2*p*r/(p+r) if p+r else 0.)


def save_cloud(path,points):
    with path.open('w',encoding='ascii') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(points)}\n')
        f.write('property float x\nproperty float y\nproperty float z\nend_header\n')
        for x,y,z in points:
            f.write(f'{x:.9g} {y:.9g} {z:.9g}\n')


def nerf(c,dest,device):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from scipy.spatial import cKDTree
    size=64
    centers=torch.tensor([[-.43,.02,0.],[.38,-.13,.18],[.20,.38,-.39]],device=device)
    radii=torch.tensor([.44,.37,.30],device=device)
    colors=torch.tensor([[.08,.60,.86],[.95,.29,.13],[.56,.24,.82]],device=device)
    light=F.normalize(torch.tensor([-.7,1.,.5],device=device),dim=0)

    def view(i):
        a=i*math.pi/24
        o=torch.tensor([2.5*math.cos(a),.65+.4*math.sin(3*a),2.5*math.sin(a)],device=device)
        front=F.normalize(-o,dim=0)
        right=F.normalize(torch.linalg.cross(front,torch.tensor([0.,1.,0.],device=device)),dim=0)
        up=torch.linalg.cross(right,front)
        axis=(torch.arange(size,device=device)+.5-size/2)/76
        y,x=torch.meshgrid(axis,axis,indexing='ij')
        rays=F.normalize(front+x.reshape(-1,1)*right-y.reshape(-1,1)*up,dim=-1)
        offset=o-centers
        b=rays@offset.T
        disc=b.square()-offset.square().sum(1)+radii.square()
        t,idx=torch.where(disc>=0,-b-disc.clamp_min(0).sqrt(),10.).min(1)
        normal=F.normalize(o+t[:,None]*rays-centers[idx],dim=-1)
        diffuse=.42+.54*(normal@light).clamp_min(0)
        rgb=torch.where(t[:,None]<9,colors[idx]*diffuse[:,None],1.)
        return o.expand_as(rays),rays,rgb,t

    # Even camera indices train the field from RGB alone. Odd angles are held out.
    train=[torch.cat(v) for v in zip(*(view(i)[:3] for i in range(0,48,2)))]
    freq=(2.**torch.arange(6,device=device))*math.pi
    def encode(x,n):
        z=(x[...,None]*freq[:n]).flatten(-2)
        return torch.cat([x,z.sin(),z.cos()],-1)

    class Field(nn.Module):
        def __init__(self):
            super().__init__()
            self.body=nn.Sequential(nn.Linear(39,96),nn.ReLU(),nn.Linear(96,96),nn.ReLU(),
                                    nn.Linear(96,96),nn.ReLU(),nn.Linear(96,65))
            self.color=nn.Sequential(nn.Linear(79,64),nn.ReLU(),nn.Linear(64,3),nn.Sigmoid())

        def forward(self,o,d,jitter):
            step=2.4/64
            u=torch.rand(len(o),64,device=device) if jitter else .5
            t=1.4+(torch.arange(64,device=device)+u)*step
            xyz=o[:,None]+t[...,None]*d[:,None]
            h=self.body(encode(xyz,6))
            sigma=F.softplus(h[...,0]-1)
            dirs=encode(d,2)[:,None].expand(-1,64,-1)
            rgb=self.color(torch.cat([h[...,1:],dirs],-1))
            alpha=1-torch.exp(-sigma*step)
            trans=torch.cumprod(torch.cat([torch.ones_like(alpha[:,:1]),1-alpha],1),1)
            w=trans[:,:-1]*alpha
            return (w[...,None]*rgb).sum(1)+trans[:,-1:],w.sum(1),(w*t).sum(1)/w.sum(1).clamp_min(1e-8)

    field=Field().to(device)
    opt=torch.optim.Adam(field.parameters(),lr=.003)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,c['budget'],eta_min=.0003)
    losses=[]
    for step in range(c['budget']):
        ids=torch.randint(len(train[0]),(1024,),device=device)
        o,d,rgb=[x[ids] for x in train]
        opt.zero_grad(set_to_none=True)
        pred,_,_=field(o,d,True)
        loss=F.mse_loss(pred,rgb)
        loss.backward()
        opt.step()
        scheduler.step()
        if (step+1)%100==0:
            losses.append(float(loss.detach()))
            print(step+1,losses[-1],flush=True)
    torch.save(field.state_dict(),dest/'model.pt')
    rows=[]; estimated=[]; reference=[]
    def image(x):
        return (x.clamp(0,1)*255).round().byte().flatten().tolist()
    with torch.inference_mode():
        for i in range(1,48,6):
            o,d,rgb,t=view(i)
            pred,opacity,z=field(o,d,False)
            estimated.append((o+z[:,None]*d)[opacity>=.5])
            reference.append((o+t[:,None]*d)[t<9])
            rows.append(dict(id=i,mse=float((pred-rgb).square().mean()),prediction=image(pred),reference=image(rgb)))
    a,b=[torch.cat(xs).cpu().numpy() for xs in (estimated,reference)]
    save_cloud(dest/'reconstruction.ply',a)
    save_cloud(dest/'reference.ply',b)
    forward=cKDTree(b).query(a)[0].tolist()
    backward=cKDTree(a).query(b)[0].tolist()
    return dict(source=SCENE,loss=losses,rows=rows,forward=forward,backward=backward,
                predictedCloud=a[::4].tolist(),trueCloud=b[::4].tolist(),
                metrics=reconstruction(rows,forward,backward))


def run(config,dest,device='cpu'):
    c=validate(config)
    import torch
    if device not in ('cpu','cuda') or (device=='cuda' and not torch.cuda.is_available()):
        raise ValueError('Choose CPU or available CUDA')
    dest.mkdir(parents=True,exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError('Choose an empty output folder')
    torch.manual_seed(c['seed'])
    torch.set_num_threads(3)
    fn=point if c['model'].startswith('PointNet') else depth if c['model']==MODELS[2] else nerf
    r=dict(schema=26,config=c,device=device,torch=torch.__version__,**fn(c,dest,device))
    (dest/'spatial-result.json').write_text(json.dumps(r,allow_nan=False),encoding='utf8')
    print(c['model'],r['metrics'],flush=True)
    return r


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('job',nargs='?',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    a=p.parse_args()
    c=json.loads(a.job.read_text(encoding='utf8')) if a.job else JOB
    run(validate(c),a.output or Path(tempfile.mkdtemp(prefix='replica26-',dir='.')),a.device)
