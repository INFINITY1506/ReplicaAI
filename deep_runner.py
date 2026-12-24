"""ReplicaAI Phase 15. Execute a reviewed JSON job or an exported standalone job."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from collections import Counter

JOB = None
# Repository, revision, folder, feature, classes, side length (zero for text).
SOURCES = {
    'ylecun/mnist': ('77f3279092a1c1579b2250db8eafed0ad422088c','mnist','image',10,28),
    'zalando-datasets/fashion_mnist': ('531be5e2ccc9dba0c201ad3ae567a4f3d16ecdd2','fashion_mnist','image',10,28),
    'uoft-cs/cifar10': ('0b2714987fa478483af9968de7c934580d0bb9a2','plain_text','img',10,32),
    'dair-ai/emotion': ('cab853a1dbdf4c42c2b3ef2173804746df8825fe','split','text',6,0),
    'stanfordnlp/imdb': ('e6281661ce1c48d982bc483cf8a173c1bbeb5d31','plain_text','text',2,0),
    'fancyzhx/ag_news': ('eb185aade064a813bc0b7f42de02595523103ca4','data','text',4,0),
}


def validate(c):
    choices = dict(dataset=SOURCES, framework=['PyTorch','TensorFlow'], device=['GPU required','CPU','Auto'],
                   optimizer=['Adam','SGD'], size=['Pilot','Full'])
    bounds = dict(batch=(8,256), epochs=(1,50), seed=(0,2147483647), lr=(1e-6,0.1))
    if not isinstance(c,dict) or set(c)!=set(choices)|set(bounds)|{'architecture','reference'}:
        raise ValueError('Unexpected job fields')
    for k,opts in choices.items():
        if type(c[k]) is not str or c[k] not in opts:
            raise ValueError('Invalid '+k)
    for k,(lo,hi) in bounds.items():
        if type(c[k]) not in ((float,int) if k=='lr' else (int,)) or not lo<=c[k]<=hi:
            raise ValueError('Invalid '+k)
    if c['reference'] is not None and (type(c['reference']) not in (float,int) or not 0<=c['reference']<=1):
        raise ValueError('Reference accuracy must be in [0,1]')
    options=['CNN','MLP'] if SOURCES[c['dataset']][-1] else ['TextCNN','Mean pooling']
    if c['architecture'] not in options:
        raise ValueError('Architecture and dataset disagree')
    return c


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def prepare(c):
    import numpy as np
    import datasets
    from huggingface_hub import hf_hub_download
    name=c['dataset']
    revision,folder,column,classes,side=SOURCES[name]
    info=dict(repository=name,revision=revision,datasets=datasets.__version__,splits={})
    values=[]
    vocab={}
    for split,limit in [('train',2048),('test',512)]:
        file=hf_hub_download(name,folder+'/'+split+'-00000-of-00001.parquet',
                             repo_type='dataset',revision=revision,token=False)
        with open(file,'rb') as f:
            digest=hashlib.file_digest(f,'sha256').hexdigest()
        ds=datasets.Dataset.from_parquet(file)
        total=len(ds)
        if c['size']=='Pilot':
            ds=ds.shuffle(seed=c['seed']).select(range(min(limit,total)))
        info['splits'][split]=dict(available=total,used=len(ds),sha256=digest)
        labels=np.array(ds['label'],dtype='int64')
        if labels.min()<0 or labels.max()>=classes:
            raise ValueError('Unexpected labels')
        if side:
            mode='RGB' if side==32 else 'L'
            x=np.empty((len(ds),side,side,len(mode)),dtype='float32')
            for i,image in enumerate(ds[column]):
                x[i]=np.asarray(image.convert(mode)).reshape(side,side,-1)
            x/=255.
            info['preprocessing']=mode+' pixels scaled to [0,1]'
        else:
            tokens=[re.findall(r"\b\w+\b",s.lower())[:128] for s in ds[column]]
            if split=='train':
                counts=Counter(t for doc in tokens for t in doc)
                vocab={t:i+2 for i,(t,_) in enumerate(counts.most_common(7998))}
                info['preprocessing']='Lowercase words, first 128, train vocabulary, PAD 0, UNK 1'
                info['vocabularySHA256']=sha(json.dumps(vocab,sort_keys=True).encode())
            x=np.zeros((len(ds),128),dtype='int32')
            for i,doc in enumerate(tokens):
                x[i,:len(doc)]=[vocab.get(t,1) for t in doc]
        values.append((x,labels))
    return values,info


def pytorch(c,shape,classes):
    import torch as t
    import torch.nn as nn
    use=c['device']!='CPU' and t.cuda.is_available()
    if not use and c['device']=='GPU required':
        raise RuntimeError('PyTorch cannot see CUDA. Select a GPU runtime or explicitly choose CPU.')
    t.manual_seed(c['seed'])
    device='cuda' if use else 'cpu'
    arch=c['architecture']
    if arch=='CNN':
        layers=[nn.Conv2d(shape[-1],16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),
                nn.Linear(32*(shape[0]//4)**2,classes)]
    elif arch=='MLP':
        layers=[nn.Flatten(),nn.Linear(shape[0]*shape[1]*shape[2],128),nn.ReLU(),nn.Linear(128,classes)]
    else:
        class Channels(nn.Module):
            def forward(self,x):
                return x.transpose(1,2)
        layers=[nn.Embedding(8000,64),Channels()]
        if arch=='TextCNN':
            layers.extend([nn.Conv1d(64,64,3),nn.ReLU(),nn.AdaptiveMaxPool1d(1)])
        else:
            layers.append(nn.AdaptiveAvgPool1d(1))
        layers.extend([nn.Flatten(),nn.Linear(64,classes)])
    model=nn.Sequential(*layers).to(device)
    opt=getattr(t.optim,c['optimizer'])(model.parameters(),lr=c['lr'])
    def step(x,y,train):
        model.train(train)
        with t.set_grad_enabled(train):
            a=t.as_tensor(x,device=device)
            if a.ndim==4:
                a=a.permute(0,3,1,2)
            b=t.as_tensor(y,device=device)
            if train:
                opt.zero_grad()
            z=model(a)
            loss=nn.functional.cross_entropy(z,b)
            if train:
                loss.backward()
                opt.step()
            return loss.item(),z.argmax(1).cpu().numpy()
    return step,dict(version=str(t.__version__),gpu=use,device=t.cuda.get_device_name(0) if use else 'CPU',
                     parameters=sum(p.numel() for p in model.parameters()))


def tensorflow(c,shape,classes):
    import tensorflow as tf
    gpus=tf.config.list_physical_devices('GPU')
    if c['device']=='CPU':
        tf.config.set_visible_devices([], 'GPU')
        gpus=[]
    if not gpus and c['device']=='GPU required':
        raise RuntimeError('TensorFlow cannot see a GPU. Use a compatible GPU runtime or explicitly choose CPU.')
    tf.keras.utils.set_random_seed(c['seed'])
    L=tf.keras.layers
    arch=c['architecture']
    layers=[tf.keras.Input(shape=shape,dtype='int32' if len(shape)==1 else 'float32')]
    if arch=='CNN':
        for width in (16,32):
            layers.extend([L.Conv2D(width,3,padding='same',activation='relu'),L.MaxPooling2D(2)])
        layers.append(L.Flatten())
    elif arch=='MLP':
        layers.extend([L.Flatten(),L.Dense(128,activation='relu')])
    else:
        layers.append(L.Embedding(8000,64))
        if arch=='TextCNN':
            layers.extend([L.Conv1D(64,3,activation='relu'),L.GlobalMaxPooling1D()])
        else:
            layers.append(L.GlobalAveragePooling1D())
    model=tf.keras.Sequential(layers+[L.Dense(classes)])
    opt=getattr(tf.keras.optimizers,c['optimizer'])(learning_rate=c['lr'])
    loss_fn=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    @tf.function(reduce_retracing=True)
    def update(x,y):
        with tf.GradientTape() as tape:
            z=model(x,training=True)
            loss=loss_fn(y,z)
        opt.apply_gradients(zip(tape.gradient(loss,model.trainable_weights),model.trainable_weights))
        return loss,z
    def step(x,y,train):
        if train:
            loss,z=update(x,y)
        else:
            z=model(x,training=False)
            loss=loss_fn(y,z)
        if c['device']=='GPU required' and 'GPU:' not in z.device:
            raise RuntimeError('Training output was placed on CPU')
        return float(loss),tf.argmax(z,1).numpy()
    return step,dict(version=tf.__version__,gpu=bool(gpus),device=gpus[0].name if gpus else 'CPU',
                     parameters=model.count_params())


def run(c):
    validate(c)
    import numpy as np
    start=time.monotonic()
    _,_,_,classes,side=SOURCES[c['dataset']]
    shape=(side,side,3 if side==32 else 1) if side else (128,)
    factory=pytorch if c['framework']=='PyTorch' else tensorflow
    step,runtime=factory(c,shape,classes)
    (train,test),data=prepare(c)
    rng=np.random.default_rng(c['seed'])
    def epoch(pair,training):
        x,y=pair
        order=rng.permutation(len(y)) if training else np.arange(len(y))
        pred=np.empty_like(y)
        total=0.
        for offset in range(0,len(y),c['batch']):
            ids=order[offset:offset+c['batch']]
            loss,pred[ids]=step(x[ids],y[ids],training)
            if not np.isfinite(loss):
                raise ValueError('Non-finite loss')
            total+=len(ids)*loss
        return dict(accuracy=float(np.mean(pred==y)),loss=total/len(y)),pred
    history=[]
    for i in range(c['epochs']):
        scores,_=epoch(train,True)
        history.append(scores)
        print('Epoch',i+1,scores,file=sys.stderr,flush=True)
    scores,pred=epoch(test,False)
    matrix=np.zeros((classes,classes),dtype=int)
    np.add.at(matrix,(test[1],pred),1)
    return dict(schema='replicaai.deep.1',config=c,data=data,runtime=runtime,history=history,
                test=scores,confusion=matrix.tolist(),seconds=round(time.monotonic()-start,3),
                difference=None if c['reference'] is None else scores['accuracy']-c['reference'])


def remote(host,c):
    if not re.fullmatch(r'[a-zA-Z0-9][\w.-]{0,99}',host):
        raise ValueError('Use a configured SSH host alias')
    encoded=base64.b64encode(json.dumps(validate(c)).encode()).decode()
    source=Path(__file__).read_text(encoding='utf8').rsplit("if __name__==",1)[0]
    source+="\nprint('REPLICA_RESULT='+json.dumps(run(json.loads(base64.b64decode('"+encoded+"'))),allow_nan=False))\n"
    proc=subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
                         host,'python3','-'],input=source.encode(),stdout=subprocess.PIPE,check=True)
    line=proc.stdout.decode().splitlines()[-1]
    if not line.startswith('REPLICA_RESULT='):
        raise RuntimeError('No remote result')
    result=json.loads(line.split('=',1)[1])
    if result['config']!=c:
        raise ValueError('Remote job mismatch')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('job',nargs='?')
    parser.add_argument('--ssh',help='Trusted SSH alias with Python dependencies provisioned')
    parser.add_argument('--output',default='deep-result.json')
    args=parser.parse_args()
    config=validate(json.loads(Path(args.job).read_text(encoding='utf8')) if args.job else JOB)
    result=remote(args.ssh,config) if args.ssh else run(config)
    Path(args.output).write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print(args.output,result['test'],result['runtime'])
