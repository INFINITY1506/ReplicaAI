"""ReplicaAI Phase 16. Execute a reviewed JSON job or an exported standalone job."""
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
    trans=isinstance(c,dict) and c.get('architecture') in ('BERT','ViT')
    if trans:
        choices.update(checkpoint=CHECKPOINTS,adaptation=['Full fine-tuning','LoRA'],
                       optimizer=['AdamW'],framework=['PyTorch'])
        bounds.update(batch=(1,32),lr=(1e-7,.005),trials=(1,4),rank=(0,64))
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
    if trans:
        options=['ViT' if SOURCES[c['dataset']][-1] else 'BERT']
        if CHECKPOINTS[c['checkpoint']][0]!=c['architecture'] or (c['rank']>0)!=(c['adaptation']=='LoRA'):
            raise ValueError('Incompatible checkpoint or LoRA rank')
    if c['architecture'] not in options:
        raise ValueError('Architecture and dataset disagree')
    return c


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def prepare(c,tokenizer=None):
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
        elif tokenizer is not None:
            x=dict(tokenizer(list(ds[column]),padding='max_length',max_length=128,truncation=True,return_tensors='np'))
            info['preprocessing']='Checkpoint WordPiece tokenizer, 128 tokens with attention masks'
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


CHECKPOINTS = {
    'google-bert/bert-base-uncased': ('BERT','86b5e0934494bd15c9632b12f734a8a67f723594'),
    'google/bert_uncased_L-2_H-128_A-2': ('BERT','30b0a37ccaaa32f332884b96992754e246e48c5f'),
    'google/vit-base-patch16-224-in21k': ('ViT','b4569560a39a0f1af58e3ddaf17facf20ab919b0'),
    'WinKawaks/vit-tiny-patch16-224': ('ViT','77d1485af66b34d4ed0fe95dbb0c60c7496f950b'),
}


def search_space(c):
    return [dict(lr=c['lr']*scale,weight_decay=decay)
            for scale,decay in [(1.,.01),(.5,0.),(2.,.01),(1.,0.)][:c['trials']]]


def partition(y,seed):
    import numpy as np
    rng=np.random.default_rng(seed)
    train,valid=[],[]
    for cls in np.unique(y):
        ids=rng.permutation(np.flatnonzero(y==cls))
        if len(ids)<2:
            raise ValueError('Need two training examples per class to tune')
        cut=max(1,int(round(len(ids)*.2)))
        valid.extend(ids[:cut])
        train.extend(ids[cut:])
    return np.array(train),np.array(valid)


def choose_trial(trials):
    return min(range(len(trials)),key=lambda i:(-trials[i]['accuracy'],trials[i]['loss'],i))


def transformer_run(c,save_to=None):
    os.environ['USE_TF']='0'
    import gc
    import numpy as np
    import torch as t
    import transformers
    from transformers import BertForSequenceClassification, ViTForImageClassification, BertTokenizerFast
    from huggingface_hub import snapshot_download
    start=time.monotonic()
    use=c['device']!='CPU' and t.cuda.is_available()
    if not use and c['device']=='GPU required':
        raise RuntimeError('A CUDA GPU is required. Choose a GPU runtime or explicitly allow CPU.')
    device='cuda' if use else 'cpu'
    repo=c['checkpoint']
    family,revision=CHECKPOINTS[repo]
    folder=snapshot_download(repo,revision=revision,token=False,allow_patterns=[
        'model.safetensors','config.json','tokenizer_config.json','vocab.txt','tokenizer.json','preprocessor_config.json'])
    with (Path(folder)/'model.safetensors').open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    text=family=='BERT'
    tokenizer=BertTokenizerFast.from_pretrained(folder,local_files_only=True) if text else None
    classes=SOURCES[c['dataset']][3]
    (train,test),data=prepare(c,tokenizer)
    runtime=dict(version=str(t.__version__),transformers=transformers.__version__,
                 device=t.cuda.get_device_name(0) if use else 'CPU',gpu=use)
    if not text:
        spec=json.loads((Path(folder)/'preprocessor_config.json').read_text())
        mean,std=[t.tensor(spec[k],device=device).reshape(1,3,1,1) for k in ['image_mean','image_std']]
        data['preprocessing']='RGB, bilinear resize to 224, checkpoint channel means and standard deviations'
    def fit(indices,params,validation=None):
        # Reset both the classification head and the minibatch order for every candidate.
        t.manual_seed(c['seed'])
        rng=np.random.default_rng(c['seed'])
        cls=BertForSequenceClassification if text else ViTForImageClassification
        model,loading=cls.from_pretrained(folder,use_safetensors=True,local_files_only=True,
                    num_labels=classes,ignore_mismatched_sizes=True,output_loading_info=True)
        for item in loading['missing_keys']+loading['mismatched_keys']:
            name=item if isinstance(item,str) else item[0]
            if not name.startswith('classifier.'):
                raise ValueError('Missing pretrained layer: '+name)
        if c['adaptation']=='LoRA':
            import peft
            runtime['peft']=peft.__version__
            cfg=peft.LoraConfig(r=c['rank'],lora_alpha=2*c['rank'],lora_dropout=.05,
                    target_modules=['query','value'],modules_to_save=['classifier'],bias='none')
            model=peft.get_peft_model(model,cfg)
            if any(p.requires_grad and 'lora_' not in n and 'classifier' not in n
                   for n,p in model.named_parameters()):
                raise ValueError('Unexpected trainable parameters outside adapters and head')
        model.to(device)
        trainable=[p for p in model.parameters() if p.requires_grad]
        runtime.update(parameters=sum(p.numel() for p in model.parameters()),
                       trainable=sum(p.numel() for p in trainable))
        opt=t.optim.AdamW(trainable,**params)
        def epoch(pair,ids,training):
            model.train(training)
            x,y=pair
            predictions=[]
            loss_sum=0.
            with t.set_grad_enabled(training):
                for offset in range(0,len(ids),c['batch']):
                    idx=ids[offset:offset+c['batch']]
                    labels=t.as_tensor(y[idx],device=device)
                    if text:
                        inputs={key:t.as_tensor(arr[idx],device=device) for key,arr in x.items()}
                    else:
                        pixels=t.as_tensor(x[idx],device=device).permute(0,3,1,2)
                        pixels=t.nn.functional.interpolate(pixels,size=(224,224),mode='bilinear',align_corners=False)
                        inputs={'pixel_values':(pixels-mean)/std}
                    if training:
                        opt.zero_grad(set_to_none=True)
                    out=model(**inputs,labels=labels)
                    if not t.isfinite(out.loss):
                        raise ValueError('Non-finite loss')
                    if training:
                        out.loss.backward()
                        t.nn.utils.clip_grad_norm_(trainable,1.)
                        opt.step()
                    loss_sum+=out.loss.item()*len(idx)
                    predictions.extend(out.logits.argmax(1).tolist())
            return dict(loss=loss_sum/len(ids),accuracy=float(np.mean(y[ids]==predictions))),predictions
        history=[]
        for i in range(c['epochs']):
            scores,_=epoch(train,rng.permutation(indices),True)
            history.append(scores)
            print('Trial' if validation is not None else 'Final','epoch',i+1,scores,file=sys.stderr,flush=True)
        if validation is not None:
            return dict(**params,**epoch(train,validation,False)[0])
        scores,pred=epoch(test,np.arange(len(test[1])),False)
        if save_to:
            Path(save_to).mkdir(parents=True,exist_ok=False)
            if c['adaptation']=='LoRA':
                model.peft_config['default'].base_model_name_or_path=repo
                model.peft_config['default'].revision=revision
            model.save_pretrained(save_to,safe_serialization=True)
            if tokenizer:
                tokenizer.save_pretrained(save_to)
            else:
                (Path(save_to)/'preprocessor_config.json').write_text(json.dumps(spec))
            (Path(save_to)/'replica-job.json').write_text(json.dumps(dict(config=c,revision=revision,params=params)))
        return scores,pred,history
    all_ids=np.arange(len(train[1]))
    space=search_space(c)
    trials=[]
    search=dict(trials=trials,selected=0,validationRows=0,refitRows=len(all_ids))
    if len(space)>1:
        ids,valid=partition(train[1],c['seed'])
        search.update(validationRows=len(valid),validationIndicesSHA256=sha(valid.astype('<i8').tobytes()))
        for params in space:
            trials.append(fit(ids,params,valid))
            gc.collect()
            if use:
                t.cuda.empty_cache()
        search['selected']=choose_trial(trials)
    search['params']=space[search['selected']]
    scores,pred,history=fit(all_ids,search['params'])
    matrix=np.zeros((classes,classes),dtype=int)
    np.add.at(matrix,(test[1],pred),1)
    return dict(schema='replicaai.transformer.1',config=c,data=data,runtime=runtime,history=history,
                checkpoint=dict(repository=repo,revision=revision,sha256=digest),search=search,
                test=scores,confusion=matrix.tolist(),seconds=round(time.monotonic()-start,3),
                difference=None if c['reference'] is None else scores['accuracy']-c['reference'])


def run(c,save_to=None):
    validate(c)
    if save_to and Path(save_to).exists():
        raise ValueError('Choose a new folder for saved weights')
    if c['architecture'] in ('BERT','ViT'):
        return transformer_run(c,save_to)
    if save_to:
        raise ValueError('Weight export is available for transformers')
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
    parser.add_argument('--save-to',help='New local folder for transformer weights or adapter')
    args=parser.parse_args()
    config=validate(json.loads(Path(args.job).read_text(encoding='utf8')) if args.job else JOB)
    if args.save_to and args.ssh:
        parser.error('--save-to is local only')
    result=remote(args.ssh,config) if args.ssh else run(config,args.save_to)
    Path(args.output).write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print(args.output,result['test'],result['runtime'])
