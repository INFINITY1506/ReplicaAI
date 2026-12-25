"""ReplicaAI generative instruction tuning on external CUDA hardware (Python 3.12)."""
import argparse
import base64
from collections import Counter
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import string
import subprocess
import sys
import tempfile
import time

JOB = None
MODELS = {
    'HuggingFaceTB/SmolLM2-135M-Instruct': '12fd25f77366fa6b3b4b768ec3050bf629380bac',
    'HuggingFaceTB/SmolLM2-360M-Instruct': 'a10cc1512eabd3dde888204e902eca88bddb4951',
    'Qwen/Qwen2.5-0.5B-Instruct': '7ae557604adf67be50417f59c2c2f167def9a775',
}
BENCHMARKS = {
    'OpenBookQA': ('allenai/openbookqa','388097ea7776314e93a529163e0fea805b8a6454','main'),
    'SQuAD': ('rajpurkar/squad','7b6d24c440a36b6815f21b70d25016731768db1f','plain_text'),
}
FILES = ['config.json','generation_config.json','model.safetensors','tokenizer.json',
         'tokenizer_config.json','special_tokens_map.json','merges.txt','vocab.json']
SIZES={'Pilot':(128,32,64),'Extended':(512,128,256)}
MODES=['QLoRA NF4','8-bit LoRA','BF16 LoRA']


def validate(c):
    options={'benchmark':BENCHMARKS,'model':['Auto',*MODELS],'mode':MODES,'size':SIZES}
    bounds={'seed':(0,2147483647),'batch':(1,8),'rank':(1,64),'epochs':(1,10),'lr':(1e-6,.002)}
    if not isinstance(c,dict) or set(c)!=set(options)|set(bounds):
        raise ValueError('Unexpected job fields')
    for key,values in options.items():
        if type(c[key]) is not str or c[key] not in values:
            raise ValueError('Unsupported '+key)
    for key,(lo,hi) in bounds.items():
        if type(c[key]) not in ((int,float) if key=='lr' else (int,)) or not lo<=c[key]<=hi:
            raise ValueError('Invalid '+key)
    return c


def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def normalize(s):
    s=s.lower().translate(str.maketrans('','',string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s).split())


def score(response,answers,choice):
    if choice:
        guess=response.strip().upper().rstrip('.')
        hit=float(guess in answers)
        return hit,hit
    x=normalize(response).split()
    hits=[]
    for answer in answers:
        y=normalize(answer).split()
        common=sum((Counter(x)&Counter(y)).values())
        hits.append((float(x==y),2*common/(len(x)+len(y)) if x or y else 1.))
    return max(a for a,b in hits),max(b for a,b in hits)


def winner(results,benchmark):
    metric='exact' if benchmark=='OpenBookQA' else 'f1'
    return min(range(len(results)),key=lambda i:(-results[i]['validation'][metric],
                                                -results[i]['validation']['exact'],i))


def row_example(row,choice):
    if choice:
        options='\n'.join(k+'. '+v for k,v in zip(row['choices']['label'],row['choices']['text']))
        prompt='Answer with just the correct option letter.\n'+row['question_stem']+'\n'+options
        answers=[row['answerKey']]
        group=row['question_stem']
    else:
        prompt='Extract a short answer from this passage. Return only the answer.\n'+row['context']+'\nQuestion: '+row['question']
        answers=row['answers']['text']
        group=row['context']
    return dict(id=row['id'],prompt=prompt,answers=answers,group=group)


def data_splits(c):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    name=c['benchmark']
    choice=name=='OpenBookQA'
    repo,rev,folder=BENCHMARKS[name]
    meta=dict(repository=repo,revision=rev,files={},splits={})
    def rows(split):
        path=hf_hub_download(repo,folder+'/'+split+'-00000-of-00001.parquet',repo_type='dataset',revision=rev,token=False)
        meta['files'][split]=digest(path)
        data=pq.read_table(path).to_pylist()
        random.Random(c['seed']).shuffle(data)
        return data
    seen=set()
    def sample(key,raw,n):
        items=[]
        for row in raw:
            item=row_example(row,choice)
            if item['group'] in seen or len(item['prompt'])>1100 or max(map(len,item['answers']))>90:
                continue
            seen.add(item['group'])
            del item['group']
            items.append(item)
            if len(items)==n:
                break
        if len(items)!=n:
            raise ValueError('Not enough distinct eligible examples')
        meta['splits'][key]=dict(count=n,idsSHA256=hashlib.sha256(json.dumps([x['id'] for x in items]).encode()).hexdigest())
        return items
    n,v,h=SIZES[c['size']]
    train=rows('train')
    training=sample('train',train,n)
    validation=sample('validation',rows('validation') if choice else train,v)
    def holdout():
        return sample('heldout',rows('test' if choice else 'validation'),h)
    return training,validation,holdout,meta


def masked(prompt,answer,eos):
    if not prompt or not answer or len(prompt)+len(answer)+1>1024:
        raise ValueError('Empty or overlong instruction pair')
    return prompt+answer+[eos],[-100]*len(prompt)+answer+[eos]


def encode(tok,item,training):
    prompt=tok.apply_chat_template([{'role':'user','content':item['prompt']}],
                                   tokenize=True,add_generation_prompt=True)
    if len(prompt)>992:
        raise ValueError('Instruction too long')
    if not training:
        return prompt
    answer=tok.encode(item['answers'][0],add_special_tokens=False)
    return masked(prompt,answer,tok.eos_token_id)


def load_base(name,c):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
    from huggingface_hub import snapshot_download
    path=snapshot_download(name,revision=MODELS[name],allow_patterns=FILES,max_workers=1,token=False)
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    opts={}
    if c['mode']=='QLoRA NF4':
        opts['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    elif c['mode']=='8-bit LoRA':
        opts['quantization_config']=BitsAndBytesConfig(load_in_8bit=True)
    model=AutoModelForCausalLM.from_pretrained(path,use_safetensors=True,trust_remote_code=False,
        local_files_only=True,dtype=torch.bfloat16,device_map={'':0},**opts)
    if opts and not getattr(model,'is_loaded_in_4bit' if c['mode']=='QLoRA NF4' else 'is_loaded_in_8bit',False):
        raise RuntimeError('Requested quantization was not applied')
    return model,tok,digest(Path(path)/'model.safetensors')


def evaluate(model,tok,items,c):
    import torch
    from transformers import GenerationConfig
    choice=c['benchmark']=='OpenBookQA'
    model.eval()
    tok.padding_side='left'
    config=GenerationConfig(max_new_tokens=4 if choice else 24,do_sample=False,use_cache=True,
                            pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
    predictions=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for offset in range(0,len(items),c['batch']):
            batch=items[offset:offset+c['batch']]
            enc=tok.pad({'input_ids':[encode(tok,x,False) for x in batch]},return_tensors='pt').to('cuda')
            out=model.generate(**enc,generation_config=config)
            texts=tok.batch_decode(out[:,enc.input_ids.shape[1]:],skip_special_tokens=True)
            for item,text in zip(batch,texts):
                exact,f1=score(text,item['answers'],choice)
                predictions.append(dict(id=item['id'],response=text,exact=exact,f1=f1))
    return dict(count=len(items),**{k:sum(x[k] for x in predictions)/len(items) for k in ('exact','f1')}),predictions


def fit(name,c,training,validation,folder):
    import torch
    import peft
    from transformers import set_seed
    set_seed(c['seed'])
    torch.cuda.reset_peak_memory_stats()
    base,tok,checksum=load_base(name,c)
    base.config.use_cache=False
    if c['mode']!='BF16 LoRA':
        base=peft.prepare_model_for_kbit_training(base,use_gradient_checkpointing=False)
    cfg=peft.LoraConfig(task_type='CAUSAL_LM',target_modules=['q_proj','v_proj'],
                        r=c['rank'],lora_alpha=2*c['rank'],lora_dropout=.05,bias='none')
    model=peft.get_peft_model(base,cfg)
    params=[p for p in model.parameters() if p.requires_grad]
    if not params or any('lora_' not in k and p.requires_grad for k,p in model.named_parameters()):
        raise RuntimeError('Expected only adapter parameters to be trainable')
    optimizer=torch.optim.AdamW(params,lr=c['lr'],weight_decay=.01)
    encoded=[encode(tok,x,True) for x in training]
    history=[]
    model.train()
    for epoch in range(c['epochs']):
        random.Random(c['seed']+epoch).shuffle(encoded)
        weighted=tokens=0
        for i in range(0,len(encoded),c['batch']):
            pairs=encoded[i:i+c['batch']]
            width=max(len(x) for x,_ in pairs)
            def pad(index,value):
                return torch.tensor([p[index]+[value]*(width-len(p[index])) for p in pairs],device='cuda')
            labels=pad(1,-100)
            mask=torch.tensor([[1]*len(x)+[0]*(width-len(x)) for x,_ in pairs],device='cuda')
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=model(input_ids=pad(0,tok.pad_token_id),attention_mask=mask,labels=labels,use_cache=False).loss
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step()
            n=int((labels!=-100).sum())
            weighted+=loss.item()*n
            tokens+=n
        history.append(weighted/tokens)
        print(name,'epoch',epoch+1,'answer loss',history[-1],file=sys.stderr,flush=True)
    validation_score,_=evaluate(model,tok,validation,c)
    print(name,'validation',validation_score,file=sys.stderr,flush=True)
    model.peft_config['default'].base_model_name_or_path=name
    model.peft_config['default'].revision=MODELS[name]
    model.save_pretrained(folder,safe_serialization=True,save_embedding_layers=False)
    return dict(model=name,revision=MODELS[name],sha256=checksum,answerLoss=history,validation=validation_score,
                trainable=sum(p.numel() for p in params),peakMiB=round(torch.cuda.max_memory_allocated()/2**20))


def run(c,save_to=None):
    validate(c)
    os.environ['USE_TF']='0'
    os.environ['TOKENIZERS_PARALLELISM']='false'
    import torch,transformers,peft,bitsandbytes,shutil
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Requires a CUDA runtime supporting BF16')
    if save_to and Path(save_to).exists():
        raise ValueError('Choose a fresh adapter directory')
    started=time.monotonic()
    training,validation,holdout,meta=data_splits(c)
    results=[]
    with tempfile.TemporaryDirectory(prefix='replica17-') as tmp:
        for i,name in enumerate(MODELS if c['model']=='Auto' else [c['model']]):
            results.append(fit(name,c,training,validation,Path(tmp)/str(i)))
            gc.collect()
            torch.cuda.empty_cache()
        selected=winner(results,c['benchmark'])
        record=results[selected]
        folder=Path(tmp)/str(selected)
        base,tok,checksum=load_base(record['model'],c)
        if checksum!=record['sha256']:
            raise ValueError('Checkpoint changed')
        if c['mode']!='BF16 LoRA':
            base=peft.prepare_model_for_kbit_training(base,use_gradient_checkpointing=False)
        model=peft.PeftModel.from_pretrained(base,folder,is_trainable=False)
        test,predictions=evaluate(model,tok,holdout(),c)
        if save_to:
            shutil.copytree(folder,save_to)
            (Path(save_to)/'replica-job.json').write_text(json.dumps(c,indent=2))
    return dict(schema='replicaai.llm.1',config=c,data=meta,candidates=results,selected=selected,
                test=test,predictions=predictions,seconds=round(time.monotonic()-started,2),
                runtime=dict(device=torch.cuda.get_device_name(0),torch=str(torch.__version__),
                    transformers=transformers.__version__,peft=peft.__version__,bitsandbytes=bitsandbytes.__version__))


def remote(host,c):
    if not re.fullmatch(r'[a-zA-Z0-9][\w.-]{0,99}',host):
        raise ValueError('Use a configured SSH host alias')
    payload=base64.b64encode(json.dumps(validate(c)).encode()).decode()
    source=Path(__file__).read_text(encoding='utf8').rsplit("if __name__==",1)[0]
    source+="\nprint('REPLICA_RESULT='+json.dumps(run(json.loads(base64.b64decode('"+payload+"'))),allow_nan=False))\n"
    proc=subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
                         host,'python3','-'],input=source.encode(),stdout=subprocess.PIPE,check=True)
    line=proc.stdout.decode().splitlines()[-1]
    if not line.startswith('REPLICA_RESULT='):
        raise RuntimeError('No remote result')
    result=json.loads(line.split('=',1)[1])
    if result.get('config')!=c or result.get('schema')!='replicaai.llm.1':
        raise ValueError('Remote job mismatch')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('job',nargs='?')
    p.add_argument('--output',default='llm-result.json')
    p.add_argument('--save-to')
    p.add_argument('--ssh')
    args=p.parse_args()
    job=json.loads(Path(args.job).read_text(encoding='utf8')) if args.job else JOB
    if args.ssh and args.save_to:
        p.error('Remote jobs return reports only')
    result=remote(args.ssh,job) if args.ssh else run(job,args.save_to)
    Path(args.output).write_text(json.dumps(result,allow_nan=False,indent=2),encoding='utf8')
    print(result['candidates'][result['selected']]['model'],result['test'])
