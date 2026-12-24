"""Phase 8. Local hybrid retrieval and a paired evaluation on frozen Phase 7 IDs."""
from pathlib import Path
import sys
import time
import threading
import hashlib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import corpus as c
from setup_retrieval import MODELS

ROOT=c.ROOT
OUT=ROOT/'semantic_run'
PRIOR=c.STORE/'a7000000000000000000000000000276'/'results.json'
gate=threading.Lock()
encoder=None
METHODS=['Section-aware','Dense','Hybrid','Reranked']
LIMIT=20
PREFIX='Represent this sentence for searching relevant passages: '

class Encoder:
    def __init__(self):
        sys.path.insert(0,str(ROOT/'.libs'))
        import torch
        import transformers
        from transformers import AutoTokenizer,AutoModel,AutoModelForSequenceClassification
        self.torch=torch
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.version=transformers.__version__
        self.tokenizers={}
        self.models={}
        for key,cls in [('dense',AutoModel),('cross',AutoModelForSequenceClassification)]:
            path=ROOT/'.models'/key
            if not (path/'model.safetensors').exists():
                raise RuntimeError('Run setup_retrieval.py to install the local model files.')
            self.tokenizers[key]=AutoTokenizer.from_pretrained(path,local_files_only=True)
            model=cls.from_pretrained(path,local_files_only=True,use_safetensors=True).eval().to(self.device)
            if self.device=='cuda':
                model.half()
            self.models[key]=model

    def predict(self,text,paired=False):
        key='cross' if paired else 'dense'
        torch=self.torch
        items=[]
        with torch.inference_mode():
            for i in range(0,len(text),48):
                inputs=self.tokenizers[key](text[i:i+48],padding=True,truncation=True,max_length=384,return_tensors='pt').to(self.device)
                out=self.models[key](**inputs)
                vec=out.logits[:,0].float() if paired else torch.nn.functional.normalize(out.last_hidden_state[:,0].float(),dim=1)
                items.append(vec.cpu().numpy())
        return np.concatenate(items)

def get():
    global encoder
    if encoder is None:
        encoder=Encoder()
    return encoder

def order(scores):
    return np.argsort(-scores,axis=1,kind='stable')

def fuse(lex,dense):
    return 1/(11+np.argsort(lex,axis=1))+1/(11+np.argsort(dense,axis=1))

def retrieve(body,sections,queries):
    if not body or not queries:
        raise ValueError('No searchable passages.')
    with gate:
        enc=get()
        strings=[s+' '+b for s,b in zip(sections,body)]
        vectorizer=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,stop_words='english')
        try:
            matrix=vectorizer.fit_transform(strings)
            lex=(vectorizer.transform(queries)@matrix.T).toarray()
        except ValueError:
            lex=np.zeros((len(queries),len(body)))
        vectors=enc.predict(strings)
        semantic=enc.predict([PREFIX+q for q in queries])@vectors.T
        a,b=order(lex),order(semantic)
        fused=order(fuse(a,b))
        shortlist=fused[:,:LIMIT]
        pairs=[(q,strings[i]) for q,indices in zip(queries,shortlist) for i in indices]
        cross=enc.predict(pairs,True).reshape(shortlist.shape)
        ranked=np.take_along_axis(shortlist,order(cross),axis=1)
        return [{k:v[i,:5].tolist() for k,v in zip(METHODS,[a,b,fused,ranked])} for i in range(len(queries))]

def evaluate(dest=OUT):
    start=time.monotonic()
    dest.mkdir(exist_ok=True)
    prior=c.read(PRIOR)
    rows=[]
    data=c.catalog()
    by_id={r['qid']:r for r in prior['rows']}
    for i,(key,p) in enumerate(sorted(data.items())):
        body,sections=c.paragraphs(p)
        qs=list(c.eligible(p,body))
        if not qs:continue
        answers=retrieve(body,sections,[q[1] for q in qs])
        for (qid,question,gold),ranks in zip(qs,answers):
            old=by_id[qid]
            if old['paper']!=key or old['gold']!=gold or old['rankings']['Section-aware']!=ranks['Section-aware']:
                raise ValueError('Phase 7 baseline changed for '+qid)
            rows.append(dict(paper=key,qid=qid,gold=gold,rankings=ranks))
        if i%20==0:
            print(i,len(rows),round(time.monotonic()-start,1),flush=True)
    if len(rows)!=len(by_id):
        raise ValueError('Incomplete study')
    chosen=set(prior['selected'])
    paired=[r for r in rows if r['qid'] in chosen]
    enc=get()
    result=dict(version='8.0',source=c.URL,sha256=c.SHA,models=MODELS,selected=prior['selected'],
        parameters=dict(rrf=10,shortlist=LIMIT,maxTokens=384,queryPrefix=PREFIX),
        device=enc.device,torch=str(enc.torch.__version__),transformers=enc.version,seconds=round(time.monotonic()-start,2),
        digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),papers=prior['papers'],rows=rows,
        full=c.summarize(rows,METHODS,'Section-aware'),paired=c.summarize(paired,METHODS,'Section-aware'))
    c.save(dest/'results.json',result)
    print(result['full'],flush=True)

if __name__=='__main__':
    evaluate()
