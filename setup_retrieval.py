"""Download pinned model data only. No remote Python modules are loaded."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
import hashlib

ROOT=Path(__file__).resolve().parent
WEIGHTS={'dense':'3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad',
         'cross':'821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae'}
MODELS={'dense':('BAAI/bge-small-en-v1.5','5c38ec7c405ec4b44b94cc5a9bb96e735b38267a'),
        'cross':('cross-encoder/ms-marco-MiniLM-L6-v2','233902d25c440f23af6f7d6e94d2946bac0bee0a')}
def fetch(key):
    model,revision=MODELS[key]
    folder=ROOT/'.models'/key
    folder.mkdir(exist_ok=True,parents=True)
    for name in ['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','model.safetensors']:
        dest=folder/name
        if dest.exists() and (name!='model.safetensors' or hashlib.sha256(dest.read_bytes()).hexdigest()==WEIGHTS[key]):
            continue
        r=requests.get(f'https://huggingface.co/{model}/resolve/{revision}/{name}',timeout=120)
        if not r.ok:raise RuntimeError(f'{key} {name} HTTP {r.status_code}')
        raw=r.content
        if name=='model.safetensors' and hashlib.sha256(raw).hexdigest()!=WEIGHTS[key]:
            raise RuntimeError('Model weight checksum mismatch.')
        print(key,name,len(raw),hashlib.sha256(raw).hexdigest(),flush=True)
        dest.write_bytes(raw)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:list(pool.map(fetch,MODELS))
