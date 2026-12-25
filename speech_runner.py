"""ReplicaAI Phase 23. English speech recognition and keyword classification."""
import argparse
import collections
import io
import json
from itertools import islice
from pathlib import Path
import random
import re
import tempfile

JOB = None
MODELS = {
    'Whisper Tiny': ('openai/whisper-tiny.en','87c7102498dcde7456f24cfd30239ca606ed9063'),
    'Whisper Base': ('openai/whisper-base.en','911407f4214e0e1d82085af863093ec0b66f9cd6'),
    'Wav2Vec2': ('facebook/wav2vec2-base-960h','22aad52d435eb6dbaf354bdad9b0da84ce7d6156'),
    'Wav2Vec2 KS': ('superb/wav2vec2-base-superb-ks','372e0486cd83e6f0c05c20a27262e9ca09450d24')}
LIBRI = ('openslr/librispeech_asr','71cacbfb7e2354c4226d01e70d77d5fca3d04ba1')
SUPERB = ('superb','4b5ccb1d4776ce2af83f86a175137663835f0b1c')
LABELS = 'yes no up down left right on off stop go _silence_ _unknown_'.split()


def validate(c):
    if not isinstance(c,dict) or set(c)!={'model','split','count','seed'}:
        raise ValueError('Invalid job fields')
    ks = c['model']=='Wav2Vec2 KS'
    if c['model'] not in tuple(MODELS) or c['split'] not in (('ks',) if ks else ('clean','other')):
        raise ValueError('Incompatible checkpoint and dataset')
    if type(c['count']) is not int or c['count'] not in ((3081,) if ks else (16,128,512)):
        raise ValueError('Unsupported evaluation size')
    if type(c['seed']) is not int or not 0<=c['seed']<=2147483647:
        raise ValueError('Invalid seed')
    return c


def words(s):
    return re.findall("[a-z0-9]+(?:'[a-z0-9]+)*",s.lower().replace('’',"'"))


def edits(reference,hypothesis):
    """Minimum word edits. Break ties by substitution, deletion, insertion."""
    a,b = words(reference),words(hypothesis)
    if not a or max(len(a),len(b))>512:
        raise ValueError('Expected 1–512 reference words and at most 512 predicted words')
    prev = [(j,0,0,j) for j in range(len(b)+1)]
    for i,x in enumerate(a,1):
        row = [(i,0,i,0)]
        for j,y in enumerate(b,1):
            if x==y:
                row.append(prev[j-1])
            else:
                choices = [prev[j-1],prev[j],row[-1]]
                op = min(range(3),key=lambda k:choices[k][0])
                counts = list(choices[op])
                counts[0]+=1
                counts[op+1]+=1
                row.append(tuple(counts))
        prev = row
    _,s,d,i = prev[-1]
    return dict(words=len(a),substitutions=s,deletions=d,insertions=i)


def score(rows,ks):
    if not rows:
        raise ValueError('Empty evaluation')
    if ks:
        matrix = [[0]*len(LABELS) for _ in LABELS]
        for r in rows:
            matrix[LABELS.index(r['reference'])][LABELS.index(r['prediction'])]+=1
        f1 = []
        for i,row in enumerate(matrix):
            denom = sum(row)+sum(t[i] for t in matrix)
            f1.append(2*row[i]/denom if denom else 0.)
        return dict(accuracy=sum(r[i] for i,r in enumerate(matrix))/len(rows),macroF1=sum(f1)/len(f1),matrix=matrix)
    totals = collections.Counter()
    for r in rows:
        totals.update(edits(r['reference'],r['prediction']))
    return dict(totals,wer=(totals['substitutions']+totals['deletions']+totals['insertions'])/totals['words'])


def waveform(source,ks):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    with sf.SoundFile(source) as f:
        if not (8000<=f.samplerate<=96000 and 1<=f.channels<=2 and .05<=len(f)/f.samplerate<=(1 if ks else 30)):
            raise ValueError('Use mono or stereo at 8–96 kHz, 0.05–30 s for ASR or 0.05–1 s for keywords')
        x=f.read(dtype='float32',always_2d=True).mean(axis=1)
        if f.samplerate!=16000:
            x=resample_poly(x,16000,f.samplerate)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite waveform')
    return np.pad(x,(0,16000-len(x))) if ks else x


def records(c):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    import soundfile as sf
    ks=c['split']=='ks'
    repo,rev=SUPERB if ks else LIBRI
    file='ks/test-00000-of-00001.parquet' if ks else c['split']+'/test/0000.parquet'
    path=hf_hub_download(repo,file,revision=rev,repo_type='dataset')
    data=pq.ParquetFile(path)
    if ks:
        names=json.loads(data.schema_arrow.metadata[b'huggingface'])['info']['features']['label']['names']
        if names!=LABELS:
            raise ValueError('Unexpected dataset labels')
    order=list(range(data.metadata.num_rows))
    if not ks:
        random.Random(c['seed']).shuffle(order)
    # Both pinned LibriSpeech splits contain fewer than 16 clips over 30 s.
    candidates=order[:c['count']+16]
    selected=set(candidates)
    table={}
    start=0
    for batch in data.iter_batches(batch_size=64):
        for j in range(batch.num_rows):
            if start+j in selected:
                table[start+j]=batch.slice(j,1).to_pylist()[0]
        start+=batch.num_rows
    accepted=0
    for i in candidates:
        row=table[i]
        buf=io.BytesIO(row['audio']['bytes'])
        if sf.info(buf).duration>30:
            continue
        buf.seek(0)
        yield str(i) if ks else row['id'],waveform(buf,ks),names[row['label']] if ks else row['text']
        accepted+=1
        if accepted==c['count']:
            break


def run(config,dest,device='cpu',wav=None,reference=None):
    c=validate(config)
    import torch
    import transformers as hf
    from huggingface_hub import snapshot_download
    ks=c['split']=='ks'
    if device not in ('cpu','cuda') or (device=='cuda' and not torch.cuda.is_available()):
        raise ValueError('Select CPU or an available CUDA device')
    if reference is not None and not wav:
        raise ValueError('Use --reference with --wav')
    if wav:
        if reference is not None:
            if ks and reference not in LABELS:
                raise ValueError('Expected one keyword class')
            if not ks:
                edits(reference,'')
        inputs=[('local',waveform(str(wav),ks),reference)]
    else:
        inputs=records(c)
    dest.mkdir(parents=True,exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError('Choose an empty output folder')
    torch.set_num_threads(3)
    torch.manual_seed(c['seed'])
    name,rev=MODELS[c['model']]
    folder=snapshot_download(name,revision=rev,max_workers=1,
        allow_patterns=['*.json','*.txt','pytorch_model.bin' if ks else 'model.safetensors'])
    whisper=c['model'].startswith('Whisper')
    cls=hf.Wav2Vec2ForSequenceClassification if ks else hf.WhisperForConditionalGeneration if whisper else hf.Wav2Vec2ForCTC
    proc=(hf.AutoFeatureExtractor if ks else hf.AutoProcessor).from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    model=cls.from_pretrained(folder,local_files_only=True,weights_only=True,use_safetensors=not ks).to(device).eval()
    if ks and set(model.config.id2label.values())!=set(LABELS):
        raise ValueError('Unexpected checkpoint labels')
    rows=[]
    with torch.inference_mode():
        it=iter(inputs)
        while True:
            batch=list(islice(it,32 if ks else 4 if whisper else 1))
            if not batch:
                break
            audio=[r[1] for r in batch]
            features=proc(audio,sampling_rate=16000,return_tensors='pt',return_attention_mask=whisper).to(device)
            if whisper:
                tokens=model.generate(**features,do_sample=False,num_beams=1,max_new_tokens=256)
                predictions=proc.batch_decode(tokens,skip_special_tokens=True)
            elif ks:
                ids=model(**features).logits.argmax(-1).tolist()
                predictions=[model.config.id2label[i] for i in ids]
            else:
                predictions=proc.batch_decode(model(**features).logits.argmax(-1))
            for (key,x,ref),pred in zip(batch,predictions,strict=True):
                rows.append(dict(id=key,seconds=len(x)/16000,reference=ref,prediction=pred.strip()))
            if len(rows)%64==0:
                print(len(rows),'clips',flush=True)
    if not wav and len(rows)!=c['count']:
        raise ValueError('Incomplete dataset')
    report=dict(schema=23,config=c,checkpoint=name,revision=rev,source=None if wav else SUPERB if ks else LIBRI,
                runtime=dict(device=device,torch=torch.__version__,transformers=hf.__version__),
                rows=rows,metrics=score(rows,ks) if not wav or reference is not None else None)
    (dest/'speech-result.json').write_text(json.dumps(report,allow_nan=False),encoding='utf8')
    print(dest,report['metrics'] if not wav else rows[0],flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('job',nargs='?',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--wav',type=Path)
    p.add_argument('--reference')
    a=p.parse_args()
    c=json.loads(a.job.read_text(encoding='utf8')) if a.job else JOB
    run(validate(c),a.output or Path(tempfile.mkdtemp(prefix='replica23-',dir='.')),a.device,a.wav,a.reference)
