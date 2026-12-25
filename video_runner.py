"""ReplicaAI Phase 24. Frozen Kinetics-400 recognition over equal-time windows."""
import argparse
import bisect
import json
import math
from pathlib import Path
import tempfile

JOB = None
MODELS = {
    'VideoMAE': ('MCG-NJU/videomae-base-finetuned-kinetics','488eb9a0565f257b32866000305c8178965eb9f6',16),
    'TimeSformer': ('facebook/timesformer-base-finetuned-k400','8aaf40ea7d3d282dcb0a5dea01a198320d15d6c0',8)
}
DATA = ('nateraw/kinetics-mini','9f4ed38128a355c352527209101be3e326471816')
ACTIONS = ['archery','bowling','flying kite','high jump']


def validate(c):
    if not isinstance(c,dict) or set(c)!={'model','windows','count'} or c['model'] not in tuple(MODELS):
        raise ValueError('Choose VideoMAE or TimeSformer')
    if type(c['windows']) is not int or c['windows'] not in (1,3,5):
        raise ValueError('Choose 1, 3 or 5 windows')
    if type(c['count']) is not int or c['count'] not in (4,12,40):
        raise ValueError('Choose 4, 12 or 40 validation clips')
    return c


def schedule(times,end,windows,frames):
    if not times or times[0]!=0 or not 0<end<=60.1 or end<=times[-1] or any(
            not math.isfinite(t) or (i and t<=times[i-1]) for i,t in enumerate(times)):
        raise ValueError('Expected increasing frame timestamps over at most 60 seconds')
    # Select the frame on screen at each equal-bin midpoint.
    return [[bisect.bisect_right(times,end*(w+(i+.5)/frames)/windows)-1
             for i in range(frames)] for w in range(windows)]


def sample(path,windows,frames):
    import av
    times=[]
    with av.open(str(path),format='mp4',options={'protocol_whitelist':'file'}) as video:
        stream=video.streams.video[0]
        ctx=stream.codec_context
        ctx.thread_count=2
        if ctx.width*ctx.height>4096*2160:
            raise ValueError('Video resolution exceeds 4K')
        for f in video.decode(video=0):
            if f.pts is None or len(times)>=3600:
                raise ValueError('Expected timestamps and at most 3,600 frames')
            if not times:
                start=f.pts
            times.append(float((f.pts-start)*f.time_base))
            if times[-1]>60:
                raise ValueError('Choose a clip up to 60 s')
        if len(times)<2:
            raise ValueError('Need at least two frames')
        duration=times[-1]+(float(f.duration*f.time_base) if f.duration else times[-1]-times[-2])
    indices=schedule(times,duration,windows,frames)
    wanted={i for group in indices for i in group}
    images={}
    with av.open(str(path),format='mp4',options={'protocol_whitelist':'file'}) as video:
        video.streams.video[0].codec_context.thread_count=2
        for i,frame in enumerate(video.decode(video=0)):
            if i in wanted:
                images[i]=frame.to_image()
            if len(images)==len(wanted):
                break
    return duration,[[times[i] for i in group] for group in indices],images,indices


def records(count):
    from huggingface_hub import snapshot_download
    folder=Path(snapshot_download(DATA[0],repo_type='dataset',revision=DATA[1],max_workers=3,
        allow_patterns=['val/'+a.replace(' ','_')+'/*.mp4' for a in ACTIONS]))
    for action in ACTIONS:
        files=sorted((folder/'val'/action.replace(' ','_')).glob('*.mp4'))
        if len(files)!=10:
            raise ValueError('Incomplete validation split')
        for p in files[:count//4]:
            yield p,p.stem,action


def rank(probs):
    return sorted(range(len(probs)),key=probs.__getitem__,reverse=True)[:5]


def score(rows,labels):
    if not rows:
        raise ValueError('Empty evaluation')
    n=len(rows)
    k=len(rows[0]['probabilities'])
    correct=[0]*k
    hits=top5=changes=0
    for r in rows:
        p=r['probabilities']
        target=labels.index(r['reference'])
        winners=[rank(v)[0] for v in p]
        for i,pred in enumerate(winners):
            correct[i]+=pred==target
        changes+=sum(a!=b for a,b in zip(winners,winners[1:]))
        top=rank([sum(col)/k for col in zip(*p,strict=True)])
        hits+=top[0]==target
        top5+=target in top
    return dict(top1=hits/n,top5=top5/n,windowAccuracy=[v/n for v in correct],
                switchRate=changes/(n*(k-1)) if k>1 else None)


def run(config,dest,device='cpu',clip=None,reference=None):
    c=validate(config)
    import av
    import torch
    import transformers as hf
    from huggingface_hub import snapshot_download
    if device not in ('cpu','cuda') or (device=='cuda' and not torch.cuda.is_available()):
        raise ValueError('Choose CPU or an available CUDA device')
    if reference is not None and clip is None:
        raise ValueError('Use --reference with --video')
    if clip is not None and (not clip.is_file() or clip.suffix.lower()!='.mp4'):
        raise ValueError('Choose a local MP4')
    dest.mkdir(parents=True,exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError('Choose an empty output folder')
    torch.set_num_threads(3)
    torch.manual_seed(42)
    name,rev,frames=MODELS[c['model']]
    mae=c['model']=='VideoMAE'
    folder=snapshot_download(name,revision=rev,allow_patterns=['*.json','model.safetensors' if mae else 'pytorch_model.bin'])
    cls=hf.VideoMAEForVideoClassification if mae else hf.TimesformerForVideoClassification
    proc=hf.VideoMAEImageProcessor.from_pretrained(folder,local_files_only=True)
    model=cls.from_pretrained(folder,local_files_only=True,use_safetensors=mae,weights_only=True).to(device).eval()
    labels=[model.config.id2label[i] for i in range(400)]
    if model.config.num_frames!=frames or len(set(labels))!=400 or not set(ACTIONS)<=set(labels):
        raise ValueError('Unexpected checkpoint configuration')
    if reference is not None and reference not in labels:
        raise ValueError('Supply an exact Kinetics-400 label')
    rows=[]
    inputs=[(clip,'local',reference)] if clip else records(c['count'])
    with torch.inference_mode():
        for path,key,ref in inputs:
            duration,times,images,indices=sample(path,c['windows'],frames)
            probs=[]
            for group in indices:
                features=proc([images[i] for i in group],return_tensors='pt').to(device)
                logits=model(**features).logits[0]
                probs.append(logits.float().softmax(-1).cpu().tolist())
            rows.append(dict(id=key,reference=ref,duration=duration,timestamps=times,probabilities=probs))
            del images
            if len(rows)%10==0:
                print(len(rows),'videos',flush=True)
    metrics=None if clip and reference is None else score(rows,labels)
    report=dict(schema=24,config=c,checkpoint=name,revision=rev,source=None if clip else DATA,
                runtime=dict(torch=torch.__version__,transformers=hf.__version__,av=av.__version__,device=device),
                labels=labels,rows=rows,metrics=metrics)
    (dest/'video-result.json').write_text(json.dumps(report,allow_nan=False),encoding='utf8')
    print(dest,metrics or [labels[i] for i in rank([sum(col) for col in zip(*probs)])],flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('job',nargs='?',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--video',type=Path)
    p.add_argument('--reference')
    a=p.parse_args()
    c=json.loads(a.job.read_text(encoding='utf8')) if a.job else JOB
    run(validate(c),a.output or Path(tempfile.mkdtemp(prefix='replica24-',dir='.')),a.device,a.video,a.reference)
