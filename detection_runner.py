"""ReplicaAI Phase 25. COCO val2017 detection and instance segmentation."""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import zipfile

JOB = None
BASE='https://s3.amazonaws.com/images.cocodataset.org/'
ANNOTATIONS=BASE+'annotations/annotations_trainval2017.zip'
SHA='113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268'
YOLO='https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx'
MASK='https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth'
MODELS={
    'YOLOX Nano':(YOLO,'c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d'),
    'DETR':('facebook/detr-resnet-50','70120ba84d68ca1211e007c4fb61d0cd5424be54'),
    'Mask R-CNN':(MASK,'bf2d0c1efbc936eeee2bc95a48e80ebc86b891f61b0106485937fc29f9315fc0'),
    'SAM':('facebook/sam-vit-base','70c1a07f894ebb5b307fd9eaaee97b9dfc16068f')}


def validate(c):
    if not isinstance(c,dict) or set(c)!={'model','count','task'} or c['model'] not in tuple(MODELS):
        raise ValueError('Choose a supported detection checkpoint')
    task={'SAM':'prompt','Mask R-CNN':'instance'}.get(c['model'],'boxes')
    if c['task']!=task or type(c['count']) is not int or c['count'] not in (4,32,128):
        raise ValueError('Check the task and select 4, 32 or 128 images')
    return c


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def fetch(url,expected=None):
    import requests
    cache=Path(os.environ.get('REPLICA_COCO',Path.home()/'.cache'/'replica25'))
    cache.mkdir(exist_ok=True,parents=True)
    path=cache/url.split('/')[-1]
    if path.exists() and (expected is None or digest(path)==expected):
        return path
    with tempfile.NamedTemporaryFile(dir=cache,delete=False) as f:
        temp=Path(f.name)
    try:
        with requests.get(url,stream=True,timeout=120) as response,temp.open('wb') as out:
            response.raise_for_status()
            for part in response.iter_content(1048576):
                out.write(part)
        if expected and digest(temp)!=expected:
            raise ValueError('Unexpected file digest for '+path.name)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def load_model(name,device):
    if name=='YOLOX Nano':
        import onnxruntime as ort
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=3
        path=fetch(YOLO,MODELS[name][1])
        return ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider']),None
    if name=='Mask R-CNN':
        from torchvision.models.detection import maskrcnn_resnet50_fpn
        import torch
        model=maskrcnn_resnet50_fpn(weights=None,weights_backbone=None,box_score_thresh=.01)
        model.load_state_dict(torch.load(fetch(MASK,MODELS[name][1]),weights_only=True,map_location='cpu'))
        return model.eval().to(device),None
    from huggingface_hub import snapshot_download
    from transformers import DetrForObjectDetection,DetrImageProcessor,SamModel,SamProcessor
    sam=name=='SAM'
    repo,rev=MODELS[name]
    path=snapshot_download(repo,revision=rev,allow_patterns=['*.json','model.safetensors' if sam else 'pytorch_model.bin'])
    proc=(SamProcessor if sam else DetrImageProcessor).from_pretrained(path,local_files_only=True)
    cls=SamModel if sam else DetrForObjectDetection
    model=cls.from_pretrained(path,local_files_only=True,weights_only=True,use_safetensors=sam)
    return model.eval().to(device),proc


def yolo(model,image,ids):
    import numpy as np
    import torch
    from torchvision.ops import batched_nms
    from PIL import Image
    inp=model.get_inputs()[0]
    _,_,h,w=inp.shape
    scale=min(w/image.width,h/image.height)
    crop=image.resize((int(image.width*scale),int(image.height*scale)),Image.Resampling.BILINEAR)
    x=np.full((h,w,3),114,dtype=np.float32)
    x[:crop.height,:crop.width]=np.asarray(crop)[:,:,::-1]
    pred=model.run(None,{inp.name:np.ascontiguousarray(x.transpose(2,0,1)[None])})[0][0]
    grids=[]
    for stride in (8,16,32):
        yy,xx=np.mgrid[:h//stride,:w//stride]
        grids.append(np.stack([xx,yy,np.full_like(xx,stride)],-1).reshape(-1,3))
    g=np.concatenate(grids)
    centers=(pred[:,:2]+g[:,:2])*g[:,2:]/scale
    radii=np.exp(pred[:,2:4])*g[:,2:]/(2*scale)
    boxes=torch.tensor(np.concatenate([centers-radii,centers+radii],1),dtype=torch.float32)
    scores,labels=torch.from_numpy(pred[:,4:5]*pred[:,5:]).max(1)
    take=scores>=.01
    boxes,scores,labels=boxes[take],scores[take],labels[take]
    keep=batched_nms(boxes.clamp(min=0),scores,labels,.45)[:100]
    return [(boxes[i].tolist(),float(scores[i]),ids[int(labels[i])],None) for i in keep]


def predict(name,model,proc,image,ids,device):
    if name=='YOLOX Nano':
        return yolo(model,image,ids)
    if name=='DETR':
        x=proc(images=image,return_tensors='pt').to(device)
        out=proc.post_process_object_detection(model(**x),threshold=.01,target_sizes=[image.size[::-1]])[0]
    else:
        from torchvision.transforms.functional import to_tensor
        out=model([to_tensor(image).to(device)])[0]
    results=[]
    for i,(box,score,label) in enumerate(zip(out['boxes'].tolist(),out['scores'].tolist(),out['labels'].tolist())):
        if label in ids:
            mask=out['masks'][i,0].cpu().numpy()>=.5 if 'masks' in out else None
            results.append((box,score,label,mask))
    return sorted(results,key=lambda x:-x[1])[:100]


def segment(model,proc,image,boxes,device):
    batch=proc(images=image,return_tensors='pt').to(device)
    embedding=model.get_image_embeddings(batch['pixel_values'])
    for start in range(0,len(boxes),8):
        group=boxes[start:start+8]
        x=proc(images=image,input_boxes=[group],return_tensors='pt').to(device)
        result=model(image_embeddings=embedding,input_boxes=x['input_boxes'],multimask_output=False)
        masks=proc.image_processor.post_process_masks(result.pred_masks.cpu(),x['original_sizes'].cpu(),x['reshaped_input_sizes'].cpu())[0]
        for mask in masks:
            yield mask[0].numpy()


def evaluate(coco,results,ids,kind):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import numpy as np
    detections=COCO()
    detections.dataset={'images':[coco.imgs[i] for i in ids],'categories':list(coco.cats.values()),'annotations':[]}
    for index,entry in enumerate(results,1):
        ann=dict(entry,id=index,iscrowd=0,area=entry['bbox'][2]*entry['bbox'][3])
        if kind=='segm':
            from pycocotools.mask import area
            ann['area']=float(area(ann['segmentation']))
        detections.dataset['annotations'].append(ann)
    with contextlib.redirect_stdout(io.StringIO()):
        detections.createIndex()
        ev=COCOeval(coco,detections,kind)
        ev.params.imgIds=ids
        ev.evaluate()
        ev.accumulate()
    precision=ev.eval['precision'][:,:,:,0,2]
    def avg(p):
        return float(p[p>=0].mean())
    stats={'map':avg(precision),'ap50':avg(precision[0]),'ap75':avg(precision[5])}
    # Export ranked match and ignore bits so the client can repeat COCO interpolation.
    evidence=[]
    for cat in ev.params.catIds:
        group=[e for e in ev.evalImgs if e and e['category_id']==cat and e['aRng']==ev.params.areaRng[0]]
        total=sum(int((e['gtIgnore']==0).sum()) for e in group)
        if not total:
            continue
        ranked=[]
        for e in group:
            for j,score in enumerate(e['dtScores']):
                matched=sum(1<<i for i in range(10) if e['dtMatches'][i,j])
                ignored=sum(1<<i for i in range(10) if e['dtIgnore'][i,j])
                ranked.append([score,matched,ignored])
        evidence.append(dict(label=coco.cats[cat]['name'],total=total,ranked=sorted(ranked,key=lambda x:-x[0])))
    return dict(metrics=stats,evidence=evidence)


def xyxy(box):
    x,y,w,h=box
    return [x,y,x+w,y+h]


def preview(mask):
    import numpy as np
    from PIL import Image
    a=np.asarray(Image.fromarray(mask.astype('uint8')).resize((96,96),Image.Resampling.NEAREST)).flatten()
    return np.flatnonzero(np.diff(np.r_[0,a,0])).tolist()


def run(config,dest,device='cpu'):
    c=validate(config)
    import torch
    import numpy as np
    from PIL import Image
    from pycocotools.coco import COCO
    from pycocotools.mask import encode
    from concurrent.futures import ThreadPoolExecutor
    name=c['model']
    if device not in ('cpu','cuda') or (device=='cuda' and (name=='YOLOX Nano' or not torch.cuda.is_available())):
        raise ValueError('Choose CPU for YOLOX or an available device for PyTorch')
    dest.mkdir(parents=True,exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError('Choose an empty result folder')
    torch.set_num_threads(3)
    torch.manual_seed(42)
    with zipfile.ZipFile(fetch(ANNOTATIONS,SHA)) as z:
        data=json.loads(z.read('annotations/instances_val2017.json'))
    coco=COCO()
    coco.dataset=data
    coco.createIndex()
    ids=sorted({a['image_id'] for a in data['annotations'] if not a.get('iscrowd')})[:c['count']]
    categories=sorted(coco.cats)
    def retrieve(i):
        return fetch(BASE+'val2017/'+format(i,'012d')+'.jpg')
    with ThreadPoolExecutor(4) as pool:
        paths=list(pool.map(retrieve,ids))
    model,proc=load_model(name,device)
    rows=[]
    results=[]
    with torch.inference_mode():
        for i,path in zip(ids,paths,strict=True):
            with Image.open(path) as src:
                image=src.convert('RGB')
            if image.size!=(coco.imgs[i]['width'],coco.imgs[i]['height']):
                raise ValueError('Unexpected image dimensions')
            anns=[a for a in coco.imgToAnns[i] if not a.get('iscrowd')]
            truth=[dict(label=coco.cats[a['category_id']]['name'],box=xyxy(a['bbox'])) for a in anns]
            predictions=[]
            if name=='SAM':
                masks=segment(model,proc,image,[x['box'] for x in truth],device)
                for ann,t,mask in zip(anns,truth,masks,strict=True):
                    actual=coco.annToMask(ann).astype(bool)
                    predictions.append(dict(**t,intersection=int((actual&mask).sum()),union=int((actual|mask).sum()),mask=preview(mask)))
                    t['mask']=preview(actual)
            else:
                for box,score,label,mask in predict(name,model,proc,image,categories,device):
                    x,y,a,b=[min(max(float(t),0),image.size[j%2]) for j,t in enumerate(box)]
                    if a<=x or b<=y:
                        continue
                    det=dict(image_id=i,category_id=label,score=float(score),bbox=[x,y,a-x,b-y])
                    if mask is not None:
                        det['segmentation']=encode(np.asfortranarray(mask.astype('uint8')))
                    results.append(det)
                    if score>=.25:
                        predictions.append(dict(box=[x,y,a,b],score=float(score),label=coco.cats[label]['name'],
                                                mask=preview(mask) if mask is not None else None))
                if name=='Mask R-CNN':
                    for t,ann in zip(truth,anns):
                        t['mask']=preview(coco.annToMask(ann))
            rows.append(dict(id=i,width=image.width,height=image.height,truth=truth,predictions=predictions,
                             sha256=digest(path)))
            if len(rows)%8==0:
                print(len(rows),'images',flush=True)
    if name=='SAM':
        scores=[p['intersection']/p['union'] for r in rows for p in r['predictions']]
        metrics=dict(meanIoU=sum(scores)/len(scores),instances=len(scores))
    else:
        metrics={'bbox':evaluate(coco,results,ids,'bbox')}
        if name=='Mask R-CNN':
            metrics['segm']=evaluate(coco,results,ids,'segm')
    report=dict(schema=25,config=c,checkpoint=MODELS[name],source=SHA,device=device,rows=rows,metrics=metrics)
    (dest/'detection-result.json').write_text(json.dumps(report,allow_nan=False),encoding='utf8')
    print(name,metrics if name=='SAM' else {k:v['metrics'] for k,v in metrics.items()},flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('job',nargs='?',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    a=p.parse_args()
    c=json.loads(a.job.read_text(encoding='utf8')) if a.job else JOB
    run(validate(c),a.output or Path(tempfile.mkdtemp(prefix='replica25-',dir='.')),a.device)
