const detection25=(()=>{
  const models={
  "YOLOX Nano": [
    "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx",
    "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"
  ],
  "DETR": [
    "facebook/detr-resnet-50",
    "70120ba84d68ca1211e007c4fb61d0cd5424be54"
  ],
  "Mask R-CNN": [
    "https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth",
    "bf2d0c1efbc936eeee2bc95a48e80ebc86b891f61b0106485937fc29f9315fc0"
  ],
  "SAM": [
    "facebook/sam-vit-base",
    "70c1a07f894ebb5b307fd9eaaee97b9dfc16068f"
  ]
}
  const source="113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"
  const labels=["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"]
  const ids=[139,285,632,724,776,785,802,872,885,1000,1268,1296,1353,1425,1490,1503,1532,1584,1675,1761,1818,1993,2006,2149,2153,2157,2261,2299,2431,2473,2532,2587,2592,2685,2923,3156,3255,3501,3553,3661,3845,3934,4134,4395,4495,4765,4795,5001,5037,5060,5193,5477,5503,5529,5586,5600,5992,6012,6040,6213,6460,6471,6614,6723,6763,6771,6818,6894,6954,7088,7108,7278,7281,7386,7511,7574,7784,7795,7816,7818,7888,7977,7991,8021,8211,8277,8532,8629,8690,8762,8844,8899,9378,9400,9448,9483,9590,9769,9772,9891,9914,10092,10363,10583,10707,10764,10977,10995,11051,11122,11149,11197,11511,11615,11699,11760,11813,12062,12120,12280,12576,12639,12667,12670,12748,13004,13177,13201]

  const task=m=>m==='SAM'?'prompt':m==='Mask R-CNN'?'instance':'boxes'
  function assert(ok,msg='Invalid COCO report'){
    if(!ok)throw Error(msg)
  }
  function validate(c){
    assert(c&&Object.keys(c).sort().join()==='count,model,task'&&Object.keys(models).includes(c.model)&&task(c.model)===c.task,'Check model and task')
    assert([4,32,128].includes(c.count),'Choose 4, 32 or 128 validation images')
    return c
  }
  function infer(t){
    const modelsFound=[]
    if(/\byolo(?:[- ]?v?\d+\w*|x)?\b/i.test(t))modelsFound.push('YOLOX Nano')
    if(/\bdetr\b/i.test(t))modelsFound.push('DETR')
    if(/\bmask[- ]?r[- ]?cnn\b/i.test(t))modelsFound.push('Mask R-CNN')
    if(/\bsegment anything\b|\bsam\b.{0,48}\b(?:segment\w*|mask\w*|coco|vit[- ]?b)\b|\b(?:segmentation|coco|mask)\b.{0,48}\bsam\b/i.test(t)||/\bSAM\b/.test(t))modelsFound.push('SAM')
    const seg=/\b(?:image|instance|semantic|panoptic) segmentation\b/i.test(t)
    const detected=!!modelsFound.length||seg||/\bobject detection\b/i.test(t)
    const issues=[],defaults=[]
    if(modelsFound.length>1)issues.push('Choose one model per run')
    const model=modelsFound[0]||(seg?'Mask R-CNN':'DETR')
    if(!modelsFound.length||model==='YOLOX Nano'&&!/yolox[- ]?nano/i.test(t))defaults.push(model)
    if(/\byolo[- ]?v?\d|yolox[- ](?:tiny|small|medium|large|s|m|l|x)\b|(?:deformable|rt)[- ]detr|detr[- ]resnet[- ]?101|sam[- ]?2\b|sam[- ]vit[- ]?[lh]\b/i.test(t))issues.push('Unsupported checkpoint variant')
    if(/panoptic segmentation|semantic segmentation|pascal voc|coco[- ]?2014|open images/i.test(t)||seg&&task(model)==='boxes')issues.push('Choose a supported COCO 2017 detection or instance task')
    if(!/coco/i.test(t))defaults.push('COCO val2017')
    if(model==='SAM')defaults.push('ground-truth box prompts')
    const counts=[...new Set(Array.from(t.matchAll(/\b(\d[\d,]*)\s+(?:validation\s+)?images\b/gi),m=>+m[1].replaceAll(',','')))]
    if(counts.length>1)issues.push('Choose one sample size')
    if(!counts.length)defaults.push('32 images')
    const config={model,count:counts[0]??32,task:task(model)}
    try{validate(config)}catch(e){issues.push(e.message)}
    return {detected,issues,defaults,config}
  }
  function plan(t,args=[]){
    const r=infer(t)
    assert(r.detected,'Supply object detection or segmentation methods')
    assert(args.every(x=>['--detection','--run','--cpu'].includes(x)),'Use --detection, --run and --cpu')
    assert(!r.issues.length,r.issues.join('. '))
    return validate(r.config)
  }
  function ap(category,bit){
    let tp=0,n=0
    const curve=[]
    for(const [,match,ignore] of category.ranked){
      if(ignore&bit)continue
      n++
      if(match&bit){
        tp++
        curve.push(tp/n)
      }
    }
    assert(tp<=category.total)
    for(let i=curve.length-2;i>=0;i--)curve[i]=Math.max(curve[i],curve[i+1])
    let sum=0,i=0
    for(let j=0;j<=100;j++){
      while(i<curve.length&&(i+1)/category.total<j*.01)i++
      sum+=curve[i]||0
    }
    return sum/101
  }
  function metrics(evidence){
    const values=Array.from({length:10},(_,j)=>evidence.reduce((s,e)=>s+ap(e,1<<j),0)/evidence.length)
    return {map:values.reduce((a,b)=>a+b,0)/10,ap50:values[0],ap75:values[5]}
  }
  const close=(a,b)=>Number.isFinite(b)&&Math.abs(a-b)<1e-9
  const unit=x=>Number.isFinite(x)&&x>=0&&x<=1
  function check(r){
    const c=validate(r.config),sam=c.task==='prompt',masks=c.task!=='boxes'
    assert(r.schema===25&&r.source===source&&JSON.stringify(r.checkpoint)===JSON.stringify(models[c.model]))
    assert(Array.isArray(r.rows)&&r.rows.length===c.count)
    const counts=new Map(),ious=[]
    r.rows.forEach((x,i)=>{
      assert(x.id===ids[i]&&/^[a-f0-9]{64}$/.test(x.sha256)&&[x.width,x.height].every(n=>Number.isInteger(n)&&n>0&&n<=4096))
      assert(Array.isArray(x.truth)&&x.truth.length>0&&Array.isArray(x.predictions)&&(sam?x.predictions.length===x.truth.length:x.predictions.length<=100))
      function shape(p){
        assert(labels.includes(p.label)&&Array.isArray(p.box)&&p.box.length===4&&p.box.every((v,j)=>Number.isFinite(v)&&v>=0&&v<=(j%2?x.height:x.width)+.01))
        assert(p.box[0]<p.box[2]&&p.box[1]<p.box[3])
        if(masks)assert(Array.isArray(p.mask)&&p.mask.length%2===0&&p.mask.every((v,j)=>Number.isInteger(v)&&v>=0&&v<=9216&&(!j||v>p.mask[j-1])))
        else assert(p.mask==null)
      }
      for(const t of x.truth){
        shape(t)
        counts.set(t.label,(counts.get(t.label)||0)+1)
      }
      x.predictions.forEach((p,j)=>{
        shape(p)
        if(!sam)return assert(unit(p.score)&&p.score>=.25)
        const t=x.truth[j]
        assert(t.label===p.label&&JSON.stringify(p.box)===JSON.stringify(t.box))
        assert(Number.isInteger(p.union)&&p.union>0&&p.union<=x.width*x.height&&Number.isInteger(p.intersection)&&unit(p.intersection/p.union))
        ious.push(p.intersection/p.union)
      })
    })
    if(sam){
      const meanIoU=ious.reduce((s,v)=>s+v,0)/ious.length
      assert(close(meanIoU,r.metrics.meanIoU)&&r.metrics.instances===ious.length,'Mask IoU mismatch')
      return {...r,metrics:{meanIoU,instances:ious.length}}
    }
    const result={}
    for(const kind of masks?['bbox','segm']:['bbox']){
      const e=r.metrics[kind].evidence
      assert(Array.isArray(e)&&e.length===counts.size&&new Set(e.map(x=>x.label)).size===counts.size)
      for(const x of e){
        assert(counts.has(x.label)&&counts.get(x.label)===x.total&&Array.isArray(x.ranked)&&x.ranked.length<=100*c.count)
        x.ranked.forEach((row,i)=>{
          assert(Array.isArray(row)&&row.length===3&&unit(row[0])&&(!i||row[0]<=x.ranked[i-1][0])&&row.slice(1).every(n=>Number.isInteger(n)&&n>=0&&n<1024))
        })
      }
      const m=metrics(e)
      assert(Object.keys(m).every(k=>close(m[k],r.metrics[kind].metrics[k])),'COCO scores disagree with matches')
      result[kind]={metrics:m,evidence:e}
    }
    return {...r,metrics:result}
  }
  function runner(src,c){
    assert(src.includes('JOB = None'),'Runner unavailable')
    return src.replace('JOB = None',()=>'JOB = json.loads('+JSON.stringify(JSON.stringify(validate(c)))+')')
  }
  function notebook(src,c){
    const cell=source=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{},cells:[
      {cell_type:'markdown',metadata:{},source:'## ReplicaAI · '+c.model+' / '+c.count+' COCO images'+'\nFrozen evaluation. Downloads the checkpoint and dataset. Save the printed archive.'},
      cell('%pip install -q torch==2.9.1 torchvision==0.24.1 transformers==4.57.3 huggingface-hub==0.36.2 safetensors numpy pillow scipy pycocotools==2.0.11 onnxruntime requests'),
      cell('import tempfile, pathlib, sys, subprocess, shutil, torch\nfolder=pathlib.Path(tempfile.mkdtemp(prefix="replica25-",dir=".")).resolve()\nscript=folder/"detection_runner.py"\nscript.write_text('+JSON.stringify(runner(src,c))+',encoding="utf8")\nsubprocess.run([sys.executable,str(script),"--output",str(folder/"results"),"--device","cuda" if '+(c.model==='YOLOX Nano'?'False':'torch.cuda.is_available()')+' else "cpu"],check=True)\nprint(shutil.make_archive(str(folder),"zip",folder))')
    ]}
  }


  const pct=n=>(100*n).toFixed(2)+'%'
  async function asset(file){
    const res=await fetch('/demo/assets/'+file)
    assert(res.ok,'Could not load '+file)
    return res
  }
  function panelImage(parent,title,x,items,url,photo){
    const column=addEl(parent,'div')
    addEl(column,'strong',title)
    const stage=addEl(column,'div')
    stage.style.cssText='position:relative;margin:8px 0;background:#151b31;border-radius:8px;overflow:hidden'
    if(photo){
      const img=addEl(stage,'img')
      img.style.cssText='position:absolute;inset:0;width:100%;height:100%'
      img.referrerPolicy='no-referrer';img.alt='COCO '+x.id;img.src=url
    }
    const canvas=addEl(stage,'canvas')
    canvas.style.cssText='position:relative;display:block;width:100%;height:auto'
    canvas.width=x.width*2;canvas.height=x.height*2
    const ctx=canvas.getContext('2d')
    ctx.scale(2,2)
    const colors=['#54dfcc','#ffae59','#ad95ff','#ff7aab','#93ddff','#e3ed70']
    for(const p of items){
      const color=colors[labels.indexOf(p.label)%colors.length]
      const [a,b,c,d]=p.box
      if(p.mask){
        ctx.fillStyle=color;ctx.globalAlpha=.52
        for(let j=0;j<p.mask.length;j+=2){
          let i=p.mask[j]
          while(i<p.mask[j+1]){
            const stop=Math.min(p.mask[j+1],i+96-i%96)
            ctx.fillRect(i%96*x.width/96,Math.floor(i/96)*x.height/96,(stop-i)*x.width/96,x.height/96)
            i=stop
          }
        }
        ctx.globalAlpha=1
      }
      ctx.strokeStyle=color;ctx.lineWidth=x.width/220
      ctx.strokeRect(a,b,c-a,d-b)
    }
    if(!items.length)addEl(column,'p','No predictions above display threshold')
    items.forEach((p,i)=>{
      const note=p.score!=null?' · '+pct(p.score):p.union?' · IoU '+pct(p.intersection/p.union):''
      const line=addEl(column,'div',p.label+note)
      line.style.cssText='font-size:13px;margin:3px 0;padding-left:7px;border-left:4px solid '+colors[labels.indexOf(p.label)%colors.length]
    })
  }
  function display(view,reports){
    view.replaceChildren()
    for(const r of reports){
      const card=addEl(view,'div','','source'),m=r.metrics
      addEl(card,'strong',r.config.model+' · '+r.rows.length+' images · '+r.device)
      if(r.config.task==='prompt')addEl(card,'p',pct(m.meanIoU)+' mean mask IoU · '+m.instances+' annotated box prompts')
      else for(const kind of Object.keys(m)){
        const values=m[kind].metrics
        addEl(card,'p',(kind==='bbox'?'Boxes':'Masks')+' · '+pct(values.map)+' mAP · '+pct(values.ap50)+' AP50 · '+pct(values.ap75)+' AP75')
      }
      action(toolbar(card),'Save '+r.config.model+' report',()=>saveJSON(r.config.model+'.json',r))
    }
    addEl(view,'h3','Compare annotations and predictions')
    const grid=addEl(view,'div','','fields')
    const model=pick(grid,'Inspect model',reports.map(r=>r.config.model))
    if(reports.length>1)model.value='Mask R-CNN'
    const select=pick(grid,'COCO image',reports[0].rows.map(x=>x.id+' · '+x.truth[0].label+' · '+x.truth.length+' objects'))
    select.selectedIndex=1
    const option=addEl(view,'label'),photo=addEl(option,'input')
    photo.type='checkbox'
    addEl(option,'span','Load the selected source photo directly from COCO on Amazon S3')
    const result=addEl(view,'div')
    model.onchange=select.onchange=photo.onchange=()=>{
      result.replaceChildren()
      const r=reports[model.selectedIndex],x=r.rows[select.selectedIndex]
      const url='https://s3.amazonaws.com/images.cocodataset.org/val2017/'+String(x.id).padStart(12,'0')+'.jpg'
      const sam=r.config.model==='SAM'
      addEl(result,'p',sam?'SAM receives the annotated boxes. Labels and boxes are supplied, only masks are predicted.':'Preview shows scores ≥ 25%. Evaluation includes lower scores and uses the COCO crowd rules.')
      const pair=addEl(result,'div')
      pair.style.cssText='display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px'
      panelImage(pair,'Reference',x,x.truth,url,photo.checked)
      panelImage(pair,r.config.model,x,x.predictions,url,photo.checked)
      addEl(result,'small','Preview masks use a 96 × 96 grid. Scoring uses original pixels. Reference previews omit crowds.')
    }
    model.onchange()
  }
  function open(text=paper?.all||''){
    const root=panel('Detection and segmentation'),info=infer(text),c=info.config
    addEl(root,'p','COCO val2017 · Frozen checkpoints. Detection mAP averages precision across IoU thresholds from 0.50 to 0.95. SAM uses ground-truth boxes and is scored separately.')
    const view=addEl(root,'div')
    let request=0
    async function pilots(){
      const id=++request
      view.textContent='Checking COCO matches…'
      try{
        const results=await Promise.all(Object.keys(models).map(async name=>{
          const r=check(await (await asset(name.replaceAll(' ','')+'.json')).json())
          assert(r.config.model===name&&r.config.count===32)
          return r
        }))
        if(id!==request)return
        assert(results.every(r=>r.rows.every((x,i)=>x.sha256===results[0].rows[i].sha256)),'Unmatched images')
        display(view,results)
      }catch(e){if(id===request)view.textContent=e.message}
    }
    pilots()
    addEl(root,'h3','Reproduce the evaluation')
    if(info.detected)addEl(root,'p',[...info.issues,...info.defaults.map(x=>'Default · '+x)].join(' / ')||'Review the detected settings.')
    const grid=addEl(root,'div','','fields')
    const model=pick(grid,'Checkpoint',Object.keys(models)),count=pick(grid,'Validation images',[4,32,128])
    model.value=c.model;count.value=[4,32,128].includes(c.count)?c.count:32
    const note=addEl(root,'p')
    model.onchange=()=>{
      note.textContent=({SAM:'SAM ViT-B · mean mask IoU with annotated box prompts.','Mask R-CNN':'Mask R-CNN ResNet-50 FPN · box and mask mAP.',DETR:'DETR ResNet-50 · box mAP.','YOLOX Nano':'YOLOX Nano · box mAP using ONNX Runtime on CPU.'})[model.value]
    }
    model.onchange()
    addEl(root,'p','Run externally on CPU or CUDA. The first run downloads the checkpoint, COCO annotation archive and selected images.')
    const buttons=toolbar(root),status=addEl(root,'p')
    for(const type of ['Job','Python','Notebook'])action(buttons,'Export '+type,async()=>{
      try{
        const job=validate({model:model.value,task:task(model.value),count:+count.value})
        if(type==='Job')saveJSON('detection-job.json',job)
        else{
          const src=await (await asset('detection_runner.py')).text()
          if(type==='Python')saveCode('detection_runner.py',new Blob([runner(src,job)],{type:'text/plain'}))
          else saveJSON('detection.ipynb',notebook(src,job))
        }
        status.textContent='Exported '+job.model
      }catch(e){status.textContent=e.message}
    })
    const file=addEl(addEl(root,'label','Recompute detection-result.json locally'),'input')
    file.type='file';file.accept='.json'
    file.onchange=async()=>{
      try{
        const f=file.files[0]
        assert(f&&f.size<=12000000,'Select a report up to 12 MB')
        const r=check(JSON.parse(await f.text()))
        request++;display(view,[r])
        status.textContent='Recomputed from supplied matches or pixel counts. Provenance unverified.'
        view.scrollIntoView()
      }catch(e){status.textContent=e.message}
    }
    action(toolbar(root),'Restore COCO comparison',pilots)
  }
  return {task,infer,plan,validate,ap,metrics,check,runner,notebook,open}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=detection25
