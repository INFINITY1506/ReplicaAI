const spatial26=(()=>{
  const models=['PointNet','PointNet++','Depth Anything V2','NeRF']
  const tasks=['Point clouds','Depth','Reconstruction']
  const names='airplane bathtub bed bench bookshelf bottle bowl car chair cone cup curtain desk door dresser flower_pot glass_box guitar keyboard lamp laptop mantel monitor night_stand person piano plant radio range_hood sink sofa stairs stool table tent toilet tv_stand vase wardrobe xbox'.split(' ')
  const sizes=[[4,12,24],[4,32,128],[200,1200,3000]]
  const units=['epochs','images','steps']
  const kind=m=>Math.max(0,models.indexOf(m)-1)
  const point=['jxie/modelnet40-2048','5ae9a4a64ed57c5340517862ab0b0bf5d8a99831']
  const depth=['train-org/nyu-depth-v2-val','d378b2e020e8c4310c46c9073f4dd5bdccf2dc8e']
  const checkpoint=['depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf','8078d68a9c75a972131914f6afd0c1723be0da7f']
  const scene='replica-three-spheres-v1'
  function assert(ok,msg='Invalid 3D report'){
    if(!ok)throw Error(msg)
  }
  function validate(c){
    assert(c&&Object.keys(c).sort().join()==='budget,model,seed'&&models.includes(c.model),'Choose a supported model')
    assert(sizes[kind(c.model)].includes(c.budget),'Unsupported '+units[kind(c.model)])
    assert(Number.isInteger(c.seed)&&c.seed>=0&&c.seed<2**31,'Invalid seed')
    return c
  }
  function infer(t){
    const pp=/\bpoint[- ]?net\s*(?:\+\s*\+|plus[- ]?plus)/i.test(t)
    const pn=/\bpoint[- ]?net\b(?!\s*(?:\+|plus))/i.test(t)
    const points=pn||pp||/\bmodelnet[- ]?40|point[- ]cloud classification/i.test(t)
    const dep=/\bdepth[- ](?:anything|estimation)|nyu[- ]?depth/i.test(t)
    const field=/\bnerf\b|neural radiance fields?|3d reconstruction/i.test(t)
    const issues=[],defaults=[]
    if(Number(points)+Number(dep)+Number(field)>1||pn&&pp)issues.push('Choose one 3D experiment')
    const model=field?'NeRF':dep?'Depth Anything V2':pp?'PointNet++':'PointNet'
    const k=kind(model)
    if(field&&!/\bnerf\b|neural radiance fields?/i.test(t))defaults.push('NeRF')
    if(!pn&&!pp&&!field&&!/depth[- ]anything/i.test(t))defaults.push(model)
    if(/modelnet[- ]?10\b|shapenet|kitti|instant[- ]ngp|mip[- ]nerf|nerf[- ]synthetic|blender dataset|depth[- ]anything[- ]v1|midas|zoedepth/i.test(t))issues.push('Dataset or architecture outside supported protocol')
    if(k===0&&/\b(?:1,?024|2,?048|4,?096)\s+points/i.test(t))issues.push('This protocol uses 512 input points')
    const re=[/\b(\d[\d,]*)\s+epochs?\b/gi,/\b(\d[\d,]*)\s+(?:validation |test )?images\b/gi,/\b(\d[\d,]*)\s+(?:steps|iterations)\b/gi][k]
    const budgets=[...new Set(Array.from(t.matchAll(re),m=>Number(m[1].replaceAll(',',''))))]
    if(budgets.length>1)issues.push('Choose one value for '+units[k])
    const seed=t.match(/\bseed\s*[:=]?\s*(-?\d+)/i)
    const config={model,budget:budgets[0]??sizes[k][1],seed:seed?Number(seed[1]):42}
    if(!budgets.length)defaults.push(config.budget+' '+units[k])
    if(!seed&&k!==1)defaults.push('seed 42')
    defaults.push(['ModelNet40 · 512 points','NYU Depth V2 · metric indoor small','Synthetic three-sphere scene'][k])
    try{validate(config)}catch(e){issues.push(e.message)}
    return {detected:points||dep||field,issues,defaults,config}
  }
  function plan(t,args=[]){
    const r=infer(t)
    assert(r.detected,'Supply PointNet, depth estimation or NeRF methods')
    assert(args.every(a=>['--3d','--run','--cpu','--cuda'].includes(a))&&!(args.includes('--cpu')&&args.includes('--cuda')),'Choose --cpu or --cuda for a 3D run')
    assert(!r.issues.length,r.issues.join('. '))
    return validate(r.config)
  }
  const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b)
  const sum=a=>a.reduce((s,x)=>s+x,0)
  const mean=a=>sum(a)/a.length
  const valid=x=>Number.isFinite(x)&&x>=0
  const list=(a,n,fn)=>Array.isArray(a)&&a.length===n&&a.every(fn)
  function cloud(a,n,scale){
    assert(list(a,n,v=>list(v,3,x=>Number.isFinite(x)&&Math.abs(x)<=scale)))
  }
  function score(r){
    const {model,budget}=validate(r.config),k=kind(model),rows=r.rows
    assert(r.schema===26&&equal(r.source,[point,depth,scene][k]))
    if(k!==1)assert(list(r.loss,k===0?budget:budget/100,valid))
    if(k===0){
      assert(list(rows,2468,a=>list(a,6,x=>Number.isInteger(x)&&x>=0&&x<40)&&new Set(a.slice(1)).size===5))
      assert(list(r.examples,40,([i,a],label)=>{
        cloud(a,512,1000)
        return Number.isInteger(i)&&rows[i]?.[0]===label
      }))
      const top=n=>mean(rows.map(a=>Number(a.slice(1,n+1).includes(a[0]))))
      return {top1:top(1),top5:top(5)}
    }
    if(k===1){
      assert(equal(r.checkpoint,checkpoint))
      const map=a=>list(a,4800,x=>Number.isInteger(x)&&x>=0&&x<=2000)
      assert(list(rows,budget,(x,i)=>x.id===i&&Number.isInteger(x.pixels)&&x.pixels>0&&x.pixels<=307200&&
        valid(x.relative)&&valid(x.squared)&&Number.isInteger(x.hits)&&x.hits>=0&&x.hits<=x.pixels&&map(x.reference)&&map(x.prediction)))
      const total=key=>sum(rows.map(r=>r[key])),n=total('pixels')
      return {rmse:Math.sqrt(total('squared')/n),absRel:total('relative')/n,delta1:total('hits')/n}
    }
    const rgb=a=>list(a,12288,x=>Number.isInteger(x)&&x>=0&&x<=255)
    assert(list(rows,8,(x,i)=>x.id===1+i*6&&valid(x.mse)&&x.mse<=1&&rgb(x.reference)&&rgb(x.prediction)))
    const a=r.forward,b=r.backward
    for(const d of [a,b])assert(Array.isArray(d)&&d.length>0&&d.length<=32768&&d.every(x=>valid(x)&&x<=12))
    cloud(r.predictedCloud,Math.ceil(a.length/4),6)
    cloud(r.trueCloud,Math.ceil(b.length/4),6)
    const inside=v=>v.filter(x=>x<=.05).length/v.length,p=inside(a),rec=inside(b)
    return {psnr:-10*Math.log10(Math.max(1e-12,mean(rows.map(x=>x.mse)))),chamfer:(mean(a)+mean(b))/2,fscore:p+rec?2*p*rec/(p+rec):0}
  }
  function check(r){
    const metrics=score(r)
    assert(Object.keys(metrics).every(k=>Number.isFinite(r.metrics?.[k])&&Math.abs(metrics[k]-r.metrics[k])<1e-8),'Metrics disagree with saved measurements')
    return {...r,metrics}
  }
  function runner(src,c){
    assert(src.includes('JOB = None'),'Runner unavailable')
    return src.replace('JOB = None',()=>'JOB = json.loads('+JSON.stringify(JSON.stringify(validate(c)))+')')
  }
  function notebook(src,c){
    const cell=source=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{},cells:[
      {cell_type:'markdown',metadata:{},source:'## ReplicaAI · '+c.model+' / '+c.budget+' '+units[kind(c.model)]+'\nUse CUDA for training when available. ModelNet40 and NYU experiments download data. Save the printed archive.'},
      cell('%pip install -q "torch==2.9.1" transformers==4.57.3 huggingface-hub==0.36.2 safetensors numpy pillow pyarrow scipy'),
      cell('import tempfile, pathlib, sys, subprocess, shutil, torch\nfolder=pathlib.Path(tempfile.mkdtemp(prefix="replica26-",dir=".")).resolve()\nscript=folder/"spatial_runner.py"\nscript.write_text('+JSON.stringify(runner(src,c))+',encoding="utf8")\nsubprocess.run([sys.executable,str(script),"--output",str(folder/"results"),"--device","cuda" if torch.cuda.is_available() else "cpu"],check=True)\nprint(shutil.make_archive(str(folder),"zip",folder))')
    ]}
  }


  const pct=x=>(100*x).toFixed(2)+'%'
  function summary(r){
    const m=r.metrics
    if('top1' in m)return pct(m.top1)+' top-1 · '+pct(m.top5)+' top-5 · 2,468 test shapes'
    if('rmse' in m)return m.rmse.toFixed(3)+' m RMSE · '+m.absRel.toFixed(3)+' AbsRel · '+pct(m.delta1)+' δ₁'
    return m.psnr.toFixed(2)+' dB PSNR · '+m.chamfer.toFixed(4)+' Chamfer · '+pct(m.fscore)+' F-score at 0.05'
  }
  function card(parent,r){
    const box=addEl(parent,'div','','source')
    addEl(box,'strong',r.config.model+' · '+r.config.budget+' '+units[kind(r.config.model)])
    addEl(box,'p',summary(r))
    action(toolbar(box),'Save report',()=>saveCode('spatial-result.json',new Blob([JSON.stringify(r)],{type:'application/json'})))
  }
  function viewer(root,sets){
    const canvas=addEl(root,'canvas')
    canvas.width=880;canvas.height=510
    canvas.style.cssText='width:100%;display:block;background:#10192e;border-radius:14px;touch-action:none;cursor:grab'
    canvas.setAttribute('aria-label','Rotatable 3D point cloud')
    const ctx=canvas.getContext('2d')
    let yaw=.42,pitch=.24
    const draw=()=>{
      ctx.clearRect(0,0,880,510)
      const points=[]
      for(const [cloud,color] of sets)for(const [x,y,z] of cloud){
        const h=Math.sin(yaw)*x+Math.cos(yaw)*z
        points.push([Math.cos(yaw)*x-Math.sin(yaw)*z,Math.cos(pitch)*y-Math.sin(pitch)*h,Math.sin(pitch)*y+Math.cos(pitch)*h,color])
      }
      points.sort((a,b)=>a[2]-b[2])
      for(const [x,y,z,color] of points){
        const s=205/(1-.14*z)
        ctx.globalAlpha=Math.max(.24,Math.min(.96,.65+z*.3))
        ctx.fillStyle=color
        ctx.beginPath();ctx.arc(440+s*x,255-s*y,sets.length===1?4.6:2.7,0,2*Math.PI);ctx.fill()
      }
    }
    let drag
    canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId)}
    canvas.onpointermove=e=>{
      if(!drag)return
      yaw+=(e.clientX-drag[0])*.012;pitch+=(e.clientY-drag[1])*.012
      drag=[e.clientX,e.clientY];draw()
    }
    canvas.onlostpointercapture=()=>{drag=null}
    const controls=toolbar(root)
    addEl(controls,'span','Drag to rotate')
    action(controls,'Turn',()=>{yaw+=Math.PI/4;draw()})
    action(controls,'Tilt',()=>{pitch+=Math.PI/6;draw()})
    action(controls,'Reset view',()=>{yaw=.42;pitch=.24;draw()})
    draw()
  }
  function raster(parent,title,data,isDepth){
    const col=addEl(parent,'div')
    addEl(col,'strong',title)
    const canvas=addEl(col,'canvas')
    const w=canvas.width=isDepth?80:64,h=canvas.height=isDepth?60:64
    canvas.style.cssText='display:block;width:100%;margin-top:6px;border-radius:8px;image-rendering:pixelated'
    const ctx=canvas.getContext('2d'),img=ctx.createImageData(w,h)
    for(let i=0;i<w*h;i++){
      const t=Math.min(1,data[i]/1000)
      const color=isDepth?[249-225*t,207-173*t,74+107*t]:data.slice(i*3,i*3+3)
      img.data.set([...color,255],i*4)
    }
    ctx.putImageData(img,0,0)
  }
  function showRuns(view,runs){
    view.replaceChildren()
    const r=runs[0],k=kind(r.config.model)
    for(const run of runs)card(view,run)
    if(k===0){
      addEl(view,'p','ModelNet40 · 512 points per shape. Inspect the first test example in each category.')
      const s=pick(view,'Reference class',names),detail=addEl(view,'div')
      s.onchange=()=>{
        detail.replaceChildren()
        const [index,xyz]=r.examples[s.selectedIndex]
        for(const run of runs)addEl(detail,'p',run.config.model+' top five · '+run.rows[index].slice(1).map(x=>names[x]).join(', '))
        viewer(detail,[[xyz.map(p=>p.map(x=>x/1000)),'#60e8d8']])
      }
      s.onchange()
      return
    }
    const depth=k===1
    addEl(view,'p',depth?'NYU Depth V2 · gold is near, violet is 10 m. Maps show sampled pixels. Metrics use valid full-resolution pixels without scale alignment.':'Three-sphere scene · RGB training from 24 views. Eight unseen views measure rendering and visible surface quality in scene units.')
    const s=pick(view,depth?'Validation image':'Held-out camera',r.rows.map(x=>String(x.id)))
    const detail=addEl(view,'div')
    s.onchange=()=>{
      detail.replaceChildren()
      const x=r.rows[s.selectedIndex],pair=addEl(detail,'div')
      pair.style.cssText='display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:12px 0'
      raster(pair,'Reference',x.reference,depth)
      raster(pair,'Prediction',x.prediction,depth)
      addEl(detail,'p',depth?'Image RMSE · '+Math.sqrt(x.squared/x.pixels).toFixed(3)+' m':'View PSNR · '+(-10*Math.log10(Math.max(x.mse,1e-12))).toFixed(2)+' dB')
    }
    s.onchange()
    if(!depth){
      addEl(view,'h3','Visible surfaces')
      addEl(view,'p','Teal marks reference points. Orange marks reconstructed points. The preview shows every fourth point.')
      const layer=pick(view,'Layers',['Both','Reference','Reconstruction']),plot=addEl(view,'div')
      layer.onchange=()=>{
        plot.replaceChildren()
        viewer(plot,[[r.trueCloud,'#60e8d8'],[r.predictedCloud,'#ff995c']].filter((_,i)=>!layer.selectedIndex||layer.selectedIndex===i+1))
      }
      layer.onchange()
    }
  }
  async function asset(name){
    const res=await fetch('/demo/assets/'+name)
    assert(res.ok,'Could not load '+name)
    return res
  }
  function open(text=paper?.all||''){
    const root=panel('3D vision lab'),info=infer(text),c=info.config
    const tabs=toolbar(root),view=addEl(root,'div')
    let request=0
    async function pilots(k){
      const id=++request
      view.textContent='Checking 3D reports…'
      try{
        const runs=await Promise.all(models.filter(m=>kind(m)===k).map(async m=>{
          const name=m.replaceAll(' ','').replace('++','PlusPlus')
          const r=check(await (await asset(name+'.json')).json())
          assert(r.config.model===m&&r.config.budget===sizes[k][1]&&r.config.seed===42)
          return r
        }))
        if(id!==request)return
        if(!k)assert(equal(runs[0].examples,runs[1].examples)&&runs[0].rows.every((a,i)=>a[0]===runs[1].rows[i][0]),'Unmatched test examples')
        showRuns(view,runs)
      }catch(e){if(id===request)view.textContent=e.message}
    }
    addEl(root,'h3','Reproduce on your machine')
    if(info.detected)addEl(root,'p',[...info.issues,...info.defaults.map(x=>'Protocol · '+x)].join(' / '))
    const grid=addEl(root,'div','','fields')
    const model=pick(grid,'Model',models),sizeBox=addEl(grid,'div'),seed=addEl(addEl(grid,'label','Seed'),'input')
    model.value=c.model;seed.type='number';seed.value=c.seed
    let size
    const hint=addEl(root,'p')
    model.onchange=()=>{
      const k=kind(model.value)
      sizeBox.replaceChildren()
      size=pick(sizeBox,units[k],sizes[k])
      size.value=model.value===c.model&&sizes[k].includes(c.budget)?c.budget:sizes[k][1]
      seed.disabled=k===1
      hint.textContent=['Train on 9,840 ModelNet40 shapes using 512 points each. CUDA recommended.','Evaluate Depth Anything V2 Metric Indoor Small on NYU validation images in dataset order.','Train a compact neural radiance field on a synthetic scene and compare back-projected point clouds. CUDA recommended.'][k]
    }
    model.onchange()
    tasks.forEach((name,k)=>action(tabs,name,()=>{
      if(kind(model.value)!==k){model.value=models[k===0?0:k+1];model.onchange()}
      pilots(k)
    }))
    pilots(kind(c.model))
    const controls=toolbar(root),status=addEl(root,'p')
    for(const type of ['Job','Python','Notebook'])action(controls,'Export '+type,async()=>{
      try{
        const job=validate({model:model.value,budget:+size.value,seed:seed.disabled?42:seed.valueAsNumber})
        if(type==='Job')saveJSON('spatial-job.json',job)
        else{
          const src=await (await asset('spatial_runner.py')).text()
          if(type==='Python')saveCode('spatial_runner.py',new Blob([runner(src,job)],{type:'text/plain'}))
          else saveJSON('spatial.ipynb',notebook(src,job))
        }
        status.textContent='Exported '+job.model
      }catch(e){status.textContent=e.message}
    })
    const file=addEl(addEl(root,'label','Check spatial-result.json in this browser'),'input')
    file.type='file';file.accept='.json'
    file.onchange=async()=>{
      try{
        const f=file.files[0]
        assert(f&&f.size<=12000000,'Select a report up to 12 MB')
        const r=check(JSON.parse(await f.text()))
        request++;showRuns(view,[r])
        status.textContent='Recomputed from submitted measurements. Provenance unverified.'
        view.scrollIntoView()
      }catch(e){status.textContent=e.message}
    }
  }
  return {infer,plan,validate,score,check,runner,notebook,open}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=spatial26
