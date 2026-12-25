const diffusion19=(()=>{
  const model='stable-diffusion-v1-5/stable-diffusion-v1-5'
  const ids=[0,1,5,7,8,12,16,18,34,37,48,55,58,67,69,71,86,88,91,92,100,105,116,119,121,127,135,143,144,150,166,169]
  function validate(c){
    const integer=(n,l,h)=>Number.isInteger(n)&&n>=l&&n<=h
    if(!c||Object.keys(c).length!==5||!integer(c.steps,5,60)||!integer(c.seed,0,2147483647)||
       !Number.isFinite(c.guidance)||c.guidance<1||c.guidance>15)throw Error('Use 5–60 steps, guidance 1–15 and a nonnegative 31-bit seed.')
    if(typeof c.prompt!=='string'||c.prompt!==c.prompt.trim()||Array.from(c.prompt).length>240||/[\p{C}\p{Zl}\p{Zp}]/u.test(c.prompt)||
       !(c.prompt?[1]:[8,32]).includes(c.count))throw Error('Enter one short prompt or select the 8/32 image benchmark.')
    return c
  }
  function infer(text){
    const detected=/\b(stable[- ]diffusion|text[- ]to[- ]image|diffusion models?|SDXL|latent diffusion)\b/i.test(text)
    const issues=[],defaults=[]
    function read(label,re,d){
      const vals=[...new Set(Array.from(text.matchAll(re),m=>Number(m[1]??m[2])))]
      if(vals.length>1)issues.push('Multiple values for '+label)
      if(!vals.length)defaults.push(label)
      return vals[0]??d
    }
    const steps=read('steps',/\b(\d+)\s+(?:(?:DDIM|sampling|inference|denoising)\s+)*steps\b|\b(?:num_inference_steps|steps)\s*[:=]\s*(-?\d+)/gi,25)
    const guidance=read('guidance',/\b(?:CFG|guidance)(?:\s+scale)?(?:\s+of)?\s*[:=]?\s*(-?\d+(?:\.\d+)?)/gi,7.5)
    const seed=read('seed',/\bseed(?:\s+of)?\s*[:=]?\s*(-?\d+)/gi,42)
    const count=read('sample size',/\b(\d+)\s+(?:images|samples|prompts)\b|\b(?:sample size|count)\s*[:=]\s*(\d+)/gi,8)
    if(/\b(?:SDXL|SD3|FLUX|stable[- ]diffusion[- ]v?(?:[23]|XL|1[.-][^5])|DPM|Euler|PNDM|LMS|DDPM|COCO|Flickr30k|fine[- ]?tun\w*|LoRA|DreamBooth)\b/i.test(text)||
       [...text.matchAll(/(\d{3,4})\s*[x×]\s*(\d{3,4})/gi)].some(m=>+m[1]!==512||+m[2]!==512))
      issues.push('Paper settings differ from the fixed SD 1.5 DDIM evaluation')
    if(![8,32].includes(count))issues.push('Unsupported sample size')
    return {detected,issues,defaults,config:{steps,guidance,seed,count,prompt:''}}
  }
  function plan(text,args=[]){
    const p=infer(text)
    if(!p.detected||p.issues.length||args.some(a=>!['--diffusion','--run'].includes(a)))
      throw Error(p.issues.join('. ')||'Use a supported diffusion passage with --diffusion and optional --run')
    return validate(p.config)
  }
  function check(r){
    const c=validate(r.config)
    function ok(x){if(!x)throw Error('Inconsistent diffusion report')}
    ok(r.schema===19&&r.model===model&&r.revision==='451f4fe16113bff5a5d2269ed5ad43b0592e9a14'&&
       r.scheduler==='DDIM'&&r.resolution===512&&r.clip==='openai/clip-vit-base-patch32'&&
       r.clipRevision==='3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'&&Array.isArray(r.rows)&&r.rows.length===c.count)
    let sum=0
    r.rows.forEach((x,i)=>{
      ok(x.id===(c.prompt?null:ids[i])&&x.seed===c.seed+i&&typeof x.prompt==='string'&&x.prompt.trim()&&(!c.prompt||x.prompt===c.prompt)&&
        x.file==='image-'+String(i).padStart(3,'0')+'.png'&&/^[a-f0-9]{64}$/.test(x.sha256)&&Number.isFinite(x.cosine)&&Math.abs(x.cosine)<=1)
      sum+=x.cosine
    })
    const {clipScore,fid}=r.metrics
    ok(Number.isFinite(clipScore)&&Math.abs(clipScore-Math.max(0,100*sum/c.count))<1e-7)
    ok(c.prompt?fid===null&&r.dataset===null&&r.inceptionSHA256===null:
      Number.isFinite(fid)&&fid>=0&&r.inceptionSHA256==='f58cb9b6ec323ed63459aa4fb441fe750cfe39fafad6da5cb504a16f19e958f4'&&
      JSON.stringify(r.dataset)===JSON.stringify(['jxie/flickr8k','56f58c967835f7c508d684f36bd7897cca9d7634','data/test-00000-of-00001-42a2661d12c73e48.parquet','caption_0']))
    return r.metrics
  }
  function runner(src,c){
    if(!src.includes('JOB = None'))throw Error('Missing evaluator')
    const payload=JSON.stringify(JSON.stringify(validate(c)))
    return src.replace('JOB = None',()=>'JOB = json.loads('+payload+')')
  }
  function notebook(src,c){
    const code=source=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{},cells:[
      {cell_type:'markdown',metadata:{},source:'## ReplicaAI · Stable Diffusion 1.5\nUse a fresh CUDA runtime with PyTorch 2.8+. Review costs, prompt and checkpoint license before running. Download the printed archive before closing.'},
      code('%pip install -q diffusers==0.36.0 transformers==4.57.3 huggingface-hub==0.36.2 accelerate==1.12.0 safetensors pillow numpy pyarrow'),
      code('import tempfile, pathlib, sys, subprocess, shutil\nfolder=pathlib.Path(tempfile.mkdtemp(prefix="replica19-",dir=".")).resolve()\nscript=folder/"diffusion_runner.py"\nscript.write_text('+JSON.stringify(runner(src,c))+', encoding="utf8")\nsubprocess.run([sys.executable,str(script),"--output",str(folder/"results")],check=True)\nprint(shutil.make_archive(str(folder),"zip",folder))'),
      code('from IPython.display import display, Image\nfor p in sorted((folder/"results").glob("*.png")): display(Image(filename=str(p),width=320))')
    ]}
  }
  function open(text=paper?.all||''){
    const root=panel('Diffusion lab'),el=addEl,p=infer(text)
    el(root,'small','PHASE 19   /   TEXT TO IMAGE','accent')
    el(root,'h3','Stable Diffusion 1.5 · DDIM · 512 × 512')
    el(root,'p','Explore generated images here or export a seeded CUDA run. The public server does not run generation.')
    const top=toolbar(root)
    action(top,'Choose paper',paperInput)
    action(top,'View GPU pilot',async()=>{
      try{show(await (await fetch('/demo/assets/diffusion_example.json')).json(),true)}
      catch(e){status.textContent=e.message}
    },'primary')
    if(text){
      el(root,'p',p.detected?'Review inferred settings. Defaults used for '+(p.defaults.join(', ')||'none')+'.':'No diffusion method detected. Review defaults.')
      for(const issue of p.issues)el(root,'p',issue+'. Exports are exploratory.','error')
    }
    const grid=el(root,'div','','fields'),mode=pick(grid,'Experiment',['8 paired images','32 paired images','Custom prompt'])
    mode.value=p.config.count===32?'32 paired images':'8 paired images'
    const fields={}
    for(const k of ['steps','guidance','seed']){
      const input=fields[k]=el(el(grid,'label',k==='guidance'?'Guidance scale':k==='steps'?'DDIM steps':'Initial seed'),'input')
      input.type='number';input.step=k==='guidance'?'any':'1';input.value=p.config[k]
    }
    const label=el(root,'label','Prompt'),prompt=el(label,'input'),hint=el(root,'p','','source')
    prompt.placeholder='A red canoe on a still lake at sunrise';prompt.maxLength=240
    function update(){
      label.hidden=mode.value!=='Custom prompt'
      label.style.display=label.hidden?'none':'block'
      hint.textContent=label.hidden?'Fixed Flickr8k dog captions and paired photos. FID measures distribution distance (lower is better). CLIPScore measures prompt alignment (higher is better). Small samples are for pipeline checks only.':'Generate one image and measure CLIPScore. FID requires a reference distribution. Use a short prompt within the model’s 77-token limit.'
    }
    mode.onchange=update;update()
    const row=toolbar(root),status=el(root,'p')
    status.role='status'
    for(const name of ['GPU notebook','Standalone evaluator','Job settings']){
      action(row,name,async()=>{
        try{
          const c=validate({count:label.hidden?parseInt(mode.value):1,prompt:label.hidden?'':prompt.value.trim(),
            ...Object.fromEntries(Object.entries(fields).map(([k,x])=>[k,x.valueAsNumber]))})
          if(name==='Job settings')saveJSON('diffusion-job.json',c)
          else{
            const src=await (await fetch('/demo/assets/diffusion_runner.py')).text()
            if(name==='GPU notebook')saveJSON('ReplicaAI-Diffusion.ipynb',notebook(src,c))
            else saveCode('diffusion_runner.py',new Blob([runner(src,c)],{type:'text/plain'}))
          }
          status.textContent='Exported. Review model terms and compute costs, then run on CUDA and import diffusion-result.json.'
        }catch(e){status.textContent=e.message}
      },name==='GPU notebook'?'primary':'')
    }
    const link=el(root,'a','Checkpoint and usage terms')
    link.href='https://huggingface.co/'+model;link.target='_blank';link.rel='noopener noreferrer'
    const file=el(el(root,'label','Import diffusion-result.json'),'input'),out=el(root,'div')
    file.type='file';file.accept='.json'
    file.onchange=async()=>{
      out.replaceChildren()
      try{
        if(!file.files.length||file.files[0].size>300000)throw Error('Choose a report under 300 KB.')
        show(JSON.parse(await file.files[0].text()),false)
      }catch(e){el(out,'p',e.message,'error')}
    }
    function show(r,pilot){
      const m=check(r)
      out.replaceChildren()
      el(out,'h3',pilot?'Archived GPU pilot · 8 generated images':'Imported report · '+r.rows.length+' generated')
      el(out,'strong','CLIPScore '+m.clipScore.toFixed(2)+'  ·  FID '+(m.fid===null?'unavailable':m.fid.toFixed(2)))
      el(out,'p',r.config.steps+' DDIM steps · guidance '+r.config.guidance+' · seed '+r.config.seed)
      el(out,'p',pilot?'Small Flickr8k dog subset. These scores do not represent a full benchmark.':'CLIPScore recomputed from reported similarities. FID and origin are unverified.')
      const gallery=el(out,'div')
      gallery.style.cssText='display:grid;grid-template-columns:repeat(auto-fit,minmax(min(185px,100%),1fr));gap:14px'
      r.rows.forEach(x=>{
        const card=el(gallery,'div','','source')
        if(pilot){
          const img=el(card,'img');img.alt='Generated · '+x.prompt;img.style.cssText='width:100%;border-radius:8px';img.src='/demo/assets/'+x.file
        }
        el(card,'p',x.prompt)
        el(card,'small','Seed '+x.seed+' · cosine '+x.cosine.toFixed(3))
      })
      action(toolbar(out),'Save diffusion report',()=>saveJSON('diffusion-result.json',r))
      out.scrollIntoView({block:'start'})
    }
  }
  return {open,infer,plan,validate,runner,notebook,check}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=diffusion19
