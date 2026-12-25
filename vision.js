const vision18=(()=>{
  const tasks=['Retrieval','Captioning','VQA'],counts=[8,32,128]
  const clip='openai/clip-vit-base-patch32',llava='llava-hf/llava-1.5-7b-hf'
  const revisions={[clip]:'3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268',[llava]:'b234b804b114d9e37bb655e11cbbb5f5e971b7a9'}
  const flickr=['jxie/flickr8k','56f58c967835f7c508d684f36bd7897cca9d7634','data/test-00000-of-00001-42a2661d12c73e48.parquet']
  const vqa=['merve/vqav2-small','4b070c6254225a7355070c94e14c3275606f521d','data/validation-00000-of-00007.parquet']
  const model=t=>t==='Retrieval'?clip:llava, dataset=t=>t==='VQA'?vqa:flickr
  const descriptions={
    Retrieval:'Rank all five captions per image and every image per caption. Report recall at 1 and 5 in both directions.',
    Captioning:'Generate one short sentence per image. Compare with five references using the best token F1.',
    VQA:'Generate a short answer per question. Score normalized single-reference exact match. This differs from official VQA consensus scoring.'
  }
  function infer(text){
    const found=[]
    if(/\b(?:image[- ](?:to[- ])?text retrieval|text[- ](?:to[- ])?image retrieval|cross[- ]modal retrieval)\b/i.test(text))found.push('Retrieval')
    if(/\b(?:image caption(?:ing|s)?|caption generation)\b/i.test(text))found.push('Captioning')
    if(/\b(?:visual question answering|VQA(?:\s?v?2(?:\.0)?)?)\b/i.test(text))found.push('VQA')
    const hasClip=/\bCLIP\b/.test(text),hasLlava=/\bllava\b/i.test(text)
    if(!found.length&&hasClip&&!hasLlava)found.push('Retrieval')
    const task=found[0],issues=[]
    if(found.length!==1)issues.push('Choose one unambiguous task')
    if(task&&((task==='VQA'&&/flickr/i.test(text))||(task==='Retrieval'&&hasLlava)||(task!=='Retrieval'&&hasClip&&!hasLlava)||/\b(?:COCO|Flickr30k|GQA|BLIP|LLaVA[- ](?:1\.6|Next)|13B|ViT-L|ViT-B\/16)\b/i.test(text)))issues.push('Checkpoint or dataset differs from this template')
    if(/\b(?:fine[- ]?tun(?:e|ing|ed)|train(?:ing|ed)?|LoRA)\b/i.test(text))issues.push('Only frozen evaluation is supported')
    const n=text.match(/\b(\d+)\s+(?:examples|images|questions|samples)\b/i)
    if(n&&!counts.includes(+n[1]))issues.push('Unsupported sample count')
    return {detected:!!(task||hasLlava||/\bvision[- ]language\b/i.test(text)),task,count:n&&counts.includes(+n[1])?+n[1]:8,issues}
  }
  function validate(c){
    if(!c||Object.keys(c).length!==2||!tasks.includes(c.task)||!counts.includes(c.count))throw Error('Invalid vision job')
    return c
  }
  function plan(text,args=[]){
    const {task,count,issues}=infer(text)
    if(issues.length)throw Error(issues.join('. '))
    if(args.some(x=>!['--vision','--run','--cpu'].includes(x))||(args.includes('--cpu')&&task!=='Retrieval'))throw Error('Use --vision, optional --run and CLIP-only --cpu')
    return validate({task,count})
  }
  function tokens(s){return s.toLowerCase().match(/[a-z0-9]+/g)||[]}
  function score(t,r){
    const a=tokens(r.answer)
    if(!a.length)return 0
    return Math.max(...r.refs.map(s=>{
      const b=tokens(s)
      if(t==='VQA')return +(a.join(' ')===b.join(' '))
      const freq=new Map()
      for(const x of b)freq.set(x,(freq.get(x)||0)+1)
      let hits=0
      for(const x of a)if(freq.get(x)){hits++;freq.set(x,freq.get(x)-1)}
      return 2*hits/(a.length+b.length)
    }))
  }
  function check(r){
    const {task,count}=validate(r.config),rows=r.rows
    const requireTrue=x=>{if(!x)throw Error('Inconsistent multimodal report')}
    requireTrue(r.schema===18&&r.model===model(task)&&r.revision===revisions[r.model]&&
      JSON.stringify(r.dataset)===JSON.stringify(dataset(task))&&Array.isArray(rows)&&rows.length===count)
    const result={},rank=(x,n)=>Number.isInteger(x)&&x>=1&&x<=n
    rows.forEach((row,i)=>{
      requireTrue(row.id===i)
      if(task==='Retrieval')requireTrue(rank(row.imageRank,5*count-4)&&Array.isArray(row.textRanks)&&row.textRanks.length===5&&row.textRanks.every(x=>rank(x,count)))
      else requireTrue(typeof row.prompt==='string'&&typeof row.answer==='string'&&Array.isArray(row.refs)&&row.refs.length===(task==='VQA'?1:5)&&row.refs.every(s=>typeof s==='string'&&s.trim()))
    })
    if(task==='Retrieval'){
      for(const [key,ranks] of [['i2t',rows.map(x=>x.imageRank)],['t2i',rows.flatMap(x=>x.textRanks)]]){
        for(const k of [1,5])result[key+'@'+k]=ranks.filter(x=>x<=k).length/ranks.length
      }
    }else result[task==='VQA'?'exact':'tokenF1']=rows.reduce((a,x)=>a+score(task,x),0)/count
    for(const [k,v] of Object.entries(result))requireTrue(Number.isFinite(r.metrics?.[k])&&Math.abs(r.metrics[k]-v)<1e-8)
    return result
  }
  function runner(src,c){
    validate(c)
    if(!src.includes('JOB = None'))throw Error('Runner unavailable')
    return src.replace('JOB = None','JOB = '+JSON.stringify({task:c.task,count:c.count}))
  }
  function notebook(src,c){
    const cell=source=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{},cells:[
      {cell_type:'markdown',metadata:{},source:'## ReplicaAI · '+c.task+'\nReview licenses and runtime costs before running. Use a CUDA runtime with PyTorch 2.8+ and sufficient memory. Use a fresh directory.'},
      cell('%pip install -q transformers==4.57.3 huggingface-hub==0.36.2 pillow pyarrow'),
      cell('%%writefile vision_runner.py\n'+runner(src,c)),
      cell('import subprocess, sys\nsubprocess.run([sys.executable,"vision_runner.py"],check=True)')]}
  }
  function open(text=paper?.all||''){
    const root=panel('Multimodal lab'),el=addEl,info=infer(text)
    el(root,'small','PHASE 18   /   VISION + LANGUAGE','accent')
    el(root,'h3','Evaluate a frozen vision–language model')
    el(root,'p','Choose a task or upload methods. This page prepares an external run. No training or model downloads happen here.')
    const top=toolbar(root)
    action(top,'Choose paper',paperInput)
    action(top,'View CLIP pilot',async()=>{
      try{display(await (await fetch('/demo/assets/vision_example.json')).json(),true)}
      catch(e){status.textContent=e.message}
    },'primary')
    if(text){
      el(root,'p','Suggested task · '+(info.task||'Review manually')+' · check the pilot settings.')
      for(const msg of info.issues)el(root,'p',msg+'. Treat exports as exploratory.','error')
    }
    const grid=el(root,'div','','fields'),task=pick(grid,'Task',tasks),count=pick(grid,'Sample size',counts)
    task.value=info.task||tasks[0];count.value=info.count
    const box=el(root,'div','','source'),current=()=>({task:task.value,count:+count.value})
    function update(){
      const t=task.value
      box.replaceChildren()
      el(box,'strong',model(t)+' · '+dataset(t)[0])
      el(box,'p',descriptions[t])
      el(box,'small','First '+count.value+' rows · '+(t==='VQA'?'validation shard 1':'test split')+' · '+(t==='Retrieval'?'CUDA or standalone --cpu':'FP16 CUDA · allow 20+ GB VRAM'))
      const links=toolbar(box)
      for(const [label,path] of [['Checkpoint',model(t)],['Dataset','datasets/'+dataset(t)[0]]]){
        const a=el(links,'a',label);a.href='https://huggingface.co/'+path;a.target='_blank';a.rel='noopener noreferrer'
      }
    }
    grid.onchange=update;update()
    const row=toolbar(root),status=el(root,'p')
    status.role='status'
    for(const label of ['GPU notebook','Standalone evaluator','Job settings']){
      action(row,label,async()=>{
        try{
          const c=current()
          if(label==='Job settings')saveJSON('vision-job.json',c)
          else{
            const src=await (await fetch('/demo/assets/vision_runner.py')).text()
            if(label==='GPU notebook')saveJSON('ReplicaAI-Vision.ipynb',notebook(src,c))
            else saveCode('vision_runner.py',new Blob([runner(src,c)],{type:'text/plain'}))
          }
          status.textContent='Exported. Run externally and bring back vision-result.json.'
        }catch(e){status.textContent=e.message}
      },label==='GPU notebook'?'primary':'')
    }
    el(root,'p','Review usage terms and compute costs before running. These subsets use fixed prompts and sample order. Scores are only comparable under the same protocol.')
    const input=el(el(root,'label','Import vision-result.json'),'input'),out=el(root,'div')
    input.type='file';input.accept='.json'
    function display(r,archived){
      const scores=check(r)
      out.replaceChildren()
      el(out,'h3',r.config.task+' · '+r.config.count+' examples')
      el(out,'p',archived?'Archived CPU pilot on Flickr8k with 128 images and 640 captions':'Recomputed from imported rows · origin unverified')
      el(out,'p',r.model+' · '+r.dataset[0])
      for(const [k,v] of Object.entries(scores)){
        el(out,'strong',k.replace('i2t','Image → text recall').replace('t2i','Text → image recall')+' · '+(100*v).toFixed(2)+'%')
        const bar=el(out,'progress');bar.max=1;bar.value=v;bar.style.width='100%'
      }
      const details=el(out,'details')
      el(details,'summary','Inspect predictions, ranks and provenance')
      el(details,'pre',JSON.stringify(r,null,2))
      action(toolbar(out),'Save report',()=>saveJSON('vision-result.json',r))
      out.scrollIntoView({block:'nearest'})
    }
    input.onchange=async()=>{
      out.replaceChildren()
      try{
        if(!input.files.length||input.files[0].size>2000000)throw Error('Choose a report under 2 MB.')
        display(JSON.parse(await input.files[0].text()),false)
      }catch(e){el(out,'p',e.message,'error')}
    }
  }
  return {open,infer,plan,validate,runner,notebook,check,score}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=vision18
