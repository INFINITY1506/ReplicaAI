// Public browser planner. Exported code uses only a validated configuration.
const llm17=(()=>{
  const models=['HuggingFaceTB/SmolLM2-135M-Instruct','HuggingFaceTB/SmolLM2-360M-Instruct','Qwen/Qwen2.5-0.5B-Instruct']
  const modes=['QLoRA NF4','8-bit LoRA','BF16 LoRA']
  const limits={epochs:[1,10],batch:[1,8],rank:[1,64],lr:[.000001,.002],seed:[0,2147483647]}
  const sizes={Pilot:[128,32,64],Extended:[512,128,256]}
  const options={model:['Auto',...models],benchmark:['OpenBookQA','SQuAD'],mode:modes,size:Object.keys(sizes)}
  const sample='OpenBookQA with automatic model selection. QLoRA NF4 rank 8, batch size 4, learning rate 0.0002, 1 epoch, seed 42.'
  const requirements='torch>=2.6 transformers==4.57.3 peft==0.18.0 bitsandbytes==0.49.1 accelerate==1.12.0 huggingface-hub==0.36.2 pyarrow>=17'
  function infer(text){
    const s=text.replace(/\s+/g,' ')
    const config={},issues=[]
    function take(key,values){
      const vs=[...new Set(values)]
      if(vs.length===1)config[key]=vs[0]
      if(vs.length>1)issues.push('Ambiguous '+key)
    }
    take('model',[/smollm2[- ]135m\b/i,/smollm2[- ]360m\b/i,/qwen2\.5[- ]0\.5b\b/i,/auto(?:matic)? model selection/i].flatMap((re,i)=>re.test(s)?[models[i]||'Auto']:[]))
    take('benchmark',[/open[- ]?book[- ]?qa/i,/\bsquad\b/i].flatMap((re,i)=>re.test(s)?[options.benchmark[i]]:[]))
    take('mode',[/\b(?:qlora|nf4)\b/i,/\b8[- ]?bit\b/i,/\bbf16[- ]lora\b/i].flatMap((re,i)=>re.test(s)?[modes[i]]:[]))
    for(const [key,re] of Object.entries({
      epochs:/\b(\d+)\s+epochs?\b|\bepochs?\s*[:=]\s*(\d+)/gi,
      batch:/batch[ _-]?size\s*(?:of|was|:|=)?\s*(\d+)/gi,
      seed:/\bseed\s*(?:of|was|:|=)?\s*(\d+)/gi,
      rank:/\b(?:rank|r)\s*(?:of|was|:|=)?\s*(\d+)/gi,
      lr:/\b(?:learning[ _-]?rate|lr)\s*(?:of|was|:|=)?\s*(\d*\.?\d+(?:e[+-]?\d+)?)/gi
    }))take(key,[...s.matchAll(re)].map(m=>Number(m[1]||m[2])))
    if(/\b(?:gptq|awq|fp4|llama\d*|mistral|squad[- ]?v?2|dpo|rlhf)\b/i.test(s))issues.push('Unsupported model, benchmark version or training method')
    return {config,issues,detected:!!(config.model||config.mode||/\b(?:qlora|llms?|instruction tuning|openbookqa|qwen|smollm2)\b/i.test(s))}
  }
  function validate(c){
    if(!c||Object.keys(c).length!==9)throw Error('Incomplete or unexpected job fields.')
    for(const [k,opts] of Object.entries(options))if(!opts.includes(c[k]))throw Error('Check '+k)
    for(const [k,[lo,hi]] of Object.entries(limits))if(!Number.isFinite(c[k])||c[k]<lo||c[k]>hi||k!=='lr'&&!Number.isInteger(c[k]))throw Error(k+' must be between '+lo+' and '+hi)
    return c
  }
  function plan(text,args){
    const {config,issues}=infer(text)
    if(issues.length)throw Error(issues.join('. '))
    if(args.includes('--select'))config.model='Auto'
    const missing=['model','benchmark','mode',...Object.keys(limits)].filter(k=>config[k]===undefined)
    if(missing.length)throw Error('Review missing LLM settings · '+missing.join(', '))
    return validate({...config,size:args.includes('--extended')?'Extended':'Pilot'})
  }
  function check(r){
    const c=validate(r.config),list=c.model==='Auto'?models:[c.model]
    const [n,v,h]=sizes[c.size],metric=c.benchmark==='OpenBookQA'?'exact':'f1'
    const valid=m=>[m.exact,m.f1].every(x=>Number.isFinite(x)&&x>=0&&x<=1)
    if(r.schema!=='replicaai.llm.1'||r.data.splits.train.count!==n||r.data.splits.validation.count!==v||r.data.splits.heldout.count!==h||
      !Array.isArray(r.candidates)||r.candidates.length!==list.length||!r.candidates.every((x,i)=>x.model===list[i]&&valid(x.validation)&&x.validation.count===v&&
        /^[a-f0-9]{40}$/.test(x.revision)&&/^[a-f0-9]{64}$/.test(x.sha256)&&Array.isArray(x.answerLoss)&&x.answerLoss.length===c.epochs&&x.answerLoss.every(a=>a>=0&&Number.isFinite(a)))||
      !valid(r.test)||r.test.count!==h||!Array.isArray(r.predictions)||r.predictions.length!==h||
      !r.predictions.every(p=>valid(p)&&typeof p.id==='string'&&typeof p.response==='string')||new Set(r.predictions.map(p=>p.id)).size!==h)
      throw Error('Invalid report or split counts.')
    const best=r.candidates.reduce((j,x,i)=>{
      const a=x.validation,b=r.candidates[j].validation
      return a[metric]>b[metric]||a[metric]===b[metric]&&a.exact>b.exact?i:j
    },0)
    if(best!==r.selected)throw Error('Winner disagrees with validation scores.')
    for(const key of ['exact','f1'])if(Math.abs(r.predictions.reduce((s,p)=>s+p[key],0)/h-r.test[key])>1e-9)throw Error('Test totals disagree with per-example scores.')
    return metric
  }
  function trainer(src,c){
    validate(c)
    if(!src.includes('JOB = None'))throw Error('Trainer unavailable.')
    return src.replace('JOB = None',"JOB = json.loads(base64.b64decode('"+btoa(JSON.stringify(c))+"'))")
  }
  function notebook(src,c){
    const cell=source=>({cell_type:'code',metadata:{},execution_count:null,outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{kernelspec:{name:'python3',display_name:'Python 3',language:'python'}},cells:[
      {cell_type:'markdown',metadata:{},source:'# ReplicaAI · generative QA\nReview model licenses and runtime costs. Select a BF16-capable CUDA GPU. Save the adapter and report before closing.\n\n'+JSON.stringify(c)},
      cell('%pip install -q '+requirements.split(' ').map(x=>'"'+x+'"').join(' ')),
      cell('import json, pathlib, sys, tempfile, subprocess\nfolder=pathlib.Path(tempfile.mkdtemp(prefix="replica17-",dir=".")).resolve()\n(folder/"replica17.py").write_text('+JSON.stringify(src)+',encoding="utf8")\nsubprocess.run([sys.executable,"replica17.py","--save-to","adapter"],cwd=folder,check=True)\nprint(folder,json.loads((folder/"llm-result.json").read_text())["test"])')
    ]}
  }
  function open(text=paper?.all||''){
    const root=panel('Language model lab'),el=addEl
    const {config,issues}=infer(text)
    el(root,'small','PHASE 17   /   GENERATIVE QUESTION ANSWERING','accent')
    el(root,'h3','Instruction tuning and model selection')
    el(root,'p','Prepare a CUDA job here. Training runs on your external GPU. Review checkpoint licenses, compute costs and the settings inferred from your paper.')
    const top=toolbar(root)
    action(top,'Choose paper',paperInput)
    action(top,'QLoRA example',()=>open(sample))
    action(top,'View GPU pilot',async()=>{
      try{const r=await fetch('/demo/assets/llm_example.json');showReport(await r.json(),true)}
      catch(e){status.textContent=e.message}
    },'primary')
    el(root,'p','Detected · '+(Object.entries(config).map(([k,v])=>k+' '+v).join(' · ')||'No paper settings. Review the pilot defaults.'),'note')
    for(const msg of issues)el(root,'p',msg+'. Export only as an exploratory run.','error')
    const f={},grid=el(root,'div','','fields')
    for(const [k,label] of Object.entries({model:'Model',benchmark:'Benchmark',mode:'Precision and adapter',size:'Run size'})){
      f[k]=pick(grid,label,options[k]);f[k].value=config[k]||options[k][0]
    }
    for(const [k,label,d] of [['batch','Batch size',4],['rank','LoRA rank',8],['lr','Learning rate',.0002],['epochs','Epochs',1],['seed','Seed',42]]){
      const n=f[k]=el(el(grid,'label',label),'input')
      n.type='number';n.step='any';n.value=config[k]??d
    }
    const hint=el(root,'p','','source'),links=toolbar(root)
    function update(){
      const [n,v,h]=sizes[f.size.value],multi=f.model.value==='Auto',choice=f.benchmark.value==='OpenBookQA'
      hint.textContent=(multi?'Train all three checkpoints sequentially. Select by validation ':'Train one checkpoint. Report validation ')+(choice?'letter accuracy. ':'token F1. ')+n+' training, '+v+' validation and '+h+' held-out examples. Only the selected adapter generates held-out answers. These are benchmark subsets.'
      links.replaceChildren()
      for(const name of [...(multi?models:[f.model.value]),'datasets/'+(choice?'allenai/openbookqa':'rajpurkar/squad')]){
        const a=el(links,'a',name.split('/').at(-1));a.href='https://huggingface.co/'+name;a.target='_blank';a.rel='noopener noreferrer'
      }
    }
    grid.onchange=update;update()
    const current=()=>validate(Object.fromEntries(Object.entries(f).map(([k,v])=>[k,k in limits?v.valueAsNumber:v.value])))
    const row=toolbar(root),status=el(root,'p')
    status.role='status'
    for(const [title,kind] of [['GPU notebook','ipynb'],['Standalone trainer','py'],['Job settings','json']]){
      action(row,title,async()=>{
        try{
          const c=current()
          if(kind==='json')saveJSON('llm-job.json',c)
          else{
            const res=await fetch('/demo/assets/llm_runner.py')
            const code=trainer(await res.text(),c)
            if(kind==='py')saveCode('replica17.py',new Blob([code],{type:'text/plain'}))
            else saveJSON('ReplicaAI-LLM.ipynb',notebook(code,c))
          }
          status.textContent='Exported. Return with llm-result.json after training.'
        }catch(e){status.textContent=e.message}
      },kind==='ipynb'?'primary':'')
    }
    const info=el(root,'details')
    el(info,'summary','How to run and interpret results')
    el(info,'p','Use a dedicated Python 3.12 environment on a BF16-capable NVIDIA GPU. Install a CUDA-enabled PyTorch build first. These commands create a new adapter folder.')
    el(info,'pre','python -m pip install '+requirements.split(' ').map(x=>'"'+x+'"').join(' ')+'\npython replica17.py --save-to adapter')
    el(info,'p','Training masks instruction tokens. OpenBookQA scores the generated letter. SQuAD uses short contexts, a training-derived validation set and official development examples for final evaluation. Results depend on the prompt, sample and checkpoint.')
    const file=el(el(root,'label','Import llm-result.json'),'input')
    file.type='file';file.accept='.json'
    const out=el(root,'div')
    file.onchange=async()=>{
      out.replaceChildren()
      try{
        if(!file.files.length||file.files[0].size>2000000)throw Error('Select a report under 2 MB.')
        showReport(JSON.parse(await file.files[0].text()),false)
      }catch(e){el(out,'p',e.message,'error')}
    }
    function showReport(r,archived){
      const key=check(r),choice=key==='exact',pct=x=>(100*x).toFixed(2)+'%'
      out.replaceChildren()
      el(out,'strong',archived?'Archived GPU pilot · no new training launched':'Imported run · internally checked, unauthenticated')
      el(out,'h3',pct(r.test[key])+' held-out '+(choice?'accuracy':'token F1')+' · '+r.config.benchmark)
      el(out,'p',r.candidates[r.selected].model+' · '+r.config.mode+' · '+r.test.count+' examples · '+r.runtime.device)
      if(!choice)el(out,'p','Exact match · '+pct(r.test.exact))
      el(out,'strong','Validation results')
      r.candidates.forEach((x,i)=>{
        const box=el(out,'div','','source')
        el(box,'strong',(i===r.selected?'Selected · ':'')+x.model.split('/').at(-1)+' · '+pct(x.validation[key]))
        const bar=el(box,'progress');bar.max=1;bar.value=x.validation[key];bar.style.width='100%'
        el(box,'small',x.trainable.toLocaleString()+' trainable parameters · '+x.peakMiB+' MiB peak allocation')
      })
      const details=el(out,'details')
      el(details,'summary','Settings and generated responses')
      el(details,'pre',JSON.stringify(r.config,null,2)+'\n'+r.predictions.map(p=>p.id+' · '+pct(p[key])+' · '+p.response).join('\n'))
      action(toolbar(out),'Save LLM report',()=>saveJSON('llm-result.json',r))
      out.scrollIntoView({block:'nearest'})
    }
  }
  return {infer,validate,check,open,plan,trainer,notebook}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=llm17
