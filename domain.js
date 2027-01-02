// Phase 37. Keep supervised transfer controls separate from unsupervised adaptation.
const domain37=(()=>{
  const domains=['MNIST','USPS','Optdigits'],seeds=[42,5042,10042]
  const uda=['DANN','CORAL'],supervised=['Target only','Frozen','Fine-tune']
  const choices={source:domains,target:domains,method:['Compare all','Source only',...uda,...supervised],
    labels:[0,20,50,100,200],epochs:[6,12,24]}
  const base={source:'MNIST',target:'USPS',method:'Compare all',labels:50,epochs:12,seed:42}
  const roles=['source','target','unseen'],held=c=>domains.find(x=>x!==c.source&&x!==c.target)
  const sum=xs=>xs.reduce((a,b)=>a+b,0),pct=x=>(x*100).toFixed(1)+'%'
  const assert=(ok,msg='Invalid domain report')=>{if(!ok)throw Error(msg)}
  const names=c=>['Source only',...uda.filter(x=>c.method===x||c.method==='Compare all'),
    ...supervised.filter(x=>c.labels&&(c.method==='Compare all'||c.method===x||x==='Target only'&&supervised.includes(c.method)))]
  function validate(c){
    assert(c&&Object.keys(c).length===6,'Invalid domain job')
    for(const [k,allowed] of Object.entries(choices))assert(allowed.includes(c[k]),'Choose '+k+' from '+allowed.join(', '))
    assert(c.source!==c.target,'Choose two different domains')
    assert(c.labels||!supervised.includes(c.method),'Supervised transfer needs labeled target examples')
    assert(Number.isInteger(c.seed)&&c.seed>=0&&c.seed<2147483648,'Choose a nonnegative 31-bit seed')
    return c
  }
  function infer(text){
    const t=text.replace(/[\u2010-\u2015]/g,'-').replace(/\s+/g,' ').replace(/labelled/ig,'labeled')
      .replace(/\b(?:uci[ -]?)?opt[ -]?digits\b/ig,'Optdigits')
    const c={...base},issues=[],defaults=[]
    const dann=/\b(?:DANN|domain[ -]adversarial|gradient reversal)\b/i.test(t)
    const coral=/\b(?:deep[ -]coral|correlation alignment)\b/i.test(t)||/\bCORAL\b/.test(t)||/\bcoral\b/i.test(t)&&/\b(?:mnist|usps|optdigits|domain adaptation)\b/i.test(t)
    const tags=domains.filter(d=>new RegExp('\\b'+d+'\\b','i').test(t))
    const detected=dann||coral||/\b(?:domain (?:adaptation|shift|generalization)|cross[ -]domain (?:generalization|transfer)|feature alignment)\b/i.test(t)
      ||(tags.length>=2&&/\b(?:transfer learning|fine[ -]?tun(?:e|ed|ing)|frozen (?:encoder|features|backbone))\b/i.test(t))
    if(/\b(?:fashion[ -]?mnist|mnist[ -]m|svhn|cifar(?:[ -]?(?:10|100))?|office[ -]?31|visda|domainnet|imagenet|amazon|webcam|pacs|office[ -]?home|synthetic digits|usps[ -]?c|mnist[ -]?c|bert|gpt|vit)\b/i.test(t))
      issues.push('Only MNIST, USPS and Optdigits are supported')
    const ds='(MNIST|USPS|Optdigits)'
    const canon=s=>domains.find(x=>x.toLowerCase()===s?.toLowerCase())
    const routes=[...t.matchAll(new RegExp('\\b'+ds+'\\s*(?:->|→|to|=>)\\s*'+ds+'\\b','gi'))]
    const role=k=>[...t.matchAll(new RegExp('\\b'+k+'(?: domain)?(?: is| was)?[ :=]*'+ds+'\\b','gi')),
      ...t.matchAll(new RegExp('\\b'+ds+'\\s*(?:as (?:the )?|\\()'+k+'\\b','gi'))].map(m=>canon(m[1]))
    const sources=[...new Set([...role('source'),...routes.map(m=>canon(m[1]))])]
    const targets=[...new Set([...role('target'),...routes.map(m=>canon(m[2]))])]
    if(sources.length>1||targets.length>1)issues.push('Choose one source and target direction')
    if(tags.length===2&&(sources.length||targets.length)){
      c.source=sources[0]||tags.find(x=>x!==targets[0])
      c.target=targets[0]||tags.find(x=>x!==sources[0])
    }else if(sources.length&&targets.length){
      c.source=sources[0];c.target=targets[0]
    }else if(tags.length===2){
      c.source=tags.sort((a,b)=>t.toLowerCase().indexOf(a.toLowerCase())-t.toLowerCase().indexOf(b.toLowerCase()))[0]
      c.target=tags[1];defaults.push('direction from mention order')
    }else if(tags.length)issues.push('Specify a pair such as USPS → MNIST')
    else defaults.push('MNIST → USPS')
    const candidates=[dann&&'DANN',coral&&'CORAL',/\bfrozen (?:features|encoder|backbone)|linear probe\b/i.test(t)&&'Frozen',
      /\bfine[ -]?tun(?:e|ed|ing)\b/i.test(t)&&'Fine-tune'].filter(Boolean)
    if(candidates.length===1&&!/\bcompare all\b/i.test(t))c.method=candidates[0]
    else if(!candidates.length&&/\bsource[ -]only\b/i.test(t))c.method='Source only'
    else if(!candidates.length&&/\btarget[ -]only\b/i.test(t))c.method='Target only'
    else defaults.push('Compare all')
    const number='(-?\\d[\\d,]{0,14}(?:\\.\\d{1,10})?)'
    function read(key,patterns,other=[]){
      const vals=new Set(other)
      for(const pattern of patterns)for(const m of t.matchAll(new RegExp(pattern,'gi')))vals.add(Number(m[1].replaceAll(',','')))
      if(vals.size>1)issues.push('Specify one '+key+' value')
      if(vals.size)c[key]=[...vals][0]
      else if(key!=='labels'||c.method==='Compare all'||supervised.includes(c.method))defaults.push(key+' '+c[key])
    }
    const noLabels=/\b(?:unsupervised domain adaptation|uda|no (?:labeled target|target labels)|without target labels|unlabeled target|zero target labels)\b/i.test(t)
    read('labels',[number+' (?:total )?(?:target labels|labeled target (?:images|examples|samples)|target labeled (?:images|examples|samples))\\b','\\btarget labels?\\s*[:=]\\s*'+number],
      (noLabels||uda.includes(c.method)||c.method==='Source only'||dann&&coral&&candidates.length===2&&!/compare all/i.test(t))?[0]:[])
    read('epochs',[number+' (?:source )?epochs?\\b','\\bepochs?\\s*[:=]\\s*'+number])
    read('seed',['\\bseed\\s*(?:of|:|=)?\\s*'+number])
    if(/\b(?:from|source(?: domain)?)\s+(?:[a-z0-9-]+)\s+(?:→|to|->)\s+[a-z0-9-]+/i.test(t)&&!routes.length)
      issues.push('Specify a supported direction such as MNIST → USPS')
    if(/\b(?:per class|learning rate|batch size|resnet|cnn|rgb|multi[ -]source|test[ -]time adaptation|partial domain adaptation)\b|% (?:labeled|target)|\b(?:lambda|coral weight|grl weight)\s*[:=]?\s*\d/i.test(t))
      issues.push('Review the fixed single-source network and training settings')
    try{validate(c)}catch(e){issues.push(e.message)}
    return {detected,config:c,defaults,issues}
  }
  function plan(text,args=[]){
    assert(args.every(x=>['--domain','--run','--cpu'].includes(x)),'Use --domain, --run or --cpu')
    const info=infer(text)
    assert(info.detected,'Supply a domain adaptation or transfer protocol')
    assert(!info.issues.length,info.issues.join('. '))
    return validate(info.config)
  }
  function bytes(s,n){
    assert(typeof s==='string'&&s.length===4*Math.ceil(n/3),'Invalid checkpoint size')
    const v=Uint8Array.from(atob(s),x=>x.charCodeAt(0))
    assert(v.length===n)
    return v
  }
  function decode(arr,sizes){
    assert(Array.isArray(arr)&&arr.length===sizes.length)
    return arr.map((s,i)=>{
      const a=new Float32Array(bytes(s,sizes[i]*4).buffer)
      assert(a.every(x=>Number.isFinite(x)&&Math.abs(x)<1e6),'Nonfinite or out-of-range weight')
      return a
    })
  }
  function affine(x,w,b,relu=false){
    return Float64Array.from(b,(bias,i)=>{
      let z=bias
      for(let j=0;j<x.length;j++)z+=x[j]*w[i*x.length+j]
      return relu?Math.max(0,z):z
    })
  }
  const weights=run=>decode(run.weights,[64*256,64,64*10,10])
  function predict(image,[w,b,v,a]){
    const z=affine(affine(Float64Array.from(image,x=>x/255),w,b,true),v,a)
    const top=Math.max(...z)
    return {label:z.indexOf(top),confidence:1/sum(z.map(x=>Math.exp(x-top)))}
  }
  function check(r){
    const c=validate(r.config),all=names(c)
    assert(r.schema===37&&r.unseen===held(c)&&Object.keys(r.runs).length===all.length)
    assert(Array.isArray(r.target_counts)&&r.target_counts.length===10&&r.target_counts.every(v=>Number.isInteger(v)&&v>=0)&&
      sum(r.target_counts)===(all.includes('Target only')?c.labels:0),'Invalid training label counts')
    for(const role of roles)bytes(r.images[role],500*256)
    for(const name of all){
      const run=r.runs[name]
      weights(run)
      assert([run.coral,run.mean_gap].every(v=>Number.isFinite(v)&&v>=0&&v<1e10))
      if(name==='Frozen')assert(run.weights.slice(0,2).every((w,i)=>w===r.runs['Source only'].weights[i]),'Frozen features changed')
      for(const role of roles){
        const metric=run.metrics[role],p=bytes(metric.predictions,500)
        assert(p.every(v=>v<10)&&metric.correct===p.reduce((a,v,i)=>a+(v===Math.floor(i/50)),0),'Prediction count mismatch')
      }
    }
    return r
  }
  function runner(src,c){
    assert(src.includes('JOB = None'),'Missing domain adaptation template')
    return src.replace('JOB = None',()=>'JOB = json.loads('+JSON.stringify(JSON.stringify(validate(c)))+')')
  }
  function notebook(src,c,deps){
    const cell=source=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{},cells:[
      {cell_type:'markdown',metadata:{},source:'## ReplicaAI · '+c.method+' · '+c.source+' → '+c.target+'\nUse Python 3.12 on CPU. Measure accuracy on source, target and unseen domains.'},
      cell('%pip install -q torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu\n%pip install -q '+deps.trim().split(/\s+/).map(x=>"'"+x+"'").join(' ')),
      cell('import pathlib, tempfile, subprocess, sys, shutil, json\nfolder=pathlib.Path(tempfile.mkdtemp(dir=".",prefix="replica37-")).resolve()\nscript=folder/"domain_runner.py"\nscript.write_text('+JSON.stringify(runner(src,c))+',encoding="utf8")\nsubprocess.run([sys.executable,str(script),"--output",str(folder/"results")],check=True)\nreport=json.loads((folder/"results"/"domain-result.json").read_bytes())\nfor name, row in report["runs"].items(): print(name, {key:v["correct"]/500 for key,v in row["metrics"].items()})\nprint(shutil.make_archive(str(folder),"zip",folder))')
    ]}
  }
  function viewer(root,r,state){
    root.replaceChildren()
    const c=r.config,all=names(c),datasets={...c,unseen:r.unseen}
    const labels=name=>supervised.includes(name)?c.labels:0
    const score=(name,role)=>r.runs[name].metrics[role].correct/500
    const baseline=name=>labels(name)?'Target only':'Source only'
    const delta=(a,b)=>((a-b)>0?'+':'')+((a-b)*100).toFixed(1)+' pp'
    const images=Object.fromEntries(roles.map(k=>[k,bytes(r.images[k],500*256)]))
    const nets=Object.fromEntries(all.map(k=>[k,weights(r.runs[k])]))
    addEl(root,'h3',c.source+' → '+c.target+' · unseen '+r.unseen)
    addEl(root,'p',c.epochs+' source epochs · seed '+c.seed+' · 500 test images per domain. Each column uses the same ten digits with 50 images per digit.')
    const row=addEl(root,'div','','daFields'),method=pick(row,'Inspect method',all)
    method.value=all.includes(state.method)?state.method:all.at(-1)
    const note=addEl(root,'p')
    const board=addEl(root,'div','','daBoard')
    const gain=addEl(root,'p'),table=addEl(addEl(root,'div','','daTable'),'table')
    addEl(root,'small','Δ compares target accuracy with source only at zero labels or target only at the same labeled budget. Negative values mean transfer hurt accuracy. The unseen dataset was reserved for testing.')
    if(all.includes('Target only')){
      const counts=addEl(root,'details'),missing=r.target_counts.flatMap((v,i)=>v?[]:[i])
      addEl(counts,'summary',c.labels+' labeled target examples for supervised training'+(missing.length?' · missing digits '+missing.join(', '):' · all digits represented'))
      addEl(counts,'p',r.target_counts.map((v,i)=>i+' × '+v).join('  /  '))
      addEl(counts,'small','Digit × count. Sampling is random without class balancing. DANN and CORAL use no target labels.')
    }
    addEl(root,'h3','Feature alignment')
    const gaps=addEl(root,'p')
    addEl(root,'small','These gaps compare source and target test features. Both depend on feature scale. A smaller gap can coincide with lower accuracy.')
    const lab=addEl(root,'div','','daLab')
    addEl(lab,'h3','Inspect the same digit across domains')
    const fields=addEl(lab,'div','','daFields')
    const digit=pick(fields,'True digit',Array.from({length:10},(_,i)=>i)),sample=pick(fields,'Example',Array.from({length:50},(_,i)=>i+1))
    const tiles=addEl(lab,'div','','daTiles')
    const toolbarRow=toolbar(lab),reason=addEl(lab,'p')
    function locate(want){
      const pred=bytes(r.runs[method.value].metrics.target.predictions,500)
      const ref=bytes(r.runs[baseline(method.value)].metrics.target.predictions,500)
      const i=+digit.value*50+sample.selectedIndex
      for(let j=1;j<=500;j++){
        const n=(i+j)%500,d=Math.floor(n/50)
        if(want(pred[n]===d,ref[n]===d)){
          digit.value=d;sample.selectedIndex=n%50;inspect();return
        }
      }
      reason.textContent='No matching target example for this comparison.'
    }
    action(toolbarRow,'Find a correction',()=>locate((ok,old)=>ok&&!old))
    action(toolbarRow,'Find a regression',()=>locate((ok,old)=>!ok&&old))
    action(toolbarRow,'Next target error',()=>locate(ok=>!ok))
    function inspect(){
      const n=+digit.value*50+sample.selectedIndex,name=method.value,ref=baseline(name)
      tiles.replaceChildren()
      for(const role of roles){
        const tile=addEl(tiles,'div'),x=images[role].subarray(n*256,n*256+256)
        addEl(tile,'b',datasets[role])
        const canvas=addEl(tile,'canvas')
        canvas.width=canvas.height=16
        canvas.setAttribute('aria-label',datasets[role]+' test digit '+digit.value)
        const ctx=canvas.getContext('2d'),im=ctx.createImageData(16,16)
        x.forEach((v,k)=>im.data.set([v,v,v,255],k*4));ctx.putImageData(im,0,0)
        const pred=predict(x,nets[name]),old=predict(x,nets[ref])
        addEl(tile,'strong',pred.label+' · '+pct(pred.confidence),pred.label===+digit.value?'daOk':'error')
        addEl(tile,'small',ref+' · '+old.label)
        if(pred.label!==bytes(r.runs[name].metrics[role].predictions,500)[n])addEl(tile,'div','Checkpoint mismatch','error')
      }
      const preds=bytes(r.runs[name].metrics.target.predictions,500).slice(+digit.value*50,+digit.value*50+50)
      reason.textContent=name+' recognized '+preds.filter(v=>v===+digit.value).length+' of 50 target examples of digit '+digit.value+'.'
    }
    digit.onchange=sample.onchange=inspect
    addEl(lab,'small','Browser predictions use the saved weights. These are different images of the same class. Percentages show model confidence.')
    function update(){
      const name=state.method=method.value,ref=baseline(name),run=r.runs[name]
      note.textContent=({
        'Source only':'Train on 2,048 labeled source images. No target data enters training.',
        DANN:'Reverse domain gradients to learn features that make source and target harder to distinguish. Use 2,048 unlabeled target images.',
        CORAL:'Align source and target feature covariances while training the source classifier. Use 2,048 unlabeled target images.',
        Frozen:'Keep the source encoder fixed. Update only the classifier on '+c.labels+' labeled target images.',
        'Fine-tune':'Start from the source model. Update all weights on '+c.labels+' labeled target images.',
        'Target only':'Train from scratch with '+c.labels+' labeled target images. No source training.'
      })[name]
      board.replaceChildren()
      for(const role of roles){
        const block=addEl(board,'div')
        addEl(block,'span',role.toUpperCase()+' · '+datasets[role])
        addEl(block,'strong',pct(score(name,role)))
        for(const k of [name,ref]){
          const bar=addEl(block,'div','','daBar')
          const fill=addEl(bar,'div')
          fill.style.width=pct(score(k,role))
          bar.title=k+' · '+pct(score(k,role))
        }
      }
      addEl(board,'small','Top bar · '+name+'     /     Lower bar · '+ref)
      gain.textContent=name===ref?'Baseline · select another method to compare.':'Compared with '+ref.toLowerCase()+' · target '+delta(score(name,'target'),score(ref,'target'))+' · unseen '+delta(score(name,'unseen'),score(ref,'unseen'))+'.'
      table.replaceChildren()
      const tr=addEl(table,'tr')
      for(const h of ['Method','Target labels','Source','Target','Unseen','Δ target'])addEl(tr,'th',h)
      for(const key of all){
        const line=addEl(table,'tr','',key===name?'daActive':'')
        for(const s of [key,labels(key),...roles.map(role=>pct(score(key,role))),key===baseline(key)?'—':delta(score(key,'target'),score(baseline(key),'target'))])addEl(line,'td',String(s))
      }
      const source=r.runs['Source only']
      gaps.textContent='CORAL loss · '+run.coral.toPrecision(4)+' (source only '+source.coral.toPrecision(4)+'). Distance between feature means · '+run.mean_gap.toFixed(3)+' (source only '+source.mean_gap.toFixed(3)+').'
      inspect()
    }
    method.onchange=update
    update()
    action(toolbar(root),'Save domain report',()=>saveJSON('domain-result.json',r))
  }
  async function asset(name){
    const response=await fetch('/demo/assets/'+name)
    assert(response.ok,'Could not load '+name)
    return response
  }
  function open(text=paper?.all||''){
    const root=panel('Domain adaptation lab'),info=infer(text),c=info.detected&&!info.issues.length?info.config:base
    addEl(root,'style',[
      '.daFields,.daBoard,.daTiles{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.daFields select,.daFields input{width:100%;min-width:0}.daFields label{min-width:0}.daBoard{background:#15233f;color:#cedbf9;padding:20px;border-radius:16px}.daBoard span{font-size:12px}.daBoard strong{display:block;color:white;font-size:26px;margin:6px 0 12px}.daBoard small{grid-column:1/-1;text-align:center}.daBar{height:8px;background:#34445f;border-radius:5px;overflow:hidden;margin-bottom:5px}.daBar div{height:100%;background:#63e6c1}.daBar+.daBar div{background:#a3abfd}',
      '.daTable{overflow:auto;margin:12px 0}.daTable table{width:100%;font-size:14px;text-align:right;font-variant-numeric:tabular-nums}.daTable td,.daTable th{padding:8px 4px;border-bottom:1px solid #e3e5f3}.daTable tr>:first-child{text-align:left}.daActive{background:#edeaff;color:#463693;font-weight:600}',
      '.daLab{margin:14px 0;background:#f3f5fc;border-radius:16px;padding:4px 16px 14px}.daTiles{margin:16px 0;text-align:center}.daTiles canvas{display:block;width:min(100%,105px);margin:10px auto;border-radius:10px;image-rendering:pixelated}.daTiles strong{display:block}.daOk{color:#067257}',
      '@media(max-width:570px){.daFields{grid-template-columns:repeat(2,minmax(0,1fr))}.daBoard,.daLab{padding:9px}.daBoard strong{font-size:17px}.daBoard span,.daBoard small,.daTable td,.daTable th{font-size:11px}.daTable td,.daTable th{padding:6px 2px}.daTiles{font-size:12px}}'
    ].join(''))
    addEl(root,'p','Compare adaptation without target labels and supervised transfer with 50 labels. Explore recorded runs or export a new CPU experiment.')
    action(toolbar(root),'Go to training settings',()=>heading.scrollIntoView())
    const fields=addEl(root,'div','','daFields')
    const routes=domains.flatMap(a=>domains.filter(b=>a!==b).map(b=>a+' → '+b))
    const route=pick(fields,'Recorded shift',routes),seed=pick(fields,'Recorded seed',seeds)
    route.value=c.source+' → '+c.target
    if(seeds.includes(c.seed))seed.value=c.seed
    const view=addEl(root,'div'),state={method:c.method==='Compare all'?'DANN':c.method}
    let ticket=0
    async function load(){
      const [source,target]=route.value.split(' → ')
      const id=++ticket,expected={...base,source,target,seed:+seed.value}
      view.textContent='Checking predictions and test counts…'
      try{
        const r=check(await (await asset('domain-'+source+'-'+target+'-'+expected.seed+'.json')).json())
        if(id!==ticket)return
        assert(Object.keys(base).every(k=>expected[k]===r.config[k]))
        viewer(view,r,state)
      }catch(e){if(id===ticket)view.textContent=e.message}
    }
    route.onchange=seed.onchange=load
    load()
    const details=addEl(root,'details')
    addEl(details,'summary','Inspect a local report')
    const upload=addEl(addEl(details,'label','Choose domain-result.json'),'input')
    upload.type='file';upload.accept='.json'
    const msg=addEl(details,'p')
    upload.onchange=async()=>{
      const file=upload.files[0]
      if(!file)return
      const id=++ticket
      try{
        assert(file.size<=5000000,'Choose a JSON file up to 5 MB')
        const r=check(JSON.parse(await file.text()))
        if(id!==ticket)return
        viewer(view,r,{method:c.method})
        view.prepend(Object.assign(document.createElement('h3'),{textContent:'Imported report · provenance unverified'}))
        msg.textContent='Checked prediction counts and checkpoint format. Use Python replay to verify the complete experiment.'
        view.scrollIntoView()
      }catch(e){if(id===ticket)msg.textContent=e.message}
    }
    action(toolbar(details),'Restore recorded runs',()=>{msg.textContent='';load()})
    const heading=addEl(root,'h3','Prepare a domain adaptation run')
    addEl(root,'p','Train with Python 3.12 on CPU. These settings are independent of the recorded comparison. Every job includes source only. Supervised transfer includes a target-only control. Set target labels to 0 for unsupervised comparisons.')
    const protocol=addEl(root,'details')
    addEl(protocol,'summary','Training protocol')
    addEl(protocol,'p','Each model has a 64-unit hidden layer. Source training uses 2,048 images and Adam at 0.003 in batches of 128. DANN uses gradient reversal and CORAL matches feature covariances on 2,048 unlabeled target images. Supervised controls train for 60 steps on the same target subset. We reserve the third domain for evaluation.')
    if(info.detected){
      if(info.issues.length)addEl(root,'p',info.issues.join('. ')+'. The settings below use a separate public example.','error')
      else if(info.defaults.length)addEl(root,'p','Defaults · '+info.defaults.join(' / '))
    }
    const options=addEl(root,'div','','daFields'),controls={}
    for(const [key,title] of Object.entries({source:'Source domain',target:'Target domain',method:'Training method',labels:'Target labels',epochs:'Source epochs'})){
      controls[key]=pick(options,title,choices[key])
      controls[key].value=c[key]
    }
    const input=addEl(addEl(options,'label','Run seed'),'input')
    input.type='number';input.min=0;input.max=2147483647;input.value=c.seed
    function job(){
      const cfg={seed:input.valueAsNumber}
      for(const [key,el] of Object.entries(controls))cfg[key]=typeof base[key]==='number'?+el.value:el.value
      if(uda.includes(cfg.method)||cfg.method==='Source only')cfg.labels=0
      return validate(cfg)
    }
    const hint=addEl(root,'p')
    let lastBudget=c.labels||50
    function sync(){
      const locked=uda.includes(controls.method.value)||controls.method.value==='Source only'
      if(locked){
        if(+controls.labels.value)lastBudget=+controls.labels.value
        controls.labels.value=0
      }else if(controls.labels.disabled&&supervised.includes(controls.method.value))controls.labels.value=lastBudget
      controls.labels.disabled=locked
      try{
        const cfg=job()
        hint.textContent=cfg.source+' → '+cfg.target+' · unseen '+held(cfg)+' · '+names(cfg).length+' methods · '+cfg.labels+' target labels for supervised controls.'
      }catch(e){hint.textContent=e.message}
    }
    for(const el of Object.values(controls))el.onchange=sync
    input.oninput=sync
    sync()
    const actions=toolbar(root),status=addEl(root,'p')
    for(const type of ['Job','Python','Notebook','Dependencies'])action(actions,'Export '+type,async()=>{
      try{
        const cfg=job()
        if(type==='Job')saveJSON('domain-job.json',cfg)
        else if(type==='Dependencies')saveCode('requirements-domain.txt',await (await asset('requirements-domain.txt')).blob())
        else{
          const src=await (await asset('domain_runner.py')).text()
          if(type==='Python')saveCode('domain_runner.py',new Blob([runner(src,cfg)],{type:'text/plain'}))
          else saveJSON('domain.ipynb',notebook(src,cfg,await (await asset('requirements-domain.txt')).text()))
        }
        status.textContent='Exported '+type+' · '+cfg.method+' on '+cfg.source+' → '+cfg.target
      }catch(e){status.textContent=e.message}
    })
  }
  return {open,infer,plan,validate,check,names,held,bytes,runner,notebook,predict,weights}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=domain37
