// Phase 31. Recompute per-task counts from the predictions in each report.
const continual31=(()=>{
  const streams=['Split MNIST','Permuted MNIST'],methods=['Sequential','Replay','EWC','Multi-head','Progressive']
  const seeds=[42,5042,10042],schedules=['Weakest first','Cyclic']
  const choices={stream:streams,method:['Compare all',...methods],epochs:[1,3,5],samples:[200,1000,2000],
    memory:[32,128,256,512],strength:[10,100,1000,10000],cycles:[1,2,3],schedule:schedules}
  const defaults={stream:streams[0],method:'Compare all',seed:42,epochs:3,samples:1000,
    memory:256,strength:1000,cycles:2,schedule:schedules[0]}
  const assert=(ok,msg='Invalid continual learning report')=>{if(!ok)throw Error(msg)}
  const int=Number.isInteger,mean=xs=>xs.reduce((a,b)=>a+b,0)/(xs.length||1)
  function validate(c){
    assert(c&&Object.keys(c).length===Object.keys(defaults).length,'Invalid continual learning job')
    for(const [k,values] of Object.entries(choices))
      assert(values.includes(c[k]),'Choose '+k+' from '+values.join(', '))
    assert(int(c.seed)&&c.seed>=0&&c.seed<2147483648,'Use a nonnegative 31-bit seed')
    return c
  }
  function infer(text){
    const t=text.replace(/\s+/g,' '),issues=[],applied=[],c={...defaults}
    const split=/\bsplit[-_ ]?mnist\b/i.test(t),perm=/\bpermuted[-_ ]?mnist\b/i.test(t)
    const hits=[/\b(?:sequential (?:training|fine[- ]?tuning)|naive fine[- ]?tuning)\b/i,
      /\b(?:experience replay|reservoir replay|rehearsal|replay buffer)\b/i,
      /\b(?:ewc|elastic weight consolidation)\b/i,/\bmulti[- ]?head(?:ed)?\b/i,
      /\b(?:progressive (?:neural )?networks?|progressive learning|pnn)\b/i]
      .map((re,i)=>re.test(t)?methods[i]:null).filter(Boolean)
    const detected=split||perm||hits.includes('EWC')||hits.includes('Progressive')||/\b(?:continual learning|lifelong (?:learning|adaptation)|catastrophic forgetting|(?:class|task|domain)[- ]incremental learning)\b/i.test(t)
    if(split&&perm)issues.push('Choose one MNIST stream')
    if(!split&&!perm)applied.push(c.stream)
    if(perm)c.stream=streams[1]
    if(hits.length===1&&!/\bcompare all\b/i.test(t))c.method=hits[0]
    else applied.push(hits.length?'compare all five methods':'compare all')
    if(/\b(?:cifar\w*|split[- ]cifar|fashion[- ]?mnist|rotated[- ]?mnist|tiny[- ]?imagenet|imagenet|omniglot|iCaRL|A-GEM|synaptic intelligence|learning without forgetting|generative replay|online EWC)\b/i.test(t))
      issues.push('Review the requested method and dataset. These pilots cover Split and Permuted MNIST')
    if(/\b(?!5\b|five\b)(?:\d+|two|three|four|six|seven|eight|nine|ten)[ -]tasks?\b/i.test(t))issues.push('These streams have five tasks')
    if(/\b(?:cyclic|fixed order|round[- ]robin)\b/i.test(t))c.schedule='Cyclic'
    if(/\bweakest[- ]first\b/i.test(t)){
      if(c.schedule==='Cyclic')issues.push('Choose one revisit order')
    }else if(c.schedule!=='Cyclic')applied.push('weakest first')
    const number=(k,patterns)=>{
      const found=[...new Set(patterns.flatMap(re=>Array.from(t.matchAll(re),m=>Number(m[1].replaceAll(',','')))))]
      if(found.length>1)issues.push('Choose one '+k+' value')
      if(found.length)c[k]=found[0]
      else applied.push(k+' '+c[k])
    }
    number('seed',[/\bseed\s*[:=]?\s*(-?\d+(?:\.\d+)?)/gi])
    number('epochs',[/(-?\d+(?:\.\d+)?)\s+epochs?\b/gi])
    number('samples',[/(-?\d[\d,]*)\s+(?:training )?(?:samples|examples|images)\s+per (?:task|stage|visit)\b/gi])
    number('memory',[/\b(?:buffer|memory|reservoir)(?: size| capacity)?\s*(?:of|=|:)?\s*(-?\d[\d,]*)/gi,/(-?\d[\d,]*)[- ](?:example|sample|image|item)\s+(?:replay )?(?:buffer|memory|reservoir)/gi])
    number('strength',[/(?:\blambda|\bEWC (?:strength|coefficient)|λ)\s*[:=]?\s*(-?\d[\d,]*(?:\.\d+)?(?:e[+-]?\d+)?)/gi])
    number('cycles',[/(-?\d+)\s+(?:cycles?|pass(?:es)? through the tasks)\b/gi])
    try{validate(c)}catch(e){issues.push(e.message)}
    return {config:c,detected,issues,defaults:applied}
  }
  function plan(text,args=[]){
    const info=infer(text)
    assert(info.detected,'Supply continual learning methods')
    assert(args.every(x=>['--continual','--run','--cpu'].includes(x)),'Supported flags are --continual, --run and --cpu')
    assert(!info.issues.length,info.issues.join('. '))
    return validate(info.config)
  }
  function scores(history){
    const final=history.at(-1).correct,drops=[],back=[]
    for(let i=0;i<Math.min(5,history.length-1);i++){
      const prior=history.slice(i,-1).map(h=>h.correct[i])
      drops.push(Math.max(0,Math.max(...prior)-final[i]))
      back.push(final[i]-prior[0])
    }
    return {accuracy:mean(final)/200,forgetting:mean(drops)/200,backward:mean(back)/200}
  }
  const truth=(split,t,j)=>split?2*t+Math.floor(j/100):Math.floor(j/20)
  function check(r){
    const c=validate(r.config),split=c.stream===streams[0]
    assert(r.schema===31&&int(r.stages)&&r.stages>=1&&r.stages<=5*c.cycles)
    const expected=c.method==='Compare all'?methods:[c.method]
    assert(Object.keys(r.runs).length===expected.length)
    for(const method of expected){
      const {history,scores:given}=r.runs[method]
      assert(Array.isArray(history)&&history.length===r.stages)
      let remaining
      history.forEach((h,i)=>{
        if(i%5===0)remaining=[0,1,2,3,4]
        if(i>=5&&c.schedule===schedules[0]){
          const v=history[i-1].validation
          remaining.sort((a,b)=>v[a]-v[b]||a-b)
        }
        assert(h.task===remaining.shift(),'Task order does not match validation scores')
        const n=Math.min(i+1,5)
        for(const key of ['correct','predictions','validation'])assert(Array.isArray(h[key])&&h[key].length===n)
        assert(h.validation.every(x=>int(x)&&x>=0&&x<=100))
        h.predictions.forEach((p,t)=>{
          assert(typeof p==='string'&&/^[0-9]{200}$/.test(p))
          const count=[...p].filter((v,j)=>+v===truth(split,t,j)).length
          assert(h.correct[t]===count,'Test predictions disagree with accuracy')
        })
        const base=85642,head=970,extra=9216*n*(n-1)/2
        const params=method==='Progressive'?base*n+extra:method==='Multi-head'?base+head*(n-1):base
        const trainable=method==='Progressive'?(i<5?base+i*9216:head):base
        assert(h.parameters===params&&h.trainable===trainable,'Unexpected model size')
        assert(h.stored===(method==='Replay'?Math.min(c.memory,(i+1)*c.samples):0))
        assert(h.fisher===(method==='EWC'?base:0))
      })
      for(const [key,value] of Object.entries(scores(history)))
        assert(Number.isFinite(given[key])&&Math.abs(value-given[key])<1e-9,'Incorrect '+key)
    }
    return r
  }
  function runner(src,c){
    assert(src.includes('JOB = None'),'Missing continual learning template')
    return src.replace('JOB = None',()=>'JOB = json.loads('+JSON.stringify(JSON.stringify(validate(c)))+')')
  }
  function notebook(src,c,deps){
    const cell=source=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{},cells:[
      {cell_type:'markdown',metadata:{},source:'## ReplicaAI · '+c.stream+' · '+c.method+'\nUse a Python 3.12 CPU runtime. The script verifies MNIST and saves a resumable checkpoint for every selected method. Keep the ZIP private if you adapt the runner to private data because replay stores examples.'},
      cell('%pip install -q torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu\n%pip install -q '+deps.trim().split(/\s+/).map(x=>"'"+x+"'").join(' ')),
      cell('import pathlib, tempfile, subprocess, sys, shutil, json\nfolder=pathlib.Path(tempfile.mkdtemp(dir=".",prefix="replica31-")).resolve()\nscript=folder/"continual_runner.py"\nscript.write_text('+JSON.stringify(runner(src,c))+',encoding="utf8")\nsubprocess.run([sys.executable,str(script),"--output",str(folder/"results")],check=True)\nreport=json.loads((folder/"results"/"continual-result.json").read_bytes())\nfor method, run in report["runs"].items(): print(method,run["scores"])\nprint(shutil.make_archive(str(folder),"zip",folder))')
    ]}
  }
  const pct=x=>(100*x).toFixed(1)+'%',points=x=>(100*x).toFixed(1)+' pp'
  function viewer(root,r,control,preferred){
    root.replaceChildren()
    const c=r.config,split=c.stream===streams[0],names=Object.keys(r.runs)
    const tasks=Array.from({length:Math.min(r.stages,5)},(_,i)=>split?2*i+' / '+(2*i+1):i?'Shuffle '+i:'Original')
    addEl(root,'strong',c.stream+' · seed '+c.seed+' · '+c.samples+' examples per stage · '+c.epochs+' epochs')
    addEl(root,'p',split?'Learn a new digit pair at each stage. All ten labels remain possible.':'Learn the same ten digits under five pixel layouts. Every stage uses fresh training images.')
    const fields=addEl(root,'div','','clPair')
    const method=pick(fields,'Inspect method',names),task=pick(fields,'Track task',tasks)
    if(names.includes(preferred))method.value=preferred
    else if(names.includes('Replay'))method.value='Replay'
    const cards=addEl(root,'div','','clCards'),caption=addEl(root,'div','','clCaption')
    const stage=addEl(root,'input','','clSlider')
    stage.type='range';stage.min=1;stage.max=r.stages;stage.value=Math.min(5,r.stages)
    stage.setAttribute('aria-label','Learning stage')
    const tools=toolbar(root)
    const first=action(tools,'First pass',()=>go(5)),end=action(tools,'Final stage',()=>go(r.stages))
    first.disabled=r.stages<5
    const jump=action(tools,'Largest drop',()=>{
      const h=r.runs[method.value].history,j=task.selectedIndex
      let best=0,at=j
      for(let i=j+1;i<h.length;i++){
        const drop=h[i-1].correct[j]-h[i].correct[j]
        if(drop>best){best=drop;at=i}
      }
      go(at+1)
    })
    const grid=addEl(root,'div','','clGrid')
    const detail=addEl(root,'div','','clDetail')
    addEl(root,'h3','Compare methods at this stage')
    const comparison=addEl(root,'div','','clScroll')
    addEl(root,'p','Accuracy averages the tasks seen so far. Forgetting averages each earlier task’s drop from its best previous score, floored at zero. Backward transfer measures change since the first visit. Both are in percentage points (pp).')
    addEl(root,'p','Multi-head and Progressive receive the task identity during testing. The other methods share a single ten-class output. Each test task has 200 images.')
    const protocol=addEl(root,'details')
    addEl(protocol,'summary','Training, memory and validation')
    const explain=addEl(protocol,'p')
    const timeline=addEl(protocol,'div','','clScroll')
    action(toolbar(root),'Save continual report',()=>saveJSON('continual-result.json',r))
    function table(box,headers,rows){
      box.replaceChildren()
      const el=addEl(box,'table','','clTable')
      for(const [i,row] of [headers,...rows].entries()){
        const tr=addEl(el,'tr')
        for(const x of row)addEl(tr,i?'td':'th',String(x))
      }
    }
    function go(n,t=task.selectedIndex){
      stage.value=n;task.selectedIndex=Math.min(n-1,t)
      draw()
    }
    function draw(){
      const name=method.value,h=r.runs[name].history,n=+stage.value,j=task.selectedIndex,row=h[n-1],s=scores(h.slice(0,n))
      const fmt=x=>n===1?'—':points(x)
      cards.replaceChildren()
      for(const [title,value] of [['Accuracy',pct(s.accuracy)],['Forgetting',fmt(s.forgetting)],['Backward transfer',fmt(s.backward)]]){
        const tile=addEl(cards,'div')
        addEl(tile,'small',title);addEl(tile,'strong',value)
      }
      caption.textContent='Stage '+n+' of '+h.length+' · '+(n<=5?'Learned ':'Revisited ')+tasks[row.task]+
        (n>5&&c.schedule==='Weakest first'?' · '+h[n-2].validation[row.task]+'% validation before training':'')
      jump.disabled=!h.some((x,i)=>i>j&&x.correct[j]<h[i-1].correct[j])
      grid.replaceChildren()
      const matrix=addEl(grid,'div','','clMatrix')
      matrix.style.gridTemplateColumns='76px repeat('+h.length+',minmax(38px,1fr))'
      addEl(matrix,'small','Task / stage')
      h.forEach((x,i)=>addEl(matrix,'b',i+1+'',n===i+1?'clPick':''))
      tasks.forEach((label,t)=>{
        addEl(matrix,'small',label,t===j?'clPick':'')
        h.forEach((step,i)=>{
          if(t>i){addEl(matrix,'span','·');return}
          const a=step.correct[t]/200
          const cell=action(matrix,(a*100).toFixed(1).replace(/\.0$/,''),()=>go(i+1,t))
          cell.style.background='hsl('+(14+154*a)+' 56% '+(95-66*a)+'%)'
          cell.style.color=a>.68?'#fff':'#112038'
          cell.setAttribute('aria-label',label+' at stage '+(i+1)+' · '+pct(a))
          cell.setAttribute('aria-pressed',String(i+1===n&&t===j))
          if(i+1===n&&t===j)cell.classList.add('clSelected')
        })
      })
      addEl(grid,'small','Test accuracy (%) · Select a cell to inspect it. Dots mark unseen tasks.')
      const curr=row.predictions[j],initial=h[j].predictions[j]
      let lost=0,gained=0
      const counts=Array(10).fill(0)
      for(let k=0;k<200;k++){
        const y=truth(split,j,k)
        if(+initial[k]===y&&+curr[k]!==y)lost++
        if(+initial[k]!==y&&+curr[k]===y)gained++
        if(+curr[k]!==y)counts[+curr[k]]++
      }
      detail.replaceChildren()
      addEl(detail,'strong',tasks[j]+' · '+row.correct[j]+'/200 correct')
      const err=Math.max(...counts)
      addEl(detail,'p','Since first learning this task, '+lost+' correct predictions became errors and '+gained+' errors became correct.'+
        (err?' The most common incorrect prediction was '+counts.indexOf(err)+' ('+err+' images).':''))
      if(control){
        const other=scores(control.runs[name].history.slice(0,n))
        addEl(detail,'small',n>5?c.schedule+' vs '+control.config.schedule+' · '+pct(s.accuracy)+' vs '+pct(other.accuracy)+' mean accuracy.':'Both schedules share the same first five stages. Choose Final stage to compare revisit orders.')
      }
      table(comparison,['Method','Accuracy','Forgetting','Backward transfer','Parameters'],names.map(k=>{
        const hist=r.runs[k].history.slice(0,n),v=scores(hist)
        return [k,pct(v.accuracy),fmt(v.forgetting),fmt(v.backward),hist.at(-1).parameters.toLocaleString('en-US')]
      }))
      const notes={
        Sequential:'Fine-tune the same network on each new batch of images.',
        Replay:'Mix each batch with an equal number of past examples. The reservoir now holds '+row.stored+' of '+c.memory+' examples.',
        EWC:'Elastic weight consolidation uses 128 examples per stage to estimate a diagonal empirical Fisher. Penalty strength λ = '+c.strength+'.',
        'Multi-head':'Train the shared feature layers and the current task’s ten-class output. Each other output stays fixed.',
        Progressive:'Freeze previous columns and add lateral connections from their features. On revisits, update only the selected output.'
      }
      explain.textContent=notes[name]+' This stage updated '+row.trainable.toLocaleString('en-US')+' parameters. '+(c.schedule==='Cyclic'?'Revisits follow the initial order.':'Revisit the weakest remaining task in each cycle using 100 validation images per task. Ties favor earlier tasks.')
      table(timeline,['Stage','Trained on','Validation after','Stored images'],h.map((x,i)=>[i+1,tasks[x.task],x.validation[x.task]+'%',x.stored]))
    }
    method.onchange=draw
    stage.oninput=()=>go(+stage.value)
    task.onchange=()=>go(Math.max(+stage.value,task.selectedIndex+1))
    draw()
  }
  async function asset(name){
    const res=await fetch('/demo/assets/'+name)
    assert(res.ok,'Could not load '+name)
    return res
  }
  function open(text=paper?.all||''){
    const root=panel('Continual learning lab'),info=infer(text)
    const c=info.detected&&!info.issues.length?info.config:defaults
    addEl(root,'style',[
      '.clPair,.clCards,.clThree{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.clCards,.clThree{grid-template-columns:repeat(3,minmax(0,1fr))}',
      '.clPair select,.clThree select{max-width:100%}.clCards div{padding:12px;background:#eff0ff;color:#403985;border-radius:12px}.clCards strong{display:block;margin-top:4px;font-size:22px;font-variant-numeric:tabular-nums}',
      '.clCaption{margin-top:15px;font-size:14px;font-weight:600}#publicLab .clSlider{height:22px;padding:0;accent-color:#5940c6;width:100%}',
      '.clScroll,.clGrid{overflow:auto}.clMatrix{display:grid;gap:4px;text-align:center;align-items:center;padding:5px 4px 10px;font-size:13px}.clMatrix small{text-align:left}.clMatrix .clPick{color:#5034b3;font-weight:800}',
      '#publicLab .clMatrix button{font-size:12px;font-weight:650;border:0;border-radius:7px;padding:9px 0;width:100%;height:auto;margin:0;font-variant-numeric:tabular-nums}#publicLab .clMatrix .clSelected{outline:3px solid #34248d;outline-offset:1px}',
      '.clDetail{margin:16px 0;padding:15px;border-radius:12px;background:#f0f7f6;color:#124643}.clTable{width:100%;font-size:13px;text-align:right;font-variant-numeric:tabular-nums}.clTable td,.clTable th{padding:8px 4px;border-bottom:1px solid #e0e5f1}.clTable tr>:first-child{text-align:left}.clTable td{white-space:nowrap}',
      '@media(max-width:560px){.clThree{grid-template-columns:repeat(2,minmax(0,1fr))}.clCards,.clPair,.clThree{gap:5px}.clCards div{padding:7px}.clCards strong{font-size:16px}.clCards small{font-size:11px}}'
    ].join(''))
    addEl(root,'p','See which tasks a network forgets. Compare five methods on the same images, then test what happens when earlier tasks return.')
    const record=addEl(root,'div','','clThree')
    const dataset=pick(record,'Recorded stream',streams),seed=pick(record,'Training seed',seeds),order=pick(record,'Revisit order',schedules)
    dataset.value=c.stream;order.value=c.schedule
    if(seeds.includes(c.seed))seed.value=c.seed
    const view=addEl(root,'div')
    let ticket=0
    async function load(){
      const id=++ticket,stream=dataset.value,s=+seed.value,which=order.selectedIndex
      view.textContent='Checking predictions and revisit order…'
      try{
        const results=await Promise.all(schedules.map(async(schedule,i)=>{
          const file='continual-'+stream.split(' ')[0]+(i?'-Cyclic':'')+'-'+s+'.json'
          const r=check(await (await asset(file)).json())
          const expected={...defaults,stream,seed:s,schedule}
          assert(Object.keys(expected).every(k=>r.config[k]===expected[k])&&r.stages===10)
          return r
        }))
        if(id!==ticket)return
        viewer(view,results[which],results[1-which],c.method)
      }catch(e){if(id===ticket)view.textContent=e.message}
    }
    load()
    const imports=addEl(root,'details')
    addEl(imports,'summary','Verify a local continual learning report')
    const file=addEl(addEl(imports,'label','Choose continual-result.json'),'input')
    file.type='file';file.accept='.json'
    const msg=addEl(imports,'p')
    file.onchange=async()=>{
      try{
        const f=file.files[0]
        assert(f&&f.size<=1000000,'Choose a JSON file up to 1 MB')
        const report=check(JSON.parse(await f.text()))
        ticket++;viewer(view,report)
        view.prepend(Object.assign(document.createElement('h3'),{textContent:'Imported run · provenance unverified'}))
        msg.textContent='Recomputed test scores and checked the schedule. Use Python to verify the final weights.'
        view.scrollIntoView()
      }catch(e){msg.textContent=e.message}
    }
    action(toolbar(imports),'Restore recorded runs',()=>{msg.textContent='';load()})
    addEl(root,'h3','Prepare a continual learning run')
    addEl(root,'p','Export for Python 3.12 on CPU. The runner checks MNIST file hashes, saves a checkpoint for each method and supports resuming at a stage boundary. Replay checkpoints contain MNIST images.')
    if(info.detected){
      if(info.issues.length)addEl(root,'p',info.issues.join('. ')+'. Review the example settings below before exporting.','error')
      else if(info.defaults.length)addEl(root,'p','Defaults · '+info.defaults.join(' / '))
    }
    const fields=addEl(root,'div','','clThree'),controls={}
    for(const [key,title] of Object.entries({stream:'Stream',method:'Method',schedule:'Schedule',cycles:'Cycles',samples:'Images per stage',epochs:'Epochs per stage',memory:'Replay capacity',strength:'EWC strength'})){
      const field=pick(fields,title,choices[key])
      controls[key]=field;field.value=c[key]
    }
    const input=addEl(addEl(fields,'label','Run seed'),'input')
    input.type='number';input.min=0;input.max=2147483647;input.value=c.seed
    const hint=addEl(root,'p')
    function sync(){
      const which=controls.method.value,all=which==='Compare all'
      controls.strength.disabled=!all&&which!=='EWC'
      controls.memory.disabled=!all&&which!=='Replay'
      controls.schedule.disabled=controls.cycles.value==='1'
      hint.textContent=(5*Number(controls.cycles.value))+' stages per method · '+(all?'five methods':'one method')+'. Each cycle visits all five tasks once. The lab above uses recorded settings.'
    }
    controls.method.onchange=controls.cycles.onchange=sync
    sync()
    dataset.onchange=()=>{controls.stream.value=dataset.value;load()}
    seed.onchange=()=>{input.value=seed.value;load()}
    order.onchange=()=>{controls.schedule.value=order.value;load()}
    const actions=toolbar(root),status=addEl(root,'p')
    for(const type of ['Job','Python','Notebook','Dependencies'])action(actions,'Export '+type,async()=>{
      try{
        const job={seed:input.valueAsNumber}
        for(const [k,field] of Object.entries(controls))job[k]=typeof defaults[k]==='number'?+field.value:field.value
        validate(job)
        if(type==='Job')saveJSON('continual-job.json',job)
        else if(type==='Dependencies')saveCode('requirements-continual.txt',await (await asset('requirements-continual.txt')).blob())
        else{
          const src=await (await asset('continual_runner.py')).text()
          if(type==='Python')saveCode('continual_runner.py',new Blob([runner(src,job)],{type:'text/plain'}))
          else saveJSON('continual.ipynb',notebook(src,job,await (await asset('requirements-continual.txt')).text()))
        }
        status.textContent='Exported '+type+' · '+job.method+' on '+job.stream
      }catch(e){status.textContent=e.message}
    })
  }
  return {open,infer,plan,validate,check,scores,runner,notebook}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=continual31
