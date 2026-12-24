const agentLink=document.createElement('button')
agentLink.textContent='Research agent'
paperButton.before(agentLink)
agentLink.onclick=()=>researchLab()
function researchLab(prefill=null,source=''){
  show('Research agent','<div id="agentPanel"><div class="line"><select id="studyQueue" aria-label="Research queue"></select><button class="primary" id="newResearch">New study</button></div><div id="studyContent"></div></div>')
  modal.scrollTop=0
  const root=$('studyContent'),picker=$('studyQueue'),add=invElement
  let generation=0
  function button(node,label,callback,cls=''){
    let b=add(node,'button',label,cls);b.type='button';b.onclick=callback;return b
  }
  function setup(config,kind){
    generation++
    root.replaceChildren()
    const gpu=kind==='GPU'
    const bar=add(root,'div','','line')
    button(bar,'CPU · Classification',()=>setup(null,'CPU'),gpu?'':'primary')
    button(bar,'GPU · Image training',()=>setup(null,'GPU'),gpu?'primary':'')
    if(current)button(bar,'Use workspace settings',()=>setup(current.p,'CPU'),'link')
    add(root,'p',gpu?'Train on CUDA. Validation loss chooses each checkpoint. Validation accuracy selects the winning trial.':'Reserve 20% for testing. Rank trials by mean five-fold accuracy on the remaining 80%. This tuning study uses its own split.')
    const form=add(root,'form',''),grid=add(form,'div','','fields')
    const fields={}
    function field(key,title,choice,def,min=0,max=4294967295,step=1){
      const label=add(grid,'label',title)
      const el=add(label,choice?'select':'input','')
      if(choice)for(let c of choice)el.add(new Option(c,c))
      else Object.assign(el,{type:'number',min,max,step})
      el.name=key;el.required=true;el.value=config?.[key]??def
      fields[key]=el;return el
    }
    field('dataset','Dataset',gpu?['MNIST','Digits']:['Wine','Iris','Digits','Breast cancer (WDBC)'],gpu?'MNIST':'Wine')
    if(gpu){
      field('arch','Network',['CNN','MLP'],'CNN')
      field('optimizer','Optimizer',['Adam','AdamW','SGD'],'Adam')
      field('lr','Learning rate',null,.001,.000001,.1,'any')
      field('batch','Batch size',[32,64,128,256],128)
      field('epochs','Epochs per trial',null,3,1,10)
    }else{
      const model=field('model','Classifier',['KNN','Logistic regression','Decision tree','Gaussian NB'],'KNN')
      field('scale','Scaling',['Raw','Standardized'],'Raw')
      const param=field('param','Neighbors',null,1,1,100)
      function adjustment(reset){
        const name=model.value,real=name==='Logistic regression'
        param.parentElement.firstChild.textContent=real?'Regularization C':name==='Decision tree'?'Maximum depth':name==='KNN'?'Neighbors (k)':'Variance smoothing'
        param.disabled=name==='Gaussian NB'
        param.min=real?.000001:1
        param.step=real?'any':1
        if(param.disabled)param.value=1e-9
        else if(reset)param.value=name==='Decision tree'?5:1
      }
      model.onchange=()=>adjustment(true);adjustment(false)
    }
    field('seed','Random seed',null,42)
    const budget=field('budget','Maximum trials',null,gpu?4:8,2,gpu?8:16)
    const line=add(form,'div','','line')
    const label=add(line,'label','Reuse validation settings from a matching dataset, model and split seed')
    const memory=document.createElement('input');memory.type='checkbox';memory.checked=true;label.prepend(memory)
    const note=add(form,'div','','note')
    add(note,'b','Baseline → targeted change → Optuna search')
    add(note,'p','Ties keep the earlier trial. Four consecutive trials without improvement stop the search. The baseline and selected model are tested only after the choice is saved.')
    if(gpu)add(note,'p','MNIST downloads about 12 MB on first use. Each trial saves a checkpoint locally.')
    const err=add(form,'p','');err.setAttribute('role','alert')
    const actions=add(form,'div','','line')
    const start=add(actions,'button','Queue study','primary')
    if(picker.value)button(actions,'Back to results',()=>refresh(picker.value),'link')
    form.onsubmit=async e=>{
      e.preventDefault()
      const cfg={}
      for(let [k,el] of Object.entries(fields))if(k!=='budget'&&!el.disabled)cfg[k]=el.value
      start.disabled=true
      try{
        const s=await api('/research/start',JSON.stringify({config:cfg,kind,budget:budget.value,memory:memory.checked,source:config?source:''}),true)
        await refresh(s.id)
      }catch(ex){err.textContent=ex.message;start.disabled=false}
    }
  }
  function desc(c){
    if(c.arch)return c.optimizer+' · LR '+c.lr+' · batch '+c.batch+' · '+c.epochs+' epochs'
    return c.scale+' · '+({'Decision tree':'depth','Logistic regression':'C','KNN':'k','Gaussian NB':'smoothing'})[c.model]+' = '+c.param
  }
  function draw(s){
    const opened=new Set([...root.querySelectorAll('details[open]')].map(d=>d.dataset.id))
    root.replaceChildren()
    const complete=s.status==='completed',running=['running','queued'].includes(s.status),trials=s.trials
    const leader=trials[s.winner],c=s.config
    const title=add(root,'div','','row')
    add(title,'strong',c.dataset+' · '+(c.arch||c.model)+' · seed '+c.seed,'title')
    add(title,'span',s.status+' · '+s.seconds.toFixed(1)+' s','pill')
    add(root,'p',s.protocol)
    if(s.source)add(root,'small','Source · '+s.source)
    if(s.exploratory)add(root,'div',s.exploratory,'note')
    if(running){
      add(root,'p',s.stage+(s.live?' · '+s.live:''))
      const bar=add(root,'progress','');bar.max=s.budget;bar.value=trials.length
      button(root,'Cancel study',async e=>{
        const b=e.currentTarget;b.disabled=true
        try{await api('/research/'+s.id+'/cancel','{}',true);b.textContent='Stopping…'}catch(ex){b.textContent=ex.message}
      },'link')
    }else if(!complete)add(root,'div',s.stage,'note')
    if(complete){
      const cards=add(root,'div','','kpis')
      for(let [label,value] of [['Baseline test',pct(s.baseline.accuracy)],['Selected test',pct(s.final.accuracy)],['Difference',signed(s.testDelta)+' pp'],['Trials run',trials.length+' / '+s.budget]]){
        const m=add(cards,'div','');add(m,'small',label);add(m,'b',value)
      }
      const note=add(root,'div','','note')
      add(note,'b',s.decision+' '+desc(leader.config))
      add(note,'p',s.interpretation+' '+s.final.correct+' of '+s.final.tested+' correct. '+s.stopReason)
      const actions=add(root,'div','','line')
      const download=add(actions,'a','Download report & replay files ↓');download.href='/research/'+s.id+'/download'
      button(actions,'New study from selection',()=>setup(leader.config,s.kind))
    }
    if(s.memory){
      const used=trials.find(t=>t.origin==='Memory')
      add(root,'small',used?'Trial '+used.number+' retested settings from study '+s.memory.id.slice(0,8)+'.':'Prior study available · '+s.memory.id.slice(0,8))
    }
    if(!trials.length)return
    const chart=add(root,'div','','source')
    const top=add(chart,'div','','row')
    add(top,'b','Validation accuracy')
    add(top,'small','Green marks the current leader')
    for(let t of trials){
      const row=add(chart,'div','','trial'+(t===leader?' best':''))
      add(row,'span','#'+t.number);add(row,'span',t.origin)
      const fill=add(add(row,'div','','track'),'div','','fill')
      fill.style.width=(t.score||0)+'%'
      add(row,'b',t.error?'Failed':pct(t.score))
    }
    add(root,'strong','Research log')
    for(let t of trials){
      const detail=add(root,'details','');detail.dataset.id=String(t.number)
      detail.open=opened.has(String(t.number))
      add(detail,'summary','Trial '+t.number+' · '+desc(t.config)+' · '+t.outcome)
      add(detail,'p',t.hypothesis)
      add(detail,'p',t.diagnosis)
      if(t.error)add(detail,'p',t.error)
      if(t.history){
        add(detail,'small',t.device+' · Best epoch '+t.bestEpoch)
        const chart=add(detail,'div','');chart.innerHTML=lossPlot(t.history)
      }
      if(t.folds)add(detail,'small','Fold accuracy · '+t.folds.map(pct).join(' / ')+' · Training mean '+pct(t.train))
      if(t.warnings?.length)add(detail,'p',t.warnings.join(' '))
    }
    add(root,'small','Results describe this study only. Repeated experiments on the same data can bias comparisons.')
  }
  async function refresh(id){
    const token=++generation
    try{
      const list=await (await fetch('/research',{cache:'no-store'})).json()
      if(!root.isConnected||!modal.open||token!==generation)return
      picker.hidden=!list.length
      picker.replaceChildren(...list.map(s=>new Option(s.config.dataset+' · '+(s.config.model||s.config.arch)+' · '+s.status+' · '+s.id.slice(0,8),s.id)))
      if(prefill){let cfg=prefill;prefill=null;setup(cfg,cfg.arch?'GPU':'CPU');return}
      if(!list.length){setup(null,'CPU');return}
      const item=list.find(s=>s.id===id)||list.find(s=>s.status==='running')||list.find(s=>s.status==='completed'&&!s.exploratory)||list[0]
      picker.value=item.id;draw(item)
      if(list.some(s=>s.status==='running'||s.status==='queued')){
        setTimeout(()=>{if(token===generation&&root.isConnected&&modal.open)refresh(item.id)},1100)
      }
    }catch(e){root.textContent=e.message}
  }
  picker.onchange=()=>refresh(picker.value)
  $('newResearch').onclick=()=>setup(null,'CPU')
  refresh()
}
if(location.hash==='#agent')researchLab()
