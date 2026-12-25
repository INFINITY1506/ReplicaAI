const graph21=(()=>{
  const models=['GCN','GAT','GraphSAGE'],datasets=['Cora','CiteSeer'],tasks=['Node classification','Link prediction']
  const limits={epochs:[1,500],hidden:[4,128],heads:[1,8],dropout:[0,.9],lr:[.00001,.1],decay:[0,.1],seed:[0,2147483640],runs:[1,5],target:[0,1]}
  const labels={epochs:'Epochs',hidden:'Total hidden width',heads:'Attention heads',dropout:'Dropout',lr:'Learning rate',decay:'Weight decay',seed:'First model seed',runs:'Model seeds',target:'Paper accuracy or AUC (0–1, optional)'}
  const splits={
    Cora:['1d3f9da1352fb5ab3ab672c637ed328520c8fdf4610efb2d0d037ef4a28cf4ec','d466f1f4d662f436b9445fc6774bedf2777cfc139f8c794e089ddbc2d25a9779'],
    CiteSeer:['9865223cbed7c4f179311f0dc8dcc536f760708883061693804c5d921d705004','7d56c9bbe0e911945d34f3fa12c1054facb1f8ae5aa97b0424f60e35e94938ce']
  }
  const unit=x=>Number.isFinite(x)&&x>=0&&x<=1
  function validate(c){
    if(!c||Object.keys(c).length!==12||!models.includes(c.model)||!datasets.includes(c.dataset)||!tasks.includes(c.task))throw Error('Select a supported model, graph and task.')
    for(const [k,[lo,hi]] of Object.entries(limits)){
      const x=c[k]
      if(k==='target'&&x===null)continue
      if(!Number.isFinite(x)||x<lo||x>hi||(['epochs','hidden','heads','seed','runs'].includes(k)&&!Number.isInteger(x)))throw Error(labels[k]+' must be in '+lo+'–'+hi)
    }
    if(c.model==='GAT'?c.hidden%c.heads!==0:c.heads!==1)throw Error('GAT splits hidden width evenly across heads. Use one head otherwise.')
    return c
  }
  function infer(text){
    const issues=[],defaults=[]
    function choose(k,choices,patterns){
      const found=choices.filter((_,i)=>patterns[i].test(text))
      if(found.length!==1)issues.push('Select one '+k)
      return found[0]||choices[0]
    }
    const model=choose('model',models,[/\bGCNs?\b|graph convolutional networks?/i,/\bGATs?\b|graph attention networks?/i,/\bGraph[- ]?SAGE\b/i])
    const dataset=choose('dataset',datasets,[/\bCora\b/i,/\bCiteSeer\b/i])
    const task=choose('task',tasks,[/\b(?:node|vertex) classification\b/i,/\b(?:link|edge) prediction\b/i])
    const detected=/\b(?:GNNs?|GCNs?|GATs?|Graph[- ]?SAGE|PyTorch Geometric|graph (?:neural|attention|convolutional) networks?|link prediction|node classification)\b/i.test(text)
    if(/\b(?:GATv2|PubMed|ogbn-\w+|neighbor sampling|inductive split|Planetoid split|public split|negative sampling ratio|[3-9][ -]layers?)\b/i.test(text))
      issues.push('The paper may require a different graph protocol')
    function get(k,re,def){
      const values=[...new Set(Array.from(text.matchAll(re),m=>Number(m[1]??m[2])))]
      if(values.length>1)issues.push('Conflicting '+labels[k])
      if(!values.length&&def!==null&&!(k==='heads'&&model!=='GAT'))defaults.push(labels[k])
      return values[0]??def
    }
    const config={model,dataset,task,
      epochs:get('epochs',/\b(\d+)\s+epochs?\b|\bepochs?\s*[:=]\s*(\d+)/gi,80),
      hidden:get('hidden',/\b(\d+)\s+hidden (?:units|features|channels)|\bhidden(?:[ _](?:dimension|dim|width|size|channels))?(?: of)?\s*[:=]?\s*(\d+)/gi,32),
      heads:get('heads',/\b(\d+)\s+(?:attention )?heads?\b|\bheads?\s*[:=]\s*(\d+)/gi,model==='GAT'?4:1),
      dropout:get('dropout',/\bdropout(?: rate)?(?: of)?\s*[:=]?\s*(\d*\.?\d+)/gi,.3),
      lr:get('lr',/\b(?:learning[ _]rate|lr)(?: of)?\s*[:=]?\s*(\d*\.?\d+(?:e[+-]?\d+)?)/gi,.01),
      decay:get('decay',/\bweight[ _]decay(?: of)?\s*[:=]?\s*(\d*\.?\d+(?:e[+-]?\d+)?)/gi,.0005),
      seed:get('seed',/\bseed\s*[:=]?\s*(\d+)/gi,42),
      runs:get('runs',/\b(\d+)\s+(?:random )?(?:runs?|seeds?)\b/gi,3),
      target:null}
    const targets=Array.from(text.matchAll(task===tasks[0]?/\baccuracy(?: of| was)?\s*[:=]?\s*(\d*\.?\d+)\s*(%?)/gi:/\b(?:ROC[- ]?)?AUC(?: of| was)?\s*[:=]?\s*(\d*\.?\d+)\s*(%?)/gi),m=>+m[1]/(m[2]?100:1))
    if(new Set(targets).size>1)issues.push('Conflicting paper scores')
    else config.target=targets[0]??null
    try{validate(config)}catch(e){issues.push(e.message)}
    return {config,detected,issues,defaults}
  }
  function plan(text,args=[]){
    const p=infer(text)
    if(args.some(x=>!['--graph','--cpu','--run'].includes(x)))throw Error('Use --graph with optional --run or --cpu')
    if(p.issues.length)throw Error(p.issues.join('. '))
    return validate(p.config)
  }
  function ok(x){if(!x)throw Error('Inconsistent graph report')}
  function classify(y,p,n){
    const cm=Array.from({length:n},()=>Array(n).fill(0))
    y.forEach((v,i)=>{ok([v,p[i]].every(x=>Number.isInteger(x)&&x>=0&&x<n));cm[v][p[i]]++})
    let correct=0,sum=0,count=0
    cm.forEach((row,i)=>{
      const total=row.reduce((a,b)=>a+b,0)+cm.reduce((a,r)=>a+r[i],0)
      if(total){sum+=2*row[i]/total;count++}
      correct+=row[i]
    })
    return {accuracy:correct/y.length,macroF1:sum/count}
  }
  function rank(y,p,curve=null){
    const order=p.map((x,i)=>i).sort((a,b)=>p[b]-p[a])
    let positives=0,area=0,precision=0
    for(let i=0;i<order.length;){
      let j=i,hits=0
      while(j<order.length&&p[order[j]]===p[order[i]])hits+=y[order[j++]]
      area+=(j-i-hits)*(positives+hits/2)
      positives+=hits
      precision+=hits*positives/j
      if(curve)curve.push([j-positives,positives])
      i=j
    }
    return {auc:area/(positives*(y.length-positives)),ap:precision/positives}
  }
  function plot(root,r,t){
    root.replaceChildren()
    const el=addEl,truth=r.truth,p=t.predictions
    if(r.config.task===tasks[1]){
      const points=[[0,0]],total=truth.length/2
      const {auc}=rank(truth,p,points)
      el(root,'strong','ROC curve · AUC '+auc.toFixed(3))
      const canvas=el(root,'canvas')
      canvas.width=640;canvas.height=390
      canvas.style.cssText='position:static;display:block;width:100%;max-width:500px;opacity:1;height:auto'
      const ctx=canvas.getContext('2d')
      ctx.font='17px sans-serif';ctx.fillStyle='#353756'
      for(let i=0;i<=4;i++){
        ctx.strokeStyle='#d5d6e8';ctx.beginPath()
        ctx.moveTo(76,20+i*75);ctx.lineTo(606,20+i*75)
        ctx.moveTo(76+i*132.5,20);ctx.lineTo(76+i*132.5,320);ctx.stroke()
        ctx.fillText(String(i*25)+'%',22,326-i*75)
        ctx.fillText(String(i*25)+'%',64+i*132.5,349)
      }
      ctx.fillText('False positive rate',259,381)
      ctx.strokeStyle='#898aa5';ctx.setLineDash([6,6]);ctx.beginPath()
      ctx.moveTo(76,320);ctx.lineTo(606,20);ctx.stroke()
      ctx.setLineDash([]);ctx.lineWidth=4;ctx.strokeStyle='#5341c5';ctx.beginPath()
      for(const [x,y] of points)ctx.lineTo(76+530*x/total,320-300*y/total)
      ctx.stroke()
      el(root,'small','Vertical axis · true positive rate. Dashed line · random ranking.')
    }else{
      const names=r.graph.classes
      el(root,'strong','Confusion matrix · actual rows and predicted columns')
      const wrap=el(root,'div')
      wrap.style.overflowX='auto'
      const table=el(wrap,'table'),head=el(table,'tr')
      table.style.cssText='width:100%;font-size:12px;border-spacing:3px'
      el(head,'th','Class')
      names.forEach((v,i)=>{el(head,'th',String(i+1)).title=v})
      names.forEach((v,i)=>{
        const row=el(table,'tr'),freq=names.map(()=>0)
        truth.forEach((y,k)=>{if(y===i)freq[p[k]]++})
        el(row,'th',(i+1)+' '+v.replaceAll('_',' ')).style.textAlign='left'
        const sum=freq.reduce((a,b)=>a+b,0)
        freq.forEach((n,j)=>{
          const cell=el(row,'td',String(n))
          cell.title=v+' → '+names[j]
          cell.style.cssText='text-align:center;padding:5px;background:rgba(96,78,209,'+(.04+.43*n/Math.max(1,sum))+')'
        })
      })
    }
  }
  function check(r){
    const c=validate(r.config),g=r.graph,link=c.task===tasks[1],cor=c.dataset==='Cora'
    const n=cor?2708:3312,m=cor?5278:4536,k=cor?7:6,b=Math.floor(m/10)
    const sizes=link?[2*(m-2*b),2*b,2*b]:[20*k,500,1000]
    const eq=(a,b)=>Number.isFinite(a)&&Math.abs(a-b)<1e-7
    ok(r.schema===21&&g.nodes===n&&g.edges===m&&Array.isArray(g.classes)&&g.classes.length===k&&
       g.splitSeed===2101&&g.splitSHA256===splits[c.dataset][+link]&&g.messageEdges===(link?m-2*b:m)&&
       JSON.stringify(g.sizes)===JSON.stringify(sizes)&&Array.isArray(r.trials)&&r.trials.length===c.runs)
    ok(Array.isArray(r.truth)&&Array.isArray(r.testIds)&&r.truth.length===sizes[2]&&r.testIds.length===sizes[2])
    const ids=new Set(),validId=x=>Number.isInteger(x)&&x>=0&&x<n
    r.testIds.forEach((v,i)=>{
      if(link)ok(Array.isArray(v)&&v.length===2&&v.every(validId)&&v[0]<v[1]&&r.truth[i]===+(i<b))
      else ok(validId(v))
      ids.add(String(v))
    })
    ok(ids.size===sizes[2])
    const key=link?'auc':'accuracy',means={}
    for(const [i,t] of r.trials.entries()){
      ok(t.seed===c.seed+i&&/^[a-f0-9]{64}$/.test(t.sha256)&&Array.isArray(t.validation)&&t.validation.length===c.epochs&&
         t.validation.every(unit)&&t.epoch===1+t.validation.indexOf(Math.max(...t.validation)))
      const p=t.predictions
      ok(Array.isArray(p)&&p.length===sizes[2]&&(!link||p.every(unit)))
      const scores=link?rank(r.truth,p):classify(r.truth,p,k)
      for(const [metric,v] of Object.entries(scores)){
        ok(eq(t.metrics[metric],v))
        means[metric]=(means[metric]||0)+v/c.runs
      }
    }
    for(const [metric,v] of Object.entries(means))ok(eq(r.means[metric],v))
    ok(c.target===null?r.gap===null:eq(r.gap,means[key]-c.target))
    ok(c.runs===1?r.std===null:eq(r.std,Math.sqrt(r.trials.reduce((s,t)=>s+(t.metrics[key]-means[key])**2,0)/(c.runs-1))))
    return means
  }
  function runner(src,c){
    if(!src.includes('JOB = None'))throw Error('Trainer unavailable')
    return src.replace('JOB = None',()=>'JOB = json.loads('+JSON.stringify(JSON.stringify(validate(c)))+')')
  }
  function notebook(src,c){
    const cell=source=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{},cells:[
      {cell_type:'markdown',metadata:{},source:'## ReplicaAI · '+c.model+' on '+c.dataset+'\n'+c.task+' with frozen split 2101. Use Python 3.12 and save the printed ZIP.'},
      cell('%pip install -q torch torch-geometric==2.7.0 scikit-learn safetensors'),
      cell('import tempfile, pathlib, sys, subprocess, shutil\nfolder=pathlib.Path(tempfile.mkdtemp(prefix="replica21-",dir=".")).resolve()\nscript=folder/"graph_runner.py"\nscript.write_text('+JSON.stringify(runner(src,c))+',encoding="utf8")\nsubprocess.run([sys.executable,str(script),"--output",str(folder/"results")],check=True)\nprint(shutil.make_archive(str(folder),"zip",folder))')
    ]}
  }
  function open(text=paper?.all||''){
    const root=panel('Graph learning lab'),el=addEl,p=infer(text)
    el(root,'small','PHASE 21   /   PYTORCH GEOMETRIC','accent')
    el(root,'h3','Citation graphs · two-layer message passing')
    el(root,'p','Compare saved experiments or export a full-batch CPU run. Training downloads verified LINQS data on the machine running the export.')
    const top=toolbar(root)
    action(top,'Choose paper',paperInput)
    action(top,'Compare pilots',compare,'primary')
    if(text){
      for(const issue of p.issues)el(root,'p',issue+'. Review before exporting an exploratory run.','error')
      if(p.defaults.length)el(root,'p','Defaults · '+p.defaults.join(', '))
    }
    const grid=el(root,'div','','fields'),fields={model:pick(grid,'Encoder',models),dataset:pick(grid,'Dataset',datasets),task:pick(grid,'Task',tasks)}
    for(const [k,label] of Object.entries(labels)){
      const x=fields[k]=el(el(grid,'label',label),'input')
      x.type='number';x.step=['lr','dropout','decay','target'].includes(k)?'any':'1'
      x.min=limits[k][0];x.max=limits[k][1]
    }
    function loadSettings(c){
      for(const [k,x] of Object.entries(fields))x.value=c[k]??''
      update()
    }
    function current(){
      return validate(Object.fromEntries(Object.entries(fields).map(([k,x])=>[k,k in limits?k==='target'&&x.value===''?null:x.valueAsNumber:x.value])))
    }
    const hint=el(root,'p','','source')
    function update(){
      fields.heads.disabled=fields.model.value!=='GAT'
      hint.textContent=fields.task.value===tasks[1]?'Undirected edges · 80/10/10 split with equal disjoint negatives. Only training positives pass messages. Dot-product decoder. Select by validation ROC-AUC.':'Transductive classification · 20 labels per class, 500 validation and 1,000 test nodes. Select by validation accuracy.'
    }
    fields.model.onchange=()=>{fields.heads.value=fields.model.value==='GAT'?4:1;update()}
    fields.task.onchange=update;loadSettings(p.config)
    el(root,'small','ReplicaAI split 2101 · compare paper scores only when protocols match. The fixed split is shared across model seeds.')
    const row=toolbar(root),status=el(root,'p')
    status.role='status'
    for(const name of ['CPU notebook','Standalone trainer','Job settings']){
      action(row,name,async()=>{
        try{
          const c=current()
          if(name==='Job settings')saveJSON('graph-job.json',c)
          else{
            const src=await (await fetch('/demo/assets/graph_runner.py')).text()
            if(name==='CPU notebook')saveJSON('ReplicaAI-Graph.ipynb',notebook(src,c))
            else saveCode('graph_runner.py',new Blob([runner(src,c)],{type:'text/plain'}))
          }
          status.textContent='Exported. Run externally and import graph-result.json.'
        }catch(e){status.textContent=e.message}
      },name==='CPU notebook'?'primary':'')
    }
    const file=el(el(root,'label','Import graph-result.json'),'input'),out=el(root,'div')
    file.type='file';file.accept='.json'
    const pct=x=>(x*100).toFixed(2)+'%'
    const names={auc:'ROC-AUC',ap:'Average precision',accuracy:'Accuracy',macroF1:'Macro F1'}
    const metrics=m=>Object.entries(m).map(([k,x])=>names[k]+' '+pct(x)).join(' · ')
    async function compare(){
      const dataset=fields.dataset.value,task=fields.task.value,link=task===tasks[1]
      out.replaceChildren()
      status.textContent='Loading saved reports…'
      try{
        const reports=await Promise.all(models.map(async model=>{
          const res=await fetch('/demo/assets/'+dataset+'-'+model+'-'+(link?'Link':'Node')+'.json')
          if(!res.ok)throw Error('Pilot unavailable')
          const r=await res.json()
          ok(r.config.model===model&&r.config.dataset===dataset&&r.config.task===task)
          check(r)
          return r
        }))
        status.textContent=''
        el(out,'h3',dataset+' · '+task+' · archived CPU runs')
        el(out,'p',reports[0].config.runs+' model seed(s) · '+reports[0].config.epochs+' epochs per seed · fixed split')
        const detail=document.createElement('div')
        for(const r of reports){
          const box=el(out,'div','','source')
          el(box,'strong',r.config.model+' · '+metrics(r.means))
          const bar=el(box,'progress');bar.max=1;bar.value=r.means[link?'auc':'accuracy'];bar.style.width='100%'
          action(toolbar(box),'Inspect '+r.config.model,()=>{display(detail,r,true);detail.scrollIntoView({block:'start'})})
        }
        out.append(detail)
        display(detail,reports.find(r=>r.config.model===fields.model.value)||reports[0],true)
        out.scrollIntoView({block:'start'})
      }catch(e){status.textContent=e.message}
    }
    function display(box,r,archived){
      const m=check(r),c=r.config,g=r.graph,link=c.task===tasks[1]
      box.replaceChildren()
      el(box,'h3',c.model+' · '+c.dataset+' · '+c.task)
      el(box,'p',g.nodes+' nodes · '+g.edges+' undirected edges · '+g.messageEdges+' edges used for message passing')
      if(g.missingEndpoints)el(box,'small',g.missingEndpoints+' citation rows skipped for missing endpoints.')
      el(box,'strong',metrics(m))
      el(box,'p','Across-seed SD · '+(r.std===null?'unavailable for one seed':pct(r.std))+(r.gap===null?'':' · Measured minus paper '+(100*r.gap).toFixed(2)+' percentage points'))
      if(!archived)el(box,'p','Metrics recomputed from supplied predictions. Report origin and split identity remain unverified.')
      for(const t of r.trials)el(box,'p','Seed '+t.seed+' · selected epoch '+t.epoch+' · '+metrics(t.metrics))
      const select=pick(box,'Model seed',r.trials.map(t=>t.seed)),chart=el(box,'div','','source')
      const inspect=el(box,'details')
      el(inspect,'summary',link?'Inspect scores for held-out pairs':'Inspect classification errors')
      const examples=el(inspect,'pre')
      function refresh(){
        const t=r.trials[select.selectedIndex]
        plot(chart,r,t)
        const rows=r.testIds.map((id,i)=>({id,y:r.truth[i],p:t.predictions[i]}))
        examples.textContent=link?'20 largest absolute errors · node pair / label / score\n'+rows.sort((a,b)=>Math.abs(b.p-b.y)-Math.abs(a.p-a.y)).slice(0,20).map(x=>x.id.join(' ↔ ')+' / '+x.y+' / '+x.p.toFixed(4)).join('\n'):
          'First 20 errors · node / true → predicted\n'+rows.filter(x=>x.y!==x.p).slice(0,20).map(x=>x.id+' / '+g.classes[x.y]+' → '+g.classes[x.p]).join('\n')
      }
      select.onchange=refresh;refresh()
      const buttons=toolbar(box)
      action(buttons,'Use these settings',()=>{loadSettings(c);grid.scrollIntoView({block:'start'})})
      action(buttons,'Save graph report',()=>saveJSON('graph-result.json',r))
    }
    file.onchange=async()=>{
      out.replaceChildren()
      try{
        if(!file.files.length||file.files[0].size>1000000)throw Error('Choose a report below 1 MB')
        display(out,JSON.parse(await file.files[0].text()),false)
      }catch(e){el(out,'p',e.message,'error')}
    }
  }
  return {open,validate,plan,infer,rank,classify,check,runner,notebook}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=graph21
