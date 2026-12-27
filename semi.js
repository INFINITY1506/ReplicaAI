// Phase 35. Audit training decisions separately from final checkpoint predictions.
const semi35=(()=>{
  const datasets=['MNIST','Fashion-MNIST'],methods=['FixMatch','Mean Teacher','Pseudo-label','Consistency']
  const seeds=[42,5042,10042],budgets=[1,10,100],cuts=[.5,.7,.8,.9,.95,.99]
  const choices={dataset:datasets,method:['Compare all',...methods,'Supervised'],labels:[1,5,10,20,50,100],
    epochs:[1,4,8,16],threshold:cuts,decay:[.9,.99,.999],weight:[.25,.5,1,2]}
  const base={dataset:'MNIST',method:'Compare all',labels:10,epochs:8,threshold:.95,decay:.99,weight:1,seed:42}
  const assert=(ok,msg='Invalid semi-supervised report')=>{if(!ok)throw Error(msg)}
  const hard=name=>name==='FixMatch'||name==='Pseudo-label'
  const names=c=>['Supervised',...(c.method==='Compare all'?methods:c.method==='Supervised'?[]:[c.method])]
  const active=(method,key)=>method==='Compare all'||(key==='threshold'?hard(method):key==='decay'?method==='Mean Teacher':key!=='weight'||method!=='Supervised')
  const pct=x=>(100*x).toFixed(1)+'%',sum=xs=>xs.reduce((a,b)=>a+b,0)
  function validate(c){
    assert(c&&Object.keys(c).length===8,'Invalid semi-supervised job')
    for(const [k,values] of Object.entries(choices))assert(values.includes(c[k]),'Choose '+k+' from '+values.join(', '))
    assert(Number.isInteger(c.seed)&&c.seed>=0&&c.seed<2147483648,'Choose a nonnegative 31-bit seed')
    return c
  }
  function infer(text){
    const t=text.replace(/\s+/g,' ').replace(/[‐‑–]/g,'-').replace(/\blabelled\b/ig,'labeled')
    const issues=[],defaults=[],c={...base}
    const fix=/\bfix[- ]?match\b/i.test(t),teacher=/\bmean[- ]?teacher\b/i.test(t)
    const pseudo=/\bpseudo[- ]?label(?:s|ing|ling|ed)?\b/i.test(t),reg=/\b(?:consistency regulari[sz]ation|pi[- ]model)\b/i.test(t)
    const detected=fix||teacher||pseudo||reg||/\bsemi[- ]?supervised (?:image |classification |representation )?(?:learning|training|classification)\b/i.test(t)
    if(/\bcompare all\b/i.test(t)||fix&&teacher&&pseudo&&reg)c.method='Compare all'
    else if(fix&&teacher||/\b(?:versus|vs\.?|compare)\b/i.test(t)&&[fix,teacher,pseudo,reg].filter(Boolean).length>1)
      issues.push('Choose one method or compare all four')
    else if(fix)c.method='FixMatch'
    else if(teacher)c.method='Mean Teacher'
    else if(pseudo)c.method='Pseudo-label'
    else if(reg)c.method='Consistency'
    else defaults.push('Compare all')
    const fashion=/\bfashion[-_ ]?mnist\b/ig,plain=/\bmnist\b/i.test(t.replace(fashion,''))
    if(fashion.test(t)){
      c.dataset=datasets[1]
      if(plain)issues.push('Choose one dataset')
    }else if(!plain)defaults.push('MNIST')
    if(/\b(?:imagenet\w*|cifar\w*|svhn|stl[- ]?10|emnist|omniglot|(?:wide)?resnet\w*|vit|mixmatch|remixmatch|flexmatch|uda|randaugment|cutmix|mixup|distribution alignment|adamw|sgd)\b/i.test(t))
      issues.push('Review unsupported details. The runner uses a dense network, Adam and fixed image augmentations on MNIST or Fashion-MNIST')
    const values=(re,convert=x=>x)=>Array.from(t.matchAll(re),m=>convert(Number(m[1].replaceAll(',','')),m))
    function field(k,...groups){
      const xs=[...new Set(groups.flat())]
      if(xs.length>1)issues.push('Choose one '+k+' value')
      if(xs.length){
        if(!active(c.method,k))issues.push(k+' is unused by '+c.method)
        c[k]=xs[0]
      }else if(active(c.method,k))defaults.push(k+' '+c[k])
    }
    field('labels',values(/(-?\d[\d,]*(?:\.\d+)?) (?:labeled (?:images?|samples?|examples?|points?)|labels?)( per class|\/class| each class)?\b/gi,(x,m)=>m[2]?x:x/10),
      values(/(-?\d+) (?:examples?|images?|samples?) per class\b/gi),
      values(/\blabels? per class\s*[:=]?\s*(-?\d+)/gi))
    field('epochs',values(/(-?\d+(?:\.\d+)?) (?:training )?epochs?\b/gi),values(/\bepochs?\s*[:=]\s*(-?\d+)/gi))
    field('threshold',values(/(?:\bthreshold|τ|confidence(?: of)?)\s*(?:of|=|:|>=|≥)?\s*(-?\d*\.?\d+)\s*(%)?/gi,(n,m)=>m[2]?n/100:n),
      values(/(\d+(?:\.\d+)?)% confidence\b/gi,x=>x/100))
    field('decay',values(/\b(?:ema(?: decay| coefficient)?|teacher decay|momentum)\s*(?:of|=|:)?\s*(-?\d*\.?\d+)/gi))
    field('weight',values(/(?:\b(?:unlabeled|consistency|unsupervised)(?: loss)? weight|λ(?:_u)?)\s*(?:of|=|:)?\s*(-?\d*\.?\d+)/gi))
    field('seed',values(/\bseed\s*[:=]?\s*(-?\d+(?:\.\d+)?)/gi))
    if(/\d+% (?:of (?:the )?data )?labeled|\b(?:few|one|five|ten) (?:labeled|labels)|\b\d+ (?:and|or) \d+ (?:labeled|labels)/i.test(t))
      issues.push('Give one numeric label budget for the ten classes')
    if(values(/(\d[\d,]*) unlabel(?:l)?ed (?:images|samples|examples)\b/gi).some(x=>x!==4096)||/\b(?:learning rate|batch size|lr)\s*(?:of|=|:)?\s*[.0-9]/i.test(t))
      issues.push('Review the fixed pool, batch sizes and learning rate')
    try{validate(c)}catch(e){issues.push(e.message)}
    return {detected,config:c,defaults,issues}
  }
  function plan(text,args=[]){
    assert(args.every(x=>['--semi','--run','--cpu'].includes(x)),'Use --semi, --run or --cpu')
    const info=infer(text)
    assert(info.detected,'Supply a semi-supervised method')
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
  const weights=run=>decode(run.weights,[128*196,128,128*10,10])
  function predict(image,[w,b,v,a]){
    const z=affine(affine(Float64Array.from(image,x=>x/255),w,b,true),v,a)
    const top=Math.max(...z)
    return {label:z.indexOf(top),confidence:1/sum(z.map(x=>Math.exp(x-top)))}
  }
  function gallery(r){
    return r.images.map(s=>{
      const pixels=bytes(s,100*196)
      return Array.from({length:100},(_,i)=>pixels.slice(i*196,(i+1)*196))
    })
  }
  function check(r,verify=false){
    const c=validate(r.config),all=names(c)
    const count=(x,max)=>Number.isInteger(x)&&x>=0&&x<=max
    const arr=(x,n)=>Array.isArray(x)&&x.length===n
    const labels=x=>arr(x,100)&&x.every(i=>count(i,9))
    assert(r.schema===35&&Object.keys(r.runs).length===all.length&&arr(r.images,3)&&labels(r.truth))
    const images=gallery(r)
    for(const name of all){
      const run=r.runs[name],w=weights(run)
      assert(arr(run.history,c.epochs)&&arr(run.predictions,3)&&run.predictions.every(labels))
      if(verify)images.forEach((batch,j)=>assert(batch.every((im,i)=>predict(im,w).label===run.predictions[j][i]),'Gallery prediction mismatch'))
      run.history.forEach((h,j)=>{
        assert(h.epoch===j+1&&count(h.correct,1000)&&[h.supervised,h.unsupervised].every(x=>Number.isFinite(x)&&x>=0))
        assert(arr(h.cuts,hard(name)?cuts.length:0))
        let prev=4096,good=4096,bad=4096
        for(const pair of h.cuts){
          assert(arr(pair,2))
          const [used,right]=pair
          assert(count(used,prev)&&count(right,Math.min(used,good))&&used-right<=bad,'Inconsistent threshold counts')
          prev=used;good=right;bad=used-right
        }
      })
      assert(arr(run.confusion,10)&&run.confusion.every(row=>arr(row,10)&&row.every(x=>count(x,100))&&sum(row)===100))
      assert(sum(run.confusion.map((row,i)=>row[i]))===run.history.at(-1).correct,'Incorrect test accuracy')
    }
    return r
  }
  function runner(src,c){
    assert(src.includes('JOB = None'),'Missing semi-supervised template')
    return src.replace('JOB = None',()=>'JOB = json.loads('+JSON.stringify(JSON.stringify(validate(c)))+')')
  }
  function notebook(src,c,deps){
    const cell=source=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{},cells:[
      {cell_type:'markdown',metadata:{},source:'## ReplicaAI · '+c.method+' · '+c.dataset+'\nUse Python 3.12 on CPU. Compare limited-label training with matched supervised updates.'},
      cell('%pip install -q torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu\n%pip install -q '+deps.trim().split(/\s+/).map(x=>"'"+x+"'").join(' ')),
      cell('import pathlib, tempfile, subprocess, sys, shutil, json\nfolder=pathlib.Path(tempfile.mkdtemp(dir=".",prefix="replica35-")).resolve()\nscript=folder/"semi_runner.py"\nscript.write_text('+JSON.stringify(runner(src,c))+',encoding="utf8")\nsubprocess.run([sys.executable,str(script),"--output",str(folder/"results")],check=True)\nreport=json.loads((folder/"results"/"semi-result.json").read_bytes())\nfor name, row in report["runs"].items(): print(name, row["history"][-1]["correct"]/1000)\nprint(shutil.make_archive(str(folder),"zip",folder))')
    ]}
  }
  function viewer(root,r,state){
    root.replaceChildren()
    const c=r.config,all=names(c),images=gallery(r)
    const classes=c.dataset==='MNIST'?Array.from({length:10},(_,i)=>String(i)):
      ['T-shirt','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Boot']
    addEl(root,'h3',c.dataset+' · '+c.labels*10+' labeled images · seed '+c.seed)
    addEl(root,'p','Each method uses the same labeled examples and 64 updates per epoch. Semi-supervised methods also see 4,096 unlabeled images. Accuracy uses 1,000 separate test images.')
    const fields=addEl(root,'div','','seFields')
    const method=pick(fields,'Inspect method',[...all.slice(1),'Supervised'])
    if(all.includes(state.method))method.value=state.method
    const epoch=pick(fields,'Inspect epoch',Array.from({length:c.epochs},(_,i)=>i+1))
    epoch.value=Math.min(c.epochs,state.epoch)
    const threshold=pick(fields,'Audit threshold',cuts)
    threshold.value=state.threshold??c.threshold
    const summary=addEl(root,'div','','seBoard'),compare=addEl(root,'div','','seTable')
    const detail=addEl(root,'p'),audit=addEl(root,'div','','sePanel')
    const notes=addEl(root,'details')
    addEl(notes,'summary','Training losses and error counts')
    const loss=addEl(notes,'p'),errors=addEl(notes,'div','','seTable')
    const examples=addEl(root,'div','','sePanel')
    addEl(examples,'h3','Compare three views')
    addEl(examples,'p','Run the final checkpoint in this tab on 100 images from the unlabeled pool. These fresh predictions are separate from the training decisions above. The hidden labels are available only for the benchmark audit.')
    const picks=toolbar(examples)
    const sample=pick(picks,'Pool image',Array.from({length:100},(_,i)=>i+1))
    const wrong=action(picks,'Find a mistake',()=>find(false)),unstable=action(picks,'Find disagreement',()=>find(true))
    const title=addEl(examples,'strong'),frames=addEl(examples,'div','','seFrames')
    function find(disagree){
      const preds=r.runs[method.value].predictions
      for(let k=1;k<=100;k++){
        const j=(sample.selectedIndex+k)%100
        if(preds.some(row=>row[j]!== (disagree?preds[0][j]:r.truth[j]))){
          sample.selectedIndex=j;inspect();return
        }
      }
    }
    function inspect(){
      const run=r.runs[method.value],w=weights(run),i=sample.selectedIndex
      title.textContent='True class · '+classes[r.truth[i]]+'   /   '+method.value+' · epoch '+c.epochs
      frames.replaceChildren()
      images.forEach((batch,j)=>{
        const box=addEl(frames,'div'),x=batch[i],p=predict(x,w)
        addEl(box,'small',['Original','Weak','Strong'][j])
        const canvas=addEl(box,'canvas')
        canvas.width=canvas.height=14
        canvas.setAttribute('aria-label',['Original','Weak','Strong'][j]+' image of '+classes[r.truth[i]])
        const ctx=canvas.getContext('2d'),im=ctx.createImageData(14,14)
        x.forEach((v,k)=>im.data.set([v,v,v,255],k*4));ctx.putImageData(im,0,0)
        addEl(box,'strong',classes[p.label])
        addEl(box,'small',pct(p.confidence)+' · '+(p.label===r.truth[i]?'correct':'wrong'))
      })
      wrong.disabled=run.predictions.every(row=>row.every((x,j)=>x===r.truth[j]))
      unstable.disabled=run.predictions.every(row=>row.every((x,j)=>x===run.predictions[0][j]))
    }
    function row(t,items,header=false,selected=false){
      const tr=addEl(t,'tr','',selected?'seActive':'')
      for(const text of items)addEl(tr,header?'th':'td',String(text))
    }
    function draw(){
      const name=method.value,run=r.runs[name],j=epoch.selectedIndex,h=run.history[j]
      const baseline=r.runs.Supervised.history[j].correct
      const delta=n=>((n-baseline)>0?'+':'')+((n-baseline)/10).toFixed(1)+' pp'
      threshold.disabled=!hard(name)
      summary.replaceChildren();compare.replaceChildren();audit.replaceChildren();errors.replaceChildren()
      for(const [label,value] of [['Test accuracy',pct(h.correct/1000)],['vs supervised',delta(h.correct)],['Labels per class',c.labels]]){
        const box=addEl(summary,'div');addEl(box,'small',label);addEl(box,'strong',String(value))
      }
      const table=addEl(compare,'table')
      row(table,['Method','Accuracy','Gain','By epoch'],true)
      for(const m of all){
        const rec=r.runs[m].history,score=rec[j].correct
        row(table,[m,pct(score/1000),delta(score),''],false,m===name)
        const bars=addEl(table.lastChild.lastChild,'div','','seBars')
        for(const v of rec){
          const bar=addEl(bars,'span','',v.epoch===j+1?'seHere':'')
          bar.style.height=pct(v.correct/1000)
          bar.title='Epoch '+v.epoch+' · '+pct(v.correct/1000)
        }
      }
      detail.textContent={
        Supervised:'The baseline uses only labeled examples with weak augmentation.',
        FixMatch:'Confident weak-view predictions teach strongly augmented versions of the same images.',
        'Pseudo-label':'Confident predictions on clean images teach weakly augmented copies.',
        'Mean Teacher':'An exponential moving average of the student supplies soft targets on a different weak view. Teacher decay is '+c.decay+'. Scores use the teacher.',
        Consistency:'Both weak views receive gradients that encourage their class probabilities to agree.'
      }[name]
      if(hard(name)){
        const [used,right]=h.cuts[threshold.selectedIndex],t=+threshold.value
        addEl(audit,'h3','Confidence audit · epoch '+h.epoch)
        addEl(audit,'strong',used.toLocaleString('en-US')+' accepted · '+(used-right).toLocaleString('en-US')+' wrong')
        const strip=addEl(audit,'div','','seStrip')
        for(const n of [right,used-right,4096-used])addEl(strip,'span').style.width=100*n/4096+'%'
        addEl(audit,'small','Correct '+right+'   /   Wrong '+(used-right)+'   /   Rejected '+(4096-used))
        addEl(audit,'p','Coverage '+pct(used/4096)+' · Precision '+(used?pct(right/used):'unavailable')+'. '+
          (c.threshold===t?'Training used this threshold.':'Training used '+pct(c.threshold)+'. This preview recounts the same predictions at '+pct(t)+' without changing the model.'))
        action(toolbar(audit),'Restore training threshold',()=>{threshold.value=c.threshold;draw()}).disabled=c.threshold===t
      }else addEl(audit,'p',name==='Supervised'?'No unlabeled updates.':'All 4,096 examples contribute to consistency. Soft targets use no confidence cutoff.')
      loss.textContent='Epoch '+h.epoch+' · supervised loss '+h.supervised.toFixed(4)+' · unlabeled loss '+h.unsupervised.toFixed(4)+' before weighting. Final checkpoint errors by class follow.'
      const t=addEl(errors,'table')
      row(t,['True class','Correct / 100','Common error','Count'],true)
      run.confusion.forEach((xs,i)=>{
        const other=xs.map((x,k)=>k===i?-1:x),v=Math.max(...other)
        row(t,[classes[i],xs[i],v?classes[other.indexOf(v)]:'—',v])
      })
      state.method=name;state.epoch=h.epoch;state.threshold=+threshold.value
      inspect()
    }
    sample.onchange=inspect
    method.onchange=epoch.onchange=threshold.onchange=draw
    draw()
    action(toolbar(root),'Save semi-supervised report',()=>saveJSON('semi-result.json',r))
  }
  async function asset(name){
    const response=await fetch('/demo/assets/'+name)
    assert(response.ok,'Could not load '+name)
    return response
  }
  function open(text=paper?.all||''){
    const root=panel('Semi-supervised learning lab'),info=infer(text),c=info.detected&&!info.issues.length?info.config:base
    addEl(root,'style',[
      '.seFields,.seBoard,.seFrames{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}.seFields select{max-width:100%}.seBoard{background:#151e39;border-radius:16px;color:#e3e9fe;padding:15px}.seBoard strong{display:block;color:#77ecd3;font-size:21px;margin-top:4px;font-variant-numeric:tabular-nums}',
      '.seTable{overflow:auto;margin:12px 0}.seTable table{width:100%;font-size:14px;text-align:right;font-variant-numeric:tabular-nums}.seTable td,.seTable th{padding:7px 5px;border-bottom:1px solid #e3e5f3}.seTable tr>:first-child{text-align:left}.seActive{background:#edeaff;color:#463693;font-weight:600}.seBars{height:30px;display:flex;justify-content:end;gap:2px;align-items:end;min-width:65px}.seBars span{background:#a3afe2;width:9px;border-radius:2px}.seBars .seHere{background:#5143c9}',
      '.sePanel{background:#f3f5fc;border-radius:16px;margin:14px 0;padding:6px 16px 14px}.seStrip{display:flex;overflow:hidden;border-radius:8px;height:14px;margin:12px 0;background:#d6dced}.seStrip span:first-child{background:#157f74}.seStrip span:nth-child(2){background:#c7513c}.seFrames{margin:10px 0;text-align:center}.seFrames>div{background:white;padding:9px 3px;border-radius:10px;overflow-wrap:anywhere}.seFrames strong{display:block}.seFrames canvas{display:block;width:86px;max-width:88%;margin:8px auto;border-radius:9px}',
      '@media(max-width:570px){.seFields{grid-template-columns:repeat(2,minmax(0,1fr))}.seBoard,.sePanel{padding:9px}.seBoard strong{font-size:15px}.seBoard small,.seFrames small{font-size:11px}.seTable td,.seTable th{padding:6px 2px;font-size:11px}.seBars{min-width:48px;gap:1px}.seFrames{gap:4px}}'
    ].join(''))
    addEl(root,'p','Compare limited-label experiments, audit pseudo-labels and run saved classifiers in your browser. Export a new CPU training job below.')
    action(toolbar(root),'Go to training settings',()=>heading.scrollIntoView())
    const fields=addEl(root,'div','','seFields'),dataset=pick(fields,'Recorded dataset',datasets),budget=pick(fields,'Recorded labels per class',budgets),seed=pick(fields,'Recorded seed',seeds)
    dataset.value=c.dataset;budget.value=budgets.includes(c.labels)?c.labels:10
    if(seeds.includes(c.seed))seed.value=c.seed
    const view=addEl(root,'div'),selectionState={method:c.method,epoch:base.epochs}
    let ticket=0
    async function load(){
      const id=++ticket,expected={...base,dataset:dataset.value,labels:+budget.value,seed:+seed.value}
      view.textContent='Checking checkpoints and confidence counts…'
      try{
        const r=check(await (await asset('semi-'+expected.dataset+'-'+expected.labels+'-'+expected.seed+'.json')).json())
        if(id!==ticket)return
        assert(Object.keys(base).every(k=>expected[k]===r.config[k]))
        viewer(view,r,selectionState)
      }catch(e){if(id===ticket)view.textContent=e.message}
    }
    dataset.onchange=budget.onchange=seed.onchange=load
    load()
    const details=addEl(root,'details')
    addEl(details,'summary','Inspect a local report')
    const upload=addEl(addEl(details,'label','Choose semi-result.json'),'input')
    upload.type='file';upload.accept='.json'
    const msg=addEl(details,'p')
    upload.onchange=async()=>{
      const file=upload.files[0]
      if(!file)return
      const id=++ticket
      try{
        assert(file.size<=1500000,'Choose a JSON file up to 1.5 MB')
        const r=check(JSON.parse(await file.text()),true)
        if(id!==ticket)return
        viewer(view,r,{method:c.method,epoch:r.config.epochs})
        view.prepend(Object.assign(document.createElement('h3'),{textContent:'Imported report · provenance unverified'}))
        msg.textContent='Checked test counts and gallery predictions. Use Python replay to retrain and verify all epochs.'
        view.scrollIntoView()
      }catch(e){if(id===ticket)msg.textContent=e.message}
    }
    action(toolbar(details),'Restore recorded runs',()=>{msg.textContent='';load()})
    const heading=addEl(root,'h3','Prepare a semi-supervised run')
    addEl(root,'p','Train with Python 3.12 on CPU. These settings are independent of the recorded comparison. Each job includes a supervised baseline.')
    const protocol=addEl(root,'details')
    addEl(protocol,'summary','Training protocol')
    addEl(protocol,'p','Each epoch pairs 64 supervised updates with one pass over the unlabeled pool. Sample 32 labeled images with replacement per step. The other methods add 64 unlabeled images. The network has one hidden layer of 128 units and uses Adam at 0.003. The confidence cutoff applies only to FixMatch and pseudo-labeling.')
    if(info.detected){
      if(info.issues.length)addEl(root,'p',info.issues.join('. ')+'. The settings below use a separate public example.','error')
      else if(info.defaults.length)addEl(root,'p','Defaults · '+info.defaults.join(' / '))
    }
    const options=addEl(root,'div','','seFields'),controls={}
    for(const [key,title] of Object.entries({dataset:'Dataset',method:'Method',labels:'Labels per class',epochs:'Training epochs',threshold:'Training threshold',decay:'Teacher decay',weight:'Unlabeled weight'})){
      controls[key]=pick(options,title,choices[key])
      controls[key].value=c[key]
    }
    const input=addEl(addEl(options,'label','Run seed'),'input')
    input.type='number';input.min=0;input.max=2147483647;input.value=c.seed
    function job(){
      const cfg={seed:input.valueAsNumber}
      for(const [key,el] of Object.entries(controls))cfg[key]=typeof base[key]==='number'?+el.value:el.value
      return validate(cfg)
    }
    const hint=addEl(root,'p')
    function sync(){
      try{
        const cfg=job()
        for(const [key,el] of Object.entries(controls))el.disabled=!active(cfg.method,key)
        hint.textContent=cfg.labels*10+' labeled images · '+64*cfg.epochs+' updates per method · '+names(cfg).length+' models · 1,000 test images.'
      }catch(e){hint.textContent=e.message}
    }
    for(const el of Object.values(controls))el.onchange=sync
    input.oninput=sync
    sync()
    const actions=toolbar(root),status=addEl(root,'p')
    for(const type of ['Job','Python','Notebook','Dependencies'])action(actions,'Export '+type,async()=>{
      try{
        const cfg=job()
        if(type==='Job')saveJSON('semi-job.json',cfg)
        else if(type==='Dependencies')saveCode('requirements-semi.txt',await (await asset('requirements-semi.txt')).blob())
        else{
          const src=await (await asset('semi_runner.py')).text()
          if(type==='Python')saveCode('semi_runner.py',new Blob([runner(src,cfg)],{type:'text/plain'}))
          else saveJSON('semi.ipynb',notebook(src,cfg,await (await asset('requirements-semi.txt')).text()))
        }
        status.textContent='Exported '+type+' · '+cfg.method+' on '+cfg.dataset
      }catch(e){status.textContent=e.message}
    })
  }
  return {open,infer,plan,validate,check,runner,notebook,gallery,predict,weights}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=semi35
