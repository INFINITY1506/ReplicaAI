// Phase 33. Identical public episodes for the trained methods and their controls.
const meta33=(()=>{
  const methods=['MAML','Reptile','ProtoNet'],datasets=['MNIST','Fashion-MNIST'],seeds=[42,5042,10042]
  const choices={source:datasets,method:['Compare all',...methods],ways:[2,3,5],shots:[1,5],
    updates:[20,100,400,1000],steps:[1,3,5],episodes:[20,100,200]}
  const base={source:'MNIST',method:'Compare all',ways:5,shots:5,updates:400,steps:3,episodes:100,seed:42}
  const assert=(ok,msg='Invalid few-shot report')=>{if(!ok)throw Error(msg)}
  const sum=xs=>xs.reduce((a,b)=>a+b,0),pct=x=>(100*x).toFixed(2)+'%'
  const diff=x=>(x>0?'+':'')+(x*100).toFixed(2)+' pp'
  const proto=name=>name.endsWith('ProtoNet')
  function validate(c){
    assert(c&&Object.keys(c).length===8,'Invalid meta-learning job')
    for(const [k,values] of Object.entries(choices))assert(values.includes(c[k]),'Choose '+k+' from '+values.join(', '))
    assert(Number.isInteger(c.seed)&&c.seed>=0&&c.seed<2147483648,'Choose a nonnegative 31-bit seed')
    return c
  }
  function infer(text){
    const t=text.replace(/\s+/g,' ').replace(/[‐‑–]/g,'-'),issues=[],defaults=[],c={...base}
    const hits=[/\b(?:maml|model[- ]agnostic meta[- ]?learning)\b/i,/\breptile\b/i,/\b(?:proto[- ]?nets?|prototypical (?:neural )?networks?)\b/i].map(r=>r.test(t))
    const selected=methods.filter((_,i)=>hits[i])
    const detected=selected.length>0||/\b(?:meta[- ]?learning|few[- ]shot (?:image )?(?:classification|learning)|fo[- ]?maml)\b/i.test(t)
    if(selected.length===1)c.method=selected[0]
    else if(selected.length===2)issues.push('Choose one method or compare all three')
    else if(!selected.length)defaults.push('Compare all')
    const norm=t.replace(/\bfashion[-_ ]?mnist\b/ig,'DomainF').replace(/\bmnist\b/ig,'DomainM')
    const a=/\bDomainM\b/.test(norm),b=/\bDomainF\b/.test(norm)
    if(a&&b){
      const sources=[...norm.matchAll(/\b(?:from|(?:meta[- ])?train(?:ing|ed)? (?:on|with)|source(?: domain)?\s*[:=]?)\s*(DomainF|DomainM)\b/gi),
        ...norm.matchAll(/\b(DomainF|DomainM)\s*(?:to|->|→)\s*(?:DomainF|DomainM)\b/gi)]
      if(new Set(sources.map(x=>x[1])).size!==1||/\b(?:both directions|vice versa)\b|Domain[FM] (?:and|\+) Domain[FM]/i.test(norm))issues.push('Specify one training domain')
      else c.source=sources[0][1]==='DomainF'?datasets[1]:datasets[0]
    }else if(b)c.source=datasets[1]
    else if(!a)defaults.push('MNIST')
    if(/\b(?:mini[- ]?imagenet|tiered[- ]?imagenet|imagenet|omniglot|cifar\w*|emnist|svhn|cub|quickdraw|meta[- ]?dataset|matching networks?|fo[- ]?maml|first[- ]order maml|meta[- ]sgd|zero[- ]shot|resnet\w*|conv[- ]?4|regression|transductive)\b/i.test(t))
      issues.push('Review unsupported details. This experiment uses a dense image network on MNIST and Fashion-MNIST')
    const numeric=t.replace(/\b(one|two|three|four|five|ten)(?=[- ](?:shot|way|step))/ig,s=>({one:1,two:2,three:3,four:4,five:5,ten:10})[s.toLowerCase()])
    function read(k,re,defaultOn=true){
      const xs=[...new Set(Array.from(numeric.matchAll(re),m=>Number(m[1].replaceAll(',',''))))]
      if(xs.length>1)issues.push('Choose one '+k+' value')
      if(xs.length)c[k]=xs[0]
      else if(defaultOn)defaults.push(k+' '+c[k])
    }
    read('ways',/(-?\d+(?:\.\d+)?)[- ]ways?\b/gi)
    read('shots',/(-?\d+(?:\.\d+)?)[- ](?:shots?|(?:support |labeled )?(?:examples|images) per class)\b/gi)
    read('updates',/(-?\d[\d,]*(?:\.\d+)?) (?:meta[- ](?:training )?|outer[- ])?(?:updates?|iterations?)\b/gi)
    read('steps',/(-?\d+(?:\.\d+)?)[- ](?:(?:inner(?:[- ]loop)?|adaptation|gradient) )*steps?\b/gi,c.method!=='ProtoNet')
    read('episodes',/(-?\d[\d,]*(?:\.\d+)?) (?:(?:test|evaluation|eval|held[- ]out) )?episodes?\b/gi)
    read('seed',/\bseed\s*[:=]?\s*(-?\d+(?:\.\d+)?)/gi)
    if(/\b\d[\d,]* (?:meta[- ])?training (?:episodes?|tasks?)\b/i.test(t))issues.push('Specify outer updates. Each update uses four training tasks')
    if(/\b\d+\s*(?:,|and|or|\/)\s*\d+[- ](?:shot|way)/i.test(numeric))issues.push('Choose a single way and shot count')
    if(/\b(?:inner|outer)(?:[- ]loop)? (?:learning rate|lr)\b|\b(?:learning rate|lr)\s*[:=]?\s*[.0-9]/i.test(t))issues.push('Review fixed learning rates in the training protocol')
    if(/\b\d+ (?:query (?:images|examples|samples)|queries)\b/i.test(t.replace(/\b10 (?:query (?:images|examples|samples)|queries) per class/ig,'')))issues.push('The evaluation uses ten queries per class')
    try{validate(c)}catch(e){issues.push(e.message)}
    return {detected,config:c,defaults,issues}
  }
  function plan(text,args=[]){
    assert(args.every(x=>['--meta','--run','--cpu'].includes(x)),'Use --meta, --run or --cpu')
    const r=infer(text)
    assert(r.detected,'Supply a meta-learning method')
    assert(!r.issues.length,r.issues.join('. '))
    return validate(r.config)
  }
  const bytes=s=>Uint8Array.from(atob(s),x=>x.charCodeAt(0))
  function params(arr){return arr.map(x=>new Float32Array(bytes(x).buffer))}
  function check(r){
    const c=validate(r.config),n=c.ways,q=n*10
    const names=c.method==='Compare all'?[...methods,'Random SGD','Random ProtoNet']:[c.method,proto(c.method)?'Random ProtoNet':'Random SGD']
    const same=obj=>Object.keys(obj).length===names.length&&names.every(x=>Object.hasOwn(obj,x))
    assert(r.schema===33&&same(r.weights)&&Array.isArray(r.domains)&&r.domains.length===2)
    for(const name of names){
      const sizes=proto(name)?[196*48,48]:[196*48,48,48*n,n]
      assert(r.weights[name].length===sizes.length)
      params(r.weights[name]).forEach((p,i)=>assert(p.length===sizes[i]&&p.every(x=>Number.isFinite(x)&&Math.abs(x)<1000),'Invalid checkpoint'))
    }
    r.domains.forEach((d,i)=>{
      assert(d.dataset===datasets[i]&&same(d.runs))
      assert(d.classes.length===n&&new Set(d.classes).size===n&&d.classes.every(x=>Number.isInteger(x)&&x>=5&&x<10))
      assert(bytes(d.support).length===n*c.shots*196&&bytes(d.query).length===q*196)
      for(const name of names){
        const rows=d.runs[name]
        assert(rows.length===(proto(name)?1:6))
        rows.forEach((v,j)=>{
          assert(v.step===(proto(name)?null:j)&&v.hits.length===c.episodes&&v.hits.every(x=>Number.isInteger(x)&&x>=0&&x<=q))
          assert(v.accuracy===sum(v.hits)/(c.episodes*q),'Incorrect accuracy')
          assert(v.first.length===q&&v.first.every(x=>Number.isInteger(x)&&x>=0&&x<n))
          assert(v.hits[0]===v.first.filter((x,k)=>x===Math.floor(k/10)).length,'Episode score mismatch')
        })
      }
    })
    return r
  }

  // Repeat adaptation locally on the first held-out task. Only support examples enter SGD.
  function adapt(r,d,name,steps,shots=r.config.shots){
    const {ways:n,shots:k}=r.config
    assert(Number.isInteger(steps)&&steps>=0&&steps<=5&&[1,k].includes(shots))
    const [a,b,w,v]=params(r.weights[name])
    const support=bytes(d.support),query=bytes(d.query)
    function encode(x,t){
      const h=Float64Array.from(b)
      for(let i=0;i<196;i++){
        const value=x[t*196+i]/255
        if(value)for(let j=0;j<48;j++)h[j]+=value*a[i*48+j]
      }
      return h.map(Math.tanh)
    }
    function scores(h){
      const s=Float64Array.from(v)
      for(let j=0;j<48;j++)for(let l=0;l<n;l++)s[l]+=h[j]*w[j*n+l]
      return s
    }
    const centers=Array.from({length:n},()=>new Float64Array(48))
    for(let step=0;step<(proto(name)?1:steps);step++){
      const grad=[a,b,w,v].map(x=>new Float64Array(x?.length||0))
      for(let l=0;l<n;l++)for(let u=0;u<shots;u++){
        const t=l*k+u,h=encode(support,t)
        if(proto(name)){
          for(let j=0;j<48;j++)centers[l][j]+=h[j]/shots
          continue
        }
        const z=scores(h),max=Math.max(...z),e=z.map(x=>Math.exp(x-max)),total=sum(e)
        const dz=e.map((x,i)=>x/total-(i===l?1:0))
        for(let i=0;i<n;i++)grad[3][i]+=dz[i]
        for(let j=0;j<48;j++){
          let g=0
          for(let i=0;i<n;i++){
            g+=w[j*n+i]*dz[i]
            grad[2][j*n+i]+=h[j]*dz[i]
          }
          g*=1-h[j]*h[j]
          grad[1][j]+=g
          for(let i=0;i<196;i++)grad[0][i*48+j]+=g*support[t*196+i]/255
        }
      }
      if(!proto(name))for(const [i,p] of [a,b,w,v].entries())
        for(let j=0;j<p.length;j++)p[j]-=.3*grad[i][j]/(n*shots)
    }
    return Array.from({length:10*n},(_,t)=>{
      const h=encode(query,t)
      const s=proto(name)?centers.map(c=>-sum(h.map((x,j)=>(x-c[j])**2))):scores(h)
      return s.indexOf(Math.max(...s))
    })
  }
  function runner(src,c){
    assert(src.includes('JOB = None'),'Missing meta template')
    return src.replace('JOB = None',()=>'JOB = json.loads('+JSON.stringify(JSON.stringify(validate(c)))+')')
  }
  function notebook(src,c,deps){
    const cell=source=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{},cells:[
      {cell_type:'markdown',metadata:{},source:'## ReplicaAI · '+c.method+' · '+c.source+'\nUse Python 3.12 on CPU. Evaluation uses new classes in both domains.'},
      cell('%pip install -q torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu\n%pip install -q '+deps.trim().split(/\s+/).map(x=>"'"+x+"'").join(' ')),
      cell('import pathlib, tempfile, subprocess, sys, shutil, json\nfolder=pathlib.Path(tempfile.mkdtemp(dir=".",prefix="replica33-")).resolve()\nscript=folder/"meta_runner.py"\nscript.write_text('+JSON.stringify(runner(src,c))+',encoding="utf8")\nsubprocess.run([sys.executable,str(script),"--output",str(folder/"results")],check=True)\nreport=json.loads((folder/"results"/"meta-result.json").read_bytes())\nfor d in report["domains"]:\n    for name, rows in d["runs"].items(): print(d["dataset"],name,rows[-1]["accuracy"])\nprint(shutil.make_archive(str(folder),"zip",folder))')
    ]}
  }
  function viewer(root,r,preferred){
    root.replaceChildren()
    const c=r.config,source=r.domains.find(d=>d.dataset===c.source),target=r.domains.find(d=>d!==source)
    const names=['MAML','Reptile','ProtoNet','Random SGD','Random ProtoNet'].filter(x=>r.weights[x])
    addEl(root,'h3',c.source+' · '+c.ways+'-way '+c.shots+'-shot · seed '+c.seed)
    addEl(root,'p',c.updates+' outer updates × 4 tasks. Each score covers '+c.episodes+' held-out episodes with 10 queries per class. Chance is '+pct(1/c.ways)+'.')
    const fields=addEl(root,'div','','msGrid')
    const method=pick(fields,'Inspect method',names),domain=pick(fields,'Test domain',[target.dataset,source.dataset])
    if(names.includes(preferred))method.value=preferred
    const steps=pick(fields,'Adaptation steps',[0,1,2,3,4,5])
    steps.value=c.steps
    const chart=addEl(root,'div','','msChart'),summary=addEl(root,'p'),table=addEl(root,'div','','msScroll')
    addEl(root,'small','The shaded row is the selected model. ProtoNet forms class means once, with no gradient steps. The two random controls use the same starting weights without meta-training.')
    const lab=addEl(root,'div','','msLab')
    addEl(lab,'h3','Try the first episode')
    const caption=addEl(lab,'p')
    const control=toolbar(lab),reduce=action(control,'Use one example per class',()=>{
      k=k===1?c.shots:1;draw()
    })
    reduce.hidden=c.shots===1
    const supportBox=addEl(lab,'div','','msSupport')
    const result=addEl(lab,'div','','msResult')
    const controls=toolbar(lab)
    let k=c.shots,index=0,pred=[],d,labels,queries
    const advance=()=>{index=(index+11)%pred.length;reveal()}
    action(controls,'Next query',advance)
    const error=action(controls,'Find a mistake',()=>{
      for(let t=0;t<pred.length;t++){
        index=(index+1)%pred.length
        if(pred[index]!==Math.floor(index/10))break
      }
      reveal()
    })
    const picture=(parent,pixels,t,title)=>{
      const canvas=addEl(parent,'canvas')
      canvas.setAttribute('aria-label',title)
      canvas.width=canvas.height=14
      const ctx=canvas.getContext('2d'),im=ctx.createImageData(14,14)
      for(let i=0;i<196;i++){
        const v=pixels[t*196+i]
        im.data.set([v,v,v,255],i*4)
      }
      ctx.putImageData(im,0,0)
    }
    function reveal(){
      result.replaceChildren()
      const correct=Math.floor(index/10),guess=pred[index]
      picture(result,queries,index,'Query image of '+labels[correct])
      const text=addEl(result,'div')
      addEl(text,'small','Query '+(index+1)+' of '+pred.length+' · '+(correct===guess?'Correct':'Missed'))
      addEl(text,'strong',method.value+' predicted '+labels[guess])
      addEl(text,'span','True label · '+labels[correct])
    }
    function draw(){
      const name=method.value,i=+steps.value,isProto=proto(name)
      const row=(domain,m)=>domain.runs[m][proto(m)?0:i]
      d=domain.value===source.dataset?source:target
      const ref=isProto?'Random ProtoNet':'Random SGD',score=row(d,name).accuracy
      summary.textContent=name+' on '+d.dataset+' · '+pct(score)+' accuracy. '+
        (name===ref?'Untrained control.':diff(score-row(d,ref).accuracy)+' vs '+ref+'.')+
        (isProto?' Support embeddings define the prototypes.':' '+diff(score-d.runs[name][0].accuracy)+' since step 0.')
      chart.replaceChildren()
      addEl(chart,'strong',isProto?'Prototype accuracy':'Accuracy by adaptation step')
      const bars=addEl(chart,'div','','msBars')
      for(const h of d.runs[name]){
        const col=addEl(bars,'div','',h.step===i||isProto?'msSelected':'')
        addEl(col,'small',pct(h.accuracy))
        const track=addEl(col,'div')
        addEl(track,'div').style.height=(h.accuracy*100)+'%'
        addEl(col,'small',isProto?'Class means':String(h.step))
      }
      table.replaceChildren()
      const t=addEl(table,'table')
      function cells(vals,tag='td',active=false){
        const tr=addEl(t,'tr','',active?'msActive':'')
        vals.forEach(x=>addEl(tr,tag,x))
      }
      cells(['Method',source.dataset,target.dataset,'Transfer Δ'],'th')
      for(const m of names){
        const a=row(source,m).accuracy,b=row(target,m).accuracy
        cells([m,pct(a),pct(b),diff(b-a)],'td',m===name)
      }
      const fashion=['T-shirt','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Boot']
      labels=d.classes.map(l=>d.dataset==='MNIST'?String(l):fashion[l])
      queries=bytes(d.query)
      const examples=bytes(d.support)
      supportBox.replaceChildren()
      supportBox.style.gridTemplateColumns='repeat('+c.ways+',minmax(0,1fr))'
      labels.forEach((label,l)=>{
        const group=addEl(supportBox,'div')
        addEl(group,'strong',label)
        for(let j=0;j<k;j++)picture(group,examples,l*c.shots+j,label+' support '+(j+1))
      })
      reduce.textContent=k===1?'Restore five examples per class':'Use one example per class'
      pred=adapt(r,d,name,i,k)
      const hits=pred.filter((x,t)=>x===Math.floor(t/10)).length
      error.disabled=hits===pred.length
      caption.textContent='Your browser '+(isProto?'formed prototypes':'ran '+i+' SGD steps')+' using '+k+' labeled '+(k===1?'example':'examples')+' per class. '+hits+' of '+pred.length+' queries correct. Changing support here leaves the recorded comparison above unchanged.'
      reveal()
    }
    domain.onchange=method.onchange=steps.onchange=draw
    draw()
    const notes=addEl(root,'details')
    addEl(notes,'summary','How to read the results')
    addEl(notes,'p','Train on labels 0–4 in one domain. Evaluate on labels 5–9 from each test split. Each episode remaps classes randomly and separates support from query images. Images can recur across episodes. Transfer Δ is the other domain’s accuracy minus the source domain’s accuracy in percentage points. The tasks have different difficulty.')
    addEl(notes,'p','MAML differentiates through the inner steps. Reptile moves toward the adapted weights. Both trained for '+c.steps+' inner steps per update when included. The step selector changes gradient-based methods only. Each trial starts from the saved checkpoint.')
    action(toolbar(root),'Save meta-learning report',()=>saveJSON('meta-result.json',r))
  }
  async function asset(name){
    const response=await fetch('/demo/assets/'+name)
    assert(response.ok,'Could not load '+name)
    return response
  }
  function open(text=paper?.all||''){
    const root=panel('Meta-learning lab'),info=infer(text)
    const c=info.detected&&!info.issues.length?info.config:base
    addEl(root,'style',[
      '.msGrid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:9px}.msGrid select{max-width:100%}',
      '.msChart{background:#151e39;color:#f5f8ff;padding:16px;border-radius:16px}.msBars{display:flex;gap:6px;margin-top:12px;text-align:center;font-variant-numeric:tabular-nums}.msBars>div{flex:1}.msBars>div>div{height:76px;display:flex;align-items:end;justify-content:center;background:#202c4a;border-radius:6px;margin:4px 0}.msBars>div>div>div{width:76%;max-width:80px;border-radius:4px 4px 0 0;background:#a3aff8}.msBars>.msSelected>div>div{background:#6fe5cb}.msSelected{color:#6fe5cb}',
      '.msScroll{overflow:auto;margin-bottom:10px}.msScroll table{width:100%;font-size:14px;text-align:right;font-variant-numeric:tabular-nums}.msScroll td,.msScroll th{padding:8px 4px;border-bottom:1px solid #e3e5f3}.msScroll tr>:first-child{text-align:left}.msActive{background:#edeaff;color:#463693;font-weight:600}',
      '.msLab{padding:8px 16px;background:#f3f5fc;border-radius:16px;margin:14px 0}.msSupport{display:grid;gap:5px}.msSupport>div{text-align:center;background:white;border-radius:8px;padding:7px 1px}.msSupport strong{font-size:13px;display:block;overflow-wrap:anywhere}.msSupport canvas{width:36px;max-width:88%;margin:3px;border-radius:5px}.msResult{display:flex;gap:16px;align-items:center;margin:12px 0}.msResult canvas{width:72px;border-radius:9px}.msResult strong{display:block;margin:4px 0}',
      '@media(max-width:570px){.msGrid{grid-template-columns:repeat(2,minmax(0,1fr))}.msBars{gap:3px;font-size:11px}.msChart,.msLab{padding:8px}.msScroll table,.msSupport strong{font-size:11px}}'
    ].join(''))
    addEl(root,'p','Compare recorded 5-way experiments and adapt a checkpoint in this tab. To train a new model, export a CPU job below.')
    action(toolbar(root),'Go to training settings',()=>heading.scrollIntoView())
    const fields=addEl(root,'div','','msGrid'),source=pick(fields,'Training domain',datasets),shots=pick(fields,'Recorded shots',[1,5]),seed=pick(fields,'Recorded seed',seeds)
    source.value=c.source;shots.value=c.shots
    if(seeds.includes(c.seed))seed.value=c.seed
    const view=addEl(root,'div')
    let ticket=0
    async function load(){
      const id=++ticket,expected={...base,source:source.value,shots:+shots.value,seed:+seed.value}
      view.textContent='Checking episode scores and model weights…'
      try{
        const r=check(await (await asset('meta-'+expected.source+'-'+expected.shots+'-'+expected.seed+'.json')).json())
        if(id!==ticket)return
        assert(Object.keys(base).every(k=>expected[k]===r.config[k]))
        viewer(view,r,c.method)
      }catch(e){if(id===ticket)view.textContent=e.message}
    }
    source.onchange=shots.onchange=seed.onchange=load
    load()
    const details=addEl(root,'details')
    addEl(details,'summary','Inspect a local report')
    const upload=addEl(addEl(details,'label','Choose meta-result.json'),'input')
    upload.type='file';upload.accept='.json'
    const msg=addEl(details,'p')
    upload.onchange=async()=>{
      const id=++ticket
      try{
        const file=upload.files[0]
        assert(file&&file.size<=1500000,'Choose a report up to 1.5 MB')
        const r=check(JSON.parse(await file.text()))
        if(id!==ticket)return
        viewer(view,r,c.method)
        view.prepend(Object.assign(document.createElement('h3'),{textContent:'Imported report · provenance unverified'}))
        msg.textContent='Checked shapes and score arithmetic. Use Python replay to check all episodes.'
        view.scrollIntoView()
      }catch(e){msg.textContent=e.message}
    }
    action(toolbar(details),'Restore recorded runs',()=>{msg.textContent='';load()})
    const heading=addEl(root,'h3','Prepare a meta-learning run')
    addEl(root,'p','Python 3.12 on CPU. Every job evaluates new classes in both domains and includes matched random controls. The training settings are independent of the recorded comparison.')
    const protocol=addEl(root,'details')
    addEl(protocol,'summary','Fixed training protocol')
    addEl(protocol,'p','Use 14 × 14 inputs and 48 tanh units. Train on labels 0–4 and test on 5–9. MAML and Reptile use full support batches with SGD at 0.3. Reptile moves 25% toward the average adapted weights. MAML and ProtoNet use Adam at 0.002 on query losses. Each update uses four episodes with ten queries per class. ProtoNet uses squared distances divided by four.')
    if(info.detected){
      if(info.issues.length)addEl(root,'p',info.issues.join('. ')+'. The settings below use a separate public example.','error')
      else if(info.defaults.length)addEl(root,'p','Defaults · '+info.defaults.join(' / '))
    }
    const options=addEl(root,'div','','msGrid'),controls={}
    for(const [key,title] of Object.entries({source:'Train on',method:'Method',ways:'Ways',shots:'Shots',updates:'Outer updates',steps:'Inner steps',episodes:'Test episodes'})){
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
      controls.steps.disabled=controls.method.value==='ProtoNet'
      try{
        const cfg=job()
        hint.textContent=cfg.updates*4+' training tasks per trained method · '+cfg.ways*cfg.shots+' support images per task · '+cfg.episodes*cfg.ways*10+' test queries per domain.'+(controls.steps.disabled?' ProtoNet has no inner SGD steps.':'')
      }catch(e){hint.textContent=e.message}
    }
    for(const el of Object.values(controls))el.onchange=sync
    input.oninput=sync
    sync()
    const actions=toolbar(root),status=addEl(root,'p')
    for(const type of ['Job','Python','Notebook','Dependencies'])action(actions,'Export '+type,async()=>{
      try{
        const cfg=job()
        if(type==='Job')saveJSON('meta-job.json',cfg)
        else if(type==='Dependencies')saveCode('requirements-meta.txt',await (await asset('requirements-meta.txt')).blob())
        else{
          const src=await (await asset('meta_runner.py')).text()
          if(type==='Python')saveCode('meta_runner.py',new Blob([runner(src,cfg)],{type:'text/plain'}))
          else saveJSON('meta.ipynb',notebook(src,cfg,await (await asset('requirements-meta.txt')).text()))
        }
        status.textContent='Exported '+type+' · '+cfg.method+' on '+cfg.source
      }catch(e){status.textContent=e.message}
    })
  }
  return {open,infer,plan,validate,check,adapt,runner,notebook}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=meta33
