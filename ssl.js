// Phase 34. Probe frozen image representations and inspect nearest neighbors locally.
const ssl34=(()=>{
  const methods=['SimCLR','MoCo','BYOL'],datasets=['MNIST','Fashion-MNIST'],seeds=[42,5042,10042]
  const choices={dataset:datasets,method:['Compare all',...methods],augmentation:['Light','Strong'],
    epochs:[1,4,8,16],batch:[64,128,256],temperature:[.07,.1,.2,.5],momentum:[.9,.99,.999],queue:[256,1024,4096]}
  const base={dataset:'MNIST',method:'Compare all',augmentation:'Strong',epochs:8,batch:128,temperature:.2,momentum:.99,queue:1024,seed:42}
  const assert=(ok,msg='Invalid self-supervised report')=>{if(!ok)throw Error(msg)}
  const sum=xs=>xs.reduce((a,b)=>a+b,0),pct=x=>(x/10).toFixed(1)+'%'
  const names=c=>['Random',...(c.method==='Compare all'?methods:[c.method])]
  const active=(c,k)=>k==='queue'?names(c).includes('MoCo'):k==='temperature'?c.method!=='BYOL':k==='momentum'?c.method!=='SimCLR':true
  function validate(c){
    assert(c&&Object.keys(c).length===Object.keys(base).length,'Invalid SSL job')
    for(const [k,values] of Object.entries(choices))assert(values.includes(c[k]),'Choose '+k+' from '+values.join(', '))
    assert(Number.isInteger(c.seed)&&c.seed>=0&&c.seed<2147483648,'Choose a nonnegative 31-bit seed')
    return c
  }
  function infer(text){
    const t=text.replace(/\s+/g,' ').replace(/[‐‑–]/g,'-'),issues=[],defaults=[],c={...base}
    const selected=methods.filter((_,i)=>[/\bsim[- ]?clr\b/i,/\b(?:mo[- ]?co|momentum contrast)\b/i,/\b(?:byol|bootstrap your own latent)\b/i][i].test(t))
    const detected=!!selected.length||/\b(?:self[- ]supervised (?:visual |image )?(?:representation )?(?:learning|pre[- ]?training)|contrastive (?:image |visual )?(?:representation )?learning|ssl (?:on|with) (?:fashion[- ]?)?mnist)\b/i.test(t)
    if(selected.length===1)c.method=selected[0]
    else if(selected.length===2)issues.push('Choose one method or compare all three')
    else if(!selected.length)defaults.push('Compare all')
    const fashion=/\bfashion[-_ ]?mnist\b/ig,plain=/\bmnist\b/i.test(t.replace(fashion,''))
    if(fashion.test(t)){
      c.dataset=datasets[1]
      if(plain)issues.push('Choose one dataset')
    }else if(!plain)defaults.push('MNIST')
    if(/\b(?:image[- ]?net\w*|cifar\w*|svhn|stl[- ]?10|emnist|omniglot|places\d*|resnet\w*|vit|dino\w*|simsiam|barlow twins|vicreg|clip|mae|bert|wav2vec\w*|simclr[- ]?v2|moco[- ]?v[23]|fine[- ]?tuning|supervised contrastive|distributed training|lars|adamw)\b/i.test(t))
      issues.push('Review the method and dataset. This protocol uses a small dense encoder, Adam and frozen linear probes on MNIST or Fashion-MNIST')
    const light=/\b(?:weak|light|mild) (?:views?|augmentations?)\b/i.test(t)
    const strong=/\bstrong (?:views?|augmentations?)\b/i.test(t)
    if(light&&strong)issues.push('Choose one augmentation strength')
    if(light)c.augmentation='Light'
    else if(!strong)defaults.push('Strong augmentation')
    function read(k,patterns){
      const values=[...new Set(patterns.flatMap(re=>Array.from(t.matchAll(re),m=>Number(m[1].replaceAll(',','')))))]
      if(values.length>1)issues.push('Choose one '+k+' value')
      if(values.length){
        if(!active(c,k))issues.push(k+' is unused by '+c.method)
        c[k]=values[0]
      }else if(active(c,k))defaults.push(k+' '+c[k])
    }
    read('epochs',[/(-?\d[\d,]*(?:\.\d+)?) (?:pre[- ]?training )?epochs?\b/gi,/\bepochs?\s*[:=]\s*(-?\d[\d,]*(?:\.\d+)?)/gi])
    read('batch',[/\bbatch(?: size)?\s*(?:of|=|:)?\s*(-?\d[\d,]*(?:\.\d+)?)/gi,/\bbatches of (-?\d[\d,]*)/gi])
    read('queue',[/\b(?:queue|dictionary)(?: size| length)?\s*(?:of|=|:)?\s*(-?\d[\d,]*(?:\.\d+)?)/gi])
    read('temperature',[/(?:\btemperature|τ)\s*(?:of|=|:)?\s*(-?\d*\.?\d+(?:e[-+]?\d+)?)/gi])
    read('momentum',[/\b(?:momentum|ema decay|ema coefficient)\s*(?:of|=|:)?\s*(-?\d*\.?\d+(?:e[-+]?\d+)?)/gi])
    read('seed',[/\bseed\s*[:=]?\s*(-?\d+(?:\.\d+)?)/gi])
    if(/\b(?:learning rate|lr)\s*(?:of|=|:)?\s*[.0-9]/i.test(t))issues.push('Review the fixed learning rates in the training protocol')
    if(/\b(?:linear (?:probe|classifier|evaluation)|probe training) (?:trained )?for \d+ epochs/i.test(t))issues.push('The linear evaluation uses 120 full-batch updates')
    if(Array.from(t.matchAll(/\b(\d+) (?:labeled |labelled )?(?:examples|labels|images|samples) per class/gi)).some(x=>![10,100].includes(+x[1])))
      issues.push('The probe budgets are 10 and 100 labeled images per class')
    try{validate(c)}catch(e){issues.push(e.message)}
    return {detected,config:c,defaults,issues}
  }
  function plan(text,args=[]){
    assert(args.every(x=>['--ssl','--run','--cpu'].includes(x)),'Use --ssl, --run or --cpu')
    const info=infer(text)
    assert(info.detected,'Supply self-supervised image learning methods')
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
  const encoder=r=>decode(r.encoder,[196*128,128,128*64,64]),linear=p=>decode(p.linear,[640,10])
  function check(r){
    const c=validate(r.config),all=names(c)
    assert(r.schema===34&&Object.keys(r.runs).length===all.length)
    bytes(r.gallery,120*196)
    for(const name of all){
      const run=r.runs[name]
      encoder(run)
      assert(Array.isArray(run.loss)&&run.loss.length===(name==='Random'?0:c.epochs)&&run.loss.every(x=>Number.isFinite(x)&&x>=-1e-5))
      assert(Number.isFinite(run.rank)&&run.rank>=0&&run.rank<=64.001&&Number.isFinite(run.alignment)&&Math.abs(run.alignment)<=1.00001)
      assert(Array.isArray(run.probes)&&run.probes.length===2)
      run.probes.forEach((p,i)=>{
        linear(p)
        assert(p.budget===[10,100][i]&&Array.isArray(p.confusion)&&p.confusion.length===10)
        assert(Array.isArray(p.gallery)&&p.gallery.length===120&&p.gallery.every(x=>Number.isInteger(x)&&x>=0&&x<10))
        p.confusion.forEach((row,j)=>{
          assert(Array.isArray(row)&&row.length===10&&sum(row)===100&&row.every((x,l)=>Number.isInteger(x)&&x>=p.gallery.slice(j*12,j*12+12).filter(a=>a===l).length),'Invalid test counts')
        })
        assert(p.correct===sum(p.confusion.map((row,j)=>row[j])),'Incorrect linear accuracy')
      })
    }
    return r
  }
  function affine(x,w,b,relu=false){
    return Float64Array.from(b,(bias,i)=>{
      let z=bias
      for(let j=0;j<x.length;j++)z+=x[j]*w[i*x.length+j]
      return relu?Math.max(0,z):z
    })
  }
  function embed(pixels,[a,b,w,v]){
    return affine(affine(Float64Array.from(pixels,x=>x/255),a,b,true),w,v,true)
  }
  function predict(x,[w,b]){
    const z=affine(x,w,b)
    return z.indexOf(Math.max(...z))
  }
  function similarity(x,y){
    let xy=0,xx=0,yy=0
    for(let j=0;j<x.length;j++){xy+=x[j]*y[j];xx+=x[j]**2;yy+=y[j]**2}
    return xy/Math.max(Math.sqrt(xx*yy),1e-12)
  }
  function gallery(r,name){
    const net=encoder(r.runs[name]),raw=bytes(r.gallery,120*196)
    const images=Array.from({length:120},(_,i)=>raw.slice(i*196,(i+1)*196))
    const features=images.map(im=>embed(im,net))
    return {net,images,features}
  }
  function explore(g,index,shift,mask,probe){
    const pixels=new Uint8Array(196)
    for(let i=0;i<196;i++){
      const x=i%14,y=Math.floor(i/14)
      if(x-shift>=0&&x-shift<14&&(!mask||x<5||x>8||y<5||y>8))pixels[i]=g.images[index][i-shift]
    }
    const h=embed(pixels,g.net)
    const neighbors=g.features.map((v,i)=>({i,score:similarity(h,v)})).filter(x=>x.i!==index).sort((a,b)=>b.score-a.score).slice(0,5)
    return {pixels,neighbors,pred:predict(h,linear(probe)),same:similarity(h,g.features[index])}
  }
  function runner(src,c){
    assert(src.includes('JOB = None'),'Missing SSL template')
    return src.replace('JOB = None',()=>'JOB = json.loads('+JSON.stringify(JSON.stringify(validate(c)))+')')
  }
  function notebook(src,c,deps){
    const cell=source=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{},cells:[
      {cell_type:'markdown',metadata:{},source:'## ReplicaAI · '+c.method+' · '+c.dataset+'\nUse Python 3.12 on CPU. Fit two linear probes per frozen encoder.'},
      cell('%pip install -q torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu\n%pip install -q '+deps.trim().split(/\s+/).map(x=>"'"+x+"'").join(' ')),
      cell('import pathlib, tempfile, subprocess, sys, shutil, json\nfolder=pathlib.Path(tempfile.mkdtemp(dir=".",prefix="replica34-")).resolve()\nscript=folder/"ssl_runner.py"\nscript.write_text('+JSON.stringify(runner(src,c))+',encoding="utf8")\nsubprocess.run([sys.executable,str(script),"--output",str(folder/"results")],check=True)\nreport=json.loads((folder/"results"/"ssl-result.json").read_bytes())\nfor name, row in report["runs"].items(): print(name, [p["correct"]/1000 for p in row["probes"]])\nprint(shutil.make_archive(str(folder),"zip",folder))')
    ]}
  }
  function viewer(root,r,selectionState){
    root.replaceChildren()
    const c=r.config,all=names(c),labels=c.dataset==='MNIST'?Array.from({length:10},(_,i)=>String(i)):
      ['T-shirt','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Boot']
    addEl(root,'h3',c.dataset+' · '+c.augmentation+' views · seed '+c.seed)
    addEl(root,'p','Encoders trained without labels on 8,192 images for '+c.epochs+' epochs. Each frozen encoder feeds two linear classifiers. Test accuracy covers 1,000 separate images.')
    const selection=addEl(root,'div','','ssFields')
    const method=pick(selection,'Inspect encoder',[...all.slice(1),'Random']),budget=pick(selection,'Labels per class',[10,100])
    if(all.includes(selectionState.method))method.value=selectionState.method
    budget.value=selectionState.budget
    const board=addEl(root,'div','','ssBoard'),comparison=addEl(root,'div','','ssTable')
    const history=addEl(root,'details')
    addEl(history,'summary','Training loss and representation metrics')
    const loss=addEl(history,'p')
    addEl(history,'p','Compare loss across epochs within a method. Objectives use different scales. Alignment averages cosine similarity between clean and strongly augmented test images. Effective rank is the exponential entropy of the centered feature covariance spectrum, with a maximum of 64. High alignment can also occur when features collapse.')
    const lab=addEl(root,'div','','ssLab')
    addEl(lab,'h3','Explore the learned features')
    addEl(lab,'p','Change the query image and run the encoder in this tab. The five closest images come from a 120-image test gallery. The search excludes the original and uses cosine similarity without labels.')
    const settings=addEl(lab,'div','','ssFields')
    const category=pick(settings,'True class',labels),sample=pick(settings,'Example',Array.from({length:12},(_,i)=>i+1))
    const shift=pick(settings,'Shift in pixels',[-3,-2,-1,0,1,2,3])
    shift.value=0
    const actions=toolbar(lab)
    const mask=action(actions,'Mask center',()=>{masked=!masked;query()})
    action(actions,'Reset image',()=>{masked=false;shift.value=0;query()})
    const mistake=action(actions,'Find a mistake',()=>{
      const p=probe()
      for(let i=1;i<=120;i++){
        const j=(index()+i)%120
        if(p.gallery[j]!==Math.floor(j/12)){
          category.selectedIndex=Math.floor(j/12);sample.selectedIndex=j%12
          masked=false;shift.value=0;query();break
        }
      }
    })
    const pair=addEl(lab,'div','','ssPair'),matches=addEl(lab,'div','','ssMatches')
    const detail=addEl(root,'details')
    addEl(detail,'summary','Test errors by class')
    const matrix=addEl(detail,'div','','ssTable')
    let g,masked=false
    const index=()=>category.selectedIndex*12+sample.selectedIndex
    const probe=()=>r.runs[method.value].probes[budget.selectedIndex]
    function image(parent,pixels,title){
      const canvas=addEl(parent,'canvas')
      canvas.setAttribute('aria-label',title)
      canvas.width=canvas.height=14
      const ctx=canvas.getContext('2d'),im=ctx.createImageData(14,14)
      pixels.forEach((v,i)=>im.data.set([v,v,v,255],i*4))
      ctx.putImageData(im,0,0)
    }
    function query(){
      const i=index(),p=probe(),q=explore(g,i,+shift.value,masked,p)
      mask.textContent=masked?'Remove mask':'Mask center'
      mask.setAttribute('aria-pressed',String(masked))
      pair.replaceChildren();matches.replaceChildren()
      for(const [title,x] of [['Original',g.images[i]],['Query',q.pixels]]){
        const box=addEl(pair,'div')
        image(box,x,title);addEl(box,'small',title)
      }
      const note=addEl(pair,'div')
      addEl(note,'small','True class · '+category.value)
      addEl(note,'strong',method.value+' predicted '+labels[q.pred])
      addEl(note,'small','Similarity to original · '+q.same.toFixed(3))
      for(const a of q.neighbors){
        const label=labels[Math.floor(a.i/12)],item=addEl(matches,'div')
        image(item,g.images[a.i],label+' example '+(a.i%12+1))
        addEl(item,'strong',label);addEl(item,'small',a.score.toFixed(3))
      }
      mistake.disabled=p.gallery.every((x,j)=>x===Math.floor(j/12))
    }
    function row(t,items,header=false,selected=false){
      const tr=addEl(t,'tr','',selected?'ssActive':'')
      for(const text of items)addEl(tr,header?'th':'td',String(text))
    }
    function draw(){
      const name=method.value,run=r.runs[name],p=probe(),gain=(p.correct-r.runs.Random.probes[budget.selectedIndex].correct)/10
      board.replaceChildren();comparison.replaceChildren();matrix.replaceChildren()
      for(const [title,value] of [['Linear accuracy',pct(p.correct)],['vs random',(gain>0?'+':'')+gain.toFixed(1)+' pp'],['Effective rank',run.rank.toFixed(1)],['Alignment',run.alignment.toFixed(3)]]){
        const card=addEl(board,'div')
        addEl(card,'small',title);addEl(card,'strong',value)
      }
      const table=addEl(comparison,'table')
      row(table,['Encoder','10 labels/class','100 labels/class'],true)
      for(const m of all){
        const item=r.runs[m]
        row(table,[m,...item.probes.map(a=>pct(a.correct))],false,m===name)
        for(const [i,cell] of Array.from(table.lastChild.children).slice(1).entries()){
          const bar=addEl(cell,'div','','ssBar')
          bar.style.width=pct(item.probes[i].correct)
        }
      }
      const description={Random:'Random initialization without pretraining.',SimCLR:'Contrastive pairs within a batch of '+c.batch+' images at temperature '+c.temperature+'.',
        MoCo:'Momentum '+c.momentum+', FIFO queue of '+c.queue+' keys and temperature '+c.temperature+'.',
        BYOL:'Online predictor and moving target with momentum '+c.momentum+'. No negatives.'}
      loss.textContent=description[name]+(run.loss.length?' Mean loss by epoch · '+run.loss.map(v=>v.toFixed(3)).join(' → '):'')
      const t=addEl(matrix,'table')
      row(t,['True class','Correct / 100','Most frequent error','Count'],true)
      p.confusion.forEach((xs,i)=>{
        const other=xs.map((x,j)=>j===i?-1:x),v=Math.max(...other)
        row(t,[labels[i],xs[i],v?labels[other.indexOf(v)]:'—',v])
      })
      g=gallery(r,name)
      query()
    }
    category.onchange=sample.onchange=shift.onchange=query
    method.onchange=budget.onchange=()=>{
      selectionState.method=method.value
      selectionState.budget=budget.value
      draw()
    }
    draw()
    action(toolbar(root),'Save SSL report',()=>saveJSON('ssl-result.json',r))
  }
  async function asset(name){
    const response=await fetch('/demo/assets/'+name)
    assert(response.ok,'Could not load '+name)
    return response
  }
  function open(text=paper?.all||''){
    const root=panel('Self-supervised learning lab'),info=infer(text),c=info.detected&&!info.issues.length?info.config:base
    addEl(root,'style',[
      '.ssFields,.ssBoard,.ssMatches{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}.ssFields select{max-width:100%}',
      '.ssBoard{grid-template-columns:repeat(4,minmax(0,1fr));background:#151e39;border-radius:14px;padding:16px;color:#e0e8ff}.ssBoard strong{display:block;font-size:21px;margin-top:6px;color:#77ecd3;font-variant-numeric:tabular-nums}',
      '.ssTable{overflow:auto;margin:12px 0}.ssTable table{width:100%;font-size:14px;text-align:right;font-variant-numeric:tabular-nums}.ssTable td,.ssTable th{padding:8px;border-bottom:1px solid #e3e5f3}.ssTable tr>:first-child{text-align:left}.ssActive{background:#edeaff;color:#463693;font-weight:600}.ssBar{height:4px;margin:5px 0 0 auto;background:#8f9ad5;border-radius:6px}.ssActive .ssBar{background:#5740d5}',
      '.ssLab{background:#f3f5fc;border-radius:16px;margin:14px 0;padding:6px 16px 16px}.ssMatches{grid-template-columns:repeat(5,minmax(0,1fr));text-align:center}.ssMatches>div{background:white;padding:10px 3px;border-radius:10px}.ssMatches strong{font-size:13px;overflow-wrap:anywhere}.ssLab canvas{display:block;margin:0 auto 5px;width:64px;max-width:90%;border-radius:8px}.ssPair{display:flex;gap:10px;align-items:center;margin:12px 0;text-align:center}.ssPair>div:last-child{text-align:left;flex:1}.ssPair strong,.ssMatches strong{display:block;margin:4px 0}',
      '@media(max-width:570px){.ssFields,.ssBoard{grid-template-columns:repeat(2,minmax(0,1fr))}.ssTable td,.ssTable th{padding:5px 2px;font-size:12px}.ssMatches{gap:3px}.ssMatches strong,.ssMatches small{font-size:11px}.ssLab{padding:5px 8px}.ssPair canvas{width:46px}.ssPair{font-size:13px;gap:4px}}'
    ].join(''))
    addEl(root,'p','Compare recorded SimCLR, MoCo and BYOL runs. Explore image representations live or export a new CPU training job.')
    action(toolbar(root),'Go to training settings',()=>heading.scrollIntoView())
    const fields=addEl(root,'div','','ssFields'),dataset=pick(fields,'Recorded dataset',datasets),views=pick(fields,'Recorded views',choices.augmentation),seed=pick(fields,'Recorded seed',seeds)
    dataset.value=c.dataset;views.value=c.augmentation
    if(seeds.includes(c.seed))seed.value=c.seed
    const view=addEl(root,'div'),selectionState={method:c.method,budget:100}
    let ticket=0
    async function load(){
      const id=++ticket,expected={...base,dataset:dataset.value,augmentation:views.value,seed:+seed.value}
      view.textContent='Checking encoders and linear scores…'
      try{
        const r=check(await (await asset('ssl-'+expected.dataset+'-'+expected.augmentation+'-'+expected.seed+'.json')).json())
        if(id!==ticket)return
        assert(Object.keys(base).every(k=>expected[k]===r.config[k]))
        viewer(view,r,selectionState)
      }catch(e){if(id===ticket)view.textContent=e.message}
    }
    dataset.onchange=views.onchange=seed.onchange=load
    load()
    const details=addEl(root,'details')
    addEl(details,'summary','Inspect a local report')
    const upload=addEl(addEl(details,'label','Choose ssl-result.json'),'input')
    upload.type='file';upload.accept='.json'
    const msg=addEl(details,'p')
    upload.onchange=async()=>{
      const file=upload.files[0]
      if(!file)return
      const id=++ticket
      try{
        assert(file.size<=1500000,'Choose a JSON file up to 1.5 MB')
        const r=check(JSON.parse(await file.text()))
        if(id!==ticket)return
        for(const [name,run] of Object.entries(r.runs)){
          const g=gallery(r,name)
          for(const p of run.probes){
            const w=linear(p)
            assert(g.features.every((x,i)=>predict(x,w)===p.gallery[i]),'Gallery prediction mismatch')
          }
        }
        viewer(view,r,selectionState)
        view.prepend(Object.assign(document.createElement('h3'),{textContent:'Imported report · provenance unverified'}))
        msg.textContent='Checked test counts and gallery predictions. Use Python replay to refit both probes.'
        view.scrollIntoView()
      }catch(e){if(id===ticket)msg.textContent=e.message}
    }
    action(toolbar(details),'Restore recorded runs',()=>{msg.textContent='';load()})
    const heading=addEl(root,'h3','Prepare a self-supervised run')
    addEl(root,'p','Train with Python 3.12 on CPU. These settings are independent of the recorded comparison. Each job includes a random encoder and two label budgets.')
    const protocol=addEl(root,'details')
    addEl(protocol,'summary','Training protocol')
    addEl(protocol,'p','Two independent views use intensity jitter, translation and noise. Strong views also erase a small patch and double the translation radius. The dense encoder produces 64 features. Pretraining uses Adam at 0.001. Discard the projection head, freeze the encoder and fit a linear classifier on 10 or 100 labeled images per class for 120 full-batch Adam steps at 0.05. The probe and pretraining sets are disjoint.')
    if(info.detected){
      if(info.issues.length)addEl(root,'p',info.issues.join('. ')+'. The settings below use a separate public example.','error')
      else if(info.defaults.length)addEl(root,'p','Defaults · '+info.defaults.join(' / '))
    }
    const options=addEl(root,'div','','ssFields'),controls={}
    for(const [key,title] of Object.entries({dataset:'Dataset',method:'Method',augmentation:'Augmentation',epochs:'Pretraining epochs',batch:'Batch size',temperature:'Temperature',momentum:'Momentum',queue:'Queue size'})){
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
        for(const [key,el] of Object.entries(controls))el.disabled=!active(cfg,key)
        hint.textContent=8192*cfg.epochs/cfg.batch+' updates per pretrained encoder · '+names(cfg).length*2+' linear probes · 1,000 held-out test images.'
      }catch(e){hint.textContent=e.message}
    }
    for(const el of Object.values(controls))el.onchange=sync
    input.oninput=sync
    sync()
    const actions=toolbar(root),status=addEl(root,'p')
    for(const type of ['Job','Python','Notebook','Dependencies'])action(actions,'Export '+type,async()=>{
      try{
        const cfg=job()
        if(type==='Job')saveJSON('ssl-job.json',cfg)
        else if(type==='Dependencies')saveCode('requirements-ssl.txt',await (await asset('requirements-ssl.txt')).blob())
        else{
          const src=await (await asset('ssl_runner.py')).text()
          if(type==='Python')saveCode('ssl_runner.py',new Blob([runner(src,cfg)],{type:'text/plain'}))
          else saveJSON('ssl.ipynb',notebook(src,cfg,await (await asset('requirements-ssl.txt')).text()))
        }
        status.textContent='Exported '+type+' · '+cfg.method+' on '+cfg.dataset
      }catch(e){status.textContent=e.message}
    })
  }
  return {open,infer,plan,validate,check,runner,notebook,embed,predict,linear,gallery,explore}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=ssl34
