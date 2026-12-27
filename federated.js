// Phase 32. Inspect public simulations and verify report arithmetic in the browser.
const federated32=(()=>{
  const methods=['FedAvg','FedProx','Ring'],formats=['FP32','INT8'],modes=['Off','Clip only','Gaussian DP']
  const datasets=['MNIST','Fashion-MNIST'],parts=['Non-IID','IID'],seeds=[42,5042,10042]
  const choices={dataset:datasets,partition:parts,method:['Compare all',...methods],clients:[20,50,100],
    rounds:[2,5,10,12,20],epochs:[1,3,5],mu:[.1,.5,1],encoding:formats,privacy:modes,clip:[.25,.5,1,2],noise:[1,2,3,5]}
  const base={dataset:'MNIST',partition:'Non-IID',method:'Compare all',clients:100,rounds:12,epochs:3,
    seed:42,mu:.5,encoding:'FP32',privacy:'Off',clip:1,noise:3}
  const assert=(ok,msg='Invalid federated report')=>{if(!ok)throw Error(msg)}
  const sum=xs=>xs.reduce((a,b)=>a+b,0),pct=x=>(100*x).toFixed(2)+'%'
  const epsilon=(round,noise)=>{
    const rho=round/(2*noise*noise)
    return rho+2*Math.sqrt(rho*Math.log(1e5))
  }
  const bytes=(encoding,n,rounds)=>(encoding==='INT8'?1974:7880)*2*n*rounds
  function validate(c){
    assert(c&&Object.keys(c).length===Object.keys(base).length,'Invalid federation job')
    for(const [k,values] of Object.entries(choices))assert(values.includes(c[k]),'Choose '+k+' from '+values.join(', '))
    assert(Number.isInteger(c.seed)&&c.seed>=0&&c.seed<2147483648,'Choose a nonnegative 31-bit seed')
    assert(c.privacy==='Off'||['FedAvg','FedProx'].includes(c.method),'Choose one trusted-server method for clipping or Gaussian DP')
    assert(c.method!=='Compare all'||c.encoding==='FP32','Compare all already includes both encodings')
    return c
  }
  function infer(text){
    const t=text.replace(/\s+/g,' '),c={...base},issues=[],defaults=[]
    const avg=/\b(?:fed[- ]?avg|federated averaging)\b/i.test(t),prox=/\bfed[- ]?prox\b/i.test(t)
    const ring=/\b(?:ring(?:[- ]gossip)?|gossip|peer[- ]to[- ]peer)\b/i.test(t)
    const decentralized=/\bdecentrali[sz]ed (?:sgd|training|learning)\b/i.test(t)
    const detected=avg||prox||decentralized||/\b(?:federated (?:learning|optimization|training)|ring gossip|gossip sgd)\b/i.test(t)
    const fashion=/\bfashion[-_ ]?mnist\b/ig,plain=/\bmnist\b/i.test(t.replace(fashion,''))
    if(fashion.test(t)){
      c.dataset='Fashion-MNIST'
      if(plain)issues.push('Choose one dataset')
    }else if(!plain)defaults.push('MNIST')
    if(/\b(?:cifar\w*|emnist|femnist|shakespeare|celeba|imagenet|fednova|scaffold|fedadam|fedopt|dirichlet|secure aggregation|local (?:dp|differential privacy)|dp[- ]?sgd|top[- ]?k|asynchronous|partial participation|client sampling)\b/i.test(t))
      issues.push('Review the dataset, aggregation and privacy settings. This protocol uses full participation with balanced or two-label clients')
    const skew=/\b(?:non[- ]?i\.?i\.?d|label skew|two[- ]label)\b/ig
    const iid=/\bi\.?i\.?d\b/i.test(t.replace(skew,''))
    if(skew.test(t)){if(iid)issues.push('Choose one partition')}
    else if(iid)c.partition='IID'
    else defaults.push('Non-IID')
    const dp=/\b(?:differential(?:ly)? (?:privacy|private)|gaussian dp|dp|noise multiplier|fedavg[- ]dp|dp[- ]?fedavg)\b/i.test(t)
    const clip=/\b(?:clip only|clipping only|clipping without noise)\b/i.test(t)
    if(dp&&clip)issues.push('Choose clipping alone or Gaussian DP')
    if(dp)c.privacy='Gaussian DP'
    if(clip)c.privacy='Clip only'
    if(/\b(?:without|no) (?:dp|differential privacy)\b/i.test(t))issues.push('Review the negated privacy setting')
    if(/(?:\b(?:epsilon|delta)|[εδϵ])\s*(?:of|=|:|≤)?\s*[\d.]/i.test(t))issues.push('This runner derives epsilon from the noise multiplier at delta 0.00001')
    const quant=/\b(?:int8|8[- ]bit)\b/i.test(t)
    if(quant)c.encoding='INT8'
    if(quant&&/\b(?:fp32|32[- ]bit)\b/i.test(t))issues.push('Choose one encoding or use Compare all')
    const selected=[avg,prox,ring].map((hit,i)=>hit?methods[i]:null).filter(Boolean)
    if(/\b(?:compare all|all eight)\b/i.test(t))c.method='Compare all'
    else if(selected.length===1)c.method=selected[0]
    else if(!selected.length&&decentralized){c.method='Ring';defaults.push('Ring')}
    else if(!selected.length&&(dp||clip||quant)){c.method='FedAvg';defaults.push('FedAvg')}
    else defaults.push('all eight public comparisons')
    const number=(key,patterns)=>{
      const xs=[...new Set(patterns.flatMap(re=>Array.from(t.matchAll(re),m=>Number(m[1].replaceAll(',','')))))]
      if(xs.length>1)issues.push('Choose one '+key+' value')
      if(xs.length)c[key]=xs[0]
      else if(!['clip','noise','mu'].includes(key)||key==='mu'&&['FedProx','Compare all'].includes(c.method)||
        key!=='mu'&&(dp||clip||c.method==='Compare all'))defaults.push(key+' '+c[key])
    }
    number('clients',[/(-?\d[\d,]*(?:\.\d+)?)\s+(?:clients?|participants?|nodes?|devices?)\b/gi])
    number('rounds',[/(-?\d[\d,]*(?:\.\d+)?)\s+(?:(?:global|communication|training) )?rounds?\b/gi])
    number('epochs',[/(-?\d+(?:\.\d+)?)\s+(?:local )?epochs?\b/gi])
    number('seed',[/\bseed\s*[:=]?\s*(-?\d+(?:\.\d+)?)/gi])
    number('mu',[/(?:\bmu|μ|µ|proximal coefficient)\s*(?:of|=|:)?\s*(-?\d*\.?\d+(?:e[-+]?\d+)?)/gi])
    number('clip',[/\b(?:clip(?:ping)?(?: norm| bound| threshold)?|norm bound)\s*(?:of|=|:)?\s*(-?\d*\.?\d+)/gi])
    number('noise',[/(?:noise multiplier|sigma|σ)\s*(?:of|=|:)?\s*(-?\d*\.?\d+)/gi])
    if(/\b(?:clip|clipping|sigma|private|privacy)\b|σ/i.test(t)&&!dp&&!clip)issues.push('Specify Gaussian DP or clipping only')
    try{validate(c)}catch(e){issues.push(e.message)}
    return {config:c,detected,issues,defaults}
  }
  function plan(text,args=[]){
    const info=infer(text)
    assert(info.detected,'Supply federated learning methods')
    assert(args.every(x=>['--federated','--run','--cpu'].includes(x)),'Supported flags are --federated, --run and --cpu')
    assert(!info.issues.length,info.issues.join('. '))
    return validate(info.config)
  }
  function profiles(c){
    if(c.method!=='Compare all')return [[c.method,c.encoding,c.privacy]]
    return [...methods.flatMap(m=>formats.map(e=>[m,e,'Off'])),['FedAvg','FP32','Clip only'],['FedAvg','FP32','Gaussian DP']]
  }
  function check(r){
    const c=validate(r.config),n=c.clients,ps=profiles(c)
    assert(r.schema===32&&r.delta===1e-5&&Array.isArray(r.runs)&&r.runs.length===ps.length)
    assert(Array.isArray(r.layout)&&r.layout.length===n)
    const span=c.partition==='IID'?10:2
    for(const row of r.layout)assert(Array.isArray(row)&&row.length===10&&row.every(x=>x===0||x===10000/n/span)&&sum(row)===10000/n,'Invalid client split')
    for(let j=0;j<10;j++)assert(sum(r.layout.map(row=>row[j]))===1000,'Incorrect label totals')
    const counts=(xs,size,max)=>Array.isArray(xs)&&xs.length===size&&xs.every(x=>Number.isInteger(x)&&x>=0&&x<=max)
    r.runs.forEach((run,i)=>{
      const [m,e,p]=ps[i],ring=m==='Ring',models=ring?n:1,size=bytes(e,n,1)/2
      assert(run.method===m&&run.encoding===e&&run.privacy===p&&Array.isArray(run.history)&&run.history.length===c.rounds)
      run.history.forEach((h,j)=>{
        assert(h.round===j+1&&h.down===(ring?0:size)&&h.up===h.down&&h.peer===(ring?2*size:0),'Payload mismatch')
        assert(p==='Gaussian DP'?Number.isFinite(h.epsilon)&&Math.abs(h.epsilon-epsilon(j+1,c.noise))<1e-10:h.epsilon===null,'Privacy accounting mismatch')
        assert(counts(h.perModel,models,1000)&&counts(h.perClass,10,100*models)&&sum(h.perModel)===sum(h.perClass))
        assert(h.accuracy===sum(h.perClass)/(1000*models),'Accuracy mismatch')
      })
    })
    return r
  }
  function runner(src,c){
    assert(src.includes('JOB = None'),'Missing federated template')
    return src.replace('JOB = None',()=>'JOB = json.loads('+JSON.stringify(JSON.stringify(validate(c)))+')')
  }
  function notebook(src,c,deps){
    const cell=source=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{},cells:[
      {cell_type:'markdown',metadata:{},source:'## ReplicaAI · '+c.method+' · '+c.dataset+'\nUse Python 3.12 on CPU. These are public benchmark simulations. Gaussian DP draws fresh noise each time. Compare all includes unprotected runs.'},
      cell('%pip install -q torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu\n%pip install -q '+deps.trim().split(/\s+/).map(x=>"'"+x+"'").join(' ')),
      cell('import pathlib, tempfile, subprocess, sys, shutil, json\nfolder=pathlib.Path(tempfile.mkdtemp(dir=".",prefix="replica32-")).resolve()\nscript=folder/"federated_runner.py"\nscript.write_text('+JSON.stringify(runner(src,c))+',encoding="utf8")\nsubprocess.run([sys.executable,str(script),"--output",str(folder/"results")],check=True)\nreport=json.loads((folder/"results"/"federated-result.json").read_bytes())\nfor r in report["runs"]: print(r["method"],r["encoding"],r["privacy"],r["history"][-1]["accuracy"])\nprint(shutil.make_archive(str(folder),"zip",folder))')
    ]}
  }
  const label=r=>r.method+' · '+r.encoding+(r.privacy==='Off'?'':' · '+r.privacy)
  const size=n=>(n/1e6).toFixed(3)+' MB'
  function graph(root,run,reference,round){
    root.replaceChildren()
    const el=(parent,tag,attrs,text='')=>{
      const node=document.createElementNS('http://www.w3.org/2000/svg',tag)
      for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v)
      node.textContent=text;parent.append(node);return node
    }
    const total=run.history.length,x=i=>53+520*(i-1)/(total-1),y=a=>149-127*a
    const svg=el(root,'svg',{viewBox:'0 0 606 182',role:'img','aria-label':label(run)+' test accuracy over '+total+' rounds'})
    for(const v of [0,.25,.5,.75,1]){
      el(svg,'line',{x1:53,x2:573,y1:y(v),y2:y(v),stroke:'#39405c'})
      el(svg,'text',{x:46,y:y(v)+4,'text-anchor':'end',fill:'#cdd6f9','font-size':12},v*100+'%')
    }
    for(const i of new Set([1,Math.ceil(total/2),total]))
      el(svg,'text',{x:x(i),y:169,'text-anchor':'middle',fill:'#cdd6f9','font-size':12},i)
    el(svg,'line',{x1:x(round),x2:x(round),y1:16,y2:149,stroke:'#ecf7ff','stroke-dasharray':'3 3'})
    function line(r,color,dash){
      const points=r.history.map(h=>x(h.round)+','+y(h.accuracy)).join(' ')
      el(svg,'polyline',{points,fill:'none',stroke:color,'stroke-width':3,'stroke-dasharray':dash,'stroke-linejoin':'round'})
      el(svg,'circle',{cx:x(round),cy:y(r.history[round-1].accuracy),r:5,fill:color,stroke:'#111935','stroke-width':2})
    }
    if(reference)line(reference,'#ffc773','6 4')
    line(run,'#67e1cd','none')
    const legend=addEl(root,'div','','flLegend')
    addEl(legend,'span','● '+label(run))
    if(reference)addEl(legend,'span','┄ '+label(reference))
  }

  function viewer(root,r,preferred){
    root.replaceChildren()
    const c=r.config,runs=r.runs
    addEl(root,'strong',c.dataset+' · '+c.partition+' · '+c.clients+' clients · '+c.epochs+' local epochs · seed '+c.seed)
    const method=pick(root,'Inspect run',runs.map(label))
    const match=runs.findIndex(v=>v.method===preferred?.method&&v.encoding===preferred.encoding&&v.privacy===preferred.privacy)
    if(match>=0)method.selectedIndex=match
    const cards=addEl(root,'div','','flCards')
    const plot=addEl(root,'div','','flPlot')
    const caption=addEl(root,'strong')
    const slider=addEl(root,'input','','flSlider')
    slider.type='range';slider.min=1;slider.max=c.rounds;slider.value=c.rounds
    slider.setAttribute('aria-label','Communication round')
    const controls=toolbar(root)
    const prev=action(controls,'Previous round',()=>go(+slider.value-1))
    const next=action(controls,'Next round',()=>go(+slider.value+1))
    const end=action(controls,'Last round',()=>go(c.rounds))
    const note=addEl(root,'p')
    const comparison=addEl(root,'div','','flScroll')
    const warning=addEl(root,'div','','flNotice')
    addEl(root,'h3','Inspect a client')
    const client=pick(root,'Client',r.layout.map((_,i)=>'Client '+(i+1)))
    const panel=addEl(root,'div','','flStrip')
    const clientInfo=addEl(root,'p')
    const weak=action(toolbar(root),'Lowest scoring peer',()=>{
      const models=current().perModel
      client.selectedIndex=models.indexOf(Math.min(...models))
      showClient()
    })
    const details=addEl(root,'details')
    addEl(details,'summary','Payloads, privacy and test protocol')
    const traffic=addEl(details,'p')
    addEl(details,'p','Every client trains locally on its own partition in a single-process CPU simulation. The server methods send one model and receive one update per client. The ring sends each local model to its two neighbors. Payloads exclude transport headers, setup and retries. INT8 uses one four-byte scale per message.')
    addEl(details,'p','Server methods evaluate one shared model. Ring scores average all peer models. Each model sees the same 1,000 public test images. The dashed line shows FP32 FedAvg, or INT8 FedAvg when FP32 FedAvg is selected.')
    addEl(details,'p','Gaussian DP assumes a trusted server and one replaced client in fixed public slots. Clip each decoded update to norm C and add Gaussian noise to the mean with standard deviation 2Cσ/N. The displayed ε covers the selected run through this round under ideal arithmetic, using zCDP at δ = 0.00001. Multiple releases require composition. This is a public-data research simulation.')
    action(toolbar(root),'Save federated report',()=>saveJSON('federated-result.json',r))
    function current(){return runs[method.selectedIndex].history[+slider.value-1]}
    function showClient(){
      const i=client.selectedIndex,n=c.clients,v=current(),ring=v.perModel.length>1
      const names=c.dataset==='MNIST'?Array.from({length:10},(_,i)=>String(i)):
        ['T-shirt','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Boot']
      panel.replaceChildren()
      const labels=j=>r.layout[j].flatMap((count,k)=>count?[names[k]]:[]).join(', ')
      const neighbors=[(i+n-1)%n,(i+1)%n]
      for(const j of ring?[neighbors[0],i,neighbors[1]]:[i]){
        const row=addEl(panel,'div','','flNode')
        addEl(row,'strong','Client '+(j+1))
        r.layout[j].forEach((v,k)=>{
          const cell=addEl(row,'span',String(v))
          cell.title=names[k]+' · '+v+' images'
          cell.style.background=v?'#c3f2e6':'#edf0f8'
        })
      }
      clientInfo.textContent='Training labels for client '+(i+1)+' · '+labels(i)+'. Columns show counts for labels 0–9. '+
        (ring?'Test accuracy · '+pct(v.perModel[i]/1000)+'. Exchanges with clients '+(neighbors[0]+1)+' and '+(neighbors[1]+1)+'.':
        'The shared model is evaluated on the public test set.')
      weak.disabled=!ring
    }
    function go(n){
      slider.value=n
      const run=runs[method.selectedIndex],h=current(),reference=runs.length>1?runs[0]:null
      const amount=bytes(run.encoding,c.clients,n),fp=bytes('FP32',c.clients,n)
      caption.textContent='Round '+n+' of '+c.rounds
      prev.disabled=n===1;end.disabled=next.disabled=n===c.rounds
      cards.replaceChildren()
      for(const [title,value] of [[run.method==='Ring'?'Mean peer accuracy':'Test accuracy',pct(h.accuracy)],['Total payload',size(amount)],['Saved vs FP32',pct(1-amount/fp)]]){
        const tile=addEl(cards,'div')
        addEl(tile,'small',title);addEl(tile,'strong',value)
      }
      graph(plot,run,reference===run?runs[1]:reference,n)
      note.textContent=run.method==='Ring'?'Each peer averages its own local model and the two messages received from its neighbors. There is no central server.':
        run.method==='FedProx'?'FedProx penalizes local drift from the received weights with μ = '+c.mu+'.':'FedAvg averages local changes. Equal client sizes give each update the same weight.'
      traffic.textContent='Through round '+n+' · downloads '+size(h.down*n)+' · uploads '+size(h.up*n)+' · peer traffic '+size(h.peer*n)+'. One message carries '+(run.encoding==='INT8'?'1,974':'7,880')+' bytes.'
      warning.textContent=h.epsilon!==null?'Single Gaussian run · ε ≤ '+(Math.ceil(h.epsilon*100)/100).toFixed(2)+' at δ = 0.00001. Clip norm '+c.clip+', noise multiplier '+c.noise+'. Trusted server only. Fresh runs draw new noise.':
        run.privacy==='Clip only'?'Clipping alone bounds update norms. It provides no differential privacy guarantee.':'This run has no differential privacy guarantee.'
      if(runs.length>1)warning.textContent+=' The comparison includes unprotected models.'
      comparison.replaceChildren()
      const table=addEl(comparison,'table','','flTable')
      function cells(values,tag='td',active=false){
        const tr=addEl(table,'tr','',active?'flActive':'')
        for(const x of values)addEl(tr,tag,x)
      }
      cells(['Run','Accuracy','Payload','ε'],'th')
      for(const a of runs){
        const row=a.history[n-1]
        cells([label(a),pct(row.accuracy),size(bytes(a.encoding,c.clients,n)),row.epsilon===null?'—':(Math.ceil(row.epsilon*100)/100).toFixed(2)],'td',a===run)
      }
      showClient()
    }
    method.onchange=slider.oninput=()=>go(+slider.value)
    client.onchange=showClient
    go(c.rounds)
  }
  async function asset(name){
    const res=await fetch('/demo/assets/'+name)
    assert(res.ok,'Could not load '+name)
    return res
  }
  function open(text=paper?.all||''){
    const root=panel('Federated learning lab'),info=infer(text)
    const c=info.detected&&!info.issues.length?info.config:base
    addEl(root,'style',[
      '.flFields,.flCards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}.flFields select{max-width:100%}',
      '.flCards div{background:#eff0ff;color:#39367c;border-radius:12px;padding:12px}.flCards strong{display:block;font-size:21px;margin-top:5px;font-variant-numeric:tabular-nums}',
      '.flPlot{border-radius:14px;background:#121b33;padding:10px;margin:14px 0}.flPlot svg{display:block;width:100%;height:auto}.flLegend{display:flex;justify-content:center;gap:12px;flex-wrap:wrap;font-size:13px;color:#67e1cd}.flLegend span+span{color:#ffc773}',
      '#publicLab .flSlider{height:24px;width:100%;padding:0;accent-color:#5940c6}.flScroll,.flStrip{overflow:auto}.flTable{text-align:right;width:100%;font-size:14px;font-variant-numeric:tabular-nums}.flTable tr>:first-child{text-align:left}.flTable th,.flTable td{padding:8px 5px;border-bottom:1px solid #dee3f0}.flActive{color:#423492;background:#eeebff;font-weight:bold}',
      '.flNotice{border-left:3px solid #b57514;padding:12px;margin:14px 0;background:#fffaeb;color:#754614;font-size:14px;line-height:1.5}.flNode{display:grid;grid-template-columns:78px repeat(10,minmax(28px,1fr));gap:4px;align-items:center;font-size:13px;margin-bottom:4px}.flNode span{border-radius:6px;color:#203457;text-align:center;padding:7px 0}',
      '@media(max-width:570px){.flFields{grid-template-columns:repeat(2,minmax(0,1fr))}.flCards div{padding:7px}.flCards strong{font-size:15px}.flCards small{font-size:11px}.flFields,.flCards{gap:5px}.flTable td,.flTable th{padding:6px 3px;font-size:12px}}'
    ].join(''))
    addEl(root,'p','Explore recorded CPU simulations on public data. Change the client distribution, compare algorithms and inspect the cost of every communication round.')
    const fields=addEl(root,'div','','flFields')
    const dataset=pick(fields,'Recorded dataset',datasets),part=pick(fields,'Client distribution',parts),seed=pick(fields,'Training seed',seeds)
    dataset.value=c.dataset;part.value=c.partition
    if(seeds.includes(c.seed))seed.value=c.seed
    const view=addEl(root,'div')
    let ticket=0
    async function load(){
      const id=++ticket,d=dataset.value,p=part.value,s=+seed.value
      view.textContent='Checking model scores, label counts and payloads…'
      try{
        const result=check(await (await asset('federated-'+d+'-'+p+'-'+s+'.json')).json())
        if(id!==ticket)return
        const expected={...base,dataset:d,partition:p,seed:s}
        assert(Object.keys(base).every(k=>expected[k]===result.config[k]))
        viewer(view,result,c)
      }catch(e){if(id===ticket)view.textContent=e.message}
    }
    load()
    const imports=addEl(root,'details')
    addEl(imports,'summary','Verify a local federated report')
    const file=addEl(addEl(imports,'label','Choose federated-result.json'),'input')
    file.type='file';file.accept='.json'
    const msg=addEl(imports,'p')
    file.onchange=async()=>{
      try{
        const f=file.files[0]
        assert(f&&f.size<=1000000,'Choose a JSON file up to 1 MB')
        const report=check(JSON.parse(await f.text()))
        ticket++;viewer(view,report)
        view.prepend(Object.assign(document.createElement('h3'),{textContent:'Imported simulation · provenance unverified'}))
        msg.textContent='Checked counts, payloads and accounting arithmetic. Use Python to verify saved models. These checks cannot establish how noise was generated.'
        view.scrollIntoView()
      }catch(e){msg.textContent=e.message}
    }
    action(toolbar(imports),'Restore recorded runs',()=>{msg.textContent='';load()})
    addEl(root,'h3','Prepare a federated run')
    addEl(root,'p','Export a Python 3.12 CPU simulation. Every client participates. IID gives clients equal class counts. Non-IID gives each client two labels. The public demo displays precomputed results.')
    if(info.detected){
      if(info.issues.length)addEl(root,'p',info.issues.join('. ')+'. The form below is a separate public example.','error')
      else if(info.defaults.length)addEl(root,'p','Defaults · '+info.defaults.join(' / '))
    }
    const options=addEl(root,'div','','flFields'),controls={}
    for(const [k,title] of Object.entries({dataset:'Dataset',partition:'Partition',method:'Method',clients:'Clients',rounds:'Rounds',epochs:'Local epochs',mu:'FedProx μ',encoding:'Encoding',privacy:'Privacy',clip:'Clip norm',noise:'Noise multiplier'})){
      const input=pick(options,title,choices[k])
      controls[k]=input;input.value=c[k]
    }
    const input=addEl(addEl(options,'label','Run seed'),'input')
    input.type='number';input.min=0;input.max=2147483647;input.value=c.seed
    const hint=addEl(root,'div','','flNotice')
    function job(){
      const cfg={seed:input.valueAsNumber}
      for(const [k,el] of Object.entries(controls))cfg[k]=typeof base[k]==='number'?+el.value:el.value
      return validate(cfg)
    }
    function sync(){
      const {method,privacy,noise,clip,mu,encoding}=controls
      const all=method.value==='Compare all',ring=method.value==='Ring'
      if(all)encoding.value='FP32'
      encoding.disabled=all
      privacy.disabled=all||ring
      if(privacy.disabled)privacy.value='Off'
      mu.disabled=!all&&method.value!=='FedProx'
      noise.disabled=!all&&privacy.value!=='Gaussian DP'
      clip.disabled=!all&&privacy.value==='Off'
      try{
        const cfg=job(),budget=profiles(cfg).reduce((n,p)=>n+bytes(p[1],cfg.clients,cfg.rounds),0)
        hint.textContent=size(budget)+' total model traffic. '+(all?'Eight public runs, including unprotected models. ':ring?'Peer exchange has no trusted server. ':privacy.value==='Clip only'?'Clipping alone provides no privacy guarantee. ':privacy.value==='Off'?'Privacy off. ':'')+
          (noise.disabled?'':'Gaussian run only · ε ≤ '+(Math.ceil(epsilon(cfg.rounds,cfg.noise)*100)/100).toFixed(2)+' at δ = 0.00001 under the fixed-client model. Fresh noise each run.')
      }catch(e){hint.textContent=e.message}
    }
    for(const el of Object.values(controls))el.onchange=sync
    input.oninput=sync
    dataset.onchange=()=>{controls.dataset.value=dataset.value;sync();load()}
    part.onchange=()=>{controls.partition.value=part.value;sync();load()}
    seed.onchange=()=>{input.value=seed.value;sync();load()}
    sync()
    const actions=toolbar(root),status=addEl(root,'p')
    for(const type of ['Job','Python','Notebook','Dependencies'])action(actions,'Export '+type,async()=>{
      try{
        const cfg=job()
        if(type==='Job')saveJSON('federated-job.json',cfg)
        else if(type==='Dependencies')saveCode('requirements-federated.txt',await (await asset('requirements-federated.txt')).blob())
        else{
          const src=await (await asset('federated_runner.py')).text()
          if(type==='Python')saveCode('federated_runner.py',new Blob([runner(src,cfg)],{type:'text/plain'}))
          else saveJSON('federated.ipynb',notebook(src,cfg,await (await asset('requirements-federated.txt')).text()))
        }
        status.textContent='Exported '+type+' · '+cfg.method+' on '+cfg.dataset
      }catch(e){status.textContent=e.message}
    })
  }
  return {open,infer,plan,validate,check,epsilon,bytes,profiles,runner,notebook}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=federated32
