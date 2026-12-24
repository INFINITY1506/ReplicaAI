const gpuButton=document.createElement('button')
gpuButton.textContent='GPU training'
gpuButton.onclick=()=>openGPU()
readerButton.after(gpuButton)
function gpuPreset(x){
  if(!x||!['mnist','digits'].includes(x.dataset.toLowerCase()))return
  const arch=/\bcnn\b|convolutional neural network/i.test(x.model)?'CNN':/\bmlp\b|multilayer perceptron/i.test(x.model)?'MLP':''
  if(!arch)return
  const p={arch,dataset:x.dataset.toLowerCase()==='mnist'?'MNIST':'Digits'}
  const t=x.training||''
  for(const [key,re] of Object.entries({epochs:/(\d+)\s+epochs?\b/i,batch:/batch size(?: of)?[ :=]+(\d+)/i,lr:/learning rate(?: of)?[ :=]+([\d.]+(?:e-?\d+)?)/i})){
    let v=t.match(re)?.[1]
    if(v)p[key]=Number(v.replace(/\.$/,''))
  }
  const opt=['AdamW','Adam','SGD'].find(s=>t.toLowerCase().includes(s.toLowerCase()))
  if(opt)p.optimizer=opt
  if(/^\d+$/.test(x.seed))p.seed=x.seed
  return p
}
function lossPlot(rows){
  if(!rows.length)return '<p>Training and validation loss will appear after the first epoch.</p>'
  let max=Math.max(.001,...rows.flatMap(d=>[d.loss,d.valLoss]))*1.1
  let svg='<svg viewBox="0 0 400 152" role="img" aria-label="Loss by epoch">'
  for(let i=0;i<=3;i++){
    let y=12+i*38
    svg+='<path stroke="#e6e9f3" d="M43 '+y+'H390"/><text x="1" y="'+(y+4)+'" fill="#6c7890" font-size="11">'+(max*(3-i)/3).toFixed(3)+'</text>'
  }
  for(let [k,color] of [['loss','#6652ed'],['valLoss','#07977d']]){
    let points=rows.map((r,i)=>[43+i*346/Math.max(rows.length-1,1),126-r[k]/max*114])
    svg+='<polyline fill="none" stroke="'+color+'" stroke-width="2.5" points="'+points.map(p=>p.join(',')).join(' ')+'"/>'
    for(const [x,y] of points)svg+='<circle cx="'+x+'" cy="'+y+'" r="2.6" fill="'+color+'"/>'
  }
  return svg+'<text x="41" y="146" fill="#657087" font-size="11">Epoch 1</text><text text-anchor="end" x="390" y="146" fill="#657087" font-size="11">'+rows.length+'</text></svg>'
}
async function openGPU(x,doc){
  show('GPU training','<div id="gpuPanel"><form id="gpuForm"><div class="fields"><label>Dataset<select id="g_dataset"><option>MNIST</option><option>Digits</option></select></label><label>Network<select id="g_arch"><option>CNN</option><option>MLP</option></select></label><label>Optimizer<select id="g_optimizer"><option>Adam</option><option>AdamW</option><option>SGD</option></select></label><label>Learning rate<input required id="g_lr" type="number" min="0.000001" max="0.1" step="any" value="0.001"></label><label>Epochs<input id="g_epochs" required type="number" min="1" max="50" value="5"></label><label>Batch size<select id="g_batch" required><option>32</option><option>64</option><option selected>128</option><option>256</option></select></label><label>Seed<input id="g_seed" required type="number" min="0" max="4294967295" value="42"></label></div><div class="note"><b id="gpuArch"></b><p id="gpuHint"></p></div><small id="gpuSource"></small><button class="primary" id="gpuStart">Start GPU training</button><p role="alert" id="gpuError"></p></form><div><div class="row"><b>Training monitor</b><span class="pill" id="gpuState">Idle</span></div><select aria-label="Training history" id="gpuRuns"></select><div id="gpuLive" aria-live="polite"></div><button id="gpuStop" hidden>Cancel training</button></div></div>')
  const panel=$('gpuPanel'),form=$('gpuForm'),picker=$('gpuRuns'),stop=$('gpuStop'),start=$('gpuStart')
  const fields=['dataset','arch','optimizer','lr','epochs','batch','seed']
  const error=$('gpuError'),live=$('gpuLive')
  const present=()=>modal.open&&panel.isConnected
  function explain(){
    $('gpuArch').textContent=$('g_arch').value==='CNN'?'CNN · 16 and 32 filters':'MLP · 128 hidden units'
    $('gpuHint').textContent=($('g_dataset').value==='MNIST'?'28×28 images. First use downloads 12 MB. ':'8×8 images. Uses bundled data. ')+'Lowest validation loss selects the checkpoint. Test scoring follows training.'
  }
  if(x){
    const preset=gpuPreset(x)
    for(let [k,v] of Object.entries(preset))$('g_'+k).value=v
    $('gpuSource').textContent='Paper suggestions: '+Object.keys(preset).join(', ')+'. Review defaults and the fixed network before training. This is a baseline.'
    const back=document.createElement('button');back.type='button';back.className='link';back.textContent='← Paper analysis';back.onclick=()=>review(doc);form.append(back)
  }
  form.onchange=explain;explain()
  function draw(r){
    const h=r.history,last=h.at(-1),result=r.result
    $('gpuState').textContent=r.status
    stop.hidden=r.status!=='running'
    stop.disabled=false
    start.disabled=r.status==='running'
    picker.disabled=start.disabled
    let html='<div class="note"><b id="stage"></b><p id="device"></p></div><progress max="'+r.config.epochs+'" value="'+h.length+'"></progress>'
    html+='<div class="metrics"><div><small>Epoch</small><strong>'+h.length+'/'+r.config.epochs+'</strong></div><div><small>Validation</small><strong>'+(last?pct(last.valAccuracy):'—')+'</strong></div><div><small>Test</small><strong class="accent">'+(result?pct(result.accuracy):'—')+'</strong></div></div>'
    html+='<div class="chart"><div class="row"><b>Loss</b><small><span class="accent">● Train</span> &nbsp; <span style="color:#07977d">● Validation</span></small></div>'+lossPlot(h)+'</div>'
    const c=r.config
    html+='<small id="runConfig"></small>'
    if(r.sizes)html+='<small>Train / validation / test · '+r.sizes.join(' / ')+'</small>'
    if(result)html+='<div class="note"><b>'+result.correct+' / '+result.tested+' correct · Macro F1 '+result.macroF1.toFixed(4)+'</b><p>Best epoch '+r.bestEpoch+' · '+r.peakMB+' MB peak tensor memory</p></div><a href="/gpu/'+r.id+'/download">Download checkpoint, code and metrics ↓</a>'
    live.innerHTML=html
    if(result){
      const investigate=document.createElement('button')
      investigate.className='primary'
      investigate.textContent='Investigate GPU run'
      investigate.onclick=()=>openInvestigation(r)
      live.append(investigate)
      const research=document.createElement('button')
      research.textContent='Optimize with research agent'
      research.onclick=()=>researchLab(r.config,'GPU run '+r.id.slice(0,8))
      live.append(research)
    }
    $('runConfig').textContent=c.dataset+' · '+c.arch+' · '+c.optimizer+' '+c.lr+' · Batch '+c.batch+' · Seed '+c.seed
    $('stage').textContent=r.stage
    $('device').textContent=[r.device,r.cuda?'CUDA '+r.cuda:'',r.seconds?r.seconds+' s':''].filter(Boolean).join(' · ')
  }
  async function refresh(id){
    try{
      const response=await fetch('/gpu',{cache:'no-store'})
      const list=await response.json()
      if(!present())return
      const r=list.find(a=>a.status==='running')||list.find(a=>a.id===id)||list[0]
      if(!r){picker.hidden=true;live.textContent='Start a run to monitor training here.';return}
      picker.hidden=false
      picker.replaceChildren(...list.map(a=>new Option(a.config.dataset+' · '+a.config.arch+' · '+a.status+' · '+a.id.slice(0,8),a.id)))
      picker.value=r.id;draw(r)
      if(r.status==='running')setTimeout(()=>{if(present())refresh(r.id)},750)
    }catch(e){error.textContent='Could not refresh training history. Reopen GPU training to retry.'}
  }
  picker.onchange=()=>refresh(picker.value)
  stop.onclick=async()=>{stop.disabled=true;try{await api('/gpu/'+picker.value+'/cancel','{}',true)}catch(e){error.textContent=e.message}}
  form.onsubmit=async e=>{
    e.preventDefault();start.disabled=true;error.textContent=''
    try{
      const cfg=Object.fromEntries(fields.map(k=>[k,$('g_'+k).value]))
      const r=await api('/gpu/start',JSON.stringify(cfg),true)
      await refresh(r.id)
    }catch(e){error.textContent=e.message;start.disabled=false}
  }
  await refresh()
}
