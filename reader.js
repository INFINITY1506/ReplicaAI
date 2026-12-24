const modal=$('modal')
let latest,reading=false
const readerButton=document.createElement('button')
readerButton.textContent='Analyze paper'
readerButton.className='primary'
readerButton.onclick=importPaper
document.querySelector('.hero').append(readerButton)
const reopen=document.createElement('button')
reopen.textContent='View analysis'
reopen.onclick=()=>review(latest)
reopen.hidden=true
readerButton.after(reopen)
const status=document.querySelector('.status')
async function checkModel(){
  let ready=false
  try{ready=(await (await fetch('/model')).json()).ready}catch{}
  status.textContent=ready?'Qwen2.5 14B · Local':'Local CPU · AI offline'
  if(ready){let dot=document.createElement('i');dot.className='dot';status.prepend(dot)}
  return ready
}
checkModel()
function importPaper(){
  if(reading){show('Reading paper','<p>Qwen is analyzing the paper locally. You can close this window and return when the analysis is ready.</p>');return}
  show('Analyze a paper','<label>Analysis method<select id="mode"><option value="ai">Local AI · Qwen2.5 14B</option><option value="quick">Quick scan · Pattern matching</option></select></label><p id="availability">Checking Ollama…</p><hr><label>Upload a text PDF<input type="file" accept=".pdf" id="file"></label><p>Up to 12 MB and 60 pages. Pasted text takes priority.</p><textarea id="passage" aria-label="Paper text" placeholder="Paste the abstract, methods and results here…"></textarea><p id="err" role="alert"></p><button class="primary" id="parse">Analyze paper</button>')
  const btn=$('parse'),mode=$('mode')
  awaitReady()
  async function awaitReady(){
    const ok=await checkModel()
    if(btn===$('parse'))$('availability').textContent=ok?'Local model ready. Review extracted claims against the original paper.':'Start Ollama with qwen2.5:14b installed, or choose Quick scan.'
    return ok
  }
  mode.onchange=()=>btn.textContent=mode.value==='ai'?'Analyze paper':'Extract settings'
  btn.onclick=async()=>{
    const file=$('file').files[0],s=$('passage').value.trim(),body=new FormData(),ai=mode.value==='ai'
    if(!s&&!file)return $('err').textContent='Add a PDF or some text.'
    if(s)body.append('text',s);else body.append('paper',file)
    body.append('mode',mode.value)
    reading=true;btn.disabled=mode.disabled=$('file').disabled=$('passage').disabled=true
    btn.textContent=readerButton.textContent=ai?'Analyzing locally…':'Scanning…'
    $('err').textContent=ai?'The first run may take a minute while the model loads.':''
    try{
      const data=await api('/extract',body)
      if(ai){
        latest=data.analysis;latest.source=file&&!s?file.name:'Pasted text'
        reopen.hidden=false
        if(btn===$('parse')||$('heading').textContent==='Reading paper')review(latest)
        return
      }
      if(btn!==$('parse'))return
      const f=data.fields,p={title:s?s.slice(0,100):file.name,scale:'Raw',seed:42,...f}
      if(!f.param&&f.model!=='Gaussian NB')p.param=f.model==='Decision tree'?5:1
      const defaults=['scale','seed','param'].filter(k=>p[k]!=null&&f[k]==null)
      p.notes=data.notes.concat(defaults.length?'Defaults to check: '+defaults.join(', '):'Verify all settings.').join(' ')
      load(p);empty('Review settings and fill in missing values before running.');modal.close()
    }catch(e){
      if(btn===$('parse'))$('err').textContent=e.message
      else $('notice').textContent=e.message
    }finally{
      reading=false;readerButton.textContent='Analyze paper'
      if(btn===$('parse')){
        btn.disabled=mode.disabled=$('file').disabled=$('passage').disabled=false
        mode.onchange()
      }
    }
  }
}
function review(doc){
  show('Paper analysis','<div id="analysisBody"></div>')
  const root=$('analysisBody')
  function add(tag,text,parent=root,cls=''){
    const el=document.createElement(tag);el.textContent=text;el.className=cls;parent.append(el);return el
  }
  add('small',doc.engine+' · '+doc.seconds+' s · '+doc.source)
  add('h2',doc.title||doc.source)
  if(doc.partial||doc.used.length<doc.pages)add('div','Partial coverage. Selected text from pages '+doc.used.join(', ')+' of '+doc.pages+' was analyzed. Other details may be missing.',root,'note')
  for(let [label,key] of [['Research question','objective'],['Method','method'],['Key mathematics','equations']]){
    if(doc[key]){add('b',label);add('p',doc[key])}
  }
  if(doc.limitations.length){
    add('b','Possible issues to verify')
    const questions=new Set()
    for(let l of doc.limitations){
      if(doc.training_sources?.length&&/optimizer|learning rate|batch size|training detail|hyperparameter/i.test(l)){
        questions.add('Check the training passages below to see which settings apply to each experiment.')
      }else questions.add(l)
    }
    for(let q of questions)add('p','• '+q)
  }
  if(doc.training_sources?.length){
    const training=add('details','')
    add('summary','Training passages ('+doc.training_sources.length+')',training)
    for(const t of doc.training_sources)add('blockquote','p. '+t.page+' · “'+t.quote+'”',training)
  }
  add('hr','')
  add('b','Experiments · '+doc.experiments.length)
  add('p','AI suggestions need review. Each quoted passage was found in the source. Check that it supports the correct experiment.')
  if(!doc.experiments.length)add('p','No experiment identified. Try a more specific passage with methods and results.')
  doc.experiments.forEach((x,i)=>{
    const box=add('div','',root,'source')
    add('strong',(i+1)+'. '+(x.model||'Unknown model')+' · '+(x.dataset||'Unknown dataset'),box)
    add('p',[x.protocol,x.scale,x.param?'Parameter '+x.param:'',x.seed?'Seed '+x.seed:''].filter(Boolean).join(' · '),box)
    add('p',[x.metric,x.score].filter(Boolean).join(' '),box,'accent')
    add('p',x.training,box)
    if(x.evidence.length){
      const det=add('details','',box)
      add('summary','Source passages ('+x.evidence.length+')',det)
      for(let e of x.evidence)add('blockquote','p. '+e.page+' · “'+e.quote+'”',det)
    }
    if(x.unsupported.length)add('p','Outside the verified runner. Missing or unsupported: '+x.unsupported.join(', '),box)
    else{
      let f=x.fields
      const missing=keys.filter(k=>!(k in f)&&!(k==='param'&&f.model==='Gaussian NB'))
      if(missing.length)add('p','Confirm or supply: '+missing.join(', '),box)
      add('button','Review in workspace →',box,'primary').onclick=()=>{
        latest=doc;reopen.hidden=false
        load({title:doc.title||doc.source,notes:'Qwen suggestion '+(i+1)+'. '+(missing.length?'Check missing values: '+missing.join(', '):'Verify against source.'),ai:doc,selected:i,...f})
        empty('Confirm the suggested configuration before running.');modal.close()
        $('setup').scrollIntoView({block:'center'})
      }
    }
    if(x.model||doc.method)add('button','Draft Python with Qwen',box).onclick=()=>draftProject(doc,x)
    if(gpuPreset(x))add('button','Review GPU settings',box).onclick=()=>openGPU(x,doc)
  })
  add('button','Export analysis JSON').onclick=()=>{
    const a=document.createElement('a')
    a.href=URL.createObjectURL(new Blob([JSON.stringify(doc,null,2)],{type:'application/json'}))
    a.download='ReplicaAI-analysis.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)
  }
  modal.scrollTop=0
}
