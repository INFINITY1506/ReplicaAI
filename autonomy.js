const autoBtn=document.createElement('button')
autoBtn.textContent='Search & reproduce'
autoBtn.className='primary'
readerButton.className=''
readerButton.before(autoBtn)
autoBtn.onclick=()=>openLab()
let lastAuto=null,autoRunning=false
function openLab(mode='run'){
  show('Search & reproduce','<div id="autoPanel"></div>')
  modal.scrollTop=0
  const root=$('autoPanel'),add=invElement
  function btn(parent,label,fn,cls=''){
    const b=add(parent,'button',label,cls);b.onclick=fn;return b
  }
  function link(parent,text,url){
    const a=add(parent,'a',text);a.href=url;a.target='_blank';a.rel='noopener';return a
  }
  const tabs=add(root,'div','','controls'),panel=add(root,'div','')
  const actions=[['run','Reproduce'],['search','Find evidence'],['scores','Retrieval benchmark']]
  if(lastAuto)actions.push(['last','Last result'])
  for(const [k,label] of actions)btn(tabs,label,()=>openLab(k),k===mode?'active':'')
  if(mode==='scores'){scores();return}
  if(mode==='last'){report(lastAuto);return}
  if(autoRunning){add(panel,'p','A local job is running. Reopen this panel to view the result.');return}
  const run=mode==='run'
  add(panel,'p',run?'Retrieve relevant passages, extract a supported classification experiment, then run and verify its generated Python.':'Rank passages in your document using section text, neural embeddings and a cross-encoder.')
  const controls=add(panel,'div','','controls')
  const src=add(controls,'select','');src.setAttribute('aria-label','Document source')
  for(const [k,label] of [['example','Published example · COFI'],['pdf','Upload PDF'],['text','Paste text']])src.add(new Option(label,k))
  const srcLink=link(controls,'Original paper ↗','https://www.cs.bilkent.edu.tr/~guvenir/publications/CSAIJ_29_3_263.pdf#page=16')
  const file=add(panel,'input','');file.type='file';file.accept='.pdf';file.setAttribute('aria-label','Text PDF')
  const excerpt=add(panel,'textarea','');excerpt.placeholder='Paste one experiment with its reported accuracy, scaling and evaluation protocol.'
  const info=add(panel,'p','')
  const question=add(panel,'input','');question.placeholder='Which evaluation method and datasets are used?';question.maxLength=500;question.hidden=run
  const label=add(panel,'div','','controls')
  const opt=add(label,'label','Allow a raw-feature baseline for supported 1-NN tables when scaling is unspecified.')
  const raw=document.createElement('input');raw.type='checkbox';opt.prepend(raw);opt.hidden=!run
  if(!run)label.remove()
  function update(){
    srcLink.hidden=src.value!=='example';file.hidden=src.value!=='pdf';excerpt.hidden=src.value!=='text'
    raw.checked=src.value==='example'
    info.textContent=src.value==='example'?'The example loads a published PDF from Bilkent University and caches it locally.':src.value==='pdf'?'Use a searchable PDF up to 12 MB and 60 pages.':'Paste a passage up to 180,000 characters.'
  }
  src.onchange=update;update()
  const more=add(panel,'details','')
  add(more,'summary','What can run automatically?')
  add(more,'p','The CPU runner supports Iris, Wine, WDBC and scikit-learn Digits. A single clearly stated method must specify KNN, logistic regression, a decision tree or Gaussian naive Bayes. Include the model parameter, scaling, evaluation, accuracy and seed where applicable. The table reader also supports paired accuracy and memory columns for Iris and Wine 1-NN. Source content is never executed.')
  const err=add(panel,'p','');err.setAttribute('role','alert')
  const go=btn(panel,run?'Run reproduction':'Search document',async()=>{
    const f=new FormData()
    if(src.value==='pdf'&&!file.files[0])return err.textContent='Select a PDF.'
    if(src.value==='text'&&!excerpt.value.trim())return err.textContent='Paste some text.'
    if(!run&&!question.value.trim())return err.textContent='Enter a question.'
    f.append('source',src.value);f.append('action',mode);f.append('query',question.value);f.append('baseline',raw.checked?'yes':'no')
    if(src.value==='pdf')f.append('paper',file.files[0])
    if(src.value==='text')f.append('text',excerpt.value)
    err.textContent='Working locally. Model loading can take a moment…'
    const progress=add(panel,'progress','')
    go.disabled=true;autoRunning=true;autoBtn.textContent='Processing…'
    try{
      lastAuto=await api('/autonomy',f)
      if(panel.isConnected&&modal.open)report(lastAuto)
    }catch(e){err.textContent=e.message}
    finally{progress.remove();go.disabled=false;autoRunning=false;autoBtn.textContent='Search & reproduce'}
  },'primary')
  function report(d){
    panel.replaceChildren()
    add(panel,'small',d.source+' · '+d.pageCount+' page(s)')
    if(d.status==='search')add(panel,'h3',d.questions[0])
    if(d.issues.length){
      const note=add(panel,'div','','note')
      add(note,'b','Review required · no experiment executed')
      add(note,'p',d.issues.join(' '))
      add(note,'p','Use a clearer passage or check the experiment settings in the workspace.')
    }
    for(const item of d.runs){
      let cfg=item.config,v=item.verification,r=v.results
      const card=add(panel,'div','','source')
      const title=add(card,'div','','row')
      add(title,'strong',cfg.dataset+' · '+cfg.model+' · '+cfg.protocol)
      add(title,'small',v.passed?'✓ '+v.checks+' runner checks matched':'Runner mismatch','pill')
      const metrics=add(card,'div','','metrics')
      for(const [key,val] of [['Reported',pct(cfg.target)],['Measured',pct(r.accuracy)],['Gap',signed(r.gap)+' pp']]){
        const m=add(metrics,'div','');add(m,'small',key);add(m,'strong',val)
      }
      add(card,'p',r.correct+' / '+r.tested+' correct · Scaling toggled: '+pct(r.alternative)+' · Macro F1 '+r.macroF1.toFixed(4))
      add(card,'p',item.assumptions.join(' '))
      const evidence=add(card,'details','')
      add(evidence,'summary','Source settings · p. '+item.pages.join(', '))
      add(evidence,'pre',item.evidence.join('\n')+'\n'+JSON.stringify(cfg,null,2))
      if(v.warnings)add(card,'p',v.warnings)
      const bar=add(card,'div','','controls')
      btn(bar,'Start research study',()=>researchLab(cfg,d.source))
      btn(bar,'Inspect in workspace',()=>{
        load({...cfg,title:d.source,notes:item.assumptions.join(' ')})
        empty('Settings loaded from the reproduction. Run again to open the full investigation workflow.')
        modal.close()
      })
      btn(bar,'Download Python project',async e=>{
        const b=e.currentTarget;b.disabled=true
        try{
          const data=await api('/code/generate',JSON.stringify(cfg),true)
          if(data.digest!==v.digest)throw Error('Generated code has changed. Repeat the run.')
          saveCode('ReplicaAI-'+cfg.dataset+'.zip',new Blob([Uint8Array.from(atob(data.archive),c=>c.charCodeAt(0))],{type:'application/zip'}))
        }catch(ex){add(card,'p',ex.message)}finally{b.disabled=false}
      })
    }
    if(d.runs.length)add(panel,'p','Runner checks compare two local implementations. The numerical gap compares against the paper. Neither confirms an identical research protocol.')
    const bar=add(panel,'div','','controls')
    btn(bar,'Export evidence JSON',()=>saveCode('ReplicaAI-evidence.json',new Blob([JSON.stringify(d,null,2)],{type:'application/json'})))
    btn(bar,'New document',()=>openLab(mode==='search'?'search':'run'),'link')
    const passages=add(panel,'details','');passages.open=!d.runs.length
    add(passages,'summary','Retrieved passages · '+d.passages.length)
    for(const p of d.passages){
      const el=add(passages,'div','','source')
      add(el,'b','Page '+p.page+' · passage '+(p.id+1))
      add(el,'p',p.text)
    }
    modal.scrollTop=0
  }
  async function scores(){
    panel.textContent='Loading the saved benchmark…'
    try{
      const d=await (await fetch('/semantic-results')).json()
      panel.replaceChildren()
      const bar=add(panel,'div','','controls')
      const pick=add(bar,'select','');pick.setAttribute('aria-label','Evaluation cohort')
      pick.add(new Option('All 888 questions','full'));pick.add(new Option('One per paper · 276','paired'))
      link(bar,'QASPER ↗','https://aclanthology.org/2021.naacl-main.365/')
      const out=add(panel,'div','')
      function refresh(){
        const rows=d[pick.value],first=rows[0],last=rows.at(-1)
        out.replaceChildren()
        add(out,'h3','Evidence retrieval · '+first.papers+' research papers')
        add(out,'p','Same questions and human evidence as Phase 7. Hit@1 measures how often the first passage matches. Hit@5 checks any of the first five.')
        const table=add(add(out,'div','','scroll'),'table','')
        const header=add(table,'tr','')
        for(let label of ['Method','Top hits','Hit@1','Hit@5','MRR@5','Δ Hit@1'])add(header,'th',label)
        for(let r of rows){
          const line=add(table,'tr','')
          for(let val of [r.method,r.correct+' / '+r.n,pct(100*r.hit1),pct(100*r.hit5),r.mrr.toFixed(3),r===first?'Baseline':signed(100*r.delta)+' pp'])add(line,'td',val)
          const fill=add(add(line.children[2],'div','','track'),'div','','fill');fill.style.width=pct(100*r.hit1)
        }
        const info=add(out,'div','','note')
        add(info,'b',(last.correct-first.correct)+' additional top matches')
        add(info,'p','Paired 95% bootstrap interval for the Hit@1 change: '+last.deltaCI.map(x=>signed(x*100)).join(' to ')+' pp. Resampled whole papers 2,000 times.')
        add(out,'p','Dense uses BGE embeddings. Hybrid combines dense and TF-IDF ranks. MiniLM reranks the top 20 hybrid candidates. This evaluates passage selection only.')
        if(d.comparison){
          const [a,b]=d.comparison.metrics
          add(out,'h3','Same Qwen model · '+a.n+' papers')
          add(out,'p','With the same prompt and one question per paper, Qwen2.5 14B selected the correct passage first '+a.correct+' times with the Phase 7 shortlist and '+b.correct+' times with the Phase 8 shortlist. Change: '+signed(b.delta*100)+' pp (95% interval '+b.deltaCI.map(x=>signed(x*100)).join(' to ')+' pp). Failed calls: '+b.failures+'.')
        }
        btn(out,'Download study JSON',()=>saveCode('semantic-results.json',new Blob([JSON.stringify(d)],{type:'application/json'})))
      }
      pick.onchange=refresh;refresh()
    }catch{panel.textContent='Run python semantic.py to build the study.'}
  }
}
if(location.hash==='#reproduce')openLab()
if(location.hash==='#retrieval')openLab('scores')
