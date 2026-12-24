const labLink=document.createElement('button')
labLink.textContent='Discovery'
agentLink.before(labLink)
labLink.onclick=()=>openDiscovery()
function openDiscovery(){
  show('Scientific discovery','<div id="lab"><div id="labTabs" class="toolbar"></div><div id="labBody"></div></div>')
  modal.scrollTop=0
  const add=invElement,root=$('labBody'),tabs=$('labTabs')
  const btn=(parent,title,fn,cls='')=>{let b=add(parent,'button',title,cls);b.onclick=fn;b.type='button';return b}
  function link(el,label,href){const a=add(el,'a',label);a.href=href;a.target='_blank';a.rel='noopener';return a}
  function select(el,label,items){const s=add(el,'select','');s.setAttribute('aria-label',label);items.forEach(([v,t])=>s.add(new Option(t,v)));return s}
  const interval=arr=>arr.map(v=>signed(v*100)).join(' to ')+' pp'
  let rev=0,meta,selected=null
  async function get(url){const r=await fetch(url,{cache:'no-store'});if(!r.ok)throw Error('Could not retrieve this study.');return await r.json()}
  const toolbar=parent=>add(parent,'div','','toolbar')
  const back=()=>tab(0)
  const views=[studies,design,library]
  ;['Studies','New hypothesis','Knowledge base'].forEach((label,i)=>btn(tabs,label,()=>tab(i)))
  async function tab(which){
    const token=++rev
    Array.from(tabs.children).forEach((b,i)=>b.classList.toggle('chosen',i===which))
    root.textContent='Loading…'
    try{
      meta=await get('/discovery')
      if(rev!==token||!root.isConnected||!modal.open)return
      root.replaceChildren()
      await views[which](token)
    }catch(e){if(token===rev)root.textContent=e.message}
  }
  function design(){
    add(root,'h2','Design a retrieval experiment')
    add(root,'p','Propose three ways to reorder the top five passages in NLP papers. Select the strongest rule on development questions by Hit@1, then reciprocal rank. The agent never runs code written by a model.')
    const form=add(root,'div','','box')
    add(form,'b','Research focus')
    const focus=select(form,'Research focus',meta.focus.map(f=>[f,f.charAt(0).toUpperCase()+f.slice(1)]))
    function checkbox(text,checked){
      let label=add(form,'label',text),box=document.createElement('input')
      box.type='checkbox';box.checked=checked;label.prepend(box);return box
    }
    const ai=checkbox('Generate proposals with Qwen2.5 14B · local rules if unavailable',true)
    const test=checkbox('Use the held-out QASPER test once after freezing the plan',false)
    test.disabled=meta.locked
    add(form,'p',meta.locked?'The test split was already reserved. New studies are exploratory and use development data only.':'Selecting the test split reserves it permanently for one finalized study in this installation. This requires the Phase 8 models.')
    add(root,'small','The model receives only development summaries and earlier development proposals. No novelty claim is made.')
    const message=add(root,'p','')
    btn(root,'Launch autonomous study',async e=>{
      const b=e.currentTarget;b.disabled=true
      try{
        const data=await api('/discovery/start',JSON.stringify({focus:focus.value,ai:ai.checked,test:test.checked}),true)
        selected=data.id;back()
      }catch(err){message.textContent=err.message;b.disabled=false}
    },'primary')
  }
  async function studies(token){
    const s=meta.studies.find(x=>x.id===selected)||meta.studies.find(x=>x.status==='running')||meta.studies.find(x=>x.test&&x.status==='completed')||meta.studies[0]
    if(!s){design();return}
    const nav=toolbar(root)
    const picker=select(nav,'Discovery studies',meta.studies.map(x=>[x.id,(x.test?'Held-out':'Development')+' · '+x.focus+' · '+new Date(x.created).toLocaleString()]))
    picker.className='flex';picker.value=s.id;picker.onchange=()=>{selected=picker.value;back()}
    const url='/discovery/'+s.id
    if(s.status==='running'){
      add(root,'h3',s.stage)
      const bar=add(root,'progress','')
      if(s.total){bar.max=s.total;bar.value=s.done}
      add(root,'p',s.total?s.done+' of '+s.total+' papers processed':'Working locally. You can close this window and return.')
      btn(root,'Cancel study',async e=>{e.currentTarget.disabled=true;await api(url+'/cancel','{}',true)},'link')
      setTimeout(()=>{if(token===rev&&root.isConnected&&modal.open)back()},1200)
      return
    }
    if(s.status!=='completed'){add(root,'p',s.stage);return}
    const d=await get(url+'/summary')
    if(token!==rev)return
    link(nav,'Read paper ↗',url+'/paper')
    link(nav,'Export study ↓',url+'/archive')
    const a=d.primary,base=d.metrics.at(-2),best=d.metrics.at(-1)
    const card=add(root,'div','','summary')
    add(card,'div',a?'Held-out result · '+a.outcome:'Exploratory result · development data','label')
    add(card,'h2',d.winner.id+' · '+d.winner.signals.join(' + '))
    const metrics=add(card,'div','','metrics')
    for(const [k,v] of [['MiniLM baseline',pct(base.hit1*100)],['Selected rule',pct(best.hit1*100)],['Change',signed(best.delta*100)+' pp'],a?['Exact p-value',a.p.toFixed(4)]:['Questions',best.n]]){
      const cell=add(metrics,'div','');add(cell,'small',k);add(cell,'strong',v)
    }
    if(a){
      add(card,'p','95% paired interval: '+interval(a.ci)+'. '+(a.outcome==='Inconclusive'?'No clear evidence of improvement. Keep the baseline.':a.outcome==='Declined'?'The rule performed worse. Keep the baseline.':'The rule improved retrieval on this split. Validate on another corpus.'))
      const bar=add(card,'div','','bars')
      for(let [field,color] of [['wins','#05866d'],['ties','#d6dbec'],['losses','#d56b3c']]){
        const seg=add(bar,'span','');seg.style.background=color;seg.style.width=(a[field]/a.n*100)+'%'
      }
      add(card,'small',a.wins+' corrected · '+a.ties+' unchanged · '+a.losses+' lost · '+a.n+' papers')
    }else add(card,'p','Development data determined the winner. This score cannot confirm a discovery.')
    add(root,'h3','Controlled comparison')
    const table=add(add(root,'div','','scroll'),'table',''),tr=add(table,'tr','')
    for(const name of ['Ranking','First hits','Hit@1','Hit@5','MRR@5'])add(tr,'th',name)
    for(let row of d.metrics){
      const line=add(table,'tr','')
      for(const value of [({'Section-aware':'TF-IDF + headings',Dense:'BGE embeddings',Hybrid:'Rank fusion',Reranked:'MiniLM baseline',Candidate:'Selected rule'})[row.method],row.correct+' / '+row.n,pct(row.hit1*100),pct(100*row.hit5),row.mrr.toFixed(3)])add(line,'td',value)
    }
    add(root,'p','Hit@1 counts questions with human evidence in first place. All methods use the same questions. The selected rule can only reorder the five MiniLM passages.')
    add(root,'h3','Hypotheses tested on development data')
    for(const x of d.dev){
      let box=add(root,'details','','box')
      add(box,'summary',x.rule.id+' · '+x.rule.signals.join(' + ')+' · '+x.metrics.correct+' / '+x.metrics.n+(x.rule.id===d.winner.id?' · selected':''))
      add(box,'p',x.rule.reason)
      add(box,'small',x.rule.source+' · '+x.rule.strength+' bonus · '+x.rule.signals.map(k=>d.plan.features[k]).join(' and '))
    }
    const plan=add(root,'details','')
    add(plan,'summary','Frozen protocol & provenance')
    add(plan,'p',d.plan.selection+' '+(a?d.plan.primary+' '+d.plan.eligibility:'No confirmatory test.'))
    add(plan,'p','Frozen '+new Date(d.plan.frozenAt).toLocaleString()+' · Local SHA-256')
    add(plan,'div',d.planDigest,'hash')
    link(plan,'QASPER source ↗','https://aclanthology.org/2021.naacl-main.365/')
  }
  async function library(){
    const bar=toolbar(root)
    const q=add(bar,'input','','flex');q.type='search';q.placeholder='Find papers, signals, studies or notes';q.setAttribute('aria-label','Search library')
    const kind=select(bar,'Record type',[['','All types'],...['Paper','Hypothesis','Experiment','Note'].map(k=>[k,k])])
    btn(bar,'Add note',note)
    const area=add(root,'div','')
    let offset=0,seq=0
    async function draw(){
      const token=++seq
      const data=await get('/discovery/library?'+new URLSearchParams({q:q.value,kind:kind.value,offset}))
      if(token!==seq)return
      area.replaceChildren()
      const pager=toolbar(area)
      add(pager,'small',data.count+' records · page '+(offset/12+1))
      btn(pager,'Previous',()=>{offset-=12;draw()}).disabled=offset===0
      btn(pager,'Next',()=>{offset+=12;draw()}).disabled=offset+12>=data.count
      btn(pager,'Refresh index',async()=>{await api('/discovery/reindex','{}',true);draw()},'link')
      for(const x of data.items){
        const card=add(area,'div','','box')
        add(card,'div',x.kind,'label');add(card,'b',x.title);add(card,'p',x.body)
        if(x.kind==='Paper')link(card,'arXiv ↗','https://arxiv.org/abs/'+x.ref)
        if(x.kind==='Hypothesis')btn(card,'View study',()=>{selected=x.ref;back()},'link')
        if(x.kind==='Experiment')link(card,'Experiment archive ↓','/research/'+x.ref+'/download')
      }
    }
    function note(){
      seq++;area.replaceChildren()
      const title=add(area,'input','');title.placeholder='Note title';title.maxLength=150
      const body=add(area,'textarea','');body.placeholder='Observation or future experiment';body.maxLength=3000
      const msg=add(area,'p','')
      btn(area,'Save locally',async()=>{
        try{await api('/discovery/library',JSON.stringify({title:title.value,body:body.value}),true);kind.value='Note';q.value='';offset=0;draw()}catch(err){msg.textContent=err.message}
      },'primary')
      btn(area,'Cancel',draw,'link')
    }
    q.oninput=kind.onchange=()=>{offset=0;draw()}
    await draw()
  }
  back()
}
if(location.hash==='#discovery')openDiscovery()
