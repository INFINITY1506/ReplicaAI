const paperButton=document.createElement('button')
paperButton.textContent='Papers'
suiteButton.before(paperButton)
paperButton.onclick=()=>openPapers()
function openPapers(id){
  show('Paper evaluation','<div id="papers"><div class="controls"><select id="studyHistory" aria-label="Study history"></select><button id="newStudy" class="primary">New study</button><a id="studyDownload" hidden>Export study ↓</a></div><div id="studyView"></div></div>')
  modal.scrollTop=0
  const add=invElement,root=$('studyView'),picker=$('studyHistory'),create=$('newStudy'),download=$('studyDownload')
  const models=['qwen2.5:14b','qwen3-coder:30b']
  const btn=(parent,text,action,cls='')=>{let b=add(parent,'button',text,cls);b.onclick=action;return b}
  const link=(parent,text,url)=>{let a=add(parent,'a',text);a.href=url;a.target='_blank';a.rel='noopener';return a}
  const choice=(parent,label,options)=>{let s=add(parent,'select','');s.setAttribute('aria-label',label);for(let [v,t] of options)s.add(new Option(t,v));return s}
  let revision=0
  function setup(){
    revision++;download.hidden=true;root.replaceChildren()
    add(root,'h3','Evaluate research evidence retrieval')
    add(root,'p','Compare four retrieval methods across the QASPER development set. Optional local models each choose one passage from the same five candidates. One question per eligible paper is selected deterministically.')
    const controls=add(root,'div','','controls')
    const engine=choice(controls,'Local models',[['both','Both Qwen models'],['0',models[0]],['1',models[1]],['none','Retrieval only']])
    const count=choice(controls,'Paired cohort',[[60,'60 papers'],[120,'120 papers'],[281,'All eligible papers']])
    const msg=add(root,'p','First use downloads approximately 11 MB of public research data. Model runs use local Ollama. Keep the server running until the study finishes.')
    const actions=add(root,'div','','controls')
    btn(actions,'Start study',async e=>{
      const b=e.currentTarget;b.disabled=true
      const selected=engine.value==='both'?models:engine.value==='none'?[]:[models[Number(engine.value)]]
      try{
        let data=await api('/studies/start',JSON.stringify({models:selected,count:Number(count.value)}),true)
        refresh(data.id)
      }catch(err){msg.textContent=err.message;b.disabled=false}
    },'primary')
    if(picker.value)btn(actions,'Back to results',()=>refresh(picker.value))
  }
  function render(d){
    download.hidden=false;download.href='/studies/'+d.id+'/export'
    const paired=new Set(d.selected),papers=Object.keys(d.papers)
    const subset=d.rows.filter(r=>paired.has(r.qid))
    root.replaceChildren()
    const head=add(root,'div','','row')
    link(head,'QASPER · Development set v0.3 ↗','https://aclanthology.org/2021.naacl-main.365/')
    add(head,'small',d.seconds.toFixed(1)+' s · '+d.models.length+' local models')
    const cards=add(root,'div','','cards')
    for(let [value,label] of [[papers.length,'Papers indexed'],[d.full[0].papers,'Eligible papers'],[d.rows.length+' / '+d.totalQuestions,'Scored questions'],[subset.length,'Paired papers']]){
      let card=add(cards,'div','');add(card,'b',value);add(card,'small',label)
    }
    let tabs=add(root,'div','','controls'),body=add(root,'div','')
    function select(i){
      Array.from(tabs.children).forEach((b,j)=>b.classList.toggle('selected',i===j))
      body.replaceChildren()
      if(i===2)explorer()
      else if(i===3)methods()
      else scores(i===0)
    }
    ;['Paired comparison','Full corpus','Paper explorer','Method'].forEach((s,i)=>btn(tabs,s,()=>select(i)))
    function scores(isPaired){
      const rows=isPaired?d.paired:d.full,baseline=isPaired?'Section-aware':'Unigrams'
      const ref=rows.find(r=>r.method===baseline)
      add(body,'h3',isPaired?'One question per selected paper':'All eligible questions')
      add(body,'p','Hit@1 counts questions where the first passage matches human evidence. Differences are in percentage points relative to '+baseline+'.')
      const wrap=add(body,'div','','scroll'),table=add(wrap,'table','')
      const head=add(add(table,'thead',''),'tr','')
      for(let name of ['Method','Top hits','Hit@1','95% interval','Hit@5','MRR@5','Δ pp','Failures'])add(head,'th',name)
      const content=add(table,'tbody','')
      for(let r of rows){
        const tr=add(content,'tr','')
        add(tr,'td',r.method)
        add(tr,'td',r.correct+' / '+r.n)
        const measure=add(add(tr,'td',''),'div','','measure')
        const bar=add(add(measure,'div','','track'),'div','','fill')
        bar.style.width=(r.hit1*100)+'%';bar.style.background=d.models.includes(r.method)?'#0e987d':'#695be8'
        add(measure,'b',pct(100*r.hit1))
        add(tr,'td',r.ci.map(v=>(100*v).toFixed(1)).join('–')+'%')
        add(tr,'td',pct(r.hit5*100))
        add(tr,'td',r.mrr.toFixed(3))
        add(tr,'td',r===ref?'Base':signed(100*r.delta))
        add(tr,'td',r.failures)
      }
      const note=add(body,'div','','note')
      if(isPaired){
        let missing=subset.filter(r=>!r.rankings['Section-aware'].some(i=>r.gold.includes(i))).length
        add(note,'b','Shortlist coverage')
        add(note,'p',missing+' of '+subset.length+' questions had no matching evidence among the five candidates. Reranking alone cannot fix those misses.')
      }else{
        add(note,'b','Coverage limits')
        add(note,'p',(d.totalQuestions-d.rows.length)+' questions lacked a matched answerable body passage. Papers with no eligible questions stay in the index.')
      }
      const details=add(body,'details','')
      add(details,'summary','Paired differences and uncertainty')
      add(details,'p','95% percentile intervals from 2,000 paired resamples of whole papers. These intervals describe this development set.')
      for(let r of rows.filter(r=>r!==ref))add(details,'p',r.method+' · '+signed(r.delta*100)+' pp (95% interval '+r.deltaCI.map(x=>signed(x*100)).join(' to ')+' pp)')
      add(body,'small','This measures passage retrieval. It does not score answer correctness or experimental reproduction.')
    }
    function methods(){
      add(body,'h3','What was evaluated')
      for(let text of [
        'The corpus is the QASPER v0.3 development split. Body paragraphs are deduplicated after whitespace normalization. A match is any exact annotated paragraph from an answerable annotation. Abstracts, figures and captions are excluded.',
        'Position uses document order. Unigrams ranks individual words by TF-IDF cosine similarity. Bigrams adds word pairs. Section-aware adds section headings. The vocabulary is fit independently per paper.',
        'The paired sample uses a fixed hash order on question and paper IDs. Each local model sees the same question and the first 700 characters of each candidate, plus up to 100 characters of its heading. The chosen passage moves to first place. Model failures count as misses.',
        'Hit@5 measures whether any of the five passages matches the reference. MRR@5 averages reciprocal rank of the first match, with zero for a miss. Human annotations may omit other valid passages.',
        'The development sample and expanded run overlap. They are not independent replications. Download the study for version information, scores, passage indices and a Python verifier.'
      ])add(body,'p',text)
      link(body,'Dataset paper and citation ↗','https://aclanthology.org/2021.naacl-main.365/')
    }
    function explorer(){
      const controls=add(body,'div','','controls')
      const search=add(controls,'input','')
      search.placeholder='Search title or arXiv ID';search.setAttribute('aria-label','Search papers')
      const filter=choice(controls,'Paper filter',[['paired','Paired papers'],['all','All indexed papers'],['miss','Outside shortlist'],['excluded','No eligible question'],...d.models.map(m=>[m,m+' · top miss'])])
      let page=0
      const list=add(body,'div',''),index=new Map(subset.map(r=>[r.paper,r]))
      function showPage(){
        list.replaceChildren()
        const term=search.value.trim().toLowerCase(),f=filter.value
        let ids=papers.filter(key=>{
          const p=d.papers[key],r=index.get(key)
          if(!(p.title+' '+key).toLowerCase().includes(term))return false
          if(f==='all')return true
          if(f==='excluded')return !p.eligible
          if(!r)return false
          if(f==='paired')return true
          if(f==='miss')return !r.rankings['Section-aware'].some(i=>r.gold.includes(i))
          return !r.gold.includes(r.rankings[f][0])
        })
        const bar=add(list,'div','','row')
        add(bar,'small',ids.length+' papers · page '+(page+1)+' of '+Math.max(1,Math.ceil(ids.length/8)))
        const pager=add(bar,'div','','controls')
        btn(pager,'Previous',()=>{page--;showPage()}).disabled=page===0
        btn(pager,'Next',()=>{page++;showPage()}).disabled=(page+1)*8>=ids.length
        for(let id of ids.slice(page*8,page*8+8)){
          let paper=d.papers[id]
          const b=btn(list,paper.title,()=>viewPaper(id),'paper')
          add(b,'small',id+' · '+paper.eligible+' eligible questions · '+paper.paragraphs+' paragraphs')
        }
      }
      function viewPaper(id){
        list.replaceChildren()
        btn(list,'← Papers',showPage,'link')
        add(list,'h3',d.papers[id].title)
        link(list,'arXiv '+id+' ↗','https://arxiv.org/abs/'+id)
        const rows=d.rows.filter(r=>r.paper===id).sort((a,b)=>Number(paired.has(b.qid))-Number(paired.has(a.qid)))
        if(!rows.length){add(list,'p','No question has matched evidence in the body text.');return}
        const menu=add(list,'div','','controls')
        let q=choice(menu,'Question',rows.map((r,i)=>[i,'Question '+(i+1)+(paired.has(r.qid)?' · paired':'')]))
        const out=add(list,'div','')
        async function question(){
          const row=rows[Number(q.value)]
          out.textContent='Reading passages…'
          try{
            const response=await fetch('/studies/'+d.id+'/evidence?qid='+encodeURIComponent(row.qid))
            if(!response.ok)throw Error()
            const ev=await response.json()
            Object.assign(row.rankings,ev.phase8||{})
            if(rows[Number(q.value)]!==row)return
            out.replaceChildren()
            add(out,'h3',ev.question)
            const actions=add(out,'div','','controls')
            let m=choice(actions,'Method',Object.keys(row.rankings).sort().map(k=>[k,k]))
            m.value=paired.has(row.qid)&&d.models.length?d.models[0]:'Section-aware'
            const display=add(out,'div','')
            function inspect(){
              display.replaceChildren()
              const ranks=row.rankings[m.value],hit=ranks.findIndex(x=>row.gold.includes(x))
              add(display,'div',!ranks.length?'Model call failed':hit<0?'No match in the top five':'First match at rank '+(hit+1),'note')
              const passage=(i,label)=>{
                const p=ev.passages[i]
                const box=add(display,'div','','excerpt'+(row.gold.includes(i)?' match':''))
                add(box,'b',label+' · ¶'+(i+1)+' · '+(p.section||'Body'))
                add(box,'p',p.text)
              }
              if(ranks.length)passage(ranks[0],'Top selection')
              for(let i of row.gold)if(i!==ranks[0])passage(i,'Human evidence')
              if(ranks.length&&row.gold.includes(ranks[0]))add(display,'small','Top selection matches a human annotation.')
            }
            m.onchange=inspect;inspect()
          }catch{out.textContent='Unable to load source passages. Check the QASPER cache or network connection.'}
        }
        q.onchange=question;question()
      }
      search.oninput=filter.onchange=()=>{page=0;showPage()}
      showPage()
    }
    select(0)
  }
  async function refresh(key){
    const token=++revision
    try{
      const list=await (await fetch('/studies',{cache:'no-store'})).json()
      if(!root.isConnected||!modal.open||token!==revision)return
      picker.hidden=!list.length
      if(!list.length){setup();return}
      const s=list.find(s=>s.status==='running')||list.find(s=>s.id===key)||list[0]
      picker.replaceChildren(...list.map(r=>new Option(new Date(r.created).toLocaleString()+' · '+(r.count===281?'All':r.count||'')+' · '+r.status,r.id)))
      picker.value=s.id
      picker.disabled=create.disabled=s.status==='running'
      download.hidden=true;root.replaceChildren()
      if(s.status==='running'){
        add(root,'h3',s.stage)
        let bar=add(root,'progress','');bar.max=s.total;bar.value=s.done
        add(root,'p',s.done+' / '+s.total+' steps · '+s.seconds+' s')
        btn(root,'Cancel after current paper',async e=>{
          e.currentTarget.disabled=true
          await api('/studies/'+s.id+'/cancel','{}',true)
        })
        setTimeout(()=>{if(token===revision&&modal.open&&root.isConnected)refresh(s.id)},1200)
      }else if(s.status==='completed'){
        const doc=await (await fetch('/studies/'+s.id+'/results')).json()
        if(token===revision)render(doc)
      }else add(root,'p',s.stage)
    }catch(err){root.textContent='Unable to load study. '+err.message}
  }
  create.onclick=setup;picker.onchange=()=>refresh(picker.value)
  refresh(id)
}
if(location.hash==='#papers')openPapers()
