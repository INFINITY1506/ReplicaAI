const suiteButton=document.createElement('button')
suiteButton.textContent='Benchmarks'
document.querySelector('nav button').after(suiteButton)
suiteButton.onclick=openSuite
function openSuite(){
  show('Research benchmarks','<div id="suite"><p>Suite 1.0 · Two published scores, 60 classifier runs, four generated programs and six synthetic methods passages.</p><div class="tool"><button id="benchGo" class="primary">Run benchmark</button><label><input id="benchAI" type="checkbox" checked>Include Qwen extraction</label><select id="benchHistory" aria-label="Benchmark history"></select></div><div id="benchProgress" role="status"></div><div id="benchResults"></div></div>')
  modal.scrollTop=0
  const panel=$('suite'),go=$('benchGo'),ai=$('benchAI'),history=$('benchHistory'),progress=$('benchProgress'),root=$('benchResults')
  let token=0
  const add=invElement
  function table(headers,rows){
    const wrap=add(root,'div','','scroll')
    const t=add(wrap,'table',''),head=add(t,'thead',''),tr=add(head,'tr','')
    headers.forEach(h=>add(tr,'th',h))
    let body=add(t,'tbody','')
    return rows.map(row=>{
      const line=add(body,'tr','')
      return row.map(v=>add(line,'td',v))
    })
  }
  function draw(d){
    root.replaceChildren()
    const info=add(root,'div','','row')
    add(info,'small',d.seconds.toFixed(1)+' s · scikit-learn '+d.sklearn+' · Python '+d.python)
    const download=add(info,'a','Download data & verifier ↓')
    download.href='/bench/'+d.id+'/download'
    add(root,'h3','Published accuracy comparison')
    const note=add(root,'p','1-NN with leave-one-out evaluation. Raw features are assumed. Standardization is a separate check. ')
    const link=add(note,'a','View Table 1 ↗')
    link.href=d.source;link.target='_blank';link.rel='noopener'
    table(['Dataset','Reported','Raw','Gap (pp)','Standardized'],d.published.map(x=>[x.dataset,pct(x.target),pct(x.accuracy),signed(x.gap),pct(x.alternative)]))
    add(root,'h3','Classifier comparison')
    add(root,'p','Mean accuracy ± sample SD in percentage points across three seeds. All methods use the same five folds for each seed. Each dataset has equal weight.')
    const data=d.ranking
    const names=data[0].datasets.map(x=>x.dataset.replace('Breast cancer (WDBC)','WDBC'))
    const printed=table(['Model',...names,'Mean','Macro F1'],data.map(x=>[x.model,...x.datasets.map(y=>y.mean.toFixed(2)+' ± '+y.sd.toFixed(2)),pct(x.accuracy),x.f1.toFixed(4)]))
    names.forEach((_,j)=>{
      const best=Math.max(...data.map(m=>m.datasets[j].mean))
      data.forEach((m,i)=>{if(m.datasets[j].mean===best)printed[i][j+1].className='winner'})
    })
    add(root,'p','Green cells mark the highest observed means. The runs share examples, so these differences do not establish statistical significance.')
    add(root,'h3','Extraction on synthetic passages')
    add(root,'p','The first extracted experiment is scored. Missing or incorrect fields lose credit. Extra fields prevent an exact match.')
    table(['Parser','Correct fields','Extra fields','Exact cases','Failures','Time'],d.extractionSummary.map(x=>[x.engine,x.correct+' / '+x.total,x.extras,x.exact+' / '+x.cases,x.failures,x.seconds<.01?'<0.01 s':x.seconds.toFixed(2)+' s']))
    const detail=add(root,'details','')
    add(detail,'summary','Inspect expected and extracted settings')
    for(let i=1;i<=6;i++){
      const rows=d.extraction.filter(r=>r.case===i)
      const box=add(detail,'div','','source')
      add(box,'b',i+'. '+rows[0].text)
      add(box,'p','Expected · '+JSON.stringify(rows[0].expected))
      for(let row of rows){
        add(box,'p',row.engine+' · '+(row.error||JSON.stringify(row.fields)))
        add(box,'small',row.exact?'Exact match':'Missing or wrong · '+(row.missed.join(', ')||'none')+' | Extra · '+(row.extra.join(', ')||'none'))
      }
    }
    const checks=add(root,'details','')
    add(checks,'summary','Generated programs · '+d.verification.filter(x=>x.passed).length+' / '+d.verification.length+' matched')
    for(let v of d.verification)add(checks,'p',v.config.dataset+' · '+v.config.model+' · '+(v.passed?v.checks+' checks matched':'Mismatches · '+v.mismatch.join(', '))+(v.warnings?' · '+v.warnings:''))
    add(root,'div','These comparisons cover two rows from one paper and a small development set. Program agreement checks implementation consistency. Neither measure establishes general research reproducibility.','note')
  }
  function fail(e){progress.textContent=e.message;go.disabled=false;ai.disabled=false;history.disabled=false}
  async function refresh(id){
    let my=++token
    try{
      const list=await (await fetch('/bench',{cache:'no-store'})).json()
      if(!panel.isConnected||!modal.open||my!==token)return
      const s=list.find(x=>x.status==='running')||list.find(x=>x.id===id)||list[0]
      history.hidden=!s
      if(!s){progress.textContent='Ready. Completed reports are stored locally.';return}
      history.replaceChildren(...list.map(x=>new Option(new Date(x.created).toLocaleString()+' · '+x.status,x.id)))
      history.value=s.id
      progress.replaceChildren();root.replaceChildren()
      history.disabled=go.disabled=ai.disabled=s.status==='running'
      if(s.status==='running'){
        add(progress,'b',s.done+' / '+s.total+' · '+s.stage)
        let bar=add(progress,'progress','');bar.max=s.total;bar.value=s.done
        add(progress,'small','Runs locally while this window is closed. Keep the server running.')
        const cancel=add(progress,'button','Cancel after current step','link')
        cancel.onclick=async()=>{try{await api('/bench/'+s.id+'/cancel','{}',true);cancel.disabled=true}catch(e){fail(e)}}
        setTimeout(()=>{if(panel.isConnected&&modal.open&&my===token)refresh(s.id)},900)
      }else if(s.status==='completed'){
        let response=await fetch('/bench/'+s.id+'/results')
        if(!response.ok)throw Error('Could not read the report.')
        let doc=await response.json()
        if(my===token)draw(doc)
      }else add(progress,'p',s.stage)
    }catch(e){fail(e)}
  }
  history.onchange=()=>refresh(history.value)
  go.onclick=async()=>{
    go.disabled=true;ai.disabled=true;history.disabled=true
    try{
      const r=await api('/bench/start',JSON.stringify({ai:ai.checked}),true)
      refresh(r.id)
    }catch(e){fail(e)}
  }
  refresh()
}
if(location.hash==='#benchmarks')openSuite()
