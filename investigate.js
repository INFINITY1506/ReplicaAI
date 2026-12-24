const caseKey=demo?'demoInvestigations':'replicaInvestigations'
let cases=[]
try{cases=JSON.parse(localStorage.getItem(caseKey)||'[]')}catch{}
const caseButton=document.createElement('button')
caseButton.textContent='Investigations'
caseButton.onclick=caseHistory
if(demo)document.querySelector('nav .status').before(caseButton);else gpuButton.after(caseButton)
function attachInvestigation(){
  if(!current||!$('analysis')||$('investButton'))return
  const b=document.createElement('button')
  b.id='investButton'
  b.textContent='Investigate discrepancy →'
  b.onclick=()=>openInvestigation()
  $('result').append(b)
}
new MutationObserver(attachInvestigation).observe($('result'),{childList:true})
attachInvestigation()

function invElement(parent,tag,text,cls=''){
  const el=document.createElement(tag)
  el.textContent=text
  el.className=cls
  parent.append(el)
  return el
}
function invWindow(title){
  show(title,'<div id="investPanel"></div>')
  modal.scrollTop=0
  return $('investPanel')
}
function caseName(d){
  return [d.config.dataset,d.config.arch||d.config.model,pct(d.accuracy),d.gap===null?'No reference':signed(d.gap)+' pp'].join(' · ')
}
let invBusy=false
function caseHistory(){
  const root=invWindow('Investigations')
  invElement(root,'p','Up to 20 reports are saved in this browser. Open a report to review its evidence or export it.')
  if(invBusy)invElement(root,'div','An investigation is running. Reopen this list when it finishes.','note')
  if(!cases.length)invElement(root,'div','Choose Investigate discrepancy under a CPU result or Investigate GPU run in the training monitor.','source')
  for(const item of cases){
    const b=invElement(root,'button',caseName(item),'item')
    invElement(b,'small',new Date(item.created).toLocaleString())
    b.onclick=()=>caseReport(item)
  }
  if(cases.length)invElement(root,'button','Clear investigations','link').onclick=()=>{
    if(confirm('Clear all investigation reports from this browser?')){
      cases=[];localStorage.removeItem(caseKey);caseHistory()
    }
  }
}
function openInvestigation(gpuRun){
  if(invBusy){caseHistory();return}
  const root=invWindow('Investigate a result')
  const p=gpuRun?gpuRun.config:current.p,r=gpuRun?gpuRun.result:current.r
  const payload=gpuRun?{kind:'GPU',id:gpuRun.id}:{kind:'CPU',config:Object.fromEntries(keys.map(k=>[k,p[k]])),previous:{fingerprint:r.fingerprint,accuracy:r.accuracy},suggested:p.ai?.experiments?.[p.selected]?.fields}
  invElement(root,'b',[p.dataset,p.arch||p.model,p.protocol||p.optimizer,pct(r.accuracy)].join(' · '))
  invElement(root,'p',gpuRun?'Review stored metrics and check the saved weights. This does not retrain the network.':'Replay this configuration and toggle scaling on identical splits. Where randomness matters, test two additional seeds.')
  const label=invElement(root,'label',gpuRun?'Reference accuracy (%) · optional':'Reference accuracy (%)')
  label.style.display='block';label.style.marginTop='14px'
  const target=invElement(label,'input','')
  Object.assign(target,{type:'number',min:'0',max:'100',step:'any',placeholder:'Leave blank for an audit without a reference',required:!gpuRun,value:gpuRun?'':p.target})
  const note=invElement(root,'div','','note')
  invElement(note,'b','Four local roles')
  invElement(note,'p','The protocol auditor, sensitivity analyst and error analyst review separate measurements. The review lead weighs their suggestions and selects a follow-up.')
  const aiLabel=invElement(root,'label','Use Qwen for the review. Fall back to rules if unavailable.')
  const ai=document.createElement('input');ai.type='checkbox';ai.checked=!demo;aiLabel.hidden=demo;ai.className='compact';aiLabel.prepend(ai)
  const actions=invElement(root,'div','','row')
  invElement(actions,'button','← Back','link').onclick=()=>gpuRun?openGPU():modal.close()
  invElement(actions,'button','Start investigation','primary').onclick=async()=>{
    if(!target.reportValidity()||invBusy)return
    if(gpuRun)payload.target=target.value
    else payload.config.target=target.value
    payload.ai=ai.checked
    invBusy=true;caseButton.textContent='Investigating…'
    root.replaceChildren()
    invElement(root,'p',gpuRun?'Checking the saved run and checkpoint…':'Replaying the experiment and comparing predictions…')
    invElement(root,'progress','')
    invElement(root,'small','You can close this window. The report will appear under Investigations.')
    try{
      const doc=await api(demo?'/demo/tools/investigate':'/investigate',JSON.stringify(demo?payload.config:payload),true)
      doc.aiRequested=payload.ai
      doc.label=gpuRun?'GPU run '+gpuRun.id.slice(0,8):p.title
      cases=[doc,...cases].slice(0,20)
      try{localStorage.setItem(caseKey,JSON.stringify(cases))}catch{doc.unsaved=true}
      if(root.isConnected&&modal.open)caseReport(doc)
    }catch(e){
      if(root.isConnected&&modal.open){root.replaceChildren();invElement(root,'p',e.message)}
      else $('notice').textContent=e.message
    }finally{invBusy=false;caseButton.textContent='Investigations'}
  }
}
function findings(d){
  let text=[]
  if(d.gap===null)text.push('No reference supplied. This is a run audit only.')
  else if(Math.abs(d.gap)<.005)text.push('Scores agree to two decimal places. That does not establish that the protocols match.')
  else text.push('The measured score is '+Math.abs(d.gap).toFixed(2)+' percentage points '+(d.gap>0?'above':'below')+' the reference. The cause remains unresolved.')
  if(d.alternative!=null){
    const change=Math.abs(d.alternative-d.target)-Math.abs(d.gap)
    text.push(Math.abs(change)<.01?'Switching scaling left the absolute gap nearly unchanged (less than 0.01 pp difference).':'Switching scaling '+(change>0?'widened':'narrowed')+' the absolute gap by '+Math.abs(change).toFixed(2)+' pp.')
  }
  if(d.seeds){
    const vals=d.seeds.map(x=>x.accuracy)
    text.push('The reference falls '+(d.target>=Math.min(...vals)&&d.target<=Math.max(...vals)?'inside':'outside')+' the observed three-seed range. This is a sensitivity check only.')
  }
  if(d.kind==='GPU')text.push(d.evidence[0].detail)
  if(d.ambiguousRows?.length===0)text.push('No conflicting nearest-neighbor ties were found on raw features.')
  return text.join(' ')
}
function caseReport(d){
  const root=invWindow('Investigation report')
  const row=invElement(root,'div','','row')
  invElement(row,'b',d.config.dataset+' · '+(d.config.arch||d.config.model)+' · '+d.kind)
  invElement(row,'small',new Date(d.created).toLocaleString())
  invElement(root,'p',d.label)
  const metrics=invElement(root,'div','','metrics')
  for(const [label,val] of [['Reference',d.target===null?'—':pct(d.target)],['Measured',pct(d.accuracy)],['Gap',d.gap===null?'—':signed(d.gap)+' pp']]){
    const m=invElement(metrics,'div','');invElement(m,'small',label);invElement(m,'strong',val)
  }
  invElement(root,'div',findings(d),'note')
  invElement(root,'small',d.aiCount+' of 4 reviews used Qwen2.5 14B locally. '+(d.aiCount<4?'Remaining checks used rules. ':'')+'AI questions are suggestions. Evidence comes from the runner.')
  if(d.unsaved)invElement(root,'p','Browser storage full. Export this report to keep a copy.')
  for(const a of [d.agents[3],...d.agents.slice(0,3)]){
    const evidence=d.evidence.find(e=>e.id===a.evidence)
    const box=invElement(root,'div','','source')
    const title=invElement(box,'div','','row')
    invElement(title,'strong',a.role==='Review lead'?'Review lead · next check':a.role)
    invElement(title,'small',a.source+' · '+a.evidence)
    invElement(box,'p',evidence.detail)
    if(a.question)invElement(box,'p',a.question,'accent')
    invElement(box,'p',a.check)
  }
  const details=invElement(root,'details','')
  invElement(details,'summary','All measurements ('+d.evidence.length+')')
  for(const f of d.evidence){
    invElement(details,'h3',f.id+' · '+f.title)
    invElement(details,'p',f.detail)
  }
  invElement(details,'h3','Confusion matrix')
  invElement(details,'small','Rows are actual classes. Columns are predictions. Order: '+d.labels.join(', '))
  invElement(details,'pre',d.confusion.map(line=>line.map(n=>String(n).padStart(5)).join(' ')).join('\n'))
  invElement(details,'pre',JSON.stringify({settings:d.config,versions:d.versions},null,2))
  const actions=invElement(root,'div','','row')
  invElement(actions,'button','All investigations','link').onclick=caseHistory
  invElement(actions,'button','Test corrections').onclick=()=>demo?demoOptimize(d.config):researchLab(d.config,'Investigation · '+d.kind)
  invElement(actions,'button','Export report JSON','primary').onclick=()=>saveCode('ReplicaAI-investigation.json',new Blob([JSON.stringify({...d,summary:findings(d)},null,2)],{type:'application/json'}))
}
