function saveCode(name,blob){
  const link=document.createElement('a')
  link.href=URL.createObjectURL(blob)
  link.download=name
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),5000)
}

function codeWindow(title,label,message,back){
  show(title,'<div class="row"><b id="codeLabel"></b><small>Python 3</small></div><div id="codeStatus" role="status"></div><pre id="codePreview" tabindex="0" hidden></pre><div class="row" id="codeActions"></div>')
  modal.scrollTop=0
  $('codeLabel').textContent=label
  const status=$('codeStatus'),preview=$('codePreview'),actions=$('codeActions')
  function set(text,state=''){status.textContent=text;status.dataset.state=state}
  function button(label,handler,cls=''){
    let b=document.createElement('button')
    b.className=cls;b.textContent=label;b.onclick=handler;actions.append(b);return b
  }
  function present(code,file){
    preview.hidden=false
    preview.textContent=code
    button('Save '+file,()=>saveCode(file,new Blob([code],{type:'text/plain;charset=utf-8'})))
  }
  if(back)button('← Analysis',back,'link')
  set(message)
  return {set,button,present}
}

async function generateProject(){
  if(!$('setup').reportValidity())return
  const p=Object.fromEntries(keys.map(k=>[k,$(k).value]))
  const ui=codeWindow('Python project',[p.dataset,p.model,p.protocol,p.scale].join(' · '),'Building an independent scikit-learn experiment…')
  try{
    const data=await api(demo?'/demo/tools/generate':'/code/generate',JSON.stringify(p),true)
    ui.present(data.code,'experiment.py')
    ui.set('Syntax checked. Verify to run this script and compare its outputs with the built-in runner.')
    ui.button('Download project ZIP',()=>{
      const bytes=Uint8Array.from(atob(data.archive),c=>c.charCodeAt(0))
      saveCode('ReplicaAI-project.zip',new Blob([bytes],{type:'application/zip'}))
    })
    const verify=ui.button('Run & verify',async()=>{
      verify.disabled=true
      ui.set('Running the generated script and the reference experiment…')
      try{
        const v=await api(demo?'/demo/tools/verify':'/code/verify',JSON.stringify(p),true)
        if(v.digest!==data.digest)throw Error('Source changed. Regenerate the project and retry.')
        ui.set((v.passed?v.checks+' checks matched · '+pct(v.results.accuracy)+' accuracy · '+v.results.correct+' of '+v.results.tested+' correct. This verifies agreement with ReplicaAI only.':'Differences found in '+v.mismatch.join(', '))+(v.warnings?' Python warnings: '+v.warnings:''),v.passed&&!v.warnings?'ok':'warn')
        verify.remove()
        ui.button('Save verification JSON',()=>saveCode('verification.json',new Blob([JSON.stringify(v,null,2)],{type:'application/json'})))
      }catch(e){ui.set(e.message,'warn');verify.disabled=false}
    },'primary')
  }catch(e){ui.set(e.message,'warn')}
}

const drafts=new WeakMap()
async function draftProject(doc,x){
  const ui=codeWindow('AI implementation draft',[x.model,x.dataset].filter(Boolean).join(' · '),'Qwen is writing Python locally. This may take a minute. The draft will be checked for syntax only.',()=>review(doc))
  try{
    if(!drafts.has(x)){
      const spec={method:doc.method,equations:doc.equations,model:x.model,dataset:x.dataset,training:x.training,metric:x.metric,protocol:x.protocol}
      drafts.set(x,api('/code/draft',JSON.stringify(spec),true))
    }
    const data=await drafts.get(x)
    ui.set(data.engine+' · Syntax checked'+(data.attempts===2?' after one revision':'')+'. Unexecuted draft. Review dependencies, assumptions and every operation before running it.','warn')
    ui.present(data.code,'draft.py')
  }catch(e){drafts.delete(x);ui.set(e.message,'warn')}
}
