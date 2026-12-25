const forecast22=(()=>{
  const models=['LSTM','GRU','TFT','PatchTST'],datasets=['ETTh1','ETTh2']
  const hashes=['f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066','a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b']
  const fields={context:['History (hours)',24,720],horizon:['Forecast (hours)',1,720],hidden:['Hidden width',8,128],epochs:['Epochs',1,100],lr:['Learning rate',.00001,.05],batch:['Batch size',8,128],seed:['Initial seed',0,2147483640],runs:['Training seeds',1,5]}
  const keys=['mae','mse','rmse']
  const horizons=h=>[...new Set([1,24,48,72,96,192,336,h].filter(x=>x<=h))]
  function validate(c){
    if(!c||Object.keys(c).length!==10||!models.includes(c.model)||!datasets.includes(c.dataset))throw Error('Choose one supported model and dataset.')
    for(const [k,[label,lo,hi]] of Object.entries(fields)){
      if(!Number.isFinite(c[k])||c[k]<lo||c[k]>hi||(k!=='lr'&&!Number.isInteger(c[k])))throw Error(label+' must be in '+lo+'–'+hi)
    }
    if(c.hidden%4)throw Error('Choose a hidden width divisible by four.')
    return c
  }
  function infer(text){
    const issues=[],defaults=[]
    const detected=/\b(?:PatchTST|temporal fusion transformers?|time[- ]series forecasting|ETTh[12]|multi[- ]horizon forecasting|TFT)\b/i.test(text)||
      (/\b(?:GRU|LSTM)\b/i.test(text)&&/forecast/i.test(text))
    const names=models.filter((_,i)=>[/\bLSTMs?\b|long short[- ]term memory/i,/\bGRUs?\b|gated recurrent units?/i,/\bTFT\b|temporal fusion transformers?/i,/\bPatchTST\b/i][i].test(text))
    const sources=datasets.filter(d=>new RegExp('\\b'+d+'\\b','i').test(text))
    if(names.length!==1)issues.push('Choose one forecasting architecture')
    if(sources.length!==1)issues.push('Choose ETTh1 or ETTh2')
    if(/\b(?:ETTm[12]|multivariate|quantile regression|probabilistic forecast\w*|bidirectional|BiLSTM|stacked LSTM|stacked GRU)\b/i.test(text))issues.push('This paper may require a different data or model protocol')
    function read(k,re,d){
      const values=[...new Set(Array.from(text.matchAll(re),m=>Number(m[1]??m[2])))]
      if(values.length>1)issues.push('Conflicting '+fields[k][0])
      if(!values.length)defaults.push(fields[k][0])
      return values[0]??d
    }
    const config={model:names[0]||models[0],dataset:sources[0]||datasets[0],
      context:read('context',/\b(?:look[- ]?back|context|input|history|sequence|seq_len)(?:[ _](?:length|window|size))?(?: of)?\s*[:=]?\s*(\d+)|\b(\d+)[- ]hours? (?:history|lookback|input|context)/gi,168),
      horizon:read('horizon',/\b(?:prediction length|forecast length|(?:forecast )?horizon|pred_len)(?: of)?\s*[:=]?\s*(\d+)|\b(\d+)[- ]hours? (?:ahead|forecast|horizon)/gi,96),
      hidden:read('hidden',/\b(?:hidden(?:[ _](?:width|size|dimension))?|d_model)(?: of)?\s*[:=]?\s*(\d+)|\b(\d+) hidden units/gi,32),
      epochs:read('epochs',/\b(\d+)\s+epochs?\b|\bepochs?\s*[:=]\s*(\d+)/gi,12),
      lr:read('lr',/\b(?:learning[ _]rate|lr)(?: of)?\s*[:=]?\s*(\d*\.?\d+(?:e[+-]?\d+)?)/gi,.001),
      batch:read('batch',/\bbatch(?:[ _]size)?(?: of)?\s*[:=]?\s*(\d+)/gi,32),
      seed:read('seed',/\bseed\s*[:=]?\s*(\d+)/gi,42),
      runs:read('runs',/\b(\d+)\s+(?:random )?(?:runs?|seeds?)\b/gi,3)}
    const multi=text.match(/\b(?:horizons?|prediction lengths?|pred_len)(?: of)?\s*[:=]?\s*[\[{]?(\d+(?:(?:\s*,\s*(?:and )?|\s+and\s+)\d+)+)/i)
    if(multi){
      const list=multi[1].match(/\d+/g).map(Number)
      config.horizon=Math.max(...list)
      if(!list.every(v=>horizons(config.horizon).includes(v)))issues.push('Some requested cutoffs are missing from this single forecast')
      if(defaults.includes(fields.horizon[0]))defaults.splice(defaults.indexOf(fields.horizon[0]),1)
    }
    if(/\b(?:patch length|patch_len)\s*[:=]?\s*(?!16\b)\d+/i.test(text))issues.push('PatchTST uses fixed 16-hour patches')
    try{validate(config)}catch(e){issues.push(e.message)}
    return {detected,config,defaults,issues}
  }
  function plan(text,args=[]){
    if(args.some(x=>!['--forecast','--cpu','--run'].includes(x)))throw Error('Use --forecast with optional --cpu and --run.')
    const p=infer(text)
    if(p.issues.length)throw Error(p.issues.join('. '))
    return validate(p.config)
  }
  function ok(v){if(!v)throw Error('Inconsistent forecast report')}
  function metrics(y,p){
    const h=y[0].length,errors=Array(h).fill(0),sq=Array(h).fill(0)
    y.forEach((row,i)=>row.forEach((v,j)=>{
      const d=v-p[i][j]
      errors[j]+=Math.abs(d);sq[j]+=d*d
    }))
    const out={}
    for(const n of horizons(h)){
      const avg=a=>a.slice(0,n).reduce((sum,v)=>sum+v,0)/(n*y.length)
      const mse=avg(sq)
      out[n]={mae:avg(errors),mse,rmse:Math.sqrt(mse)}
    }
    return out
  }
  function baseline(r,type){
    return r.history.map(row=>Array.from({length:r.config.horizon},(_,j)=>row[type==='last'?23:j%24]))
  }
  function check(r){
    const c=validate(r.config),h=c.horizon,count=Math.floor((2880-h)/24)+1
    const same=(x,y)=>JSON.stringify(x)===JSON.stringify(y)
    ok(r.schema===22&&r.target==='OT'&&r.start==='2016-07-01 00:00:00'&&r.sha256===hashes[datasets.indexOf(c.dataset)])
    ok(same(r.cuts,[8640,11520,14400])&&same(r.counts,[Math.floor((8640-c.context-h)/12)+1,count,count]))
    ok(Number.isFinite(r.mean)&&Number.isFinite(r.scale)&&r.scale>0&&Array.isArray(r.origins)&&r.origins.length===count&&r.origins.every((v,i)=>v===11520+i*24))
    const matrix=(x,w)=>Array.isArray(x)&&x.length===count&&x.every(row=>Array.isArray(row)&&row.length===w&&row.every(Number.isFinite))
    ok(matrix(r.truth,h)&&matrix(r.history,24)&&Array.isArray(r.trials)&&r.trials.length===c.runs)
    for(let i=1;i<count;i++){
      const prior=r.truth[i-1]
      ok(same(r.history[i].slice(0,Math.min(24,h)),prior.slice(0,24)))
      if(h>24)ok(same(r.truth[i].slice(0,h-24),prior.slice(24)))
    }
    function verify(scores,actual){
      for(const n of horizons(h))for(const k of keys){
        const value=actual[n][k],reported=scores[n][k]
        ok(Number.isFinite(value)&&Number.isFinite(reported)&&Math.abs(reported-value)<1e-7)
      }
    }
    for(const type of ['daily','last'])verify(r.baseline[type],metrics(r.truth,baseline(r,type)))
    const mean={}
    r.trials.forEach((t,i)=>{
      ok(t.seed===c.seed+i&&/^[a-f0-9]{64}$/.test(t.sha256)&&Array.isArray(t.validation)&&t.validation.length===c.epochs&&
         t.validation.every(x=>Number.isFinite(x)&&x>=0)&&t.epoch===1+t.validation.indexOf(Math.min(...t.validation))&&matrix(t.predictions,h))
      const scores=metrics(r.truth,t.predictions)
      verify(t.metrics,scores)
      for(const n of horizons(h)){
        mean[n]??={mae:0,mse:0,rmse:0}
        for(const k of keys)mean[n][k]+=scores[n][k]/c.runs
      }
    })
    verify(r.summary,mean)
    return mean
  }
  function runner(src,c){
    if(!src.includes('JOB = None'))throw Error('Trainer unavailable')
    return src.replace('JOB = None',()=>'JOB = json.loads('+JSON.stringify(JSON.stringify(validate(c)))+')')
  }
  function notebook(src,c){
    const cell=source=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{},cells:[
      {cell_type:'markdown',metadata:{},source:'## ReplicaAI · '+c.model+' on '+c.dataset+'\nRolling hourly forecasts using CPU. Save the printed archive before closing.'},
      cell('%pip install -q torch numpy safetensors'),
      cell('import tempfile, pathlib, sys, subprocess, shutil\nfolder=pathlib.Path(tempfile.mkdtemp(prefix="replica22-",dir=".")).resolve()\nscript=folder/"forecast_runner.py"\nscript.write_text('+JSON.stringify(runner(src,c))+',encoding="utf8")\nsubprocess.run([sys.executable,str(script),"--output",str(folder/"results")],check=True)\nprint(shutil.make_archive(str(folder),"zip",folder))')
    ]}
  }
  function plot(canvas,series){
    const ctx=canvas.getContext('2d'),W=1000,H=400
    canvas.width=W;canvas.height=H
    canvas.style.cssText='position:static;display:block;width:100%;height:auto;opacity:1;margin:8px 0'
    const values=series.flatMap(x=>x.data)
    const lo=Math.floor(Math.min(...values)),hi=Math.max(lo+1,Math.ceil(Math.max(...values)))
    const len=series[0].data.length,x=i=>78+880*i/Math.max(1,len-1),y=v=>337-306*(v-lo)/(hi-lo)
    ctx.font='22px sans-serif';ctx.fillStyle='#494760';ctx.textAlign='right'
    for(let i=0;i<=4;i++){
      const v=lo+(hi-lo)*i/4
      ctx.fillText(v.toFixed(1),68,y(v)+7)
      ctx.strokeStyle='#d8d8e9';ctx.beginPath();ctx.moveTo(78,y(v));ctx.lineTo(960,y(v));ctx.stroke()
    }
    ctx.textAlign='center'
    for(const i of new Set([0,1,2,3,4].map(j=>Math.round((len-1)*j/4))))ctx.fillText('+'+(i+1)+'h',x(i),378)
    series.forEach(({data,color,dash})=>{
      ctx.strokeStyle=color;ctx.lineWidth=4;ctx.setLineDash(dash?[10,7]:[])
      ctx.beginPath();data.forEach((v,i)=>ctx.lineTo(x(i),y(v)));ctx.stroke()
      if(len===1){ctx.fillStyle=color;ctx.beginPath();ctx.arc(x(0),y(data[0]),6,0,Math.PI*2);ctx.fill()}
    })
  }
  function display(out,reports,archived){
    const el=addEl,r=reports[0],c=r.config,h=c.horizon
    const eq=(x,y)=>JSON.stringify(x)===JSON.stringify(y)
    reports.forEach(a=>{
      check(a)
      ok(a.config.dataset===c.dataset&&a.config.horizon===h&&eq(a.truth,r.truth)&&eq(a.history,r.history))
    })
    out.replaceChildren()
    el(out,'h3',c.dataset+' · '+h+'-hour '+(archived?'CPU pilots':'imported forecast'))
    el(out,'p',r.origins.length+' forecast starts, 24 hours apart. Scores cover all hours up to the selected cutoff, averaged across seeds. Lower is better.')
    if(!archived)el(out,'small','Metrics checked against submitted data. Origin and checkpoint identity unverified.')
    const cutoff=pick(out,'Score through hour',horizons(h)),table=el(out,'div','','source')
    const seedScores=el(out,'details')
    el(seedScores,'summary','Inspect MAE by seed and change from the daily baseline')
    const seedText=el(seedScores,'pre')
    cutoff.value=h
    function score(){
      table.replaceChildren()
      const rows=reports.map(a=>[a.config.model,a.summary[cutoff.value]])
      rows.push(['Repeat day',r.baseline.daily[cutoff.value]],['Last value',r.baseline.last[cutoff.value]])
      table.style.overflowX='auto'
      const t=el(table,'table'),head=el(t,'tr')
      t.style.cssText='width:100%;border-spacing:5px;text-align:right;font-variant-numeric:tabular-nums'
      for(const k of ['Model','MAE','RMSE','MSE'])el(head,'th',k)
      const best=Math.min(...rows.map(x=>x[1].mae))
      const n=cutoff.value,base=r.baseline.daily[n].mae
      seedText.textContent=reports.map(a=>{
        const delta=a.summary[n].mae-base
        return a.config.model+' · MAE difference '+(delta>0?'+':'')+delta.toFixed(4)+'\n'+
          a.trials.map(t=>'Seed '+t.seed+' · '+t.metrics[n].mae.toFixed(4)).join('  /  ')
      }).join('\n\n')
      for(const [label,m] of rows){
        const row=el(t,'tr')
        if(m.mae===best)row.style.cssText='color:#5142c3;font-weight:bold'
        el(row,'td',label).style.textAlign='left'
        for(const k of ['mae','rmse','mse'])el(row,'td',m[k].toFixed(3))
      }
    }
    cutoff.onchange=score;score()
    const grid=el(out,'div','','fields')
    const model=pick(grid,'Plot model',reports.map(a=>a.config.model))
    const seed=pick(grid,'Plot seed',r.trials.map(t=>t.seed))
    const slider=el(el(out,'label','Forecast start'),'input')
    slider.type='range';slider.min=0;slider.max=r.origins.length-1;slider.value=0;slider.style.cssText='width:100%;height:24px;accent-color:#5142c3'
    const title=el(out,'strong'),legend=toolbar(out),canvas=el(out,'canvas')
    canvas.setAttribute('aria-label','Oil temperature against hours ahead')
    const note=el(out,'p'),details=el(out,'details')
    el(details,'summary','Inspect hourly values')
    const values=el(details,'pre')
    const day=baseline(r,'daily')
    function update(){
      const i=+slider.value,a=reports[model.selectedIndex],t=a.trials[seed.selectedIndex]
      const date=new Date(Date.UTC(2016,6,1)+r.origins[i]*3600000).toISOString().slice(0,16).replace('T',' ')
      title.textContent=date+' · oil temperature (OT)'
      const series=[{name:'Repeat day',color:'#af600a',data:day[i],dash:true},{name:'Observed',color:'#087465',data:r.truth[i]},{name:a.config.model,color:'#5142c3',data:t.predictions[i]}]
      legend.replaceChildren()
      for(const s of series)el(legend,'strong',s.name).style.color=s.color
      plot(canvas,series)
      note.textContent='Seed '+t.seed+' · selected epoch '+t.epoch+' of '+a.config.epochs+' · '+h+'-hour MAE at this start '+metrics([r.truth[i]],[t.predictions[i]])[h].mae.toFixed(3)
      values.textContent='Hour / Observed / Forecast / Repeat day\n'+r.truth[i].map((v,j)=>[j+1,v.toFixed(3),t.predictions[i][j].toFixed(3),day[i][j].toFixed(3)].join(' / ')).join('\n')
    }
    model.onchange=seed.onchange=slider.oninput=update;update()
    action(toolbar(out),'Save selected report',()=>saveJSON('forecast-result.json',reports[model.selectedIndex]))
    out.scrollIntoView({block:'start'})
  }
  function open(text=paper?.all||''){
    const root=panel('Forecasting lab'),el=addEl,p=infer(text)
    el(root,'small','PHASE 22   /   TIME SERIES','accent')
    el(root,'h3','Forecast transformer oil temperature')
    el(root,'p','Compare archived 96-hour forecasts on the selected dataset, or export a fresh CPU run. Training runs outside this website.')
    const top=toolbar(root)
    action(top,'Choose paper',paperInput)
    action(top,'Compare forecasts',async()=>{
      const d=f.dataset.value
      status.textContent='Checking forecasts…'
      try{
        const reports=await Promise.all(models.map(async m=>{
          const res=await fetch('/demo/assets/'+d+'-'+m+'.json')
          if(!res.ok)throw Error('Report unavailable')
          const r=await res.json()
          ok(r.config.dataset===d&&r.config.model===m&&r.config.horizon===96&&r.config.runs===3)
          return r
        }))
        display(out,reports,true);status.textContent=''
      }catch(e){status.textContent=e.message}
    },'primary')
    if(text){
      for(const issue of p.issues)el(root,'p',issue+'. Review the exploratory settings.','error')
      if(p.defaults.length)el(root,'p','Defaults · '+p.defaults.join(', '))
    }
    const grid=el(root,'div','','fields'),f={model:pick(grid,'Architecture',models),dataset:pick(grid,'Hourly series',datasets)}
    for(const [k,[label,lo,hi]] of Object.entries(fields)){
      const x=f[k]=el(el(grid,'label',label),'input')
      x.type='number';x.min=lo;x.max=hi;x.step=k==='lr'?'any':'1'
    }
    for(const [k,x] of Object.entries(f))x.value=p.config[k]
    const hint=el(root,'p','','source')
    const current=()=>validate(Object.fromEntries(Object.entries(f).map(([k,x])=>[k,k in fields?x.valueAsNumber:x.value])))
    function update(){
      try{
        const c=current()
        const info={LSTM:'LSTM encoder with a direct prediction head.',GRU:'GRU encoder with a direct prediction head.',TFT:'Temporal Fusion Transformer with known calendar features and causal attention.',PatchTST:'PatchTST with 16-hour patches and 8-hour stride.'}
        hint.textContent=info[c.model]+' Score one forecast through hours '+horizons(c.horizon).join(', ')+'. Validation and test targets are chronologically separate.'
      }catch(e){hint.textContent=e.message}
    }
    grid.oninput=grid.onchange=update;update()
    const row=toolbar(root),status=el(root,'p')
    status.role='status'
    for(const name of ['CPU notebook','Standalone trainer','Job settings']){
      action(row,name,async()=>{
        try{
          const c=current()
          if(name==='Job settings')saveJSON('forecast-job.json',c)
          else{
            const src=await (await fetch('/demo/assets/forecast_runner.py')).text()
            if(name==='CPU notebook')saveJSON('ReplicaAI-Forecast.ipynb',notebook(src,c))
            else saveCode('forecast_runner.py',new Blob([runner(src,c)],{type:'text/plain'}))
          }
          status.textContent='Exported. Run externally and import forecast-result.json.'
        }catch(e){status.textContent=e.message}
      },name==='CPU notebook'?'primary':'')
    }
    const file=el(el(root,'label','Import forecast-result.json'),'input'),out=el(root,'div')
    file.type='file';file.accept='.json'
    file.onchange=async()=>{
      out.replaceChildren()
      try{
        if(!file.files.length||file.files[0].size>12000000)throw Error('Choose a report below 12 MB')
        display(out,[JSON.parse(await file.files[0].text())],false)
      }catch(e){el(out,'p',e.message,'error')}
    }
  }
  return {open,validate,plan,infer,runner,notebook,check,metrics,horizons}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=forecast22
