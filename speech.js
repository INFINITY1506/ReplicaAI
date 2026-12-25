const speech23=(()=>{
  const models={
  "Whisper Tiny": [
    "openai/whisper-tiny.en",
    "87c7102498dcde7456f24cfd30239ca606ed9063"
  ],
  "Whisper Base": [
    "openai/whisper-base.en",
    "911407f4214e0e1d82085af863093ec0b66f9cd6"
  ],
  "Wav2Vec2": [
    "facebook/wav2vec2-base-960h",
    "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
  ],
  "Wav2Vec2 KS": [
    "superb/wav2vec2-base-superb-ks",
    "372e0486cd83e6f0c05c20a27262e9ca09450d24"
  ]
}
  const libri=["openslr/librispeech_asr","71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"], superb=["superb","4b5ccb1d4776ce2af83f86a175137663835f0b1c"]
  const labels=["yes","no","up","down","left","right","on","off","stop","go","_silence_","_unknown_"]

  function requireValid(ok,msg='Invalid speech report'){
    if(!ok)throw Error(msg)
  }
  function validate(c){
    requireValid(c&&Object.keys(c).sort().join()==='count,model,seed,split'&&Object.keys(models).includes(c.model),'Invalid speech job')
    const ks=c.model==='Wav2Vec2 KS'
    requireValid((ks?['ks']:['clean','other']).includes(c.split)&&(ks?[3081]:[16,128,512]).includes(c.count)&&Number.isInteger(c.seed)&&c.seed>=0&&c.seed<=2147483647,'Check task, count and seed')
    return c
  }
  function infer(t){
    const ks=/\b(keyword spotting|speech commands|superb[- ]ks|wav2vec2 ks|kws)\b/i.test(t)
    const classification=/\baudio classification\b/i.test(t)
    const w=/\bwhisper\b/i.test(t),v=/\bwav2vec[- ]?2(?:\.0)?\b/i.test(t)
    const asr=/\b(asr|speech recognition|libri[- ]?speech|word error rate)\b/i.test(t)
    const base=/whisper[- .]?(?:tiny[ ,/and]+)?base\b/i.test(t)
    const other=/test[- ]other/i.test(t),clean=/test[- ]clean/i.test(t)
    const seed=t.match(/\bseed\s*[:=]?\s*(-?\d+)/i),count=t.replace(/(\d),(?=\d{3}\b)/g,'$1').match(/\b(\d+)\s+(?:clips|utterances)\b/i)
    const issues=[],defaults=[]
    if(classification&&!ks)issues.push('Audio classification requires Speech Commands keyword spotting')
    if((ks&&(w||asr))||(v&&w)||(base&&/whisper[- .]?tiny/i.test(t))||(other&&clean))issues.push('Choose one task, model and split')
    if(/whisper[- .]?(small|medium|large|turbo)|wav2vec[- ]?2(?:\.0)?[- ]large/i.test(t))issues.push('Checkpoint outside supported set')
    if(!ks&&!v&&!base&&!/whisper[- .]?tiny/i.test(t))defaults.push('Whisper Tiny')
    if(!ks&&!other&&!clean)defaults.push('test-clean')
    if(!count)defaults.push(ks?'3,081 clips':'128 clips')
    if(!seed)defaults.push('seed 42')
    const config={model:ks?'Wav2Vec2 KS':v?'Wav2Vec2':base?'Whisper Base':'Whisper Tiny',split:ks?'ks':other?'other':'clean',count:count?Number(count[1]):ks?3081:128,seed:seed?Number(seed[1]):42}
    try{validate(config)}catch(e){issues.push(e.message)}
    return {detected:ks||w||v||asr||classification,config,issues,defaults}
  }
  function plan(text,args=[]){
    const r=infer(text)
    requireValid(args.every(a=>['--run','--speech','--cpu'].includes(a)),'Speech supports --speech, --run and --cpu')
    requireValid(r.detected,'Supply speech recognition or keyword spotting methods')
    requireValid(!r.issues.length,r.issues.join('. '))
    return validate(r.config)
  }
  function edits(ref,hyp){
    const words=s=>s.toLowerCase().replace(/’/g,"'").match(/[a-z0-9]+(?:'[a-z0-9]+)*/g)||[]
    const a=words(ref),b=words(hyp)
    requireValid(a.length&&Math.max(a.length,b.length)<=512,'Use 1–512 reference words and at most 512 predicted words')
    const n=b.length+1,d=new Uint16Array((a.length+1)*n)
    for(let j=1;j<n;j++)d[j]=j
    for(let i=1;i<=a.length;i++){
      d[i*n]=i
      for(let j=1;j<n;j++){
        const k=i*n+j
        d[k]=a[i-1]===b[j-1]?d[k-n-1]:1+Math.min(d[k-n-1],d[k-n],d[k-1])
      }
    }
    let i=a.length,j=b.length,substitutions=0,deletions=0,insertions=0
    while(i||j){
      const k=i*n+j
      if(i&&j&&a[i-1]===b[j-1]){i--;j--}
      else if(i&&j&&d[k]===1+d[k-n-1]){i--;j--;substitutions++}
      else if(i&&d[k]===1+d[k-n]){i--;deletions++}
      else{j--;insertions++}
    }
    return {words:a.length,substitutions,deletions,insertions,wer:d[d.length-1]/a.length}
  }
  function score(rows,ks){
    if(ks){
      const matrix=labels.map(()=>labels.map(()=>0))
      for(const r of rows){
        const a=labels.indexOf(r.reference),b=labels.indexOf(r.prediction)
        requireValid(a>=0&&b>=0)
        matrix[a][b]++
      }
      let hits=0,sum=0
      matrix.forEach((row,i)=>{
        hits+=row[i]
        sum+=2*row[i]/(row.reduce((s,x,j)=>s+x+matrix[j][i],0)||1)
      })
      return {accuracy:hits/rows.length,macroF1:sum/labels.length,matrix}
    }
    const counts={words:0,substitutions:0,deletions:0,insertions:0}
    for(const r of rows){
      const e=edits(r.reference,r.prediction)
      for(const k in counts)counts[k]+=e[k]
    }
    return {...counts,wer:(counts.substitutions+counts.deletions+counts.insertions)/counts.words}
  }
  function check(r){
    const c=validate(r.config),ks=c.split==='ks',local=r.source===null
    const [name,rev]=models[c.model]
    requireValid(r.schema===23&&name===r.checkpoint&&rev===r.revision&&
      (local||JSON.stringify(r.source)===JSON.stringify(ks?superb:libri)))
    requireValid(Array.isArray(r.rows)&&r.rows.length===(local?1:c.count)&&new Set(r.rows.map(x=>x.id)).size===r.rows.length)
    for(const x of r.rows){
      requireValid(typeof x.id==='string'&&(local?x.id==='local':ks?/^(0|[1-9]\d*)$/.test(x.id)&&Number(x.id)<3081:/^\d+-\d+-\d+$/.test(x.id))&&
        Number.isFinite(x.seconds)&&x.seconds>=.05&&x.seconds<=(ks?1:30)&&typeof x.prediction==='string'&&
        (!ks||labels.includes(x.prediction))&&(typeof x.reference==='string'||(local&&x.reference===null)))
    }
    const m=local&&r.rows[0].reference===null?null:score(r.rows,ks)
    requireValid(m?Object.keys(m).every(k=>k==='matrix'?JSON.stringify(m[k])===JSON.stringify(r.metrics?.matrix):
      Number.isFinite(r.metrics?.[k])&&Math.abs(m[k]-r.metrics[k])<1e-10):r.metrics===null,'Scores disagree with predictions')
    return {...r,metrics:m}
  }
  function runner(src,c){
    requireValid(src.includes('JOB = None'),'Runner unavailable')
    return src.replace('JOB = None',()=>'JOB = json.loads('+JSON.stringify(JSON.stringify(validate(c)))+')')
  }
  function notebook(src,c){
    const cell=source=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{},cells:[
      {cell_type:'markdown',metadata:{},source:'## ReplicaAI · '+c.model+' / '+c.split+'\nFrozen evaluation. Downloads the checkpoint and dataset. Save the printed archive.'},
      cell('%pip install -q "torch>=2.6" transformers==4.57.3 huggingface-hub==0.36.2 safetensors numpy scipy soundfile==0.13.1 pyarrow'),
      cell('import tempfile, pathlib, sys, subprocess, shutil, torch\nfolder=pathlib.Path(tempfile.mkdtemp(prefix="replica23-",dir=".")).resolve()\nscript=folder/"speech_runner.py"\nscript.write_text('+JSON.stringify(runner(src,c))+',encoding="utf8")\nsubprocess.run([sys.executable,str(script),"--output",str(folder/"results"),"--device","cuda" if torch.cuda.is_available() else "cpu"],check=True)\nprint(shutil.make_archive(str(folder),"zip",folder))')
    ]}
  }

  const samples={clean:[1,6,7],other:[0,3,6,7],ks:[0,257,514,767,1018,1285,1537,1799,2045,2304,2553,2825]}
  const pct=x=>(100*x).toFixed(2)+'%'
  function summary(m){
    if(!m)return 'No reference supplied'
    if(m.matrix)return pct(m.accuracy)+' accuracy · '+pct(m.macroF1)+' macro F1'
    return pct(m.wer)+' WER · '+m.words+' words · '+m.substitutions+' substitutions, '+m.deletions+' deletions, '+m.insertions+' insertions'
  }
  async function asset(name){
    const r=await fetch('/demo/assets/'+name)
    requireValid(r.ok,'Could not load '+name)
    return r
  }
  function open(text=paper?.all||''){
    const root=panel('Audio and speech lab'),info=infer(text),c=info.config
    addEl(root,'p','Compare English transcription errors or classify spoken commands. Listen to selected clips from the recorded runs.')
    const tabs=toolbar(root),view=addEl(root,'div')
    function display(reports,split){
      for(const r of reports){
        const box=addEl(view,'div','','source')
        addEl(box,'strong',r.config.model+' · '+r.rows.length+' clips')
        addEl(box,'p',summary(r.metrics))
        if(r.metrics?.matrix){
          const details=addEl(box,'details')
          addEl(details,'summary','Correct predictions by class')
          r.metrics.matrix.forEach((row,i)=>addEl(details,'p',labels[i]+' · '+row[i]+' / '+row.reduce((a,b)=>a+b)))
        }
        action(toolbar(box),'Save predictions',()=>saveJSON(r.config.model+'-'+r.config.split+'.json',r))
      }
      const rows=reports[0].rows
      const ids=split?samples[split]:rows.map((_,i)=>i)
      const sel=pick(view,'Inspect clip',ids.map(i=>rows[i].id+(reports[0].config.split==='ks'?' · '+rows[i].reference:'')))
      const detail=addEl(view,'div')
      sel.onchange=()=>{
        const i=ids[sel.selectedIndex]
        detail.replaceChildren()
        if(split){
          const audio=addEl(detail,'audio')
          audio.controls=true;audio.preload='metadata';audio.src='/demo/assets/sample-'+split+'-'+i+'.wav'
          audio.style.maxWidth='100%'
        }
        addEl(detail,'p','Reference · '+(rows[i].reference??'None'))
        for(const r of reports)addEl(detail,'p',r.config.model+' · '+(r.rows[i].prediction||'[empty]'))
      }
      sel.onchange()
      if(split){
        const note=addEl(view,'small','16 kHz mono PCM excerpts · ')
        const ks=split==='ks'
        addEl(note,'a',ks?'Speech Commands by Pete Warden / Google via SUPERB':'LibriSpeech by Panayotov, Chen, Povey & Khudanpur').href=ks?'https://research.google/blog/launching-the-speech-commands-dataset/':'https://www.openslr.org/12/'
        addEl(note,'a',' · CC BY 4.0').href='https://creativecommons.org/licenses/by/4.0/'
      }
    }
    let request=0
    async function pilot(split){
      const id=++request
      view.textContent='Checking recorded predictions…'
      try{
        const names=split==='ks'?['Wav2Vec2KS']:['WhisperTiny','WhisperBase','Wav2Vec2']
        const reports=await Promise.all(names.map(async name=>check(await (await asset(name+'-'+split+'.json')).json())))
        if(id!==request)return
        requireValid(reports.every((r,k)=>r.config.model.replaceAll(' ','')===names[k]&&r.config.split===split&&r.rows.every((x,i)=>x.id===reports[0].rows[i].id&&x.reference===reports[0].rows[i].reference)),'Mismatched pilots')
        view.replaceChildren()
        addEl(view,'p',split==='ks'?'SUPERB KS · full test set · 12 classes':'LibriSpeech test-'+split+' · matched sample, seed 42 · lower WER is better')
        display(reports,split)
      }catch(e){if(id===request)view.textContent=e.message}
    }
    action(tabs,'Test clean',()=>pilot('clean'))
    action(tabs,'Test other',()=>pilot('other'))
    action(tabs,'Keyword pilot',()=>pilot('ks'))
    pilot(c.split)
    addEl(root,'h3','Word error rate calculator')
    const a=addEl(addEl(root,'label','Reference'),'textarea'),b=addEl(addEl(root,'label','Transcript'),'textarea')
    a.value='Turn on the light';b.value='Turn on the lights'
    const out=addEl(root,'p')
    a.oninput=b.oninput=()=>{try{out.textContent=summary(edits(a.value,b.value))}catch(e){out.textContent=e.message}}
    a.oninput()
    addEl(root,'h3','Reproduce on your machine')
    if(info.detected)addEl(root,'p',[...info.issues,...info.defaults.map(x=>'Default · '+x)].join(' / ')||'Review detected settings below.')
    const grid=addEl(root,'div','','fields')
    const model=pick(grid,'Checkpoint',Object.keys(models)),split=pick(grid,'LibriSpeech test split',['clean','other']),count=pick(grid,'Clips',[16,128,512]),seed=addEl(addEl(grid,'label','Seed'),'input')
    model.value=c.model;split.value=c.split==='ks'?'clean':c.split
    count.value=[16,128,512].includes(c.count)?c.count:128;seed.type='number';seed.value=c.seed
    const hint=addEl(root,'p')
    model.onchange=()=>{
      const ks=model.value==='Wav2Vec2 KS'
      split.parentElement.hidden=count.parentElement.hidden=ks
      hint.textContent=ks?'All 3,081 SUPERB keyword clips. Local audio up to 1 second.':'Frozen English ASR · clips up to 30 seconds.'
    }
    model.onchange()
    addEl(root,'p','Model inference runs externally. The notebook installs dependencies. For a private recording use the exported Python script with --wav clip.wav and optional --reference "your transcript".')
    const buttons=toolbar(root),status=addEl(root,'p')
    for(const type of ['Job','Python','Notebook'])action(buttons,'Export '+type,async()=>{
      try{
        const ks=model.value==='Wav2Vec2 KS'
        const job=validate({model:model.value,split:ks?'ks':split.value,count:ks?3081:+count.value,seed:seed.valueAsNumber})
        if(type==='Job')saveJSON('speech-job.json',job)
        else{
          const src=await (await asset('speech_runner.py')).text()
          if(type==='Python')saveCode('speech_runner.py',new Blob([runner(src,job)],{type:'text/plain'}))
          else saveJSON('speech.ipynb',notebook(src,job))
        }
        status.textContent='Exported '+job.model
      }catch(e){status.textContent=e.message}
    })
    const file=addEl(addEl(root,'label','Recompute scores from speech-result.json locally'),'input')
    file.type='file';file.accept='.json'
    file.onchange=async()=>{
      try{
        const f=file.files[0]
        requireValid(f&&f.size<=2000000,'Choose a report up to 2 MB')
        const r=check(JSON.parse(await f.text()))
        request++;view.replaceChildren();display([r]);status.textContent='Recomputed from supplied predictions. Provenance unverified.'
        view.scrollIntoView()
      }catch(e){status.textContent=e.message}
    }
  }
  return {validate,infer,plan,check,score,edits,runner,notebook,open}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=speech23
