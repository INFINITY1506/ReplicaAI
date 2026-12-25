const rl20=(()=>{
  const envs={'CartPole-v1':[500,4],'Acrobot-v1':[500,6],'MountainCar-v0':[200,2],
    'Pendulum-v1':[200,3],'MountainCarContinuous-v0':[999,2]}
  const algorithms=['PPO','DQN','SAC']
  const bounds={steps:[1000,500000],seed:[0,999990],runs:[1,5],episodes:[5,50],lr:[.000001,.01],gamma:[.8,1],target:[-1e6,1e6]}
  const labels={steps:'Steps per run',seed:'First training seed',runs:'Training seeds',episodes:'Evaluation episodes per seed',lr:'Learning rate',gamma:'Discount factor',target:'Paper mean return (optional)'}
  function compatible(a,e){
    return algorithms.includes(a)&&Object.hasOwn(envs,e)&&(a==='PPO'||(a==='SAC')===['Pendulum-v1','MountainCarContinuous-v0'].includes(e))
  }
  function validate(c){
    if(!c||Object.keys(c).length!==9||!compatible(c.algorithm,c.env))throw Error('DQN needs discrete actions. SAC needs continuous actions. PPO supports both.')
    for(const [k,[lo,hi]] of Object.entries(bounds)){
      const x=c[k]
      if(k==='target'&&x===null)continue
      if(!Number.isFinite(x)||x<lo||x>hi||(!['gamma','lr','target'].includes(k)&&!Number.isInteger(x)))
        throw Error(labels[k]+' must be in '+lo+'–'+hi)
    }
    return c
  }
  function infer(text){
    const names=algorithms.filter((a,i)=>[/\b(?:PPO|proximal policy optimization)\b/i,/\b(?:DQN|deep Q[- ](?:network|learning)s?)\b/i,/\b(?:SAC|soft actor[- ]critic)\b/i][i].test(text))
    const matches=Object.keys(envs).filter(e=>new RegExp('\\b'+e.replace(/-v\d$/,'(?:$&)?(?!-v\\d)')+'\\b','i').test(text))
    const detected=!!(names.length||matches.length||/\b(?:reinforcement learning|gymnasium)\b/i.test(text))
    const issues=[],defaults=[]
    if(names.length!==1)issues.push('Select one supported algorithm')
    if(matches.length!==1)issues.push('Select one supported Gymnasium environment and version')
    if(/\b(?:double DQN|dueling|recurrent PPO|multi[- ]agent|HER|prioritized replay|reward shaping)\b/i.test(text))issues.push('Unsupported algorithm variant or reward protocol')
    const algorithm=names[0]||'PPO',env=matches[0]||(algorithm==='SAC'?'Pendulum-v1':'CartPole-v1')
    function read(k,re,def){
      const numbers=[...new Set(Array.from(text.matchAll(re),m=>{
        const raw=(m[1]??m[2]).replaceAll(',','').toLowerCase()
        return /[km]$/.test(raw)?Number(raw.slice(0,-1))*(raw.endsWith('k')?1000:1000000):Number(raw)
      }))]
      if(numbers.length>1)issues.push('Conflicting '+labels[k])
      if(!numbers.length&&def!==null)defaults.push(labels[k])
      return numbers[0]??def
    }
    const config={algorithm,env,
      steps:read('steps',/\b(\d[\d,]*(?:\.\d+)?(?:e[+-]?\d+|[km])?)\s+(?:(?:training|environment|time)\s+)*(?:timesteps|steps)\b|\b(?:total_timesteps|steps)\s*[:=]\s*(\d[\d,]*(?:\.\d+)?(?:e[+-]?\d+|[km])?)/gi,algorithm==='SAC'?8192:16384),
      seed:read('seed',/\bseed(?:\s+of)?\s*[:=]?\s*(-?\d+)/gi,42),
      runs:read('runs',/\b(\d+)\s+(?:(?:independent|training|random)\s+)*(?:seeds?|runs?)\b/gi,3),
      episodes:read('episodes',/\b(\d+)\s+(?:evaluation|test|eval)\s+episodes\b|evaluat\w* (?:over|for|on) (\d+) episodes/gi,10),
      lr:read('lr',/\b(?:learning[ _]rate|lr)(?:\s+of)?\s*[:=]?\s*(-?\d*\.?\d+(?:e[+-]?\d+)?)/gi,algorithm==='DQN'?.001:.0003),
      gamma:read('gamma',/(?:\bgamma|γ|discount factor)(?:\s+of)?\s*[:=]?\s*(-?\d*\.?\d+)/gi,.99),
      target:read('target',/\b(?:mean|average) (?:episodic )?(?:return|reward)(?:\s+(?:was|of))?\s*[:=]?\s*(-?\d+(?:\.\d+)?)/gi,null)}
    try{validate(config)}catch(e){issues.push(e.message)}
    return {detected,issues,defaults,config}
  }
  function plan(text,args=[]){
    const info=infer(text)
    if(args.some(x=>!['--rl','--cpu','--run'].includes(x)))throw Error('Use --rl with optional --run or --cpu')
    if(info.issues.length)throw Error(info.issues.join('. '))
    return validate(info.config)
  }
  function steps(c){
    const n={PPO:256,DQN:4,SAC:1}[c.algorithm]
    return Math.ceil(c.steps/n)*n
  }
  function check(r){
    const c=validate(r.config),[limit,dim]=envs[c.env],s=r.summary
    const ok=x=>{if(!x)throw Error('Inconsistent policy report')}
    const close=(x,y)=>Number.isFinite(x)&&Math.abs(x-y)<1e-7
    const avg=a=>a.reduce((x,y)=>x+y,0)/a.length
    function score(v){
      ok(Array.isArray(v.episodes)&&v.episodes.length===c.episodes)
      const m=avg(v.episodes.map((x,i)=>{
        ok(x.seed===1000000+i&&Number.isInteger(x.length)&&x.length>=1&&x.length<=limit&&Number.isFinite(x.reward)&&
          typeof x.terminated==='boolean'&&typeof x.truncated==='boolean'&&(x.terminated||x.truncated)&&(!x.truncated||x.length===limit))
        if(c.env==='CartPole-v1')ok(x.reward===x.length)
        return x.reward
      }))
      ok(close(v.mean,m))
      return m
    }
    ok(r.schema===20&&['train','replay'].includes(r.mode)&&Array.isArray(r.trials)&&r.trials.length===c.runs)
    const base=score(r.baseline)
    const values=r.trials.map((t,i)=>{
      ok(t.seed===c.seed+i&&t.steps===steps(c)&&t.file==='policy-'+t.seed+'.safetensors'&&/^[0-9a-f]{64}$/.test(t.sha256))
      return score(t.evaluation)
    })
    const m=avg(values)
    ok(close(s.mean,m)&&close(s.improvement,m-base))
    ok(c.target===null?s.gap===null:close(s.gap,m-c.target))
    ok(values.length===1?s.seedStd===null:close(s.seedStd,Math.sqrt(values.reduce((v,x)=>v+(x-m)**2,0)/(values.length-1))))
    ok(Array.isArray(r.trace)&&r.trace.length===r.trials[0].evaluation.episodes[0].length+1&&
       r.trace.every(x=>Array.isArray(x)&&x.length===dim&&x.every(y=>Number.isFinite(y)&&Math.abs(y)<10000)))
    return s
  }
  function runner(src,c){
    if(!src.includes('JOB = None'))throw Error('Trainer unavailable')
    return src.replace('JOB = None',()=>'JOB = json.loads('+JSON.stringify(JSON.stringify(validate(c)))+')')
  }
  function notebook(src,c){
    const cell=source=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{},cells:[
      {cell_type:'markdown',metadata:{},source:'## ReplicaAI · '+c.algorithm+' on '+c.env+'\nCPU training and deterministic evaluation. Save the printed ZIP before closing.'},
      cell('%pip install -q stable-baselines3==2.7.1 gymnasium==1.2.3 safetensors'),
      cell('import pathlib, tempfile, sys, subprocess, shutil\nfolder=pathlib.Path(tempfile.mkdtemp(prefix="replica20-",dir=".")).resolve()\nscript=folder/"rl_runner.py"\nscript.write_text('+JSON.stringify(runner(src,c))+',encoding="utf8")\nsubprocess.run([sys.executable,str(script),"--output",str(folder/"results")],check=True)\nprint(shutil.make_archive(str(folder),"zip",folder))')
    ]}
  }
  function replay(root,r){
    const cart=r.config.env==='CartPole-v1'
    if(!cart&&r.config.env!=='Pendulum-v1')return
    const el=addEl,trace=r.trace,box=el(root,'div','','source')
    el(box,'strong','Episode replay · training seed '+r.config.seed+' · evaluation seed 1000000')
    const canvas=el(box,'canvas')
    canvas.width=960;canvas.height=324
    canvas.style.cssText='position:static;display:block;width:100%;height:auto;opacity:1;border-radius:12px;margin-top:12px'
    const ctx=canvas.getContext('2d'),slider=el(box,'input')
    slider.type='range';slider.min=0;slider.max=trace.length-1;slider.value=0;slider.setAttribute('aria-label','Episode step')
    slider.style.cssText='width:100%;height:24px;accent-color:#5142c3'
    const bar=toolbar(box),status=el(bar,'span')
    let id=0,start=0
    function draw(){
      const i=+slider.value,s=trace[i]
      status.textContent='Step '+i+' / '+(trace.length-1)
      ctx.fillStyle='#141632';ctx.fillRect(0,0,960,324)
      function line(x,y,a,b,col,w){
        ctx.strokeStyle=col;ctx.lineWidth=w;ctx.lineCap='round';ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(a,b);ctx.stroke()
      }
      for(let x=40;x<960;x+=40)line(x,0,x,324,'#252749',1)
      for(let y=2;y<324;y+=40)line(0,y,960,y,'#252749',1)
      const x=cart?480+160*s[0]:480,y=cart?236:162
      if(cart){
        line(36,272,924,272,'#817db7',5)
        for(const p of [96,864])line(p,245,p,284,'#ff917f',5)
        ctx.fillStyle='#9988ff';ctx.fillRect(x-45,224,90,34)
        for(const p of [x-28,x+28])line(p,261,p,262,'#ebeaff',18)
      }
      const dx=cart?190*Math.sin(s[2]):-124*s[1],dy=cart?-190*Math.cos(s[2]):-124*s[0]
      line(x,y,x+dx,y+dy,'#54ecc9',14)
      line(x+dx,y+dy,x+dx,y+dy+0.1,'#54ecc9',cart?16:38)
      line(x,y,x,y+.1,'#f6f6ff',18)
    }
    const button=action(bar,'Play episode',()=>{
      if(id)return stop()
      if(+slider.value===trace.length-1)slider.value=0
      const ms=cart?20:50
      start=performance.now()-ms*Number(slider.value)
      button.textContent='Pause'
      function frame(t){
        if(!box.isConnected||!box.getClientRects().length)return stop()
        slider.value=Math.floor((t-start)/ms);draw()
        if(+slider.value>=trace.length-1)return stop()
        id=requestAnimationFrame(frame)
      }
      id=requestAnimationFrame(frame)
    })
    function stop(){cancelAnimationFrame(id);id=0;button.textContent='Play episode'}
    slider.oninput=()=>{stop();draw()}
    draw()
  }
  function open(text=paper?.all||''){
    const root=panel('Reinforcement learning lab'),el=addEl,p=infer(text)
    el(root,'small','PHASE 20   /   GYMNASIUM','accent')
    el(root,'h3','Train a policy and evaluate it against random actions')
    el(root,'p','Explore recorded runs below or prepare a CPU experiment. Training runs on your machine. Each seed gets the same evaluation starts in a separate environment.')
    const top=toolbar(root)
    action(top,'Choose paper',paperInput)
    for(const a of algorithms)action(top,a+' pilot',async()=>{
      try{display(await (await fetch('/demo/assets/rl_'+a+'.json')).json(),true)}
      catch(e){status.textContent=e.message}
    })
    if(text){
      for(const issue of p.issues)el(root,'p',issue+'. Review this exploratory configuration.','error')
      if(p.defaults.length)el(root,'p','Default values · '+p.defaults.join(', '))
    }
    const grid=el(root,'div','','fields'),a=pick(grid,'Algorithm',algorithms),e=pick(grid,'Environment',Object.keys(envs)),fields={}
    a.value=p.config.algorithm;e.value=p.config.env
    for(const [k,label] of Object.entries(labels)){
      const x=fields[k]=el(el(grid,'label',label),'input')
      x.type='number';x.step=['gamma','lr','target'].includes(k)?'any':'1'
      x.min=bounds[k][0];x.max=bounds[k][1];x.value=p.config[k]??''
    }
    function current(){
      const c={algorithm:a.value,env:e.value}
      for(const [k,x] of Object.entries(fields))c[k]=k==='target'&&x.value===''?null:x.valueAsNumber
      return validate(c)
    }
    const note=el(root,'p','','source')
    function update(){
      try{
        const c=current()
        note.textContent=steps(c)+' actual steps per seed · '+(steps(c)*c.runs).toLocaleString()+' total training steps · '+c.episodes*c.runs+' deterministic evaluation episodes. PPO completes 256-step rollouts and DQN completes 4-step blocks.'
      }catch(err){note.textContent=err.message}
    }
    a.onchange=()=>{
      if(!compatible(a.value,e.value))e.value=a.value==='SAC'?'Pendulum-v1':'CartPole-v1'
      update()
    }
    grid.oninput=update;grid.onchange=update;update()
    const row=toolbar(root),status=el(root,'p')
    status.role='status'
    for(const name of ['CPU notebook','Standalone trainer','Job settings']){
      action(row,name,async()=>{
        try{
          const c=current()
          if(name==='Job settings')saveJSON('rl-job.json',c)
          else{
            const src=await (await fetch('/demo/assets/rl_runner.py')).text()
            if(name==='CPU notebook')saveJSON('ReplicaAI-RL.ipynb',notebook(src,c))
            else saveCode('rl_runner.py',new Blob([runner(src,c)],{type:'text/plain'}))
          }
          status.textContent='Exported. Run externally and import rl-result.json. Keep the policy files for replay.'
        }catch(err){status.textContent=err.message}
      },name==='CPU notebook'?'primary':'')
    }
    const file=el(el(root,'label','Import rl-result.json'),'input'),out=el(root,'div')
    file.type='file';file.accept='.json'
    file.onchange=async()=>{
      out.replaceChildren()
      try{
        if(!file.files.length||file.files[0].size>1000000)throw Error('Choose a report below 1 MB')
        display(JSON.parse(await file.files[0].text()),false)
      }catch(err){el(out,'p',err.message,'error')}
    }
    function display(r,archived){
      const s=check(r),c=r.config,fmt=x=>x.toFixed(2)
      out.replaceChildren()
      el(out,'h3',c.algorithm+' · '+c.env+' · '+(archived?'Archived CPU pilot':'Imported report'))
      el(out,'p',c.runs+' seeds · '+steps(c)+' steps each · '+c.episodes+' evaluation episodes per seed')
      el(out,'strong','Mean return '+fmt(s.mean)+' · Random '+fmt(r.baseline.mean)+' · Difference '+fmt(s.improvement))
      el(out,'p','Across-seed SD '+(s.seedStd===null?'unavailable':fmt(s.seedStd))+(s.gap===null?'':' · Measured minus paper '+fmt(s.gap)))
      if(!archived)el(out,'small','Episode totals checked. Source and policy identity unverified.')
      replay(out,r)
      for(const trial of r.trials){
        const box=el(out,'div','','source')
        el(box,'strong','Seed '+trial.seed+' · mean '+fmt(trial.evaluation.mean))
        el(box,'p',trial.evaluation.episodes.map(x=>fmt(x.reward)).join('  /  '))
      }
      const details=el(out,'details')
      el(details,'summary','Training settings and software versions')
      el(details,'pre',JSON.stringify({config:c,options:r.options,runtime:r.runtime},null,2))
      action(toolbar(out),'Save policy report',()=>saveJSON('rl-result.json',r))
      out.scrollIntoView({block:'start'})
    }
  }
  return {open,infer,plan,validate,steps,runner,notebook,check}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=rl20
