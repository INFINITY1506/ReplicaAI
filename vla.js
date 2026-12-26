// ReplicaAI Phase 28. Paper text and imported reports stay in the browser.
const vla28=(()=>{
  const OPEN='OpenVLA',DIFF='Diffusion'
  const revision='962318cec55ac10993ff0f5f43eda9a270b4c873'
  const model='openvla/openvla-7b-finetuned-libero-spatial'
  const locations=['between the plate and the ramekin','next to the ramekin','from table center','on the cookie box',
    'in the top drawer of the wooden cabinet','on the ramekin','next to the cookie box','on the stove',
    'next to the plate','on the wooden cabinet']
  const instructions=locations.map(x=>'pick up the black bowl '+x+' and place it on the plate')
  const commands=['red','blue'].map(color=>'Place the green block on the '+color+' pad.')
  const seeds=[42,5042,10042]
  const assert=(ok,msg='Check the VLA report format')=>{if(!ok)throw Error(msg)}
  const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b)
  const vector=(xs,n,test)=>Array.isArray(xs)&&xs.length===n&&xs.every(test)
  const finite=Number.isFinite,int=Number.isInteger
  const bounded=x=>finite(x)&&Math.abs(x)<10
  const unit=x=>finite(x)&&Math.abs(x)<=1
  const near=(x,y)=>finite(x)&&Math.abs(x-y)<1e-8
  const distance=(p,q)=>Math.hypot(p[0]-q[0],p[1]-q[1],p[2]-q[2])
  function validate(c){
    assert(c&&[OPEN,DIFF].includes(c.policy),'Choose OpenVLA or Diffusion')
    const spatial=c.policy===OPEN
    assert(Object.keys(c).sort().join()===(spatial?'episodes,policy,seed,task':'demos,policy,scenes,seed'),'Invalid job fields')
    assert(int(c.seed)&&c.seed>=0&&c.seed<2**31,'Use an integer seed from 0 to 2147483647')
    if(spatial){
      assert(int(c.task)&&c.task>=0&&c.task<10,'Choose LIBERO-Spatial task 0 to 9')
      assert([1,5,10,50].includes(c.episodes),'Choose 1, 5, 10 or 50 initial states')
    }else{
      assert([32,96,192].includes(c.demos),'Use 32, 96 or 192 demonstrations')
      assert([4,16,32].includes(c.scenes),'Choose 4, 16 or 32 paired scenes')
    }
    return c
  }
  function infer(t){
    const open=/\bopen[- ]?vla\b/i.test(t),diff=/\bdiffusion[- ]polic(?:y|ies)\b|\baction[- ]diffusion\b/i.test(t)
    const spatial=/\blibero[- _]spatial\b/i.test(t)
    const detected=open||diff||spatial||/\bvision[- ]language[- ]action\b|\bVLA\b|\blanguage[- ](?:guided|conditioned) (?:robotic )?manipulation\b/i.test(t)
    const issues=[],defaults=[]
    const number=(re,fallback,unit)=>{
      const values=[...new Set(Array.from(t.matchAll(re),m=>Number(m[1].replaceAll(',',''))))]
      if(values.length>1)issues.push('Choose one value for '+unit)
      if(!values.length)defaults.push(unit+' '+fallback)
      return values[0]??fallback
    }
    const seed=number(/\bseed\s*[:=]?\s*(-?\d+(?:\.\d+)?)/gi,42,'seed')
    if(open&&diff)issues.push('Prepare OpenVLA and Diffusion Policy as separate experiments')
    if(/\b(?:libero[- _](?:object|goal|10|90|100|long)|aloha|push[- ]?t|droid|metaworld|fetchpush|rt[- ]?[12]|smolvla|openvla[- ]oft|octo)\b/i.test(t))
      issues.push('This model or benchmark needs a different protocol')
    let config
    if(open||spatial){
      if(diff||/\bfetch|(?:\b\d+\s+(?:demonstrations|demos|epochs))|\b(?:lora|fine[- ]tuning|8[- ]?bit|full precision)\b/i.test(t))
        issues.push('OpenVLA uses frozen 4-bit inference on LIBERO-Spatial')
      if(!open)defaults.push('OpenVLA 7B NF4')
      if(!spatial)defaults.push('LIBERO-Spatial')
      const matches=instructions.map((x,i)=>t.toLowerCase().includes(x)?i:null).filter(i=>i!==null)
      const task=number(/\btask(?: id| index)?\s*[:=#]?\s*(-?\d+(?:\.\d+)?)/gi,matches[0]??0,'task')
      if(matches.length&&defaults.includes('task '+task))defaults.splice(defaults.indexOf('task '+task),1)
      if(matches.some(i=>i!==task))issues.push('Choose a single matching spatial task')
      config={policy:OPEN,seed,task,episodes:number(/(-?\d[\d,]*(?:\.\d+)?)\s+(?:(?:evaluation|test) )?(?:episodes?|trials?|initial states?)\b/gi,5,'episodes')}
    }else{
      if(!diff)defaults.push('Diffusion Policy')
      if(!/\bfetch[- ]?pick[- ]?and[- ]?place\b/i.test(t))defaults.push('two-pad Fetch task')
      if(/\blibero\b|\bfetchpickandplace-v(?!4\b)\d+|\b\d+\s+(?:test )?episodes?\b/i.test(t))
        issues.push('Diffusion uses FetchPickAndPlace-v4 with two instructions per scene. Specify paired scenes.')
      for(const m of t.matchAll(/\b(\d+)\s+(denoising steps?|training epochs?|epochs?|action steps?)\b/gi)){
        if(+m[1]!==(/^denois/i.test(m[2])?12:/^action/i.test(m[2])?8:60))issues.push('Use 12 denoising steps, 8 action steps and 60 epochs')
      }
      config={policy:DIFF,seed,demos:number(/(-?\d[\d,]*(?:\.\d+)?)\s+(?:(?:expert|scripted) )?(?:demonstrations|demos)\b/gi,192,'demonstrations'),
        scenes:number(/(-?\d[\d,]*(?:\.\d+)?)\s+(?:(?:held[- ]out|test|paired) )*scenes?\b/gi,16,'paired scenes')}
    }
    try{validate(config)}catch(e){issues.push(e.message)}
    return {detected,config,issues,defaults}
  }
  function plan(t,args=[]){
    const info=infer(t)
    assert(info.detected,'Supply OpenVLA or language-guided diffusion methods')
    assert(!info.issues.length,info.issues.join('. '))
    const flags=['--vla','--run',info.config.policy===OPEN?'--cuda':'--cpu']
    assert(args.every(a=>flags.includes(a)),'Valid flags for this policy are '+flags.join(', '))
    return validate(info.config)
  }

  function shot(jpeg){
    return typeof jpeg==='string'&&jpeg.length<82000&&/^\/9j\/[a-zA-Z0-9+/]+={0,2}$/.test(jpeg)
  }
  function shots(xs,steps){
    return vector(xs,Math.ceil(steps/5)+1,(pair,i)=>Array.isArray(pair)&&pair.length===2&&
      pair[0]===Math.min(i*5,steps)&&shot(pair[1]))
  }
  function score(trace,goal){
    const last=trace.at(-1),gap=distance(last,goal)
    const lifted=trace.some(f=>f[2]>.48),released=Math.min(last[6],last[7])>.025
    return {gap,lifted,released,win:gap<.05&&lifted&&released}
  }
  const modes={guided:'Full instruction',noText:'Masked color word',noRGB:'Masked image features'}
  function summarize(rows,key){
    let wins=0,pairs=0,wrong=0,gap=0
    for(const row of rows){
      let count=0
      row[key].forEach(({trace},i)=>{
        const s=score(trace,row.targets[i])
        gap+=s.gap
        count+=Number(s.win)
        wrong+=Number(score(trace,row.targets[1-i]).win)
      })
      pairs+=Number(count===2)
      wins+=count
    }
    return {wins,pairs,wrong,gap:gap/(2*rows.length)}
  }
  function checkFetch(r,c){
    assert(same(r.instructions,commands)&&['trained','loaded'].includes(r.source))
    assert(vector(r.losses,r.source==='trained'?60:0,x=>finite(x)&&x>=0))
    assert(Array.isArray(r.rows)&&r.rows.length===c.scenes)
    r.rows.forEach((row,i)=>{
      assert(row.seed===c.seed+3000+i&&shot(row.overview)&&vector(row.centers,3,p=>vector(p,2,bounded)))
      assert(vector(row.targets,2,p=>vector(p,3,bounded)&&p[2]===.425)&&distance(...row.targets)>.14)
      const initial=row.guided[0].trace[0]
      assert(row.targets.every(p=>distance(p,initial)>.10))
      for(const key of Object.keys(modes)){
        assert(vector(row[key],2,x=>vector(x.trace,51,f=>vector(f,8,bounded))&&same(x.trace[0],initial)&&
          vector(x.actions,50,a=>vector(a,4,unit))&&(key==='guided'?shots(x.shots,50):same(x.shots,[]))),'Check paired reset, action and frame counts')
      }
      assert(same(row.noText[0].actions,row.noText[1].actions),'Masked commands must have the same actions')
    })
    for(const key of Object.keys(modes)){
      const value=summarize(r.rows,key)
      assert(Object.keys(value).every(k=>near(r.metrics[key][k],value[k])),'Scores disagree with the trajectories')
    }
  }
  // Independent token decoding for the frozen LIBERO-Spatial normalization.
  const low=[-.7454732114076613,-.6616071462631226,-.9375,-.1071428582072258,-.20678570866584778,-.1842857152223587]
  const high=[.9375,.8758928775787354,.9321428537368774,.1039285734295845,.17678570747375488,.14571428298950195]
  function decode(id,i){
    const center=(Math.min(31999-id,254)+.5)/255
    return i===6?(center<.75?1:-1):low[i]+center*(high[i]-low[i])
  }
  function checkOpen(r,c){
    assert(r.model===model&&r.revision===revision&&r.precision==='NF4'&&r.instruction===instructions[c.task],'Check OpenVLA checkpoint and spatial instruction')
    assert(Array.isArray(r.rows)&&r.rows.length===c.episodes)
    let wins=0
    r.rows.forEach((row,i)=>{
      const n=row.actions.length
      assert(row.state===i&&typeof row.success==='boolean'&&n>0&&n<=220&&shots(row.shots,n))
      assert(vector(row.positions,n+1,p=>vector(p,3,bounded)))
      assert(vector(row.actions,n,a=>vector(a,7,unit))&&vector(row.tokens,n,(t,j)=>vector(t,7,
        (id,k)=>int(id)&&id>=31744&&id<32000&&near(row.actions[j][k],decode(id,k)))),'Action tokens disagree with the simulator commands')
      wins+=Number(row.success)
    })
    assert(near(r.success,wins/c.episodes),'Check success count')
  }
  function check(r){
    const c=validate(r.config)
    assert(r.schema===28&&['torch','mujoco','numpy'].every(k=>typeof r.runtime[k]==='string'))
    if(c.policy===OPEN)checkOpen(r,c)
    else checkFetch(r,c)
    return r
  }

  const base='torch==2.9.1 numpy==1.26.4 mujoco==3.3.7 pillow==13.0.0 safetensors==0.8.0'
  const deps=policy=>base+(policy===OPEN?
    ' torchvision==0.24.1 transformers==4.57.3 timm==0.9.16 bitsandbytes==0.49.1 accelerate==1.12.0 huggingface-hub==0.36.2 hf-libero==0.1.6 opencv-python==4.11.0.86':
    ' gymnasium-robotics==1.4.3 gymnasium==1.4.0')
  function runner(src,c){
    assert(src.includes('JOB = None'),'Invalid VLA runner template')
    return src.replace('JOB = None',()=>'JOB = json.loads('+JSON.stringify(JSON.stringify(validate(c)))+')')
  }
  function notebook(src,c){
    const cell=source=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source})
    const help=c.policy===OPEN?'Select a BF16 CUDA runtime. This downloads approximately 15 GB of frozen weights and LIBERO assets.':'Training runs on CPU. MuJoCo requires a working OpenGL backend.'
    return {nbformat:4,nbformat_minor:4,metadata:{},cells:[
      {cell_type:'markdown',metadata:{},source:'## ReplicaAI · '+c.policy+' in simulation\n'+help+' Use Python 3.12. The final cell saves the evidence in a ZIP.'},
      cell((c.policy===OPEN?'%pip install -q torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128\n':'')+'%pip install -q '+deps(c.policy)),
      cell('import sys, os, tempfile, pathlib, subprocess, shutil\nfolder=pathlib.Path(tempfile.mkdtemp(prefix="replica28-",dir=".")).resolve()\nscript=folder/"vla_runner.py"\nscript.write_text('+JSON.stringify(runner(src,c))+',encoding="utf8")\nenv=os.environ.copy()\nif sys.platform=="linux" and not env.get("DISPLAY"):\n    env.setdefault("MUJOCO_GL","egl")\nsubprocess.run([sys.executable,str(script),"--output",str(folder/"results")],env=env,check=True)\nprint(shutil.make_archive(str(folder),"zip",folder))')
    ]}
  }
  const cm=d=>(100*d).toFixed(2)+' cm'
  const img=(el,alt)=>{
    const tag=addEl(el,'img')
    tag.alt=alt
    return tag
  }
  function styles28(root){
    addEl(root,'style',[
      '.vlaGrid{display:grid;grid-template-columns:1fr 1fr;gap:14px;align-items:start}',
      '.vlaTile{border:1px solid #dfe3ee;border-radius:14px;overflow:hidden;background:#f8f9fd}',
      '.vlaTile img{display:block;width:100%;aspect-ratio:1;background:#e4e7f0;object-fit:cover}',
      '.vlaTile strong,.vlaTile small{padding:9px 12px;display:block;font-variant-numeric:tabular-nums}',
      '.vlaTile small{font-size:13px;color:#42516b}',
      '.vlaScores{width:100%;border-collapse:collapse;text-align:right;font-size:13px;font-variant-numeric:tabular-nums}',
      '.vlaScores td,.vlaScores th{padding:8px;border-bottom:1px solid #e4e7ef}',
      '.vlaScores :is(td,th):first-child{text-align:left}',
      '.vlaScores tr:nth-child(2){color:#305f55;background:#edf9f4;font-weight:600}',
      '#publicLab .vlaScrub{width:100%;accent-color:#584bcb;cursor:pointer;height:22px;padding:0}',
      '.vlaAction{display:grid;grid-template-columns:52px 1fr 52px;gap:8px;align-items:center;font-variant-numeric:tabular-nums;font-size:12px;margin:6px 0}',
      '.vlaAction div{position:relative;background:#e8ebf3;height:8px;border-radius:5px}',
      '.vlaAction i{position:absolute;height:100%;border-radius:5px}',
      '.vlaAction output{text-align:right}.vlaSide{padding:12px;background:#f6f7fb;border-radius:12px}',
      '@media(max-width:520px){.vlaGrid{gap:7px}.vlaScores td,.vlaScores th{padding:5px 3px}.vlaTelemetry{grid-template-columns:1fr}.vlaTile strong,.vlaTile small{padding:6px;font-size:12px}}'
    ].join(''))
  }
  function replay(view,r){
    view.replaceChildren()
    const c=r.config,open=c.policy===OPEN
    const n=r.rows.length
    const heading=addEl(view,'strong',open?'OpenVLA 7B · LIBERO-Spatial · NF4':'Diffusion Policy · Fetch · seed '+c.seed)
    if(open){
      const won=r.rows.filter(x=>x.success).length
      addEl(view,'p',r.instruction[0].toUpperCase()+r.instruction.slice(1)+'.')
      heading.textContent+=' · '+won+' / '+n+' successful'
    }else{
      addEl(view,'p','Same scene, same starting noise, different target words. Compare both instructions side by side.')
      const table=addEl(view,'table','','vlaScores')
      const line=(cells,tag)=>{const row=addEl(table,'tr');cells.forEach(t=>addEl(row,tag,t))}
      line(['Inputs','Placed','Both pads','Mean gap'],'th')
      for(const [key,label] of Object.entries(modes)){
        const s=summarize(r.rows,key)
        line([label,s.wins+' / '+n*2,s.pairs+' / '+n,cm(s.gap)],'td')
      }
    }
    const choices=toolbar(view)
    const selector=pick(choices,open?'Initial state':'Paired scene',r.rows.map((x,i)=>open?String(x.state):((i+1)+' · seed '+x.seed)))
    const failure=x=>open?!x.success:x.guided.some((a,j)=>!score(a.trace,x.targets[j]).win)
    const miss=action(choices,'Next miss',()=>{
      const i=selector.selectedIndex
      for(let d=1;d<=n;d++)if(failure(r.rows[(i+d)%n])){
        selector.selectedIndex=(i+d)%n;reset(true);break
      }
    })
    miss.disabled=!r.rows.some(failure)
    const grid=addEl(view,'div','','vlaGrid'+(open?' vlaTelemetry':''))
    const cards=(open?['Agent camera']:commands).map((label,i)=>{
      const card=addEl(grid,'div','','vlaTile')
      const h=addEl(card,'strong',label)
      if(!open)h.style.color=i?'#2559ba':'#b43338'
      return {frame:img(card,label+' simulation'),detail:addEl(card,'small')}
    })
    let bar,tokenLine,overview
    if(open){
      const side=addEl(grid,'div','','vlaSide')
      addEl(side,'strong','Executed command')
      bar=['ΔX','ΔY','ΔZ','Roll','Pitch','Yaw','Grip'].map(title=>{
        const box=addEl(side,'div','','vlaAction')
        addEl(box,'span',title)
        return [addEl(addEl(box,'div'),'i'),addEl(box,'output')]
      })
      tokenLine=addEl(side,'small')
    }
    const controls=toolbar(view),play=action(controls,'Play trial',toggle,'primary'),state=addEl(controls,'strong')
    const slide=addEl(view,'input','','vlaScrub')
    slide.type='range';slide.min=0;slide.step=1;slide.setAttribute('aria-label','Camera frame')
    if(!open){
      const info=addEl(view,'details')
      addEl(info,'summary','See the policy input and scoring rules')
      overview=img(info,'Overhead RGB at reset')
      overview.width=160;overview.height=160
      addEl(info,'p','The policy receives color centroids from this overhead view, a target color word, gripper state and a phase clock. The replay cameras show the arm. Success requires a lift above 48 cm, open fingers and a final block center less than 5 cm from the requested pad. Both pads means both instructions succeeded on that reset.')
    }
    addEl(view,'p',open?'Camera samples every five actions. The lab checks seven tokens per action and counts success flags recorded by LIBERO. The chart shows the most recent action.':'The lab recalculates lift, release and placement from all 51 states. Replay cameras sample every five actions.')
    let anim=null
    const current=()=>r.rows[selector.selectedIndex]
    function paint(){
      const row=current(),idx=+slide.value
      const step=(open?row:row.guided[0]).shots[idx][0]
      state.textContent='Step '+step+' / '+(open?row.actions.length:50)
      cards.forEach(({frame,detail},j)=>{
        const run=open?row:row.guided[j]
        frame.src='data:image/jpeg;base64,'+run.shots[idx][1]
        if(open){
          detail.textContent='Final outcome · '+(row.success?'Success':'Miss')+' after '+run.actions.length+' actions'
          const a=run.actions[step-1]||Array(7).fill(0)
          a.forEach((v,i)=>{
            const [fill,num]=bar[i]
            fill.style.cssText='left:'+(50+Math.min(0,v)*50)+'%;width:'+Math.abs(v)*50+'%;background:'+(v<0?'#bd6442':'#584bcb')
            num.textContent=step?v.toFixed(3):'—'
          })
          tokenLine.textContent=step?'Tokens · '+run.tokens[step-1].join(' '):'At reset · no action yet'
        }else{
          const s=score(run.trace,row.targets[j])
          detail.textContent=(s.win?'Placed':!s.lifted?'No lift':!s.released?'No release':'Miss')+' · final gap '+cm(s.gap)
        }
      })
    }
    function stop(){
      if(anim!==null)cancelAnimationFrame(anim)
      anim=null;play.textContent='Play trial'
    }
    function reset(end=false){
      stop()
      const row=current()
      slide.max=(open?row:row.guided[0]).shots.length-1
      slide.value=end?slide.max:0
      if(overview)overview.src='data:image/jpeg;base64,'+row.overview
      paint()
    }
    function toggle(){
      if(anim!==null){stop();return}
      if(slide.value===slide.max)slide.value=0
      const period=open?160:285
      const start=performance.now()-period*(+slide.value)
      play.textContent='Pause trial'
      function tick(now){
        if(!view.isConnected||!modal.open||!slide.isConnected){stop();return}
        const next=Math.min(+slide.max,Math.max(0,Math.floor((now-start)/period)))
        if(+slide.value!==next){slide.value=next;paint()}
        if(next===+slide.max)stop()
        else anim=requestAnimationFrame(tick)
      }
      paint();anim=requestAnimationFrame(tick)
    }
    selector.onchange=()=>reset()
    slide.oninput=()=>{stop();paint()}
    reset()
    action(toolbar(view),'Save checked report',()=>saveCode('vla-result.json',new Blob([JSON.stringify(r)],{type:'application/json'})))
  }

  async function asset(name){
    const res=await fetch('/demo/assets/'+name)
    assert(res.ok,'Unable to load '+name)
    return res
  }
  function open(text=paper?.all||''){
    const root=panel('Vision-language-action lab')
    styles28(root)
    const info=infer(text),c=info.config
    addEl(root,'p','Watch recorded MuJoCo trials or prepare a new run. OpenVLA and the diffusion policy use different robots, goals and success criteria.')
    const grid=addEl(root,'div','','vlaGrid')
    const recorded=pick(grid,'Recorded experiment',['Diffusion · Fetch','OpenVLA · LIBERO-Spatial'])
    recorded.selectedIndex=Number(c.policy===OPEN)
    const trial=pick(grid,'Recorded seed',seeds)
    if(seeds.includes(c.seed))trial.value=c.seed
    const view=addEl(root,'div')
    let request=0
    async function load(){
      const spatial=recorded.selectedIndex===1,seed=spatial?42:+trial.value,id=++request
      trial.parentElement.style.display=spatial?'none':'block'
      trial.disabled=spatial
      if(spatial)trial.value=42
      view.textContent='Checking simulation evidence…'
      try{
        const r=check(await (await asset(spatial?'vla-spatial.json':'vla-fetch-'+seed+'.json')).json())
        if(id!==request)return
        assert(r.config.seed===seed&&r.config.policy===(spatial?OPEN:DIFF),'Mismatched recorded experiment')
        replay(view,r)
      }catch(e){if(id===request)view.textContent=e.message}
    }
    load()
    const importPanel=addEl(root,'details')
    addEl(importPanel,'summary','Check a local simulation report')
    const file=addEl(addEl(importPanel,'label','Choose vla-result.json'),'input')
    file.type='file';file.accept='.json'
    const notice=addEl(importPanel,'p')
    file.onchange=async()=>{
      try{
        const f=file.files[0]
        assert(f&&f.size<=48000000,'Choose a JSON report under 48 MB')
        const r=check(JSON.parse(await f.text()))
        request++
        replay(view,r)
        view.prepend(Object.assign(document.createElement('h3'),{textContent:'Imported report · provenance unverified'}))
        notice.textContent='Report structure and scores checked in this tab.'
        view.scrollIntoView()
      }catch(e){notice.textContent=e.message}
    }
    action(toolbar(importPanel),'Restore recorded experiment',()=>{notice.textContent='';load()})
    addEl(root,'h3','Prepare a simulation')
    addEl(root,'p','Fresh runs use an external Python 3.12 environment. No physical robot is connected.')
    if(info.detected){
      if(info.issues.length)addEl(root,'p',info.issues.join('. ')+'. The form below is an editable pilot. Review differences before exporting.','error')
      addEl(root,'p',info.defaults.length?'Defaults · '+info.defaults.join(' / '):'Review the settings extracted from the paper.')
    }
    const main=addEl(root,'div','','vlaGrid'),policy=pick(main,'Run policy',[DIFF,OPEN])
    policy.value=c.policy
    const seed=addEl(addEl(main,'label','Run seed'),'input')
    seed.type='number';seed.min=0;seed.max=2147483647;seed.value=c.seed
    const params=addEl(root,'div'),hint=addEl(root,'p'),buttons=toolbar(root),status=addEl(root,'p')
    let job
    function setup(){
      params.replaceChildren();status.textContent=''
      if(policy.value===OPEN){
        const task=pick(params,'LIBERO-Spatial task',locations.map((x,i)=>i+' · Bowl '+x))
        const episodes=pick(params,'Initial states',[1,5,10,50])
        task.selectedIndex=locations[c.task]?c.task:0
        episodes.value=[1,5,10,50].includes(c.episodes)?c.episodes:5
        task.onchange=()=>{hint.textContent='“'+instructions[task.selectedIndex]+'” · Frozen OpenVLA 7B, NF4, up to 220 actions. A BF16 CUDA GPU and about 15 GB of model downloads are required.'}
        task.onchange()
        job=()=>validate({policy:OPEN,seed:seed.valueAsNumber,episodes:+episodes.value,task:task.selectedIndex})
      }else{
        const box=addEl(params,'div','','vlaGrid')
        const demos=pick(box,'Demonstrations',[32,96,192]),scenes=pick(box,'Paired scenes',[4,16,32])
        demos.value=[32,96,192].includes(c.demos)?c.demos:192
        scenes.value=[4,16,32].includes(c.scenes)?c.scenes:16
        hint.textContent='CPU training · 60 epochs · 12 denoising steps · predict eight actions, execute two. Test the red and blue commands on each scene, then mask the language and image features separately.'
        job=()=>validate({policy:DIFF,seed:seed.valueAsNumber,demos:+demos.value,scenes:+scenes.value})
      }
    }
    policy.onchange=setup
    recorded.onchange=()=>{
      policy.value=recorded.selectedIndex?OPEN:DIFF
      load();setup()
      seed.value=trial.value
    }
    trial.onchange=()=>{seed.value=trial.value;load()}
    setup()
    for(const kind of ['Job','Python','Notebook','Dependencies'])action(buttons,'Export '+kind,async()=>{
      try{
        const cfg=job()
        if(kind==='Job')saveJSON('vla-job.json',cfg)
        else if(kind==='Dependencies')saveCode('requirements-vla.txt',new Blob([deps(cfg.policy).split(' ').join('\n')+'\n'],{type:'text/plain'}))
        else{
          const src=await (await asset('vla_runner.py')).text()
          if(kind==='Python')saveCode('vla_runner.py',new Blob([runner(src,cfg)],{type:'text/plain'}))
          else saveJSON('vla.ipynb',notebook(src,cfg))
        }
        status.textContent='Exported '+kind+' for '+cfg.policy
      }catch(e){status.textContent=e.message}
    })
  }
  return {infer,plan,validate,check,score,summarize,runner,notebook,open,instructions}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=vla28
