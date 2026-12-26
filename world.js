// Phase 29. Re-simulate each trajectory and score RGB predictions in this tab.
const world29=(()=>{
  const revision='e01491fad6434b2245a3b8ca201dd7faedcc458c'
  const seeds=[42,5042,10042],tasks=['Catch','Bounce'],names=['Random','Actor','Planner']
  const budgets=[50,1000,3000,6000],arrows=['←','·','→']
  const starts={
    Catch:[[0,0,0],[0,6,0],[1,5,0],[1,7,0],[2,5,0],[2,6,0],[3,0,0],[3,6,0],[4,1,0],[4,5,0],[5,3,0],[5,2,0],[6,7,0],[6,4,0],[7,6,0],[7,7,0]],
    Bounce:[[0,0,1],[0,6,1],[1,2,1],[1,3,-1],[2,2,1],[2,0,1],[3,4,-1],[3,0,1],[4,1,1],[4,4,-1],[5,7,-1],[5,1,-1],[6,0,1],[6,6,-1],[7,0,-1],[7,5,-1]]
  }
  const assert=(ok,msg='Invalid world model report')=>{if(!ok)throw Error(msg)}
  const vector=(xs,n,test)=>Array.isArray(xs)&&xs.length===n&&xs.every(test)
  const finite=Number.isFinite,int=Number.isInteger
  const near=(x,y)=>finite(x)&&Math.abs(x-y)<1e-6
  const same=(x,y)=>JSON.stringify(x)===JSON.stringify(y)
  const mean=xs=>xs.reduce((x,y)=>x+y,0)/xs.length
  function validate(c){
    assert(c&&Object.keys(c).sort().join()==='horizon,seed,task,updates','Invalid job fields')
    assert(tasks.includes(c.task),'Choose Catch or Bounce')
    assert(budgets.includes(c.updates),'Use 50, 1000, 3000 or 6000 updates')
    assert(int(c.seed)&&c.seed>=0&&c.seed<2**31,'Choose a nonnegative 31-bit seed')
    assert([1,2,3].includes(c.horizon),'Use a planning horizon of 1, 2 or 3')
    return c
  }
  function infer(t){
    const detected=/\bdreamer[- ]?v?3\b|\bworld[- ]models?\b|\bRSSM\b|\bmodel[- ]based (?:RL|reinforcement learning)\b|\blatent dynamics\b|\bvideo prediction\b/i.test(t)
    const issues=[],defaults=[]
    const bounce=/\bbounce\b/i.test(t),straight=/\bcatch\b/i.test(t)
    if(straight&&bounce)issues.push('Choose one task per job')
    if(!straight&&!bounce)defaults.push('Bounce')
    if(/\b(?:atari\w*|minecraft|crafter|dm[-_ ]?control|dmc|pendulum|cartpole|mujoco|procgen|bsuite|dreamer[- ]?v?[12]|td[- ]?mpc2?|muzero|ppo|sac|dqn|cem)\b/i.test(t))issues.push('This protocol supports DreamerV3 on the two ReplicaAI interception tasks')
    if(/\b\d[\d,]*\s+(?:environment steps|frames of training|epochs|training steps)\b/i.test(t))issues.push('Specify gradient updates for this protocol')
    const number=(re,d,label)=>{
      const xs=[...new Set(Array.from(t.matchAll(re),m=>Number(m[1].replaceAll(',',''))))]
      if(xs.length>1)issues.push('Choose one '+label)
      if(!xs.length)defaults.push(label+' '+d)
      return xs[0]??d
    }
    const config={task:straight?'Catch':'Bounce',updates:number(/(-?\d[\d,]*(?:\.\d+)?)\s+(?:(?:gradient|training|optimizer) )?updates?\b/gi,3000,'updates'),
      seed:number(/\bseed\s*[:=]?\s*(-?\d+(?:\.\d+)?)/gi,42,'seed'),
      horizon:number(/\b(?:planning |planner )?horizon\s*(?:of |[:=]\s*)?(-?\d+(?:\.\d+)?)/gi,3,'planning horizon')}
    try{validate(config)}catch(e){issues.push(e.message)}
    return {detected,config,issues,defaults}
  }
  function plan(t,args=[]){
    const info=infer(t)
    assert(info.detected,'Supply DreamerV3 or world model methods')
    assert(args.every(x=>['--world','--run','--cpu'].includes(x)),'Supported flags are --world, --cpu and --run')
    assert(!info.issues.length,info.issues.join('. '))
    return validate(info.config)
  }
  function simulate(start,actions){
    assert(vector(actions,7,a=>int(a)&&a>=0&&a<=2),'Check action sequence')
    let [x,p,v]=start
    const frames=[],rewards=[]
    for(let t=0;t<=7;t++){
      if(t){
        if(x+v<0||x+v>=8)v=-v
        x+=v;p=Math.max(0,Math.min(7,p+actions[t-1]-1))
        rewards.push(-Math.abs(x-p)/7+(t===7?(x===p?1:-1):0))
      }
      const frame=new Uint8Array(192)
      frame[3*(8*t+x)]=255;frame[3*(8*t+x)+1]=190;frame[3*(56+p)+2]=255
      frames.push(frame)
    }
    return {frames,rewards}
  }
  function rgb(s){
    assert(typeof s==='string'&&s.length===256&&/^[A-Za-z0-9+/]+$/.test(s),'Expected 8 × 8 RGB frame')
    return Uint8Array.from(atob(s),x=>x.charCodeAt(0))
  }
  const mse=(a,b)=>a.reduce((s,x,i)=>s+(x-b[i])**2,0)/(192*255**2)
  function summarize(rows){
    const scores={}
    for(const name of names){
      const runs=rows.map(x=>x.runs[name])
      scores[name]={catches:runs.filter(x=>x.rewards[6]>0).length,mean:mean(runs.map(x=>x.rewards.reduce((a,b)=>a+b,0)))}
    }
    const all=rows.flatMap(x=>x.forecasts)
    const errors=f=>Array.from({length:6},(_,i)=>mean(all.map(x=>mse(rgb(x.frames[i+2]),rgb(f(x,i))))))
    scores.video={mse:errors((x,i)=>x.predicted[i]),frozen:errors(x=>x.frames[1]),
      rewardMAE:mean(all.flatMap(x=>x.predictedRewards.map((a,i)=>Math.abs(a-x.rewards[i+1]))))}
    return scores
  }
  function check(r){
    const c=validate(r.config)
    assert(r.schema===29&&r.revision===revision&&int(r.parameters)&&r.parameters>0)
    assert(['jax','jaxlib','ninjax','elements','numpy','optax'].every(k=>typeof r.runtime[k]==='string'))
    assert(vector(r.history,1+Math.ceil(c.updates/100),(h,i)=>h.update===(i?Math.min(100*i,c.updates):1)&&
      ['image','con','dyn','rep','rew','value','policy','repval'].every(k=>finite(h[k]))))
    assert(Array.isArray(r.rows)&&r.rows.length===16)
    r.rows.forEach((row,i)=>{
      assert(same(row.start,starts[c.task][i]),'Wrong evaluation start')
      function verify(run){
        const sim=simulate(row.start,run.actions)
        assert(vector(run.rewards,7,(v,j)=>near(v,sim.rewards[j])),'Reward disagrees with simulation')
        return sim.frames
      }
      for(const name of names){
        const run=row.runs[name]
        verify(run)
        assert(vector(run.scores,name==='Planner'?7:0,(s,t)=>{
          const paths=3**Math.min(c.horizon,7-t)
          return vector(s,paths,finite)&&Math.floor(s.indexOf(Math.max(...s))/(paths/3))===run.actions[t]
        }),'Planner action disagrees with imagined returns')
      }
      assert(row.forecasts.length===4)
      row.forecasts.forEach((f,b)=>{
        const frames=verify(f)
        assert(vector(f.frames,8,(v,j)=>rgb(v).every((x,k)=>x===frames[j][k])),'Camera disagrees with simulation')
        assert(f.actions[0]===row.forecasts[0].actions[0]&&(!b||f.actions.slice(1).every(a=>a===b-1)))
        assert(vector(f.predicted,6,v=>rgb(v).length===192)&&vector(f.predictedRewards,6,finite))
        assert(vector(f.codes,6,x=>vector(x,12,k=>int(k)&&k>=0&&k<8)))
      })
    })
    const scores=summarize(r.rows)
    for(const name of names)assert(r.scores[name].catches===scores[name].catches&&near(r.scores[name].mean,scores[name].mean),'Control score mismatch')
    for(const k of ['mse','frozen'])assert(vector(r.scores.video[k],6,(v,i)=>near(v,scores.video[k][i])),'Video error mismatch')
    assert(near(r.scores.video.rewardMAE,scores.video.rewardMAE))
    return r
  }

  function runner(src,c){
    assert(src.includes('JOB = None'),'Missing world model template')
    return src.replace('JOB = None',()=>'JOB = json.loads('+JSON.stringify(JSON.stringify(validate(c)))+')')
  }
  function notebook(src,c,deps){
    const cell=source=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{},cells:[
      {cell_type:'markdown',metadata:{},source:'## ReplicaAI · DreamerV3 on '+c.task+'\nUse a Python 3.12 CPU runtime. The script checks the pinned upstream code before loading it. The ZIP includes experience, inference weights and the scored RGB clips.'},
      cell('%pip install -q '+deps.trim().split(/\s+/).map(x=>"'"+x+"'").join(' ')),
      cell('import pathlib, tempfile, subprocess, sys, shutil\nfolder=pathlib.Path(tempfile.mkdtemp(dir=".",prefix="replica29-")).resolve()\nscript=folder/"world_runner.py"\nscript.write_text('+JSON.stringify(runner(src,c))+',encoding="utf8")\nsubprocess.run([sys.executable,str(script),"--output",str(folder/"results")],check=True)\nprint(shutil.make_archive(str(folder),"zip",folder))')
    ]}
  }
  function board(canvas,bytes){
    const g=canvas.getContext('2d')
    g.fillStyle='#101931';g.fillRect(0,0,320,320)
    for(let i=0;i<64;i++){
      const [r,b,c]=bytes.slice(3*i,3*i+3)
      const x=4+39*(i%8),y=4+39*Math.floor(i/8)
      g.fillStyle='rgb('+Math.min(255,27+r)+','+Math.min(255,39+b+c*.44)+','+Math.min(255,67+c)+')'
      g.beginPath();g.roundRect(x+1,y+1,37,37,6);g.fill()
    }
  }
  const labels=['Mixed actions','Move left','Stay still','Move right']
  const sum=xs=>xs.reduce((a,b)=>a+b,0)
  function viewer(view,r){
    view.replaceChildren()
    const c=r.config,s=summarize(r.rows)
    addEl(view,'strong',c.task+' · seed '+c.seed+' · '+c.updates.toLocaleString('en-US')+' gradient updates')
    const line=addEl(view,'div','','wmScores')
    for(const name of names){
      const box=addEl(line,'div')
      addEl(box,'span',name==='Actor'?'DreamerV3 actor':name)
      addEl(box,'strong',s[name].catches+' / 16')
      addEl(box,'small','Return '+s[name].mean.toFixed(2))
    }
    addEl(view,'p','Catches on identical held-out starts. Each step costs the horizontal gap divided by seven. The final step adds one for a catch or subtracts one for a miss.')
    const top=addEl(view,'div','','wmPair')
    const mode=pick(top,'Inspect',['Video forecast','Planning decisions'])
    const scene=pick(top,'Test scene',r.rows.map((x,i)=>'Scene '+(i+1)))
    const branch=pick(view,'Actions after the two observed frames',labels)
    const stage=addEl(view,'div','','wmPair')
    const cards=[0,1].map(()=>{
      const div=addEl(stage,'div','','wmBoard')
      const title=addEl(div,'strong'),cv=addEl(div,'canvas')
      cv.width=cv.height=320
      return {title,cv,caption:addEl(div,'span')}
    })
    const bar=toolbar(view)
    const play=action(bar,'Play clip',toggle,'primary')
    const next=action(bar,'Next planner miss',()=>{
      for(let i=1;i<=16;i++){
        const index=(scene.selectedIndex+i)%16
        if(r.rows[index].runs.Planner.rewards[6]<0){scene.selectedIndex=index;reset(7);return}
      }
    })
    next.disabled=s.Planner.catches===16
    const marker=addEl(bar,'strong')
    const time=addEl(view,'input','','wmSlider')
    time.type='range';time.min=0;time.max=7;time.step=1;time.setAttribute('aria-label','Simulation frame')
    const detail=addEl(view,'div','','wmDetail'),notes=addEl(view,'p')
    let id=null
    function refresh(){
      const planning=mode.selectedIndex===1
      const row=r.rows[scene.selectedIndex],t=+time.value
      marker.textContent='Frame '+t+' / 7'
      detail.replaceChildren()
      branch.parentElement.style.display=planning?'none':'block'
      next.hidden=!planning
      const f=row.forecasts[branch.selectedIndex]
      cards.forEach(({title,cv,caption},j)=>{
        if(planning){
          const name=j?'Planner':'Actor',run=row.runs[name]
          title.textContent=j?'Latent planner':'DreamerV3 actor'
          board(cv,simulate(row.start,run.actions).frames[t])
          caption.textContent=(t===7?(run.rewards[6]>0?'Caught':'Missed'):'Return')+' · '+sum(run.rewards.slice(0,t)).toFixed(2)
        }else{
          const predict=j&&t>=2
          title.textContent=j?(predict?'Model forecast':'Observed input'):'Simulator'
          board(cv,rgb(predict?f.predicted[t-2]:f.frames[t]))
          caption.textContent=predict?'Predicted reward '+f.predictedRewards[t-2].toFixed(2):t?'Reward '+f.rewards[t-1].toFixed(2):'Initial frame'
        }
        cv.setAttribute('aria-label',title.textContent+' at frame '+t)
      })
      if(planning){
        const step=Math.min(t,6),run=row.runs.Planner,values=run.scores[step],path=values.indexOf(Math.max(...values))
        const best=path.toString(3).padStart(Math.round(Math.log(values.length)/Math.log(3)),'0')
        addEl(detail,'strong','Decision '+(step+1)+' · best imagined sequence '+[...best].map(a=>arrows[a]).join('  '))
        const group=addEl(detail,'div','','wmScores')
        for(let i=0;i<3;i++){
          const tile=addEl(group,'div','',run.actions[step]===i?'wmWin':'')
          addEl(tile,'small',['Left','Stay','Right'][i])
          addEl(tile,'strong',Math.max(...values.slice(i*values.length/3,(i+1)*values.length/3)).toFixed(2))
        }
        notes.textContent='Best predicted return for each first move. The planner scores '+values.length+' sequences with eight latent samples each. It executes the first action and replans after the next observation.'
      }else{
        addEl(detail,'strong',t<2?'Two frames of context':'Forecast +'+(t-1)+' · pixel MSE '+mse(rgb(f.frames[t]),rgb(f.predicted[t-2])).toFixed(5))
        if(t>=2){
          const codes=addEl(detail,'div','','wmCodes')
          f.codes[t-2].forEach(v=>{
            const cell=addEl(codes,'span',String(v))
            cell.style.background='hsl('+(175+v*11)+' 54% 86%)'
          })
          addEl(detail,'small','12 categorical variables from one latent sample. The predicted image averages eight samples.')
        }
        notes.textContent='Gold marks the ball, blue marks the paddle and white marks an overlap. Only frames 0 and 1 reach the encoder. Switch actions to test different futures from that same context.'
      }
    }
    function pause(){if(id!==null)cancelAnimationFrame(id);id=null;play.textContent='Play clip'}
    function reset(t){pause();time.value=t;refresh()}
    function toggle(){
      if(id!==null){pause();return}
      if(+time.value===7)time.value=0
      const start=performance.now()-480*Number(time.value)
      play.textContent='Pause clip'
      function tick(now){
        if(!time.isConnected||!modal.open){pause();return}
        const t=Math.min(7,Math.max(0,Math.floor((now-start)/480)))
        if(+time.value!==t){time.value=t;refresh()}
        if(t===7)pause()
        else id=requestAnimationFrame(tick)
      }
      refresh();id=requestAnimationFrame(tick)
    }
    mode.onchange=scene.onchange=()=>reset(0)
    branch.onchange=()=>reset(Math.max(2,+time.value))
    time.oninput=()=>{pause();refresh()}
    reset(0)
    const evidence=addEl(view,'details')
    addEl(evidence,'summary','Forecast errors and training history')
    addEl(evidence,'p','RGB mean squared error on 64 clips, normalized to [0, 1]. The baseline repeats the last observed frame. Reward mean absolute error · '+s.video.rewardMAE.toFixed(4))
    const table=addEl(evidence,'table','','wmTable')
    function cells(xs,tag='td'){const tr=addEl(table,'tr');xs.forEach(x=>addEl(tr,tag,x))}
    cells(['Horizon','DreamerV3','Repeat frame'],'th')
    s.video.mse.forEach((v,i)=>cells(['+'+(i+1),v.toFixed(6),s.video.frozen[i].toFixed(6)]))
    const a=r.history[0],b=r.history.at(-1)
    addEl(evidence,'p','Training losses from update 1 to '+b.update+' · image '+a.image.toFixed(3)+' → '+b.image.toFixed(3)+' · reward '+a.rew.toFixed(3)+' → '+b.rew.toFixed(3)+'.')
    action(toolbar(view),'Save world report',()=>saveCode('world-result.json',new Blob([JSON.stringify(r)],{type:'application/json'})))
  }

  async function asset(name){
    const r=await fetch('/demo/assets/'+name)
    assert(r.ok,'Unable to load '+name)
    return r
  }
  function open(text=paper?.all||''){
    const root=panel('World model lab'),info=infer(text),c=info.config
    addEl(root,'style',[
      '.wmPair,.wmScores{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}',
      '.wmScores{grid-template-columns:repeat(3,minmax(0,1fr));margin:10px 0;font-variant-numeric:tabular-nums}',
      '.wmScores>div{background:#f1f4fb;border-radius:12px;padding:10px}.wmScores strong{display:block;font-size:21px;letter-spacing:-.4px}',
      '.wmScores small,.wmDetail small{color:#51607b}.wmScores .wmWin{background:#d5f4e8;color:#145947}',
      '.wmBoard{background:#101931;color:#fff;border-radius:14px;overflow:hidden;padding:8px}.wmBoard canvas{display:block;width:100%}',
      '.wmBoard strong,.wmBoard span{display:block;padding:4px 5px}.wmBoard span{font-size:12px;color:#cbd3ff}',
      '#publicLab .wmSlider{width:100%;padding:0;accent-color:#5c49c8;cursor:pointer;height:22px}',
      '.wmDetail{border:1px solid #e1e4f0;border-radius:12px;margin:8px 0;padding:12px}.wmCodes{display:flex;gap:3px;margin:8px 0}',
      '.wmCodes span{flex:1;text-align:center;padding:4px 0;border-radius:6px;color:#1d3253}',
      '.wmTable{width:100%;font-variant-numeric:tabular-nums;text-align:right}.wmTable td,.wmTable th{padding:5px;border-bottom:1px solid #e2e4f1}',
      '.wmTable :first-child{text-align:left}.wmPair select{max-width:100%}.demoActions button[hidden]{display:none}',
      '@media(max-width:500px){.wmPair,.wmScores{gap:5px}.wmBoard,.wmScores>div{padding:5px;font-size:12px}.wmScores strong{font-size:17px}}'
    ].join(''))
    addEl(root,'p','DreamerV3 · Learn motion from 8 × 8 RGB frames. Predict six steps ahead or compare the learned actor with a planner that searches imagined actions.')
    const record=addEl(root,'div','','wmPair')
    const task=pick(record,'Recorded task',tasks),seed=pick(record,'Training seed',seeds)
    task.value=c.task
    if(seeds.includes(c.seed))seed.value=c.seed
    const view=addEl(root,'div')
    let request=0
    async function load(){
      const id=++request,t=task.value,s=+seed.value
      view.textContent='Replaying actions and checking video scores…'
      try{
        const r=check(await (await asset('world-'+t+'-'+s+'.json')).json())
        if(id!==request)return
        assert(r.config.task===t&&r.config.seed===s&&r.config.horizon===3&&r.config.updates===3000)
        viewer(view,r)
      }catch(e){if(id===request)view.textContent=e.message}
    }
    load()
    const imports=addEl(root,'details')
    addEl(imports,'summary','Verify a local report')
    const file=addEl(addEl(imports,'label','Choose world-result.json'),'input')
    file.type='file';file.accept='.json'
    const message=addEl(imports,'p')
    file.onchange=async()=>{
      try{
        const f=file.files[0]
        assert(f&&f.size<=2000000,'Choose a JSON file up to 2 MB')
        const r=check(JSON.parse(await f.text()))
        request++;viewer(view,r)
        view.prepend(Object.assign(document.createElement('h3'),{textContent:'Imported run · provenance unverified'}))
        message.textContent='Replayed actions and checked scores. Use the Python runner to verify the model predictions.'
        view.scrollIntoView()
      }catch(e){message.textContent=e.message}
    }
    action(toolbar(imports),'Restore simulation',()=>{message.textContent='';load()})
    addEl(root,'h3','Prepare a world model run')
    addEl(root,'p','The ball falls vertically in Catch and bounces off side walls in Bounce. These are custom tasks. Fresh runs use Python 3.12 on CPU and the pinned upstream DreamerV3 code with reduced network sizes.')
    if(info.detected){
      if(info.issues.length)addEl(root,'p',info.issues.join('. ')+'. The form below shows an editable pilot.','error')
      if(info.defaults.length)addEl(root,'p','Defaults · '+info.defaults.join(' / '))
    }
    const options=addEl(root,'div','','wmPair')
    const sim=pick(options,'Simulation',tasks),updates=pick(options,'Gradient updates',budgets)
    const horizon=pick(options,'Planning horizon',[1,2,3]),runSeed=addEl(addEl(options,'label','Run seed'),'input')
    sim.value=c.task;runSeed.type='number';runSeed.min=0;runSeed.max=2147483647;runSeed.value=c.seed
    updates.value=budgets.includes(c.updates)?c.updates:3000
    horizon.value=[1,2,3].includes(c.horizon)?c.horizon:3
    task.onchange=()=>{sim.value=task.value;load()}
    seed.onchange=()=>{runSeed.value=seed.value;load()}
    const hint=addEl(root,'p')
    updates.onchange=horizon.onchange=()=>{hint.textContent=(+updates.value===50?'50 updates is a setup check. ':'')+'The planner compares up to '+3**Number(horizon.value)+' candidate sequences at each step. Training uses five-step imagination.'}
    updates.onchange()
    const actions=toolbar(root),status=addEl(root,'p')
    for(const type of ['Job','Python','Notebook','Dependencies'])action(actions,'Export '+type,async()=>{
      try{
        const job=validate({task:sim.value,seed:runSeed.valueAsNumber,updates:+updates.value,horizon:+horizon.value})
        if(type==='Job')saveJSON('world-job.json',job)
        else if(type==='Dependencies')saveCode('requirements-world.txt',await (await asset('requirements-world.txt')).blob())
        else{
          const src=await (await asset('world_runner.py')).text()
          if(type==='Python')saveCode('world_runner.py',new Blob([runner(src,job)],{type:'text/plain'}))
          else saveJSON('world.ipynb',notebook(src,job,await (await asset('requirements-world.txt')).text()))
        }
        status.textContent='Exported '+type+' · DreamerV3 on '+job.task
      }catch(e){status.textContent=e.message}
    })
  }
  return {open,infer,plan,validate,check,simulate,summarize,runner,notebook}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=world29
