const robotics27=(()=>{
  const tasks=['FetchPush-v4','FetchPickAndPlace-v4']
  const algorithms=['BC','DAgger','Compare']
  const seeds=[42,5042,10042]
  const labels={Random:'Random',Scripted:'Scripted',BC:'Behavior cloning',DAgger:'DAgger'}
  const policies=c=>c.algorithm==='Compare'?Object.keys(labels):['Random','Scripted',c.algorithm]
  const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b)
  const finite=Number.isFinite
  const integer=Number.isInteger
  const vector=(x,n,fn)=>Array.isArray(x)&&x.length===n&&x.every(fn)
  const distance=(v,g)=>Math.hypot(v[0]-g[0],v[1]-g[1],v[2]-g[2])
  function assert(ok,message='Invalid robotics report'){
    if(!ok)throw Error(message)
  }
  function validate(c){
    assert(c&&Object.keys(c).sort().join()==='algorithm,demos,environment,episodes,seed','Invalid job fields')
    assert(tasks.includes(c.environment)&&algorithms.includes(c.algorithm),'Choose a Fetch task and an imitation algorithm')
    assert([32,96,192].includes(c.demos)&&[16,64,128].includes(c.episodes),'Use 32, 96 or 192 demonstrations and 16, 64 or 128 test episodes')
    assert(integer(c.seed)&&c.seed>=0&&c.seed<2**31,'Invalid seed')
    return c
  }
  function infer(t){
    const push=/\bfetch[- ]?push\b|\b(?:robotic|block|cube|object) pushing\b/i.test(t)
    const pick=/\b(?:fetch[- ]?)?pick[- ]?(?:and|&)[- ]?place\b/i.test(t)
    const dagger=/\bdagger\b|\bdataset aggregation\b/i.test(t)
    const bc=/\bbehaviou?r(?:al)?[- ]cloning\b/i.test(t)||/\bBC\b/.test(t)
    const robotics=/\b(?:mujoco|robotic manipulation|embodied ai|robotics|robot arm|fetchreach|fetchslide)\b/i.test(t)
    const detected=push||pick||(robotics&&(bc||dagger))||/\b(?:robotic manipulation|imitation learning|behaviou?r(?:al)?[- ]cloning)\b/i.test(t)
    const issues=[],defaults=[]
    if(push&&pick)issues.push('Choose one Fetch task')
    if(/\b(?:fetch[- ]?(?:reach|slide)|robosuite|metaworld|adroit|franka|panda arm|ant-v\d+|hopper-v\d+|halfcheetah|humanoid-v\d+)\b|fetch(?:push|pickandplace)(?:dense|-v(?!4\b)\d+)/i.test(t))issues.push('Only sparse FetchPush-v4 and FetchPickAndPlace-v4 are supported')
    if(/\b(?:gail|airl|td3|ppo|sac|dqn|diffusion policy|inverse reinforcement learning)\b/i.test(t))issues.push('This protocol supports behavior cloning and DAgger')
    if(!push&&!pick)defaults.push('FetchPush-v4')
    if(!bc&&!dagger)defaults.push('compare BC and DAgger')
    const number=(re,fallback,unit)=>{
      const values=[...new Set(Array.from(t.matchAll(re),m=>Number(m[1].replaceAll(',',''))))]
      if(values.length>1)issues.push('Choose one value for '+unit)
      if(!values.length)defaults.push(unit+' '+fallback)
      return values[0]??fallback
    }
    const config={environment:tasks[Number(pick)],algorithm:bc===dagger?'Compare':dagger?'DAgger':'BC',
      demos:number(/\b(\d[\d,]*)\s+(?:scripted |expert )?(?:demonstrations|demos|demonstration trajectories)\b/gi,96,'demonstrations'),
      episodes:number(/\b(\d[\d,]*)\s+(?:(?:test|held[- ]out|evaluation|eval) )?episodes\b/gi,64,'test episodes'),
      seed:number(/\bseed\s*[:=]?\s*(-?\d+)/gi,42,'seed')}
    for(const match of t.matchAll(/\b(\d+)\s+(?:training )?epochs?\b/gi))if(+match[1]!==50)issues.push('Training uses 50 epochs per fit')
    try{validate(config)}catch(e){issues.push(e.message)}
    return {detected,config,issues,defaults}
  }
  function plan(t,args=[]){
    const info=infer(t)
    assert(info.detected,'Supply a Fetch task or imitation learning methods')
    assert(args.every(a=>['--robotics','--cpu','--run'].includes(a)),'Robotics supports --robotics, --run and --cpu')
    assert(!info.issues.length,info.issues.join('. '))
    return validate(info.config)
  }
  function summarize(rows,name){
    let success=0,ever=0,total=0,reward=0,outside=0,winsOutside=0
    for(const x of rows){
      const ds=x.traces[name].slice(1).map(f=>distance(f,x.goal))
      const final=ds.at(-1)
      total+=final
      success+=Number(final<.05)
      ever+=Number(ds.some(d=>d<.05))
      reward-=ds.filter(d=>d>.05).length
      if(distance(x.initial,x.goal)>=.05){outside++;winsOutside+=Number(final<.05)}
    }
    const n=rows.length
    return {success:success/n,ever:ever/n,distance:total/n,meanReturn:reward/n,outside,winsOutside}
  }
  function check(r){
    const c=validate(r.config),names=policies(c)
    const seq=(offset,n)=>Array.from({length:n},(_,i)=>c.seed+offset+i)
    assert(r.schema===27&&r.runtime&&['gymnasium','gymnasium_robotics','mujoco','numpy'].every(k=>typeof r.runtime[k]==='string'))
    assert(same(r.seeds.demo,seq(0,c.demos))&&same(r.seeds.aggregate,seq(1000,c.algorithm==='BC'?0:c.demos/2))&&same(r.seeds.test,seq(3000,c.episodes)),'Mismatched seed partitions')
    assert(vector(r.history,c.algorithm==='BC'?1:3,h=>vector(h,50,v=>finite(v)&&v>=0)))
    assert(Array.isArray(r.rows)&&r.rows.length===c.episodes)
    const coord=n=>finite(n)&&Math.abs(n)<10
    r.rows.forEach((x,i)=>{
      assert(x.seed===r.seeds.test[i]&&vector(x.goal,3,coord)&&vector(x.initial,3,coord))
      assert(same(Object.keys(x.traces).sort(),[...names].sort()))
      for(const name of names){
        const path=x.traces[name]
        assert(Array.isArray(path)&&path.length===51&&same(path[0],x.traces.Random[0])&&same(path[0].slice(0,3),x.initial),'Unmatched reset or missing control steps')
        for(const f of path)assert(vector(f,21,(v,j)=>j<3?coord(v):integer(v)&&Math.abs(v)<=10000)&&Math.abs(Math.hypot(...f.slice(17))-10000)<1.1,'Invalid pose')
      }
    })
    const metrics={}
    for(const name of names){
      const m=metrics[name]=summarize(r.rows,name)
      assert(Object.keys(m).every(k=>finite(r.metrics[name][k])&&Math.abs(m[k]-r.metrics[name][k])<1e-9),'Reported metrics disagree with trajectories')
    }
    return {...r,metrics}
  }
  function runner(src,c){
    assert(src.includes('JOB = None'),'Runner unavailable')
    return src.replace('JOB = None',()=>'JOB = json.loads('+JSON.stringify(JSON.stringify(validate(c)))+')')
  }
  function notebook(src,c){
    const cell=source=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{},cells:[
      {cell_type:'markdown',metadata:{},source:'## ReplicaAI · '+c.environment+' / '+c.algorithm+'\nHeadless MuJoCo simulation on CPU. Save the ZIP containing numeric demonstrations, learned weights and the report.'},
      cell('%pip install -q gymnasium-robotics==1.4.3 gymnasium==1.4.0 mujoco==4.2.0 numpy==2.2.6 threadpoolctl==3.8.0'),
      cell('import tempfile, pathlib, sys, subprocess, shutil\nfolder=pathlib.Path(tempfile.mkdtemp(prefix="replica27-",dir=".")).resolve()\nscript=folder/"robotics_runner.py"\nscript.write_text('+JSON.stringify(runner(src,c))+',encoding="utf8")\nsubprocess.run([sys.executable,str(script),"--output",str(folder/"results")],check=True)\nprint(shutil.make_archive(str(folder),"zip",folder))')
    ]}
  }

  const colors={Random:'#8998ae',Scripted:'#6577c8',BC:'#169e91',DAgger:'#c17526'}
  const cm=v=>(v*100).toFixed(2)+' cm'
  const pct=v=>(100*v).toFixed(2)+'%'
  function stage(canvas,row,name,step){
    const ctx=canvas.getContext('2d'),path=row.traces[name],f=path[step]
    const obj=f.slice(0,3),goal=row.goal
    const joint=i=>f.slice(i,i+3).map(mm=>mm/1000)
    const [tip,wrist,elbow,shoulder]=[3,8,11,14].map(joint)
    const project=([x,y,z])=>[530+685*(x-1.16)-445*(y-.75),360+168*(x-1.3)+220*(y-.75)-390*(z-.4)]
    const line=(points,color,width,fill=null)=>{
      ctx.beginPath()
      points.forEach((p,i)=>i?ctx.lineTo(...project(p)):ctx.moveTo(...project(p)))
      if(fill){ctx.closePath();ctx.fillStyle=fill;ctx.fill()}
      ctx.lineWidth=width;ctx.strokeStyle=color;ctx.stroke()
    }
    const dot=(p,r,color)=>{
      ctx.beginPath();ctx.arc(...project(p),r,0,Math.PI*2)
      ctx.fillStyle=color;ctx.fill()
    }
    const background=ctx.createLinearGradient(0,0,0,540)
    background.addColorStop(0,'#10192f');background.addColorStop(1,'#1c2d49')
    ctx.fillStyle=background;ctx.fillRect(0,0,1040,540)
    ctx.lineCap='round';ctx.lineJoin='round'
    const table=[[1.05,.4,.4],[1.55,.4,.4],[1.55,1.1,.4],[1.05,1.1,.4]]
    line(table.map(([x,y,z])=>[x,y,z-.046]),'#273f5c',3,'#0d192d')
    line(table,'#537899',2,'#263f59')
    for(let i=1;i<=6;i++){
      const y=.4+i*.1
      line([[1.05,y,.4],[1.55,y,.4]],'#36526d',1)
      if(i<5){
        const x=1.05+i*.1
        line([[x,.4,.4],[x,1.1,.4]],'#36526d',1)
      }
    }
    ctx.setLineDash([6,6])
    line([[goal[0],goal[1],.4],goal],'#78e3bd',3)
    ctx.setLineDash([])
    const ring=(p,r,z)=>Array.from({length:49},(_,i)=>[p[0]+r*Math.cos(i*Math.PI/24),p[1]+r*Math.sin(i*Math.PI/24),z])
    line(ring(goal,.05,goal[2]),'#70efc5',3,'rgba(86,235,179,.13)')
    line(ring(obj,.034,.402),'#192e42',1,'#192e42')
    line(path.slice(0,step+1),'#ffc177',3)
    const base=[shoulder[0],shoulder[1],.08]
    line([base,shoulder],'#596f91',68)
    line([base,shoulder],'#a4b7cb',49)
    line([shoulder,elbow,wrist,tip],'#0a1627',43)
    line([shoulder,elbow,wrist,tip],'#a3b8d4',34)
    line([shoulder,elbow,wrist,tip],'#dae7f6',18)
    for(const p of [shoulder,elbow,wrist]){
      dot(p,26,'#101f39');dot(p,21,'#647fa1');dot(p,12,'#bed5e6')
    }
    const palm=[tip[0],tip[1],tip[2]+.085]
    line([palm,[tip[0],tip[1],tip[2]+.045]],'#30537d',48)
    dot(palm,12,'#8abdf4')
    function finger(side,gap){
      const y=tip[1]+side*(gap/1000+.008)
      line([palm,[tip[0],y,tip[2]+.065],[tip[0],y,tip[2]-.01]],'#14233c',14)
      line([palm,[tip[0],y,tip[2]+.065],[tip[0],y,tip[2]-.01]],'#92bad9',8)
    }
    finger(-1,f[6])
    // Rotate the 5 cm block using the recorded MuJoCo quaternion.
    const [w,a,b,c]=f.slice(17).map(x=>x/10000)
    const vertices=Array.from({length:8},(_,i)=>{
      const [x,y,z]=[1,2,4].map(bit=>(i&bit) ? .025 : -.025)
      const u=2*(b*z-c*y),v=2*(c*x-a*z),h=2*(a*y-b*x)
      return [obj[0]+x+w*u+b*h-c*v,obj[1]+y+w*v+c*u-a*h,obj[2]+z+w*h+a*v-b*u]
    })
    const faces=[[0,1,3,2],[4,5,7,6],[0,1,5,4],[2,3,7,6],[0,2,6,4],[1,3,7,5]]
    const facesInOrder=faces.map((q,i)=>({ps:q.map(j=>vertices[j]),color:['#de873a','#ffce84','#ce7632','#f4a64f','#df8732','#ef9943'][i]}))
    const near=face=>face.ps.reduce((s,[x,y,z])=>s+.44*x+.68*y+.58*z,0)
    facesInOrder.sort((a,b)=>near(a)-near(b)).forEach(face=>line(face.ps,'#7a451f',1.5,face.color))
    finger(1,f[7])
    dot(goal,5,'#73f6c7')
    ctx.fillStyle='#f6faff';ctx.font='600 23px system-ui';ctx.fillText(labels[name],28,42)
    ctx.font='20px system-ui';ctx.fillStyle='#c2d5eb';ctx.fillText('Step '+step+' / 50',28,75)
    ctx.textAlign='right';ctx.fillStyle=distance(obj,goal)<.05?'#73f6c7':'#ffce84'
    ctx.fillText(cm(distance(obj,goal))+' to goal',1010,42)
    ctx.textAlign='left';ctx.fillStyle='#73f6c7';ctx.fillText('◎ Goal',28,511)
    ctx.fillStyle='#ffce84';ctx.fillText('■ Block',150,511)
  }
  function plot(canvas,row,step){
    const ctx=canvas.getContext('2d')
    const series=Object.entries(row.traces).map(([name,path])=>[name,path.map(f=>distance(f,row.goal))])
    const max=Math.ceil(Math.max(.1,...series.flatMap(x=>x[1]))*10)/10
    const X=i=>85+i*18.2,Y=d=>164-d*135/max
    ctx.clearRect(0,0,1040,200)
    ctx.fillStyle='#d9f5ed';ctx.fillRect(X(0),Y(.05),910,Y(0)-Y(.05))
    ctx.font='18px system-ui';ctx.fillStyle='#4b5e77'
    ctx.fillText(Math.round(max*100)+' cm',10,32);ctx.fillText('5 cm',15,Y(.05)+4)
    ctx.fillText('0',X(0),190);ctx.fillText('50',X(50)-12,190)
    ctx.fillText('Control step',470,190)
    for(const [name,ds] of series){
      ctx.beginPath();ctx.lineWidth=3;ctx.strokeStyle=colors[name]
      ds.forEach((d,i)=>i?ctx.lineTo(X(i),Y(d)):ctx.moveTo(X(i),Y(d)))
      ctx.stroke()
    }
    ctx.strokeStyle='#18253d';ctx.lineWidth=2;ctx.beginPath()
    ctx.moveTo(X(step),15);ctx.lineTo(X(step),164);ctx.stroke()
  }

  function display(root,r){
    root.replaceChildren()
    const c=r.config,names=policies(c),pickTask=c.environment===tasks[1]
    addEl(root,'h3',c.environment+' · '+c.episodes+' matched test episodes')
    addEl(root,'p','Success means finishing within 5 cm of the target after 50 control steps. The last column excludes blocks already in range at reset.')
    const wrapper=addEl(root,'div')
    wrapper.style.overflowX='auto'
    const table=addEl(wrapper,'table')
    table.style.cssText='border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums'
    function tr(items,name){
      const row=addEl(table,'tr')
      items.forEach((text,i)=>{
        const el=addEl(row,name?'td':'th',text)
        el.style.cssText='text-align:'+(i?'right':'left')+';border-bottom:1px solid #dbe0ee;padding:9px 5px;white-space:nowrap'
        if(!i&&name)el.style.borderLeft='4px solid '+colors[name]
      })
    }
    tr(['Policy','Success','Final gap','Return','Outside at reset'])
    for(const n of names){
      const m=r.metrics[n]
      tr([labels[n],pct(m.success),cm(m.distance),m.meanReturn.toFixed(2),m.winsOutside+' / '+m.outside],n)
    }
    addEl(root,'p',c.demos+' demonstrations · '+r.seeds.aggregate.length+' additional DAgger episodes · seed '+c.seed)
    const grid=addEl(root,'div','','fields')
    const policy=pick(grid,'Replay policy',names.map(n=>labels[n]))
    policy.selectedIndex=names.length-1
    const episodes=pick(grid,'Test episode',r.rows.map((x,i)=>(i+1)+' · seed '+x.seed))
    const choose=pickTask?r.rows.findIndex(x=>x.goal[2]>.6):0
    episodes.selectedIndex=Math.max(0,choose)
    const canvas=addEl(root,'canvas')
    canvas.width=1040;canvas.height=540
    canvas.style.cssText='display:block;width:100%;height:auto;border-radius:12px;margin-top:12px'
    canvas.setAttribute('aria-label','Fetch robot replay from simulator poses')
    const strip=toolbar(root)
    let animation=null
    const play=action(strip,'Play replay',toggle,'primary')
    action(strip,'Reset',()=>{pause();time.value=0;refresh()})
    const miss=action(strip,'Next failure',()=>{
      const i=episodes.selectedIndex
      const j=Array.from({length:c.episodes},(_,k)=>(i+1+k)%c.episodes).find(failure)
      if(j!==undefined){pause();episodes.selectedIndex=j;time.value=50;refresh()}
    })
    const time=addEl(root,'input')
    time.type='range';time.min=0;time.max=50;time.step=1;time.value=0
    time.setAttribute('aria-label','Control step')
    time.style.cssText='display:block;width:100%;height:20px;margin:0;accent-color:#5446ce'
    const status=addEl(root,'p')
    const graph=addEl(root,'canvas')
    graph.width=1040;graph.height=200
    graph.style.cssText='display:block;width:100%;height:auto'
    graph.setAttribute('aria-label','Goal distance per control step. Line colors match the policy table.')
    addEl(root,'small','Recorded poses at half speed. Lines track the gap for each policy using the table colors. The green band marks 5 cm. Return loses one point for every step outside the goal.')
    function failure(i){
      const row=r.rows[i]
      return distance(row.traces[names[policy.selectedIndex]].at(-1),row.goal)>=.05
    }
    function refresh(){
      const row=r.rows[episodes.selectedIndex],name=names[policy.selectedIndex],step=+time.value
      stage(canvas,row,name,step)
      plot(graph,row,step)
      const gap=distance(row.traces[name].at(-1),row.goal)
      status.textContent='Step '+step+' · '+(step*.04).toFixed(2)+' s · Final gap '+cm(gap)+' · '+(gap<.05?'Success':'Miss')+
        (distance(row.initial,row.goal)<.05?' · Started in range':'')
      miss.disabled=r.metrics[name].success===1
    }
    function pause(){
      if(animation!==null)cancelAnimationFrame(animation)
      animation=null;play.textContent='Play replay'
    }
    function toggle(){
      if(animation!==null){pause();return}
      if(+time.value===50)time.value=0
      const start=performance.now()-80*Number(time.value)
      play.textContent='Pause'
      const tick=now=>{
        if(!canvas.isConnected||!modal.open){pause();return}
        const step=Math.max(0,Math.min(50,Math.floor((now-start)/80)))
        if(+time.value!==step){time.value=step;refresh()}
        if(step<50)animation=requestAnimationFrame(tick)
        else pause()
      }
      refresh()
      animation=requestAnimationFrame(tick)
    }
    time.oninput=policy.onchange=()=>{pause();refresh()}
    episodes.onchange=()=>{pause();time.value=0;refresh()}
    refresh()
    action(toolbar(root),'Save simulation report',()=>saveCode('robotics-result.json',new Blob([JSON.stringify(r)],{type:'application/json'})))
  }
  async function asset(name){
    const response=await fetch('/demo/assets/'+name)
    assert(response.ok,'Could not load '+name)
    return response
  }
  function open(text=paper?.all||''){
    const root=panel('Robotics lab'),info=infer(text),c=info.config
    addEl(root,'p','MuJoCo · Compare a scripted demonstrator with behavior cloning (BC) and DAgger. DAgger also learns from teacher corrections on states visited by the learner.')
    const selectors=addEl(root,'div','','fields')
    const replay=pick(selectors,'Recorded task',tasks),trial=pick(selectors,'Recorded seed',seeds)
    replay.value=c.environment
    if(seeds.includes(c.seed))trial.value=c.seed
    const view=addEl(root,'div')
    let request=0
    async function loadPilot(){
      const id=++request,task=replay.value,seed=+trial.value
      view.textContent='Checking MuJoCo trajectories…'
      try{
        const r=check(await (await asset(task+(seed===42?'':'-'+seed)+'.json')).json())
        if(id!==request)return
        assert(r.config.environment===task&&r.config.seed===seed&&r.config.algorithm==='Compare'&&r.config.demos===96&&r.config.episodes===64)
        display(view,r)
      }catch(e){if(id===request)view.textContent=e.message}
    }
    loadPilot()
    addEl(root,'h3','Reproduce in simulation')
    addEl(root,'p','The CPU runner generates demonstrations in MuJoCo, trains a neural policy and saves its weights. It uses simulator state and a phase clock. No camera input or physical robot is involved.')
    if(info.detected)addEl(root,'p',[...info.issues,...info.defaults.map(x=>'Default · '+x)].join(' / ')||'Review detected settings before export.')
    const grid=addEl(root,'div','','fields')
    const task=pick(grid,'Environment',tasks),method=pick(grid,'Training method',algorithms)
    const demos=pick(grid,'Demonstrations',[32,96,192]),episodes=pick(grid,'Test episodes',[16,64,128])
    const seed=addEl(addEl(grid,'label','Training seed'),'input')
    task.value=c.environment;method.value=c.algorithm
    demos.value=[32,96,192].includes(c.demos)?c.demos:96
    episodes.value=[16,64,128].includes(c.episodes)?c.episodes:64
    seed.type='number';seed.value=c.seed
    const hint=addEl(root,'p')
    replay.onchange=()=>{task.value=replay.value;loadPilot()}
    trial.onchange=()=>{seed.value=trial.value;loadPilot()}
    demos.onchange=method.onchange=()=>{
      hint.textContent='50 epochs per fit · '+(method.value==='BC'?'one supervised fit':'BC initialization and two rounds of '+(+demos.value/4)+' learner episodes')+'. The test reset seeds are separate from training.'
    }
    method.onchange()
    const buttons=toolbar(root),status=addEl(root,'p')
    for(const type of ['Job','Python','Notebook'])action(buttons,'Export '+type,async()=>{
      try{
        const job=validate({environment:task.value,algorithm:method.value,demos:+demos.value,episodes:+episodes.value,seed:seed.valueAsNumber})
        if(type==='Job')saveJSON('robotics-job.json',job)
        else{
          const src=await (await asset('robotics_runner.py')).text()
          if(type==='Python')saveCode('robotics_runner.py',new Blob([runner(src,job)],{type:'text/plain'}))
          else saveJSON('robotics.ipynb',notebook(src,job))
        }
        status.textContent='Exported '+job.algorithm+' on '+job.environment
      }catch(e){status.textContent=e.message}
    })
    const file=addEl(addEl(root,'label','Recompute robotics-result.json in this browser'),'input')
    file.type='file';file.accept='.json'
    file.onchange=async()=>{
      try{
        const f=file.files[0]
        assert(f&&f.size<=12000000,'Choose a report up to 12 MB')
        const r=check(JSON.parse(await f.text()))
        request++;display(view,r)
        status.textContent='Recomputed from supplied trajectories. Provenance unverified.'
        view.scrollIntoView()
      }catch(e){status.textContent=e.message}
    }
    action(toolbar(root),'Restore recorded task',loadPilot)
  }
  return {infer,validate,plan,check,summarize,runner,notebook,open}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=robotics27
