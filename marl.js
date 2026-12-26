// Phase 30. Validate both players' trajectories locally before display.
const marl30=(()=>{
  const tasks=['Twin Beacons','rps_v2'],algorithms=['MAPPO','QMIX'],seeds=[42,5042,10042]
  const episodes=[32,1024,4096,8192],opponents=['Repeat','Cycle','Mirror','Self-play','Reverse','Random']
  const team=['Team','Hidden','Random'],moves=['Rock','Paper','Scissors']
  const starts=[[0,1],[3,0],[1,5],[6,2],[3,4],[5,4],[8,9],[12,8],[9,11],[13,10],[11,14],[14,13],
    [0,14],[12,1],[2,10],[11,3],[4,8],[9,5],[6,8],[10,6],[1,7],[7,5],[7,11],[14,7]]
  const assert=(ok,msg='Invalid multi-agent report')=>{if(!ok)throw Error(msg)}
  const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b)
  const pair=a=>Array.isArray(a)&&a.length===2&&a.every(i=>Number.isInteger(i)&&i>=0&&i<3)
  function validate(c){
    assert(c&&same(Object.keys(c).sort(),['algorithm','episodes','seed','task']),'Invalid multi-agent job')
    assert(tasks.includes(c.task)&&algorithms.includes(c.algorithm),'Unsupported task or algorithm')
    assert(c.task===tasks[0]||c.algorithm==='MAPPO','QMIX needs shared rewards. Choose MAPPO for rps_v2.')
    assert(episodes.includes(c.episodes),'Choose 32, 1024, 4096 or 8192 episodes')
    assert(Number.isInteger(c.seed)&&c.seed>=0&&c.seed<2147483648,'Choose a nonnegative 31-bit seed')
    return c
  }
  function infer(text){
    const t=text.replace(/\s+/g,' '),issues=[],defaults=[]
    const ppo=/\b(?:mappo|multi[- ]?agent (?:ppo|proximal policy optimization))\b/i.test(t)
    const mix=/\bq[- ]?mix\b/i.test(t),rps=/\b(?:rps(?:_v2)?|rock[ ,_-]+paper[ ,_-]+scissors)\b/i.test(t)
    const twin=/\btwin[ _-]beacons(?:_v0)?\b/i.test(t)
    const detected=ppo||mix||twin||/\b(?:multi[- ]?agent reinforcement learning|marl|pettingzoo|rps_v2)\b/i.test(t)
    if(ppo&&mix)issues.push('Choose one algorithm per run')
    if(twin&&rps)issues.push('Choose one environment per run')
    if(!ppo&&!mix)defaults.push('MAPPO')
    if(!twin&&!rps)defaults.push('Twin Beacons')
    if(!rps&&/\b(?:competitive|zero[- ]sum|self[- ]play)\b/i.test(t))issues.push('Choose rps_v2 explicitly for competitive play')
    if(!twin&&!rps&&/\b(?:environment|task)\s*[:=]\s*\w/i.test(t))issues.push('Choose Twin Beacons or rps_v2 explicitly')
    if(/\b(?:rps_v2|rock[ ,_-]+paper[ ,_-]+scissors)\b/i.test(t)&&/\b(?:lizard|spock)\b/i.test(t))issues.push('The competitive experiment uses three moves')
    if(/\b(?:smac\w*|starcraft|mpe2?|simple[_ -](?:spread|tag|adversary)\w*|pistonball\w*|pursuit\w*|hanabi|overcooked|maddpg|vdn|ippo|coma|[a-z0-9_]+_v\d+)\b/i.test(t.replace(/\b(?:rps_v2|twin_beacons_v0)\b/gi,'')))issues.push('Supported environments are Twin Beacons and PettingZoo rps_v2 with MAPPO or cooperative QMIX')
    if(/\d+\s+(?:(?:environment|training) )?(?:steps|timesteps|updates|epochs)\b/i.test(t)&&!/\d\s+(?:training )?episodes?\b/i.test(t))issues.push('Specify a training budget in episodes')
    if(/\b(?!12\b)\d+\s+(?:steps|rounds) per (?:episode|match)\b/i.test(t))issues.push('Each episode lasts 12 steps')
    if(/\b(?!2\b|two\b)(?:\d+|three|four|five|six|seven|eight)[ -]agents?\b/i.test(t))issues.push('These tasks have two agents')
    const number=(re,d,label)=>{
      const xs=[...new Set(Array.from(t.matchAll(re),m=>Number(m[1].replaceAll(',',''))))]
      if(xs.length>1)issues.push('Choose one '+label)
      if(!xs.length)defaults.push(label+' '+d)
      return xs[0]??d
    }
    const config={task:rps?tasks[1]:tasks[0],algorithm:mix?'QMIX':'MAPPO',
      episodes:number(/(-?\d[\d,]*(?:\.\d+)?)\s+(?:training )?episodes?\b/gi,4096,'episodes'),
      seed:number(/\bseed\s*[:=]?\s*(-?\d+(?:\.\d+)?)/gi,42,'seed')}
    try{validate(config)}catch(e){issues.push(e.message)}
    return {detected,config,issues,defaults}
  }
  function plan(text,args=[]){
    const info=infer(text)
    assert(info.detected,'Supply MAPPO, QMIX or PettingZoo methods')
    assert(args.every(x=>['--marl','--run','--cpu'].includes(x)),'Supported flags are --marl, --run and --cpu')
    assert(!info.issues.length,info.issues.join('. '))
    return validate(info.config)
  }

  const covers=([x,y])=>Math.min(x,y)===2&&Math.max(x,y)===12
  function replay(row,duel,index){
    const {start,kind,actions,rewards,positions}=row
    assert(Array.isArray(actions)&&actions.length===12&&actions.every(pair))
    assert(Array.isArray(rewards)&&rewards.length===12&&rewards.every(Number.isFinite))
    if(duel)assert(start===index%3&&positions===undefined)
    else assert(same(start,starts[index])&&Array.isArray(positions)&&positions.length===13&&same(start,positions[0]))
    actions.forEach(([a,b],t)=>{
      let reward
      if(duel){
        if(kind==='Repeat')assert(b===start)
        if(kind==='Cycle')assert(b===(start+t)%3)
        if(kind==='Reverse')assert(b===(start+12-t)%3)
        if(kind==='Mirror')assert(b===(t?actions[t-1][0]:start))
        reward=[0,1,-1][(a-b+3)%3]
      }else{
        const p=positions[t].map((x,i)=>Math.min(14,Math.max(0,x+actions[t][i]-1)))
        assert(same(positions[t+1],p),'Position mismatch')
        const lo=Math.min(...p),hi=Math.max(...p)
        reward=.5*(p.includes(2)+p.includes(12))-(Math.abs(lo-2)+Math.abs(hi-12))/10+Number(covers(p))-.5*(lo===hi)
      }
      assert(Math.abs(rewards[t]-reward)<1e-6,'Reward mismatch')
    })
  }
  function summarize(rows){
    const groups={}
    for(const row of rows){
      const g=groups[row.kind]??={count:0,total:0,wins:0,losses:0,contacts:0,ordered:0,sameSide:0}
      g.count++
      g.total+=row.rewards.reduce((x,y)=>x+y,0)
      if(row.positions){
        g.contacts+=row.positions.slice(1).filter(([x,y])=>x===y).length
        const [a,b]=row.start,[x,y]=row.positions.at(-1)
        if(covers([x,y])){
          g.wins++
          if((a-b)*(x-y)>0)g.ordered++
          if((a-7)*(b-7)>0)g.sameSide++
        }
      }else{
        g.wins+=row.rewards.filter(x=>x===1).length
        g.losses+=row.rewards.filter(x=>x===-1).length
      }
    }
    for(const g of Object.values(groups))g.total=+g.total.toFixed(5)
    return groups
  }
  function check(r){
    assert(r?.schema===30)
    const c=validate(r.config),duel=c.task===tasks[1],groups=duel?opponents:team
    assert(Array.isArray(r.history)&&r.history.length===c.episodes/32&&r.history.every((x,i)=>
      x.episodes===(i+1)*32&&Number.isFinite(x.loss)&&Number.isFinite(x.mean)&&Math.abs(x.mean)<=24))
    assert(Array.isArray(r.rows)&&r.rows.length===groups.length*24)
    r.rows.forEach((row,i)=>{
      assert(row.kind===groups[Math.floor(i/24)])
      replay(row,duel,i%24)
    })
    const computed=summarize(r.rows)
    assert(r.scores&&Object.keys(r.scores).length===groups.length)
    for(const [k,g] of Object.entries(computed))for(const [metric,value] of Object.entries(g))
      assert(r.scores[k]?.[metric]===value,'Score mismatch for '+k)
    return r
  }
  function runner(src,c){
    assert(src.includes('JOB = None'),'Missing multi-agent template')
    return src.replace('JOB = None',()=>'JOB = json.loads('+JSON.stringify(JSON.stringify(validate(c)))+')')
  }
  function notebook(src,c,deps){
    const cell=source=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{},cells:[
      {cell_type:'markdown',metadata:{},source:'## ReplicaAI · '+c.algorithm+' on '+c.task+'\nUse a Python 3.12 CPU runtime. The ZIP contains the trained networks, settings, history and evaluation trajectories.'},
      cell('%pip install -q torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu\n%pip install -q '+deps.trim().split(/\s+/).map(x=>"'"+x+"'").join(' ')),
      cell('import pathlib, tempfile, subprocess, sys, shutil, json\nfolder=pathlib.Path(tempfile.mkdtemp(dir=".",prefix="replica30-")).resolve()\nscript=folder/"marl_runner.py"\nscript.write_text('+JSON.stringify(runner(src,c))+',encoding="utf8")\nsubprocess.run([sys.executable,str(script),"--output",str(folder/"results")],check=True)\nprint(json.loads((folder/"results"/"marl-result.json").read_bytes())["scores"])\nprint(shutil.make_archive(str(folder),"zip",folder))')
    ]}
  }
  const presets=['QMIX · Twin Beacons','MAPPO · Twin Beacons','MAPPO · Rock Paper Scissors']
  const label=c=>presets[c.task===tasks[1]?2:c.algorithm==='QMIX'?0:1]
  function viewer(root,r){
    root.replaceChildren()
    const c=r.config,duel=c.task===tasks[1],s=r.scores
    addEl(root,'strong',label(c)+' · seed '+c.seed+' · '+c.episodes.toLocaleString('en-US')+' episodes')
    const cards=addEl(root,'div','','maCards')
    function card(title,value){
      const d=addEl(cards,'div')
      addEl(d,'small',title);addEl(d,'strong',value)
    }
    if(duel){
      card('Cycle score',s.Cycle.total)
      card('Reverse score',s.Reverse.total)
      card('Random score',s.Random.total)
      addEl(root,'p','Net points over 288 rounds per opponent. A win earns one, a loss costs one. Reverse and Random were held out of training.')
    }else{
      const reached=r.rows.slice(0,24).filter(x=>x.positions.slice(1).some(covers)).length
      card('Reached both',reached+'/24')
      card('Both at finish',s.Team.wins+'/24')
      card('Hidden at finish',s.Hidden.wins+'/24')
      addEl(root,'p','Two agents share one policy and reward. Try the same start with teammate position hidden. Both runs use the same weights. A ring marks each beacon.')
    }
    const controls=addEl(root,'div','','maPair')
    const mode=pick(controls,duel?'Opponent':'Compare with',duel?opponents:['Hidden','Random'])
    if(duel)mode.value='Reverse'
    const scene=pick(controls,duel?'Match':'Start',starts.map(([x,y],i)=>duel?'Match '+(i+1): (i+1)+' · '+x+' and '+y))
    const board=addEl(root,'div','','maBoard')
    board.setAttribute('role','img')
    const timeline=addEl(root,'input','','maTime')
    timeline.type='range';timeline.min=duel?1:0;timeline.max=12
    timeline.setAttribute('aria-label',duel?'Round':'Step')
    const buttons=toolbar(root),play=action(buttons,'Play episode',toggle,'primary')
    const jump=action(buttons,duel?'Next loss':'Next missed finish',()=>{
      if(duel){
        const rows=selected(),pos=scene.selectedIndex*12 + +timeline.value
        for(let i=pos;i<pos+288;i++){
          const j=i%288
          if(rows[Math.floor(j/12)].rewards[j%12]===-1){scene.selectedIndex=Math.floor(j/12);reset(j%12+1);break}
        }
      }else{
        for(let i=1;i<=24;i++){
          const j=(scene.selectedIndex+i)%24
          if(!covers(r.rows[j].positions.at(-1))){scene.selectedIndex=j;reset(12);break}
        }
      }
    })
    const info=addEl(root,'p'),selected=()=>r.rows.filter(x=>x.kind===mode.value)
    function lane(row,t,title){
      const [blue,gold]=row.positions[t],head=addEl(board,'div','','maHead')
      addEl(head,'strong',title)
      addEl(head,'span',covers([blue,gold])?'Both covered':blue===gold?'Overlap':'')
      const strip=addEl(board,'div','','maStrip')
      for(let j=0;j<15;j++){
        const cell=addEl(strip,'div','',j===2||j===12?'maBeacon':'')
        if(j===blue)addEl(cell,'b','A','maBlue')
        if(j===gold)addEl(cell,'b','B','maGold')
      }
      addEl(board,'small','A at '+blue+' · B at '+gold+' · return '+row.rewards.slice(0,t).reduce((a,b)=>a+b,0).toFixed(1))
    }
    function paint(){
      const i=scene.selectedIndex,t=+timeline.value,other=selected()[i]
      board.replaceChildren()
      if(duel){
        const [a,b]=other.actions[t-1],v=other.rewards[t-1]
        addEl(board,'strong','Round '+t+' of 12 · '+['Loss','Draw','Win'][1+v])
        const pair=addEl(board,'div','','maPair')
        for(const [name,m,cls] of [['MAPPO',a,'maBlue'],[mode.value,b,'maGold']]){
          const box=addEl(pair,'div','','maHand '+cls)
          addEl(box,'small',name);addEl(box,'strong',moves[m])
        }
        const track=addEl(board,'div','','maRounds')
        other.rewards.forEach((v,j)=>addEl(track,'span',j<t?['L','–','W'][v+1]:'·',j===t-1?'maFocus':''))
        const score=other.rewards.slice(0,t).reduce((a,b)=>a+b,0)
        info.textContent='Net points so far · '+score+'. '+({
          Repeat:'The opponent keeps its opening move.',Cycle:'The opponent advances rock → paper → scissors.',
          Mirror:'After the first round the opponent copies your last move.',
          'Self-play':'Both players sample from the same trained policy.',
          Reverse:'An unseen opponent reverses the training cycle. Compare with Cycle.',
          Random:'The opponent samples each move uniformly.'
        })[mode.value]
        jump.disabled=!s[mode.value].losses
      }else{
        const row=r.rows[i]
        addEl(board,'small','Step '+t+' of 12 · beacons at 2 and 12')
        lane(row,t,'Team')
        lane(other,t,mode.value==='Hidden'?'Teammate hidden':'Random actions')
        const first=row.positions.findIndex(covers)
        info.textContent=(first<0?'The team never covered both beacons.':'First joint coverage at step '+first+'. '+
          (covers(row.positions[12])?'Both targets are covered at the finish.':'The team moved off target before the finish.'))+
          ' In '+s.Team.ordered+' of '+s.Team.wins+' successful trials, the agent starting farther left finished on the left.'
        jump.disabled=s.Team.wins===24
      }
      board.setAttribute('aria-label',board.innerText.replace(/\s+/g,' '))
    }
    let timer
    function stop(){clearInterval(timer);play.textContent='Play episode';timer=null}
    function reset(t){stop();timeline.value=t;paint()}
    function toggle(){
      if(timer){stop();return}
      if(+timeline.value===12)reset(+timeline.min)
      play.textContent='Pause episode'
      timer=setInterval(()=>{
        if(!modal.open||!board.isConnected){stop();return}
        timeline.value=+timeline.value+1;paint()
        if(+timeline.value===12)stop()
      },440)
    }
    timeline.oninput=()=>reset(+timeline.value)
    scene.onchange=mode.onchange=()=>reset(+timeline.min)
    reset(+timeline.min)
    const table=addEl(root,'table','','maTable')
    function cells(values,tag='td'){const tr=addEl(table,'tr');values.forEach(v=>addEl(tr,tag,String(v)))}
    cells(duel?['Opponent','Wins','Draws','Losses','Score']:['Policy','Final','Same side','Overlap','Return'],'th')
    for(const [kind,g] of Object.entries(s)){
      cells(duel?[kind,g.wins,288-g.wins-g.losses,g.losses,g.total]:
        [kind,g.wins+'/24',g.sameSide+'/12',g.contacts,(g.total/24).toFixed(2)])
    }
    addEl(root,'p',duel?'Each opponent plays 24 matches of 12 rounds. The actor sees its last move and the last two opponent moves. Only the critic knows the opponent type.':
      'Same side counts successful finishes when both agents started on one side of center. Overlap counts shared cells across 288 steps. Return is the mean team reward per episode. Hidden sets the relative position to zero, which also signals overlap.')
    const details=addEl(root,'details')
    addEl(details,'summary','Training history and evaluation protocol')
    addEl(details,'p',duel?'Training alternates equally between Repeat, Cycle, Mirror and self-play. Evaluation samples the policy. Opponent scripts supply no action labels.':
      'Training excludes all 24 test pairs and their reversals. Evaluation uses greedy actions. Agents share weights and receive no ID or goal assignment. The central network is used only for training.')
    addEl(details,'p','Each point covers 32 training episodes. The last column reports the final optimization loss for the batch. Losses from different algorithms have different scales.')
    const log=addEl(details,'table','','maTable'),tr=addEl(log,'tr')
    for(const title of ['Episodes','Mean return','Loss'])addEl(tr,'th',title)
    for(const h of r.history){
      const line=addEl(log,'tr')
      for(const value of [h.episodes,h.mean.toFixed(3),h.loss.toFixed(4)])addEl(line,'td',String(value))
    }
    action(toolbar(root),'Save multi-agent report',()=>saveJSON('marl-result.json',r))
  }
  async function asset(name){
    const res=await fetch('/demo/assets/'+name)
    assert(res.ok,'Could not load '+name)
    return res
  }
  function open(text=paper?.all||''){
    const root=panel('Multi-agent lab'),info=infer(text)
    const c=info.detected&&!info.issues.length?info.config:{algorithm:'QMIX',task:tasks[0],episodes:4096,seed:42}
    addEl(root,'style',[
      '.maPair,.maCards{display:grid;grid-template-columns:minmax(0,1.45fr) minmax(0,1fr);gap:10px}.maPair select{max-width:100%}',
      '.maCards{grid-template-columns:repeat(3,minmax(0,1fr));margin:12px 0}.maCards div,.maHand{padding:12px;border-radius:12px;background:#efefff;color:#413490}',
      '.maCards strong,.maHand strong{display:block;font-size:23px;margin-top:5px;font-variant-numeric:tabular-nums}',
      '.maBoard{background:#111c34;color:#f6f8ff;border-radius:16px;padding:16px}.maBoard small{color:#d4ddf6}.maHead{display:flex;justify-content:space-between;margin:13px 0 6px}.maHead span{color:#97edc6}',
      '.maStrip,.maRounds{display:grid;grid-template-columns:repeat(15,minmax(0,1fr));gap:3px;margin:6px 0}.maStrip>div{display:flex;flex-direction:column;justify-content:center;align-items:center;background:#243452;height:52px;border-radius:6px}',
      '.maStrip .maBeacon{box-shadow:inset 0 0 0 2px #75e5bf;background:#1a484b}.maStrip b{border-radius:50%;width:min(100%,21px);line-height:21px;font-size:12px;text-align:center}',
      '.maBoard .maBlue{background:#92d9ff;color:#092c49}.maBoard .maGold{background:#ffd584;color:#422915}.maHand small{color:inherit}.maBoard .maPair{margin:14px 0;grid-template-columns:1fr 1fr}',
      '.maRounds{grid-template-columns:repeat(12,1fr);text-align:center}.maRounds span{padding:5px 0}.maFocus{background:#455886;border-radius:6px}',
      '#publicLab .maTime{width:100%;height:22px;padding:0;accent-color:#5e50be;margin-top:12px}.maTable{text-align:right;font-variant-numeric:tabular-nums;width:100%;font-size:14px}.maTable :first-child{text-align:left}.maTable td,.maTable th{padding:6px;border-bottom:1px solid #dee2ec}',
      '@media(max-width:540px){.maPair{grid-template-columns:1fr;gap:0}.maBoard .maPair{gap:6px}.maBoard,.maCards div,.maHand{padding:8px}.maCards strong,.maHand strong{font-size:17px}.maStrip{gap:1px}.maTable td,.maTable th{padding:5px 1px;font-size:11px}.maCards{gap:4px}}'
    ].join(''))
    addEl(root,'p','Cooperate to cover two beacons or compete in PettingZoo Rock Paper Scissors. Explore recorded CPU runs, inspect failures and export a new experiment.')
    const record=addEl(root,'div','','maPair')
    const preset=pick(record,'Recorded experiment',presets),seed=pick(record,'Training seed',seeds)
    preset.value=label(c)
    if(seeds.includes(c.seed))seed.value=c.seed
    const view=addEl(root,'div')
    let ticket=0
    async function load(){
      const id=++ticket,s=+seed.value,p=preset.value
      view.textContent='Checking both agents’ moves and rewards…'
      try{
        const file=['QMIX-Twin','MAPPO-Twin','MAPPO-RPS'][preset.selectedIndex]
        const r=check(await (await asset('marl-'+file+'-'+s+'.json')).json())
        if(id!==ticket)return
        assert(label(r.config)===p&&r.config.seed===s&&r.config.episodes===4096)
        viewer(view,r)
      }catch(e){if(id===ticket)view.textContent=e.message}
    }
    load()
    const imports=addEl(root,'details')
    addEl(imports,'summary','Check a local multi-agent report')
    const file=addEl(addEl(imports,'label','Choose marl-result.json'),'input')
    file.type='file';file.accept='.json'
    const msg=addEl(imports,'p')
    file.onchange=async()=>{
      try{
        const f=file.files[0]
        assert(f&&f.size<=1000000,'Choose a JSON file up to 1 MB')
        const report=check(JSON.parse(await f.text()))
        ticket++;viewer(view,report)
        view.prepend(Object.assign(document.createElement('h3'),{textContent:'Imported run · provenance unverified'}))
        msg.textContent='Checked recorded moves and recomputed scores. Use the checkpoint for policy verification.'
        view.scrollIntoView()
      }catch(e){msg.textContent=e.message}
    }
    action(toolbar(imports),'Restore recorded experiment',()=>{msg.textContent='';load()})
    addEl(root,'h3','Prepare a multi-agent run')
    addEl(root,'p','Training runs outside the demo with Python 3.12 on CPU. Twin Beacons is a custom PettingZoo environment. Competitive play uses the official rps_v2 environment.')
    if(info.detected){
      if(info.issues.length)addEl(root,'p',info.issues.join('. ')+'. The example below requires manual review.','error')
      else if(info.defaults.length)addEl(root,'p','Defaults · '+info.defaults.join(' / '))
    }
    const fields=addEl(root,'div','','maPair')
    const task=pick(fields,'Environment',tasks),algo=pick(fields,'Algorithm',algorithms)
    const budget=pick(fields,'Training episodes',episodes),runSeed=addEl(addEl(fields,'label','Run seed'),'input')
    runSeed.type='number';runSeed.min=0;runSeed.max=2147483647
    budget.value=c.episodes;runSeed.value=c.seed;task.value=c.task;algo.value=c.algorithm
    const hint=addEl(root,'p')
    function sync(){
      const duel=task.value===tasks[1]
      algo.options[1].disabled=duel
      if(duel)algo.value='MAPPO'
      hint.textContent=(+budget.value===32?'32 episodes is a setup check. ':'')+(duel?'QMIX requires shared rewards. Competitive MAPPO includes self-play.':algo.value==='QMIX'?'Monotonic mixing with replay and target networks.':'Shared actor with a centralized critic and clipped policy updates.')
    }
    task.onchange=algo.onchange=budget.onchange=sync
    preset.onchange=()=>{task.value=tasks[Number(preset.selectedIndex===2)];algo.value=preset.selectedIndex===0?'QMIX':'MAPPO';sync();load()}
    seed.onchange=()=>{runSeed.value=seed.value;load()}
    sync()
    const actions=toolbar(root),status=addEl(root,'p')
    for(const type of ['Job','Python','Notebook','Dependencies'])action(actions,'Export '+type,async()=>{
      try{
        const job=validate({algorithm:algo.value,task:task.value,episodes:+budget.value,seed:runSeed.valueAsNumber})
        if(type==='Job')saveJSON('marl-job.json',job)
        else if(type==='Dependencies')saveCode('requirements-marl.txt',await (await asset('requirements-marl.txt')).blob())
        else{
          const src=await (await asset('marl_runner.py')).text()
          if(type==='Python')saveCode('marl_runner.py',new Blob([runner(src,job)],{type:'text/plain'}))
          else saveJSON('marl.ipynb',notebook(src,job,await (await asset('requirements-marl.txt')).text()))
        }
        status.textContent='Exported '+type+' · '+job.algorithm+' on '+job.task
      }catch(e){status.textContent=e.message}
    })
  }
  return {open,infer,plan,validate,check,summarize,runner,notebook}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=marl30
