const video24=(()=>{
  const models={
    "VideoMAE": [
      "MCG-NJU/videomae-base-finetuned-kinetics",
      "488eb9a0565f257b32866000305c8178965eb9f6",
      16
    ],
    "TimeSformer": [
      "facebook/timesformer-base-finetuned-k400",
      "8aaf40ea7d3d282dcb0a5dea01a198320d15d6c0",
      8
    ]
  }
  const source=[
    "nateraw/kinetics-mini",
    "9f4ed38128a355c352527209101be3e326471816"
  ]
  const actions=[
    "archery",
    "bowling",
    "flying kite",
    "high jump"
  ]
  const classes=[
    "abseiling",
    "air drumming",
    "answering questions",
    "applauding",
    "applying cream",
    "archery",
    "arm wrestling",
    "arranging flowers",
    "assembling computer",
    "auctioning",
    "baby waking up",
    "baking cookies",
    "balloon blowing",
    "bandaging",
    "barbequing",
    "bartending",
    "beatboxing",
    "bee keeping",
    "belly dancing",
    "bench pressing",
    "bending back",
    "bending metal",
    "biking through snow",
    "blasting sand",
    "blowing glass",
    "blowing leaves",
    "blowing nose",
    "blowing out candles",
    "bobsledding",
    "bookbinding",
    "bouncing on trampoline",
    "bowling",
    "braiding hair",
    "breading or breadcrumbing",
    "breakdancing",
    "brush painting",
    "brushing hair",
    "brushing teeth",
    "building cabinet",
    "building shed",
    "bungee jumping",
    "busking",
    "canoeing or kayaking",
    "capoeira",
    "carrying baby",
    "cartwheeling",
    "carving pumpkin",
    "catching fish",
    "catching or throwing baseball",
    "catching or throwing frisbee",
    "catching or throwing softball",
    "celebrating",
    "changing oil",
    "changing wheel",
    "checking tires",
    "cheerleading",
    "chopping wood",
    "clapping",
    "clay pottery making",
    "clean and jerk",
    "cleaning floor",
    "cleaning gutters",
    "cleaning pool",
    "cleaning shoes",
    "cleaning toilet",
    "cleaning windows",
    "climbing a rope",
    "climbing ladder",
    "climbing tree",
    "contact juggling",
    "cooking chicken",
    "cooking egg",
    "cooking on campfire",
    "cooking sausages",
    "counting money",
    "country line dancing",
    "cracking neck",
    "crawling baby",
    "crossing river",
    "crying",
    "curling hair",
    "cutting nails",
    "cutting pineapple",
    "cutting watermelon",
    "dancing ballet",
    "dancing charleston",
    "dancing gangnam style",
    "dancing macarena",
    "deadlifting",
    "decorating the christmas tree",
    "digging",
    "dining",
    "disc golfing",
    "diving cliff",
    "dodgeball",
    "doing aerobics",
    "doing laundry",
    "doing nails",
    "drawing",
    "dribbling basketball",
    "drinking",
    "drinking beer",
    "drinking shots",
    "driving car",
    "driving tractor",
    "drop kicking",
    "drumming fingers",
    "dunking basketball",
    "dying hair",
    "eating burger",
    "eating cake",
    "eating carrots",
    "eating chips",
    "eating doughnuts",
    "eating hotdog",
    "eating ice cream",
    "eating spaghetti",
    "eating watermelon",
    "egg hunting",
    "exercising arm",
    "exercising with an exercise ball",
    "extinguishing fire",
    "faceplanting",
    "feeding birds",
    "feeding fish",
    "feeding goats",
    "filling eyebrows",
    "finger snapping",
    "fixing hair",
    "flipping pancake",
    "flying kite",
    "folding clothes",
    "folding napkins",
    "folding paper",
    "front raises",
    "frying vegetables",
    "garbage collecting",
    "gargling",
    "getting a haircut",
    "getting a tattoo",
    "giving or receiving award",
    "golf chipping",
    "golf driving",
    "golf putting",
    "grinding meat",
    "grooming dog",
    "grooming horse",
    "gymnastics tumbling",
    "hammer throw",
    "headbanging",
    "headbutting",
    "high jump",
    "high kick",
    "hitting baseball",
    "hockey stop",
    "holding snake",
    "hopscotch",
    "hoverboarding",
    "hugging",
    "hula hooping",
    "hurdling",
    "hurling (sport)",
    "ice climbing",
    "ice fishing",
    "ice skating",
    "ironing",
    "javelin throw",
    "jetskiing",
    "jogging",
    "juggling balls",
    "juggling fire",
    "juggling soccer ball",
    "jumping into pool",
    "jumpstyle dancing",
    "kicking field goal",
    "kicking soccer ball",
    "kissing",
    "kitesurfing",
    "knitting",
    "krumping",
    "laughing",
    "laying bricks",
    "long jump",
    "lunge",
    "making a cake",
    "making a sandwich",
    "making bed",
    "making jewelry",
    "making pizza",
    "making snowman",
    "making sushi",
    "making tea",
    "marching",
    "massaging back",
    "massaging feet",
    "massaging legs",
    "massaging person's head",
    "milking cow",
    "mopping floor",
    "motorcycling",
    "moving furniture",
    "mowing lawn",
    "news anchoring",
    "opening bottle",
    "opening present",
    "paragliding",
    "parasailing",
    "parkour",
    "passing American football (in game)",
    "passing American football (not in game)",
    "peeling apples",
    "peeling potatoes",
    "petting animal (not cat)",
    "petting cat",
    "picking fruit",
    "planting trees",
    "plastering",
    "playing accordion",
    "playing badminton",
    "playing bagpipes",
    "playing basketball",
    "playing bass guitar",
    "playing cards",
    "playing cello",
    "playing chess",
    "playing clarinet",
    "playing controller",
    "playing cricket",
    "playing cymbals",
    "playing didgeridoo",
    "playing drums",
    "playing flute",
    "playing guitar",
    "playing harmonica",
    "playing harp",
    "playing ice hockey",
    "playing keyboard",
    "playing kickball",
    "playing monopoly",
    "playing organ",
    "playing paintball",
    "playing piano",
    "playing poker",
    "playing recorder",
    "playing saxophone",
    "playing squash or racquetball",
    "playing tennis",
    "playing trombone",
    "playing trumpet",
    "playing ukulele",
    "playing violin",
    "playing volleyball",
    "playing xylophone",
    "pole vault",
    "presenting weather forecast",
    "pull ups",
    "pumping fist",
    "pumping gas",
    "punching bag",
    "punching person (boxing)",
    "push up",
    "pushing car",
    "pushing cart",
    "pushing wheelchair",
    "reading book",
    "reading newspaper",
    "recording music",
    "riding a bike",
    "riding camel",
    "riding elephant",
    "riding mechanical bull",
    "riding mountain bike",
    "riding mule",
    "riding or walking with horse",
    "riding scooter",
    "riding unicycle",
    "ripping paper",
    "robot dancing",
    "rock climbing",
    "rock scissors paper",
    "roller skating",
    "running on treadmill",
    "sailing",
    "salsa dancing",
    "sanding floor",
    "scrambling eggs",
    "scuba diving",
    "setting table",
    "shaking hands",
    "shaking head",
    "sharpening knives",
    "sharpening pencil",
    "shaving head",
    "shaving legs",
    "shearing sheep",
    "shining shoes",
    "shooting basketball",
    "shooting goal (soccer)",
    "shot put",
    "shoveling snow",
    "shredding paper",
    "shuffling cards",
    "side kick",
    "sign language interpreting",
    "singing",
    "situp",
    "skateboarding",
    "ski jumping",
    "skiing (not slalom or crosscountry)",
    "skiing crosscountry",
    "skiing slalom",
    "skipping rope",
    "skydiving",
    "slacklining",
    "slapping",
    "sled dog racing",
    "smoking",
    "smoking hookah",
    "snatch weight lifting",
    "sneezing",
    "sniffing",
    "snorkeling",
    "snowboarding",
    "snowkiting",
    "snowmobiling",
    "somersaulting",
    "spinning poi",
    "spray painting",
    "spraying",
    "springboard diving",
    "squat",
    "sticking tongue out",
    "stomping grapes",
    "stretching arm",
    "stretching leg",
    "strumming guitar",
    "surfing crowd",
    "surfing water",
    "sweeping floor",
    "swimming backstroke",
    "swimming breast stroke",
    "swimming butterfly stroke",
    "swing dancing",
    "swinging legs",
    "swinging on something",
    "sword fighting",
    "tai chi",
    "taking a shower",
    "tango dancing",
    "tap dancing",
    "tapping guitar",
    "tapping pen",
    "tasting beer",
    "tasting food",
    "testifying",
    "texting",
    "throwing axe",
    "throwing ball",
    "throwing discus",
    "tickling",
    "tobogganing",
    "tossing coin",
    "tossing salad",
    "training dog",
    "trapezing",
    "trimming or shaving beard",
    "trimming trees",
    "triple jump",
    "tying bow tie",
    "tying knot (not on a tie)",
    "tying tie",
    "unboxing",
    "unloading truck",
    "using computer",
    "using remote controller (not gaming)",
    "using segway",
    "vault",
    "waiting in line",
    "walking the dog",
    "washing dishes",
    "washing feet",
    "washing hair",
    "washing hands",
    "water skiing",
    "water sliding",
    "watering plants",
    "waxing back",
    "waxing chest",
    "waxing eyebrows",
    "waxing legs",
    "weaving basket",
    "welding",
    "whistling",
    "windsurfing",
    "wrapping present",
    "wrestling",
    "writing",
    "yawning",
    "yoga",
    "zumba"
  ]
  const ids=[
    "-Qz25rXdMjE_000014_000024",
    "-UJgyiWe500_000029_000039",
    "0S-P4lr_c7s_000022_000032",
    "27jJKXiB9Y8_000009_000019",
    "2x1lIrgKxYo_000589_000599",
    "36E29x22tnQ_000018_000028",
    "3and4vWkW4s_000011_000021",
    "3hoSk280ndk_000025_000035",
    "4hxnP0stMN0_000003_000013",
    "4wXnaqEDh3c_000014_000024",
    "--dVV4_CSvw_000033_000043",
    "-jOClYqKtE8_000003_000013",
    "-WH-lxmGJVY_000005_000015",
    "1W7HNDBA4pA_000002_000012",
    "4JxH3S5JwMs_000003_000013",
    "5NLQMrXzCQA_000003_000013",
    "5P0Szq9VDYg_000021_000031",
    "5Vu8HJ__eMg_000277_000287",
    "6V6DgC9u7Y0_000000_000010",
    "8TiYnWFX-ow_000042_000052",
    "07xOT83TIG4_000040_000050",
    "0huAN2gC6Pc_000143_000153",
    "0QH8uFjXiW4_000003_000013",
    "0yNXOIqJLtA_000012_000022",
    "1elGm6gzpwI_000000_000010",
    "1K1b8Zphi3U_000009_000019",
    "29aSgwRL_7Q_000005_000015",
    "3dnRiA5pSwU_000024_000034",
    "3nvWUCaMHIs_000024_000034",
    "5BWqkXc8r90_000007_000017",
    "01fAWEHzudA_000002_000012",
    "0oL36GHlSXw_000022_000032",
    "3sBYgcb4bEY_000003_000013",
    "4DP5vsyAg1c_000003_000013",
    "4Zcjoek-1-4_000003_000013",
    "5gVK5JsNRSc_000005_000015",
    "5jgye7jxJtY_000027_000037",
    "5RIe5niLskU_000004_000014",
    "6VTvoRhQCxU_000003_000013",
    "8K6x4rDOJEc_000001_000011"
  ]

  function assert(ok,msg='Invalid video report'){
    if(!ok)throw Error(msg)
  }
  function validate(c){
    assert(c&&Object.keys(c).sort().join()==='count,model,windows'&&Object.keys(models).includes(c.model),'Choose VideoMAE or TimeSformer')
    assert([1,3,5].includes(c.windows)&&[4,12,40].includes(c.count),'Choose 1, 3 or 5 windows and 4, 12 or 40 clips')
    return c
  }
  function infer(t){
    const mae=/\bvideo[- ]?mae\b/i.test(t),ts=/\btime[- ]?sformer\b/i.test(t)
    const detected=mae||ts||/\b(video classification|action recognition|kinetics[- ]?400)\b/i.test(t)
    const issues=[],defaults=[]
    if(mae&&ts)issues.push('Choose one model per run')
    if(!mae&&!ts)defaults.push('VideoMAE')
    if(/\b(ucf[- ]?101|hmdb[- ]?51|kinetics[- ]?(600|700)|something[- ]something|ava dataset)\b/i.test(t))issues.push('Only the Kinetics Mini validation pilot is available')
    if(/\b(video[- ]?mae|time[- ]?sformer)[- ]?(v2|large|huge|small|hr|l)\b/i.test(t))issues.push('Only base checkpoints are supported')
    const model=ts?'TimeSformer':'VideoMAE'
    const number=(re,fallback,unit)=>{
      const values=[...new Set(Array.from(t.matchAll(re),m=>Number(m[1].replaceAll(',',''))))]
      if(values.length>1)issues.push('Choose one value for '+unit)
      if(!values.length)defaults.push(fallback+' '+unit)
      return values[0]??fallback
    }
    const windows=number(/\b(\d[\d,]*)[ -]+(?:temporal[ -]+)?(?:windows?|views?|segments?)\b/gi,3,'windows')
    const count=number(/\b(\d[\d,]*)\s+(?:validation\s+)?(?:videos|clips)\b/gi,40,'clips')
    const frames=t.match(/\b(\d+)[ -]frames?\b/i)
    if(frames&&Number(frames[1])!==models[model][2])issues.push('Checkpoint expects '+models[model][2]+' frames per window')
    const config={model,windows,count}
    try{validate(config)}catch(e){issues.push(e.message)}
    return {detected,config,issues,defaults}
  }
  function plan(t,args=[]){
    const r=infer(t)
    assert(r.detected,'Supply video classification or action recognition methods')
    assert(args.every(x=>['--video','--run','--cpu'].includes(x)),'Video supports --video, --run and --cpu')
    assert(!r.issues.length,r.issues.join('. '))
    return validate(r.config)
  }
  const rank=p=>p.map((_,i)=>i).sort((i,j)=>p[j]-p[i]).slice(0,5)
  const mean=ps=>ps[0].map((_,i)=>ps.reduce((s,p)=>s+p[i],0)/ps.length)
  function score(rows){
    const n=rows.length,k=rows[0].probabilities.length
    let hits=0,five=0,changes=0
    const correct=Array(k).fill(0)
    for(const row of rows){
      const y=classes.indexOf(row.reference),p=row.probabilities
      const top=rank(mean(p))
      hits+=Number(top[0]===y)
      five+=Number(top.includes(y))
      let prev
      p.forEach((v,i)=>{
        const winner=rank(v)[0]
        correct[i]+=Number(winner===y)
        if(i&&prev!==winner)changes++
        prev=winner
      })
    }
    return {top1:hits/n,top5:five/n,windowAccuracy:correct.map(x=>x/n),switchRate:k===1?null:changes/(n*(k-1))}
  }
  function check(r){
    const c=validate(r.config),local=r.source===null
    const [name,rev,frames]=models[c.model]
    assert(r.schema===24&&r.checkpoint===name&&r.revision===rev&&(local||JSON.stringify(r.source)===JSON.stringify(source)))
    assert(JSON.stringify(r.labels)===JSON.stringify(classes)&&Array.isArray(r.rows)&&r.rows.length===(local?1:c.count))
    r.rows.forEach((x,i)=>{
      const group=Math.floor(i/(c.count/4))
      assert(local?x.id==='local'&&(x.reference===null||classes.includes(x.reference)):
        x.id===ids[group*10+i%(c.count/4)]&&x.reference===actions[group])
      assert(Number.isFinite(x.duration)&&x.duration>0&&x.duration<=60.1&&Array.isArray(x.timestamps)&&x.timestamps.length===c.windows)
      assert(Array.isArray(x.probabilities)&&x.probabilities.length===c.windows)
      let last=0
      x.probabilities.forEach((p,j)=>{
        assert(Array.isArray(p)&&p.length===400&&p.every(v=>Number.isFinite(v)&&v>=0&&v<=1)&&Math.abs(p.reduce((a,b)=>a+b,0)-1)<1e-5,'Invalid probabilities')
        const ts=x.timestamps[j]
        assert(Array.isArray(ts)&&ts.length===frames)
        ts.forEach((t,f)=>{
          assert(Number.isFinite(t)&&t>=last&&t<=x.duration*(j+(f+.5)/frames)/c.windows+1e-8,'Invalid frame times')
          last=t
        })
      })
    })
    const m=local&&r.rows[0].reference===null?null:score(r.rows)
    assert(m?Object.keys(m).every(k=>JSON.stringify(m[k])===JSON.stringify(r.metrics?.[k])):r.metrics===null,'Metrics disagree with predictions')
    return {...r,metrics:m}
  }
  function runner(src,c){
    assert(src.includes('JOB = None'),'Runner unavailable')
    return src.replace('JOB = None',()=>'JOB = json.loads('+JSON.stringify(JSON.stringify(validate(c)))+')')
  }
  function notebook(src,c){
    const cell=source=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{},cells:[
      {cell_type:'markdown',metadata:{},source:'## ReplicaAI · '+c.model+' / '+c.windows+' windows'+'\nFrozen evaluation. Downloads the checkpoint and dataset. Save the printed archive.'},
      cell('%pip install -q "torch>=2.6" transformers==4.57.3 huggingface-hub==0.36.2 safetensors numpy pillow av==19.1.0'),
      cell('import tempfile, pathlib, sys, subprocess, shutil, torch\nfolder=pathlib.Path(tempfile.mkdtemp(prefix="replica24-",dir=".")).resolve()\nscript=folder/"video_runner.py"\nscript.write_text('+JSON.stringify(runner(src,c))+',encoding="utf8")\nsubprocess.run([sys.executable,str(script),"--output",str(folder/"results"),"--device","cuda" if torch.cuda.is_available() else "cpu"],check=True)\nprint(shutil.make_archive(str(folder),"zip",folder))')
    ]}
  }


  const pct=x=>(100*x).toFixed(2).replace(/\.?0+$/,'')+'%'
  async function asset(name){
    const response=await fetch('/demo/assets/'+name)
    assert(response.ok,'Unable to load '+name)
    return response
  }
  function render(root,reports){
    root.replaceChildren()
    const rows=reports[0].rows
    for(const r of reports){
      const box=addEl(root,'div','','source'),m=r.metrics
      addEl(box,'strong',r.config.model+' · '+r.rows.length+' video'+(r.rows.length===1?'':'s')+' · '+models[r.config.model][2]+' frames per window')
      if(m){
        addEl(box,'p',pct(m.top1)+' top-1 · '+pct(m.top5)+' top-5'+(m.switchRate===null?'':' · '+pct(m.switchRate)+' adjacent predictions changed'))
        addEl(box,'small','Window accuracy in time order · '+m.windowAccuracy.map(pct).join(' → '))
      }else addEl(box,'p','Unscored local video')
      action(toolbar(box),'Save '+r.config.model+' report',()=>saveJSON(r.config.model+'.json',r))
    }
    addEl(root,'h3','Follow an action through time')
    const select=pick(root,'Video and reference label',rows.map((x,i)=>{
      const miss=x.reference&&reports.some(r=>classes[rank(mean(r.rows[i].probabilities))[0]]!==x.reference)
      return (i+1)+' · '+(x.reference||'unlabeled')+(miss?' · missed':'')+' · '+x.id
    }))
    const detail=addEl(root,'div')
    select.onchange=()=>{
      detail.replaceChildren()
      const i=select.selectedIndex
      for(const r of reports){
        const x=r.rows[i],p=x.probabilities,avg=mean(p),best=rank(avg)
        const box=addEl(detail,'div','','source')
        addEl(box,'strong',r.config.model+' → '+classes[best[0]]+' · '+pct(avg[best[0]]))
        const grid=addEl(box,'div')
        grid.style.cssText='display:grid;grid-template-columns:repeat(auto-fit,minmax(106px,1fr));gap:12px;margin:14px 0'
        p.forEach((v,j)=>{
          const cell=addEl(grid,'div'),winner=rank(v)[0],dt=x.duration/p.length
          addEl(cell,'small',(dt*j).toFixed(1)+'–'+(dt*(j+1)).toFixed(1)+' s')
          const bar=addEl(cell,'progress')
          bar.max=1;bar.value=v[winner]
          bar.style.cssText='display:block;width:100%;margin:6px 0;accent-color:'+(x.reference&&classes[winner]!==x.reference?'#c66622':'#5142c3')
          bar.setAttribute('aria-label',classes[winner]+' probability')
          addEl(cell,'div',classes[winner]+' · '+pct(v[winner]))
        })
        const more=addEl(box,'details')
        addEl(more,'summary','Top five and sampled frame times')
        addEl(more,'p',best.map(k=>classes[k]+' '+pct(avg[k])).join(' / '))
        x.timestamps.forEach((ts,j)=>addEl(more,'p','Window '+(j+1)+' (s) · '+ts.map(t=>t.toFixed(3)).join(', ')))
      }
    }
    if(reports.length===2)select.selectedIndex=rows.findIndex((x,i)=>rank(mean(reports[0].rows[i].probabilities))[0]!==rank(mean(reports[1].rows[i].probabilities))[0]&&x.reference==='high jump')
    if(select.selectedIndex<0)select.selectedIndex=0
    select.onchange()
  }
  function open(text=paper?.all||''){
    const root=panel('Video and action recognition'),info=infer(text),c=info.config
    addEl(root,'p','Compare frozen Kinetics-400 models across equal time windows. The final prediction averages class probabilities. Window scores use the whole video label, so they cannot locate action boundaries.')
    const view=addEl(root,'div')
    let request=0
    async function pilots(){
      const id=++request
      view.textContent='Checking recorded video predictions…'
      try{
        const results=await Promise.all(Object.keys(models).map(async name=>{
          const r=check(await (await asset(name+'.json')).json())
          assert(r.config.model===name&&r.source&&r.config.count===40&&r.config.windows===3)
          return r
        }))
        if(id!==request)return
        assert(results[0].rows.every((x,i)=>x.duration===results[1].rows[i].duration),'Unmatched videos')
        render(view,results)
        addEl(view,'p','Kinetics Mini validation subset · 10 clips each for archery, bowling, flying kite and high jump. Only predictions and timestamps are distributed.')
      }catch(e){if(id===request)view.textContent=e.message}
    }
    pilots()
    addEl(root,'h3','Reproduce on CPU or CUDA')
    if(info.detected)addEl(root,'p',[...info.issues,...info.defaults.map(x=>'Default · '+x)].join(' / ')||'Review the detected settings.')
    const grid=addEl(root,'div','','fields')
    const model=pick(grid,'Model',Object.keys(models)),windows=pick(grid,'Time windows',[1,3,5]),count=pick(grid,'Validation clips',[4,12,40])
    model.value=c.model;windows.value=[1,3,5].includes(c.windows)?c.windows:3;count.value=[4,12,40].includes(c.count)?c.count:40
    const note=addEl(root,'p')
    model.onchange=windows.onchange=count.onchange=()=>{
      note.textContent=count.value+' videos × '+windows.value+' windows × '+models[model.value][2]+' frames. The notebook downloads the checkpoint and four validation classes. For a local MP4 up to 60 s, run the Python export with --video clip.mp4 and optional --reference "high jump".'
    }
    model.onchange()
    const buttons=toolbar(root),status=addEl(root,'p')
    for(const type of ['Job','Python','Notebook'])action(buttons,'Export '+type,async()=>{
      try{
        const job=validate({model:model.value,windows:+windows.value,count:+count.value})
        if(type==='Job')saveJSON('video-job.json',job)
        else{
          const src=await (await asset('video_runner.py')).text()
          if(type==='Python')saveCode('video_runner.py',new Blob([runner(src,job)],{type:'text/plain'}))
          else saveJSON('video.ipynb',notebook(src,job))
        }
        status.textContent='Exported '+job.model
      }catch(e){status.textContent=e.message}
    })
    const file=addEl(addEl(root,'label','Recompute video-result.json locally'),'input')
    file.type='file';file.accept='.json'
    file.onchange=async()=>{
      try{
        const f=file.files[0]
        assert(f&&f.size<=4000000,'Select a report up to 4 MB')
        const r=check(JSON.parse(await f.text()))
        request++;render(view,[r])
        status.textContent='Recomputed from supplied predictions. Provenance unverified.'
        view.scrollIntoView()
      }catch(e){status.textContent=e.message}
    }
    action(toolbar(root),'Restore video comparison',pilots)
  }
  return {infer,plan,validate,rank,mean,score,check,runner,notebook,open}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=video24
