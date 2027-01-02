// Run a supported paper on a machine you control. No paper content is forwarded to SSH.
const fs=require('node:fs')
const path=require('node:path')
const {spawnSync}=require('node:child_process')
const api=require('./deep.js')
const speech=require('./speech.js')
const video=require('./video.js')
const detection=require('./detection.js')
const robotics=require('./robotics.js')
const vla=require('./vla.js')
const world=require('./world.js')
const marl=require('./marl.js')
const continual=require('./continual.js')
const federated=require('./federated.js')
const meta=require('./meta.js')
const ssl=require('./ssl.js')
const semi=require('./semi.js')
const active=require('./active.js')
const domain=require('./domain.js')
const xai=require('./xai.js')
const spatial=require('./spatial.js')
const forecast=require('./forecast.js')
const graph=require('./graph.js')
const rl=require('./rl.js')
const diffusion=require('./diffusion.js')
const vision=require('./vision.js')
const llm=require('./llm.js')
const python=process.env.REPLICA_PYTHON||'python'
function call(args,opts={}){
  const res=spawnSync(python,args,{...opts,encoding:'utf8',maxBuffer:3000000})
  if(res.error)throw res.error
  if(res.status!==0)throw Error(res.stderr||'Python training failed')
  return res.stdout
}
function plan(text,args){
  if(args.includes('--xai')||(args.every(x=>['--run','--cpu'].includes(x))&&xai.infer(text).detected)){
    const other=[domain,active,semi,ssl,meta,federated,continual,marl,world,vla,robotics,spatial,detection,video,speech,forecast,graph,rl,diffusion,vision,llm]
    if(!args.includes('--xai')&&other.some(m=>m.infer(text).detected))
      throw Error('Multiple protocols detected. Choose --xai for the explanation experiment alone')
    return xai.plan(text,args)
  }
  if(args.includes('--domain')||(args.every(x=>['--run','--cpu'].includes(x))&&domain.infer(text).detected)){
    if(!args.includes('--domain')&&[active,semi,ssl,meta,federated,continual].some(m=>m.infer(text).detected))
      throw Error('Multiple protocols detected. Choose --domain for domain adaptation alone')
    return domain.plan(text,args)
  }
  if(args.includes('--active')||(args.every(x=>['--run','--cpu'].includes(x))&&active.infer(text).detected)){
    if(!args.includes('--active')&&[semi,ssl,meta,federated,continual].some(m=>m.infer(text).detected))
      throw Error('Multiple protocols detected. Choose --active for active learning alone')
    return active.plan(text,args)
  }
  if(args.includes('--semi')||(args.every(x=>['--run','--cpu'].includes(x))&&semi.infer(text).detected)){
    if(!args.includes('--semi')&&(ssl.infer(text).detected||meta.infer(text).detected||federated.infer(text).detected||continual.infer(text).detected))
      throw Error('Multiple protocols detected. Choose --semi to train the semi-supervised protocol alone')
    return semi.plan(text,args)
  }
  if(args.includes('--ssl')||(args.every(x=>['--run','--cpu'].includes(x))&&ssl.infer(text).detected)){
    if(!args.includes('--ssl')&&(meta.infer(text).detected||federated.infer(text).detected||continual.infer(text).detected))
      throw Error('Multiple protocols detected. Specify --ssl to train the self-supervised protocol alone')
    return ssl.plan(text,args)
  }
  if(args.includes('--meta')||(args.every(x=>['--run','--cpu'].includes(x))&&meta.infer(text).detected)){
    if(!args.includes('--meta')&&federated.infer(text).detected)throw Error('Choose --meta or --federated for a single protocol')
    return meta.plan(text,args)
  }
  if(args.includes('--federated')||(args.every(x=>['--run','--cpu'].includes(x))&&federated.infer(text).detected)){
    return federated.plan(text,args)
  }
  if(args.includes('--continual')||(args.every(x=>['--run','--cpu'].includes(x))&&continual.infer(text).detected)){
    return continual.plan(text,args)
  }
  if(args.includes('--marl')||(args.every(x=>['--run','--cpu'].includes(x))&&marl.infer(text).detected)){
    return marl.plan(text,args)
  }
  if(args.includes('--world')||(!args.some(x=>['--vision','--llm','--diffusion','--rl','--graph','--speech','--detection','--video','--forecast','--3d','--robotics','--vla'].includes(x))&&world.infer(text).detected)){
    return world.plan(text,args)
  }
  if(args.includes('--vla')||(!args.some(x=>['--vision','--llm','--diffusion','--rl','--graph','--speech','--detection','--video','--forecast','--3d','--robotics'].includes(x))&&vla.infer(text).detected)){
    return vla.plan(text,args)
  }
  if(args.includes('--robotics')||(!args.some(x=>['--vision','--llm','--diffusion','--rl','--graph','--speech','--detection','--video','--forecast','--3d'].includes(x))&&robotics.infer(text).detected)){
    return robotics.plan(text,args)
  }
  if(args.includes('--3d')||(!args.some(x=>['--vision','--llm','--diffusion','--rl','--graph','--speech','--detection','--video','--forecast'].includes(x))&&spatial.infer(text).detected)){
    return spatial.plan(text,args)
  }
  if(args.includes('--cuda'))throw Error('Use --cuda only with a 3D experiment')
  if(args.includes('--detection')||(!args.some(x=>['--vision','--llm','--diffusion','--rl','--graph','--speech','--video','--forecast'].includes(x))&&detection.infer(text).detected)){
    return detection.plan(text,args)
  }
  if(args.includes('--video')||(!args.some(x=>['--vision','--llm','--diffusion','--rl','--graph','--speech','--forecast'].includes(x))&&video.infer(text).detected)){
    return video.plan(text,args)
  }
  if(args.includes('--speech')||(!args.some(x=>['--vision','--llm','--diffusion','--rl','--graph','--forecast'].includes(x))&&speech.infer(text).detected)){
    return speech.plan(text,args)
  }
  if(args.includes('--forecast')||(!args.some(x=>['--vision','--llm','--diffusion','--rl','--graph'].includes(x))&&forecast.infer(text).detected)){
    return forecast.plan(text,args)
  }
  if(args.includes('--graph')||(!args.some(x=>['--vision','--llm','--diffusion','--rl'].includes(x))&&graph.infer(text).detected)){
    return graph.plan(text,args)
  }
  if(args.includes('--rl')||(!args.some(x=>['--vision','--llm','--diffusion'].includes(x))&&rl.infer(text).detected)){
    return rl.plan(text,args)
  }
  if(args.includes('--diffusion')||(!args.includes('--vision')&&!args.includes('--llm')&&diffusion.infer(text).detected)){
    return diffusion.plan(text,args)
  }
  if(args.includes('--vision')||(!args.includes('--llm')&&vision.infer(text).detected)){
    return vision.plan(text,args)
  }
  if(args.includes('--llm')||llm.infer(text).detected){
    if(args.some(s=>['--cpu','--tune','--full'].includes(s)))throw Error('LLM runs require CUDA. Use --extended or --select.')
    return llm.plan(text,args)
  }
  if(args.includes('--extended')||args.includes('--select'))throw Error('Use --llm for a language model job.')
  const {config,issues}=api.infer(text)
  if(issues.length)throw Error(issues.join('. '))
  const required=['dataset','architecture','framework','epochs','optimizer','batch','lr','seed']
  if(['BERT','ViT'].includes(config.architecture)){
    required.push('checkpoint','adaptation','rank')
    config.trials??=1
    if(args.includes('--tune'))config.trials=4
  }else if(args.includes('--tune'))throw Error('Search requires BERT or ViT')
  const missing=required.filter(key=>config[key]===undefined)
  if(missing.length)throw Error('Review missing settings in the lab: '+missing.join(', '))
  return api.validate({reference:null,...config,device:args.includes('--cpu')?'CPU':'GPU required',size:args.includes('--full')?'Full':'Pilot'})
}
function main([file,...args]){
  if(!file)throw Error('Usage: node deep_paper.cjs paper.pdf [--speech] [--video] [--detection] [--robotics] [--vla] [--world] [--marl] [--continual] [--federated] [--meta] [--ssl] [--semi] [--active] [--domain] [--xai] [--3d] [--forecast] [--graph] [--rl] [--run] [--tune] [--full] [--cpu] [--ssh gpu-host]')
  let host
  const i=args.indexOf('--ssh')
  if(i>=0){
    host=args[i+1]
    if(!host||!/^[a-z0-9][\w.-]{0,99}$/i.test(host))throw Error('Expected an SSH alias')
    args.splice(i,2)
  }
  if(args.some(s=>!['--run','--full','--cpu','--tune','--llm','--vision','--diffusion','--rl','--graph','--forecast','--speech','--video','--detection','--robotics','--vla','--world','--marl','--continual','--federated','--meta','--ssl','--semi','--active','--domain','--xai','--3d','--cuda','--extended','--select'].includes(s)))throw Error('Unsupported argument')
  if(fs.statSync(file).size>12*1024*1024)throw Error('Paper exceeds 12 MB')
  const text=/\.pdf$/i.test(file)?call(['-X','utf8','-c',
    'from pypdf import PdfReader; import sys; print("\\n".join(page.extract_text() or "" for page in PdfReader(sys.argv[1]).pages))',file]):fs.readFileSync(file,'utf8')
  if(!text.trim()||text.length>500000)throw Error('Supply a readable methods passage under 500,000 characters')
  const config=plan(text,args)
  if(config.dataset&&config.method&&config.baseline&&config.epochs&&Object.hasOwn(config,'steps')){
    if(host)throw Error('Use the exported explanation job on the external host')
    console.log('Explainable AI / '+config.method,JSON.stringify(config,null,2))
    const defaults=xai.infer(text).defaults
    if(defaults.length)console.log('Defaults applied to',defaults.join(', '))
    if(!args.includes('--run'))return
    const folder=fs.mkdtempSync(path.resolve('replica38-'))
    const job=path.join(folder,'xai-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    call([path.join(__dirname,'xai_runner.py'),job,'--output',path.join(folder,'results')],{stdio:'inherit'})
    return
  }
  if(config.source&&config.target&&config.epochs&&Object.hasOwn(config,'labels')){
    if(host)throw Error('Run the exported domain job on the external host')
    console.log('Domain adaptation / unseen '+domain.held(config),JSON.stringify(config,null,2))
    const defaults=domain.infer(text).defaults
    if(defaults.length)console.log('Defaults applied to',defaults.join(', '))
    if(!args.includes('--run'))return
    const folder=fs.mkdtempSync(path.resolve('replica37-'))
    const job=path.join(folder,'domain-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    call([path.join(__dirname,'domain_runner.py'),job,'--output',path.join(folder,'results')],{stdio:'inherit'})
    return
  }
  if(config.initial&&config.rounds&&config.committee){
    if(host)throw Error('Run the exported active learning job on the external host')
    console.log('Active learning / '+active.cost(config)+' labels per strategy',JSON.stringify(config,null,2))
    const defaults=active.infer(text).defaults
    if(defaults.length)console.log('Defaults applied to',defaults.join(', '))
    if(!args.includes('--run'))return
    const folder=fs.mkdtempSync(path.resolve('replica36-'))
    const job=path.join(folder,'active-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    call([path.join(__dirname,'active_runner.py'),job,'--output',path.join(folder,'results')],{stdio:'inherit'})
    return
  }
  if(config.labels&&config.threshold&&config.decay){
    if(host)throw Error('Run the exported semi-supervised CPU job on the external host')
    console.log('Semi-supervised classification / labels per class',JSON.stringify(config,null,2))
    const defaults=semi.infer(text).defaults
    if(defaults.length)console.log('Defaults applied to',defaults.join(', '))
    if(!args.includes('--run'))return
    const folder=fs.mkdtempSync(path.resolve('replica35-'))
    const job=path.join(folder,'semi-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    call([path.join(__dirname,'semi_runner.py'),job,'--output',path.join(folder,'results')],{stdio:'inherit'})
    return
  }
  if(config.augmentation&&config.queue&&config.momentum){
    if(host)throw Error('Use the exported CPU self-supervised job on the external host')
    console.log('Self-supervised learning / frozen linear probes',JSON.stringify(config,null,2))
    const defaults=ssl.infer(text).defaults
    if(defaults.length)console.log('Defaults applied to',defaults.join(', '))
    if(!args.includes('--run'))return
    const folder=fs.mkdtempSync(path.resolve('replica34-'))
    const job=path.join(folder,'ssl-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    call([path.join(__dirname,'ssl_runner.py'),job,'--output',path.join(folder,'results')],{stdio:'inherit'})
    return
  }
  if(config.ways&&config.shots&&config.updates){
    if(host)throw Error('Run the exported CPU meta-learning job on the external host')
    console.log('Few-shot classification / both test domains',JSON.stringify(config,null,2))
    const defaults=meta.infer(text).defaults
    if(defaults.length)console.log('Defaults applied to',defaults.join(', '))
    if(!args.includes('--run'))return
    const folder=fs.mkdtempSync(path.resolve('replica33-'))
    const job=path.join(folder,'meta-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    call([path.join(__dirname,'meta_runner.py'),job,'--output',path.join(folder,'results')],{stdio:'inherit'})
    return
  }
  if(config.clients&&config.partition&&config.encoding){
    if(host)throw Error('Run the exported federated CPU simulation on the external host')
    console.log('Federated learning / public simulation',JSON.stringify(config,null,2))
    const defaults=federated.infer(text).defaults
    if(defaults.length)console.log('Defaults applied to',defaults.join(', '))
    if(config.method==='Compare all')console.log('Comparison includes unprotected models.')
    if(!args.includes('--run'))return
    const folder=fs.mkdtempSync(path.resolve('replica32-'))
    const job=path.join(folder,'federated-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    call([path.join(__dirname,'federated_runner.py'),job,'--output',path.join(folder,'results')],{stdio:'inherit'})
    return
  }
  if(config.stream&&config.schedule&&config.cycles){
    if(host)throw Error('Run the exported CPU continual learning job on the external host')
    console.log('Continual learning / CPU',JSON.stringify(config,null,2))
    const defaults=continual.infer(text).defaults
    if(defaults.length)console.log('Defaults applied to',defaults.join(', '))
    if(!args.includes('--run'))return
    const folder=fs.mkdtempSync(path.resolve('replica31-'))
    const job=path.join(folder,'continual-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    call([path.join(__dirname,'continual_runner.py'),job,'--output',path.join(folder,'results')],{stdio:'inherit'})
    return
  }
  if(['MAPPO','QMIX'].includes(config.algorithm)){
    if(host)throw Error('Run the exported CPU multi-agent job on the external host')
    console.log('PettingZoo / CPU',JSON.stringify(config,null,2))
    const defaults=marl.infer(text).defaults
    if(defaults.length)console.log('Defaults applied to',defaults.join(', '))
    if(!args.includes('--run'))return
    const folder=fs.mkdtempSync(path.resolve('replica30-'))
    const job=path.join(folder,'marl-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    call([path.join(__dirname,'marl_runner.py'),job,'--output',path.join(folder,'results')],{stdio:'inherit'})
    console.log('Results in',path.join(folder,'results'))
    return
  }
  if(config.updates!==undefined&&['Catch','Bounce'].includes(config.task)){
    if(host)throw Error('Run the exported CPU world model on the external host')
    console.log('DreamerV3 / custom visual simulation / CPU',JSON.stringify(config,null,2))
    const defaults=world.infer(text).defaults
    if(defaults.length)console.log('Defaults applied to',defaults.join(', '))
    if(!args.includes('--run'))return
    const folder=fs.mkdtempSync(path.resolve('replica29-'))
    const job=path.join(folder,'world-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    call([path.join(__dirname,'world_runner.py'),job,'--output',path.join(folder,'results')],{stdio:'inherit'})
    return
  }
  if(config.policy==='Diffusion'||config.policy==='OpenVLA'){
    if(host)throw Error('Run the exported VLA script on the external host')
    console.log(config.policy==='OpenVLA'?'OpenVLA 7B / LIBERO-Spatial / NF4 CUDA / ~15 GB checkpoint':'Fetch / CPU diffusion / two commands per scene',JSON.stringify(config,null,2))
    const defaults=vla.infer(text).defaults
    if(defaults.length)console.log('Defaults applied to',defaults.join(', '))
    if(!args.includes('--run'))return
    const folder=fs.mkdtempSync(path.resolve('replica28-'))
    const job=path.join(folder,'vla-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    call([path.join(__dirname,'vla_runner.py'),job,'--output',path.join(folder,'results')],{stdio:'inherit'})
    return
  }
  if(config.environment&&config.demos!==undefined){
    if(host)throw Error('Run the exported CPU simulation on the external host')
    console.log('MuJoCo Fetch / simulation only / CPU',JSON.stringify(config,null,2))
    const defaults=robotics.infer(text).defaults
    if(defaults.length)console.log('Defaults applied to',defaults.join(', '))
    if(!args.includes('--run'))return
    const folder=fs.mkdtempSync(path.resolve('replica27-'))
    const job=path.join(folder,'robotics-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    call([path.join(__dirname,'robotics_runner.py'),job,'--output',path.join(folder,'results')],{stdio:'inherit'})
    return
  }
  if(config.model&&config.split&&config.count){
    if(host)throw Error('Run the exported speech script on the external host')
    console.log('Frozen speech evaluation / CPU',JSON.stringify(config,null,2))
    const defaults=speech.infer(text).defaults
    if(defaults.length)console.log('Defaults applied to',defaults.join(', '))
    if(!args.includes('--run'))return
    const folder=fs.mkdtempSync(path.resolve('replica23-'))
    const job=path.join(folder,'speech-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    call([path.join(__dirname,'speech_runner.py'),job,'--output',path.join(folder,'results')],{stdio:'inherit'})
    return
  }
  if(config.model&&config.windows&&config.count){
    if(host)throw Error('Run the exported video script on the external host')
    console.log('Frozen video evaluation / CPU',JSON.stringify(config,null,2))
    const defaults=video.infer(text).defaults
    if(defaults.length)console.log('Defaults applied to',defaults.join(', '))
    if(!args.includes('--run'))return
    const folder=fs.mkdtempSync(path.resolve('replica24-'))
    const job=path.join(folder,'video-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    call([path.join(__dirname,'video_runner.py'),job,'--output',path.join(folder,'results')],{stdio:'inherit'})
    return
  }
  if(config.model&&config.count&&['boxes','prompt','instance'].includes(config.task)){
    if(host)throw Error('Run the exported detection script on the external host')
    console.log('Frozen detection evaluation / CPU',JSON.stringify(config,null,2))
    const defaults=detection.infer(text).defaults
    if(defaults.length)console.log('Defaults applied to',defaults.join(', '))
    if(!args.includes('--run'))return
    const folder=fs.mkdtempSync(path.resolve('replica25-'))
    const job=path.join(folder,'detection-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    call([path.join(__dirname,'detection_runner.py'),job,'--output',path.join(folder,'results')],{stdio:'inherit'})
    return
  }
  if(config.model&&config.budget!==undefined){
    if(host)throw Error('Run the exported spatial script on the external host')
    const device=args.includes('--cuda')?'cuda':'cpu'
    console.log('3D experiment / '+device,JSON.stringify(config,null,2))
    const defaults=spatial.infer(text).defaults
    if(defaults.length)console.log('Defaults applied to',defaults.join(', '))
    if(!args.includes('--run'))return
    const folder=fs.mkdtempSync(path.resolve('replica26-'))
    const job=path.join(folder,'spatial-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    call([path.join(__dirname,'spatial_runner.py'),job,'--device',device,'--output',path.join(folder,'results')],{stdio:'inherit'})
    return
  }
  if(config.horizon!==undefined){
    if(host)throw Error('Run the exported CPU script directly on the external host')
    console.log('Hourly ETT / OT / cumulative errors at hours '+forecast.horizons(config.horizon).join(', '))
    console.log(JSON.stringify(config,null,2))
    const defaults=forecast.infer(text).defaults
    if(defaults.length)console.log('Defaults applied to',defaults.join(', '))
    if(!args.includes('--run'))return
    const folder=fs.mkdtempSync(path.resolve('replica22-'))
    const job=path.join(folder,'forecast-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    call([path.join(__dirname,'forecast_runner.py'),job,'--output',path.join(folder,'results')],{stdio:'inherit'})
    return
  }
  if(config.model && config.task){
    if(host)throw Error('Run the exported graph trainer on the external host')
    console.log('PyTorch Geometric / CPU / ReplicaAI split 2101')
    console.log(JSON.stringify(config,null,2))
    const defaults=graph.infer(text).defaults
    if(defaults.length)console.log('Defaults applied to',defaults.join(', '))
    if(!args.includes('--run'))return
    const folder=fs.mkdtempSync(path.resolve('replica21-'))
    const job=path.join(folder,'graph-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    call([path.join(__dirname,'graph_runner.py'),job,'--output',path.join(folder,'results')],{stdio:'inherit'})
    return
  }
  if(config.algorithm){
    if(host)throw Error('Use the CPU trainer directly on your external host')
    console.log('Gymnasium / MLP / CPU / '+rl.steps(config)+' actual steps per seed')
    console.log(JSON.stringify(config,null,2))
    const defaults=rl.infer(text).defaults
    if(defaults.length)console.log('Defaults applied to',defaults.join(', '))
    if(!args.includes('--run'))return
    const folder=fs.mkdtempSync(path.resolve('replica20-'))
    const job=path.join(folder,'rl-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    call([path.join(__dirname,'rl_runner.py'),job,'--output',path.join(folder,'results')],{stdio:'inherit'})
    return
  }
  if(config.prompt!==undefined){
    if(host)throw Error('Run the exported diffusion evaluator directly on the external host')
    console.log('Stable Diffusion 1.5 / DDIM / 512 x 512 / Flickr8k dog subset')
    console.log(JSON.stringify(config,null,2))
    const defaults=diffusion.infer(text).defaults
    if(defaults.length)console.log('Defaults applied to',defaults.join(', '))
    if(!args.includes('--run'))return
    const folder=fs.mkdtempSync(path.resolve('replica19-'))
    const job=path.join(folder,'diffusion-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    call([path.join(__dirname,'diffusion_runner.py'),job,'--output',path.join(folder,'results')],{stdio:'inherit'})
    return
  }
  console.log(JSON.stringify(config,null,2))
  if(config.task&&host)throw Error('Run the exported vision script directly on your external host')
  if(!args.includes('--run'))return
  if(config.task){
    const folder=fs.mkdtempSync(path.resolve('replica18-'))
    const job=path.join(folder,'vision-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    console.log('Vision evaluation in',folder)
    call([path.join(__dirname,'vision_runner.py'),job,'--output',path.join(folder,'vision-result.json'),
      ...(args.includes('--cpu')?['--cpu']:[])],{stdio:'inherit'})
    return
  }
  const generative=!!config.benchmark
  const folder=fs.mkdtempSync(path.resolve(generative?'replica17-':'replica15-'))
  if(generative){
    const job=path.join(folder,'llm-job.json')
    fs.writeFileSync(job,JSON.stringify(config,null,2))
    console.log('Instruction run in',folder)
    call([path.join(__dirname,'llm_runner.py'),job,'--output',path.join(folder,'llm-result.json'),
      ...(host?['--ssh',host]:['--save-to',path.join(folder,'adapter')])],{stdio:'inherit'})
    return
  }
  const job=path.join(folder,'deep-job.json')
  fs.writeFileSync(job,JSON.stringify(config,null,2))
  console.log('Template run in',folder)
  call([path.join(__dirname,'deep_runner.py'),job,'--output',path.join(folder,'deep-result.json'),
    ...(host?['--ssh',host]:[])],{stdio:'inherit'})
}
if(require.main===module){
  try{main(process.argv.slice(2))}catch(e){console.error(e.message);process.exitCode=1}
}
module.exports={plan}
