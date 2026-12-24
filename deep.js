// Phase 15. Paper text only selects supported settings. Never execute document code.
const deep15=(()=>{
  const catalog=[
    ['ylecun/mnist',/\bmnist\b/i,10],
    ['zalando-datasets/fashion_mnist',/fashion[ _-]?mnist/i,10],
    ['uoft-cs/cifar10',/\bcifar[ _-]?10\b/i,10],
    ['dair-ai/emotion',/dair-ai\/emotion|\bemotion dataset\b/i,6],
    ['stanfordnlp/imdb',/\bimdb\b/i,2],
    ['fancyzhx/ag_news',/\bag[ _-]?news\b/i,4]
  ]
  const arches=id=>catalog.slice(0,3).some(([repo])=>repo===id)?['CNN','MLP']:['TextCNN','Mean pooling']
  const choices={framework:['PyTorch','TensorFlow'],dataset:catalog.map(r=>r[0]),optimizer:['Adam','SGD'],
    size:['Pilot','Full'],device:['GPU required','Auto','CPU']}
  const bounds={epochs:[1,50],batch:[8,256],lr:[.000001,.1],seed:[0,2147483647],reference:[0,1]}
  function infer(text){
    const s=text.replace(/\s+/g,' ')
    const config={},issues=[]
    function take(key,values){
      const candidates=[...new Set(values)]
      if(candidates.length===1)config[key]=candidates[0]
      if(candidates.length>1)issues.push('Multiple values for '+key)
    }
    take('dataset',catalog.filter(([id,re])=>re.test(id==='ylecun/mnist'?s.replace(/fashion[ _-]?mnist/gi,''):s)).map(r=>r[0]))
    for(const [key,patterns] of Object.entries({
      framework:{PyTorch:/pytorch/i,TensorFlow:/tensorflow|\bkeras\b/i},
      optimizer:{Adam:/\badam\b/i,SGD:/\bsgd\b|stochastic gradient descent/i},
      architecture:{CNN:/(?<!text[ -])\bcnn\b|convolutional neural network/i,MLP:/\bmlp\b|multilayer perceptron/i,
        TextCNN:/text[ -]?cnn|1d convolution/i,'Mean pooling':/mean[ -]pooling/i}
    }))take(key,Object.entries(patterns).filter(([,re])=>re.test(s)).map(([name])=>name))
    for(const [key,re] of Object.entries({
      epochs:/\b(\d+)\s+epochs?\b|\bepochs?\s*[:=]\s*(\d+)/gi,
      batch:/batch[ _-]?size\s*(?:of|was|:|=)?\s*(\d+)/gi,
      seed:/\bseed\s*(?:of|was|:|=)?\s*(\d+)/gi,
      lr:/\b(?:learning[ _-]?rate|lr)\s*(?:of|was|:|=)?\s*(\d*\.?\d+(?:e[+-]?\d+)?)/gi
    }))take(key,[...s.matchAll(re)].map(m=>Number(m[1]||m[2])))
    take('reference',[...s.matchAll(/(?<!balanced )\baccuracy\s*(?:of|was|is|:|=)?\s*(\d*\.?\d+)\s*(%)?/gi)].map(m=>Number(m[1])/(m[2]?100:1)))
    if(/\b(?:resnet\d*|transformer[s]?|bert|vit|lstm|gru|gpt|adamw|fine[- ]tuning|pretrained|data augmentation)\b/i.test(s))
      issues.push('Unsupported architecture, optimizer or preprocessing mentioned. Any template is exploratory.')
    if(config.dataset&&config.architecture&&!arches(config.dataset).includes(config.architecture)){
      issues.push('Model and task differ. Choose a compatible template.');delete config.architecture
    }
    return {config,issues}
  }
  function validate(c){
    const options={...choices,architecture:arches(c.dataset)}
    for(const [key,opts] of Object.entries(options))if(!opts.includes(c[key]))throw Error('Check '+key)
    for(const [key,[min,max]] of Object.entries(bounds)){
      if(key==='reference'&&c[key]===null)continue
      if(!Number.isFinite(c[key])||c[key]<min||c[key]>max||(!['reference','lr'].includes(key)&&!Number.isInteger(c[key])))
        throw Error(key+' must be between '+min+' and '+max)
    }
    if(Object.keys(c).length!==Object.keys(options).length+Object.keys(bounds).length)throw Error('Unexpected fields')
    return c
  }
  function checkReport(r){
    const c=validate(r.config)
    const count=catalog.find(([id])=>id===c.dataset)[2]
    const valid=m=>Number.isFinite(m.accuracy)&&m.accuracy>=0&&m.accuracy<=1&&Number.isFinite(m.loss)&&m.loss>=0
    if(r.schema!=='replicaai.deep.1'||r.data.repository!==c.dataset||!/^[0-9a-f]{40}$/.test(r.data.revision)||
       !Array.isArray(r.history)||r.history.length!==c.epochs||!r.history.every(valid)||!valid(r.test)||
       typeof r.runtime.gpu!=='boolean'||(c.device==='GPU required'&&!r.runtime.gpu)||(c.device==='CPU'&&r.runtime.gpu)||
       !Array.isArray(r.confusion)||r.confusion.length!==count||
       !r.confusion.every(row=>Array.isArray(row)&&row.length===count&&row.every(n=>Number.isSafeInteger(n)&&n>=0)))
      throw Error('Invalid training report.')
    for(const [name,limit] of [['train',2048],['test',512]]){
      const d=r.data.splits[name]
      if(!Number.isSafeInteger(d.available)||d.available<1||d.used!==(c.size==='Pilot'?Math.min(limit,d.available):d.available)||
         !/^[a-f0-9]{64}$/.test(d.sha256))throw Error('Invalid split metadata.')
    }
    const n=r.confusion.flat().reduce((a,b)=>a+b,0)
    const accuracy=r.confusion.reduce((a,row,i)=>a+row[i],0)/n
    if(!n||n!==r.data.splits.test.used||Math.abs(accuracy-r.test.accuracy)>1e-9)throw Error('Confusion matrix disagrees with the reported test score.')
    return accuracy
  }
  function packageCode(src,c){
    validate(c)
    if(!src.includes('JOB = None'))throw Error('Runner unavailable.')
    return src.replace('JOB = None',"JOB = json.loads(base64.b64decode('"+btoa(JSON.stringify(c))+"'))")
  }
  function deps(c){
    return 'datasets==4.4.1 huggingface-hub==0.36.2 pillow>=11 numpy==2.2.5 '+(c.framework==='TensorFlow'?'tensorflow==2.20.0':'torch>=2.6')
  }
  function notebook(src,c){
    const cell=source=>({cell_type:'code',metadata:{},execution_count:null,outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{kernelspec:{name:'python3',display_name:'Python 3',language:'python'}},cells:[
      {cell_type:'markdown',metadata:{},source:'# ReplicaAI · external training\nReview the job and dataset terms. Select a compatible accelerator before running. Compute and storage may incur costs. Keep the JSON report.\n\n'+JSON.stringify(c)},
      cell('%pip install -q '+deps(c).split(' ').map(s=>'"'+s+'"').join(' ')),
      cell('import tempfile, pathlib, sys, subprocess, json\nfolder = pathlib.Path(tempfile.mkdtemp(prefix="replica15-",dir=".")).resolve()\n(folder/"replica15.py").write_text('+JSON.stringify(src)+',encoding="utf8")\nsubprocess.run([sys.executable,"replica15.py"],cwd=folder,check=True)\nreport=folder/"deep-result.json"\nprint(report, json.loads(report.read_text())["test"])'),
      cell('from IPython.display import FileLink, display\ndisplay(FileLink(str(report.relative_to(pathlib.Path.cwd()))))')
    ]}
  }
  function open(text=paper?.all||''){
    const root=panel('Deep learning lab')
    const {config,issues}=infer(text)
    const el=addEl,fields={}
    el(root,'small','PHASE 15   /   EXTERNAL TRAINING','accent')
    el(root,'p','Train a vision or text classifier on your GPU machine, a trusted SSH host or a notebook runtime. Render never runs the job. Review provider costs and dataset terms first.')
    const top=toolbar(root)
    action(top,'Choose paper',paperInput)
    action(top,'Vision example',()=>open('PyTorch CNN on MNIST. Adam, learning rate 0.001, batch size 64, 2 epochs, seed 42.'))
    action(top,'NLP example',()=>open('TensorFlow TextCNN on dair-ai/emotion. Adam, learning rate 0.001, batch size 64, 2 epochs, seed 42.'))
    el(root,'p','Detected · '+(Object.entries(config).map(([k,v])=>k+' '+v).join(' · ')||'No supported settings. Select an exploratory template.'),'note')
    for(const issue of issues)el(root,'p',issue,'error')
    const grid=el(root,'div','','fields')
    function select(key,title,list){
      fields[key]=pick(grid,title,list)
      if(list.includes(config[key]))fields[key].value=config[key]
    }
    select('dataset','Hugging Face dataset',['',...choices.dataset])
    select('framework','Framework',choices.framework)
    select('architecture','Architecture',[])
    select('optimizer','Optimizer',choices.optimizer)
    select('size','Run size',choices.size)
    select('device','Execution device',choices.device)
    for(const [key,title,value] of [['epochs','Epochs',2],['batch','Batch size',64],['lr','Learning rate',.001],['seed','Seed',42],['reference','Paper accuracy · fraction','']]){
      const n=el(el(grid,'label',title),'input')
      n.type='number';n.step='any';n.value=config[key]??value;fields[key]=n
    }
    const hint=el(root,'p'),source=el(root,'a','View dataset and license')
    source.target='_blank';source.rel='noopener noreferrer'
    function change(){
      const id=fields.dataset.value
      fields.architecture.replaceChildren()
      if(id){
        for(const a of arches(id))fields.architecture.add(new Option(a,a))
        if(arches(id).includes(config.architecture))fields.architecture.value=config.architecture
        source.href='https://huggingface.co/datasets/'+id
      }
      source.hidden=!id
      explain()
    }
    function explain(){
      const a=fields.architecture.value
      const details={CNN:'Two 3×3 convolutions (16, 32), ReLU and max pooling. Pixels scaled to [0,1].',MLP:'Flattened pixels, 128 ReLU units.',
        TextCNN:'64-dimensional embeddings and 64 width-3 filters with global max pooling.','Mean pooling':'Average of 64-dimensional token embeddings, including padding.'}
      hint.textContent=(details[a]||'Choose a supported dataset.')+(a&&arches(fields.dataset.value)[0]==='TextCNN'?' First 128 lowercase words. Training vocabulary capped at 8,000.':'')+' '+(fields.size.value==='Pilot'?'Pilot uses 2,048 training and 512 test examples.':'Full uses the complete training and test splits.')+' Both download full source shards. Unspecified fields use template defaults.'
    }
    fields.dataset.onchange=change;fields.size.onchange=fields.architecture.onchange=explain;change()
    const configNow=()=>validate(Object.fromEntries(Object.entries(fields).map(([k,f])=>[k,f.type==='number'?f.value===''?null:Number(f.value):f.value])))
    const row=toolbar(root),status=el(root,'p')
    status.role='status'
    async function build(kind){
      try{
        const c=configNow()
        if(kind==='job')saveJSON('deep-job.json',c)
        else{
          const res=await fetch('/demo/assets/deep_runner.py')
          if(!res.ok)throw Error('Cannot load trainer.')
          const src=packageCode(await res.text(),c)
          if(kind==='script')saveCode('replica15.py',new Blob([src],{type:'text/plain'}))
          else saveJSON('ReplicaAI-deep.ipynb',notebook(src,c))
        }
        status.textContent='Exported settings for '+c.dataset+'. Run externally, then import deep-result.json below.'
      }catch(e){status.textContent=e.message}
    }
    action(row,'Download GPU notebook',()=>build('notebook'),'primary')
    action(row,'Download trainer',()=>build('script'))
    action(row,'Job JSON',()=>build('job'))
    const instructions=el(root,'details')
    el(instructions,'summary','Run the trainer locally or over SSH')
    el(instructions,'p','Use Python 3.12 with a compatible framework installed on the execution machine. For TensorFlow GPU use a configured Linux GPU runtime. SSH uses your known host alias and its default python3. No credentials go to ReplicaAI.')
    const commands=el(instructions,'pre')
    function update(){commands.textContent='python -m pip install '+deps({framework:fields.framework.value}).split(' ').map(s=>'"'+s+'"').join(' ')+'\npython replica15.py\n# Or use a prepared remote host\npython replica15.py --ssh gpu-host'}
    fields.framework.onchange=update;update()
    el(root,'h3','Review an external run')
    const input=el(el(root,'label','Import deep-result.json'),'input')
    input.type='file';input.accept='.json'
    const output=el(root,'div')
    const examples=toolbar(root)
    for(const [i,title] of ['View MNIST run','View Emotion run'].entries()){
      action(examples,title,async()=>{
        try{
          const reports=await (await fetch('/demo/assets/deep_examples.json')).json()
          showResult(reports[i],true)
        }catch(e){output.textContent=e.message}
      })
    }
    input.onchange=async()=>{
      output.replaceChildren()
      try{
        const file=input.files[0]
        if(!file||file.size>1000000)throw Error('Choose a report under 1 MB.')
        showResult(JSON.parse(await file.text()),false)
      }catch(e){el(output,'p',e.message,'error')}
    }
    function showResult(r,archived){
        output.replaceChildren()
        const accuracy=checkReport(r),c=r.config
        if(archived)el(output,'strong','Archived template benchmark · no new training launched')
        const pct=n=>(n*100).toFixed(2)+'%'
        const matches=Object.entries(fields).every(([k,f])=>String(c[k]??'')===f.value)
        el(output,'h3',pct(accuracy)+' test accuracy · '+c.size)
        el(output,'p',c.dataset+' · '+c.framework+' '+r.runtime.version+' · '+c.architecture+' · '+r.runtime.device+' · '+r.data.splits.test.used+' test examples')
        if(c.reference!==null)el(output,'p','Job reference '+pct(c.reference)+' · difference '+((accuracy-c.reference)*100).toFixed(2)+' percentage points')
        el(output,'p',(matches?'Settings match the form.':'Settings differ from the current form.')+' Imported evidence. The confusion matrix agrees with the score. Verify the external run and paper protocol independently.','note')
        el(output,'pre',r.history.map((m,i)=>'Epoch '+(i+1)+' · training '+pct(m.accuracy)+' · loss '+m.loss.toFixed(4)).join('\n')+'\n\nTest confusion matrix\n'+r.confusion.map(row=>row.join('\t')).join('\n'))
        el(output,'p','Hugging Face revision · '+r.data.revision)
        const summary=el(output,'details')
        el(summary,'summary','Job configuration and data fingerprints')
        el(summary,'pre',JSON.stringify({config:c,data:r.data},null,2))
        if(archived)action(toolbar(output),'Save benchmark report',()=>saveJSON('benchmark-result.json',r))
        output.scrollIntoView({block:'nearest'})
    }
  }
  return {open,infer,validate,checkReport,packageCode,notebook}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=deep15
