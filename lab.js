// Phase 13. No part of a document is evaluated as a program.
function inferStudy(text){
  const s=text.replace(/\s+/g,' ')
  const candidates=(rules)=>Object.entries(rules).filter(([,rx])=>rx.test(s)).map(([key])=>key)
  const models=candidates({
    'Random forest':/\brandom[\s_-]*forest(?:s|classifier|regressor)?\b/i,
    'Extra trees':/\bextra[ -]?trees|extremely randomized trees/i,
    'Gradient boosting':/\bgradient[ -]?boosting(?:classifier|regressor)?\b/i,
    'Decision tree':/\bdecision[ -]?tree(?:s|classifier|regressor)?\b/i,
    'Linear SVM':/linear (?:svm|support vector machine)|linearsvc/i,
    'SVM':/\b(?:svm|svc|svr|support vector (?:machine|classifier|regression))s?\b/i,
    'KNN':/\b(?:knn|[0-9]+[ -]?nn|k[ -]?nearest neighbou?rs?)\b/i,
    'Gaussian NB':/gaussiannb|gaussian na[iï]ve bayes/i,
    'Multinomial NB':/multinomialnb|multinomial na[iï]ve bayes/i,
    'Logistic regression':/logistic[ -]?regression/i,
    'Linear regression':/linear[ -]?regression|ordinary least squares|\bOLS\b/i,
    'Ridge':/\bridge(?: regression)?\b/i,'Lasso':/\blasso\b/i,'Elastic net':/\belastic[ -]?net\b/i,
    'K-means':/\bk[ -]?means\b/i
  })
  if(models.includes('Linear SVM')&&models.includes('SVM'))models.splice(models.indexOf('SVM'),1)
  const metrics=candidates({
    'Balanced accuracy':/balanced accuracy/i,'Accuracy':/\baccuracy\b/i,'Macro F1':/macro[ -]?(?:averaged )?f1/i,
    'Weighted F1':/weighted[ -]?f1/i,'ROC AUC':/\b(?:roc[ -]?auc|auroc|auc)\b/i,
    'RMSE':/\brmse\b|root mean square[d]? error/i,'MAE':/\bmae\b|mean absolute error/i,
    'MSE':/\bmse\b|mean squared error/i,'R2':/\br(?:\^?2|²)|coefficient of determination/i,
    'Silhouette':/silhouette/i,'Adjusted Rand':/adjusted rand|\bari\b/i
  })
  if(/balanced accuracy/i.test(s)&&!/\baccuracy\b/i.test(s.replace(/balanced accuracy/ig,'')))metrics.splice(metrics.indexOf('Accuracy'),1)
  if(metrics.includes('RMSE')&&!/\bmse\b|mean squared error/i.test(s.replace(/root mean squared error/ig,''))&&metrics.includes('MSE'))metrics.splice(metrics.indexOf('MSE'),1)
  const tasks=candidates({
    classification:/classificatio[n]|classifier|accuracy|macro[ -]?f1|weighted[ -]?f1|logistic regression|na[iï]ve bayes|auc\b/i,
    regression:/\b(?:rmse|mse|mae|svr|regressor|lasso|ridge)\b|(?<!logistic[ -])\bregression\b|mean squared error|elastic net/i,
    clustering:/k[ -]?means|silhouette|clustering/i
  })
  const folds=s.match(/\b(\d+)[ -]?fold/i)?.[1]
  const ratios=[...s.matchAll(/\b(\d{1,2})\s*%?\s*[:/–-]\s*(\d{1,2})\b/gi)].filter(m=>+m[1]+ +m[2]===100)
  const ratio=ratios[0]
  const fraction=s.match(/test_size\s*=\s*0?\.(\d+)/i)
  const testPercent=fraction?100*Number('0.'+fraction[1]):ratio&&+ratio[1]+ +ratio[2]===100?+ratio[2]:Number(s.match(/(\d+)\s*%\s+(?:of (?:the )?data )?(?:for )?(?:testing|test set|test)\b/i)?.[1])||null
  const split=/predefined|provided (?:train|test)|official split/i.test(s)?'Predefined':
    /time[ -]?series split|rolling (?:window|origin)|forward chaining/i.test(s)?'Forward folds':
    /chronolog|temporal split/i.test(s)?'Chronological':
    /groupkfold|group(?:ed)? cross-validation/i.test(s)?'Group folds':
    /group shuffle split|group holdout/i.test(s)?'Group holdout':
    /leave[ -]one[ -]out|loocv/i.test(s)?'Leave one out':folds||/cross[ -]?validation/i.test(s)?'Cross-validation':testPercent?'Holdout':''
  const params={},conflicts=[]
  if(new Set(ratios.map(m=>m[2])).size>1)conflicts.push('split ratio')
  if(new Set([...s.matchAll(/(?:target|label|outcome|dependent variable)(?: column| variable)?\s*(?:is|was|=|:|named)\s*["']?([\w-]+)/gi)].map(m=>m[1].toLowerCase())).size>1)conflicts.push('target')
  if(/(?:no|without|not)\s+(?:shuffl|stratif|standardiz|standardis)/i.test(s))conflicts.push('negated preprocessing or split')
  if(/\b(xgboost|lightgbm|catboost|neural networks?|transformers?|bert|cnn|lstm|resnet\d*)\b/i.test(s))conflicts.push('unsupported model mentioned')
  if(new Set([...s.matchAll(/\b(\d+)[ -]?fold/gi)].map(m=>m[1])).size>1)conflicts.push('fold count')
  if(folds&&testPercent)conflicts.push('holdout and folds')
  for(const [key,re] of Object.entries({
    n_estimators:/(?:n_estimators\s*[=:]?\s*|(?:forest of |using |with )?)(\d+)\s*(?:trees|estimators)\b|n_estimators\s*[=:]\s*(\d+)/gi,
    n_neighbors:/(?:n_neighbors\s*=\s*)(\d+)|\b(\d+)[ -]?nn\b/gi,
    max_depth:/(?:max[_ ]depth|maximum depth)\s*(?:of|=|:)?\s*(\d+)/gi,
    alpha:/\b(?:alpha|α)\s*[=:]\s*([\d.e+-]+)/gi,C:/\bC\s*=\s*([\d.e+-]+)/g,
    n_clusters:/n_clusters\s*=\s*(\d+)|(\d+) clusters\b/gi,
    learning_rate:/learning[_ ]rate\s*(?:of|=|:)?\s*([\d.e+-]+)/gi
  })){
    const vs=[...new Set([...s.matchAll(re)].map(m=>Number((m[1]??m[2]).replace(/\.$/,''))).filter(Number.isFinite))]
    if(vs.length===1)params[key]=vs[0]
    if(vs.length>1)conflicts.push(key)
  }
  const k=s.match(/\bk\s*=\s*(\d+)/i)?.[1]
  if(k&&models.length===1&&['KNN','K-means'].includes(models[0]))params[models[0]==='KNN'?'n_neighbors':'n_clusters']=Number(k)
  const kernel=s.match(/\b(linear|rbf|poly|sigmoid) kernel/i)?.[1]
  if(kernel&&models.includes('SVM'))params.kernel=kernel.toLowerCase()
  const metric=metrics.length===1?metrics[0]:''
  const pattern=metric==='R2'?'R(?:\\^?2|²)':metric.replace(' ','[ -]?')
  const values=metric?[...s.matchAll(new RegExp('(?:\\b'+pattern+'(?: score)?\\s*(?:was|of|is|=|:)?\\s*)(-?\\d*\\.?\\d+)\\s*(%)?','gi'))]:[]
  const refs=[...new Set(values.map(m=>Number(m[1])/(m[2]?100:1)))]
  if(refs.length>1)conflicts.push('reported score')
  const urls=[...new Set((s.match(/https?:\/\/[^\s<>"'`]+/g)||[]).map(x=>x.replace(/[.,;)\]]+$/,'')))].slice(0,12)
  const seeds=[...new Set([...s.matchAll(/\b(?:random_state|seed)\s*(?:of|=|:)?\s*(\d+)/gi)].map(m=>Number(m[1])))]
  if(seeds.length>1)conflicts.push('seed')
  const scale=/standardscaler|standardized|standardised|z-score/i.test(s)?'Standardized':/min[ -]?max/i.test(s)?'Min-max':/raw features|unscaled|without scaling/i.test(s)?'Raw':''
  const target=s.match(/(?:target|label|outcome|dependent variable)(?: column| variable)?\s*(?:is|was|=|:|named)\s*["']?([\w-]+)/i)?.[1]
  const evidence=s.split(/(?<=[.!?])\s+/).filter(t=>/train|fold|dataset|split|seed|accuracy|score|loss|regression|classifier|target|cluster|rmse|auc/i.test(t)).slice(0,10).map(t=>t.slice(0,420))
  return {tasks,models,metrics,params,split,folds:folds?+folds:null,testPercent,target,scale,
    seed:seeds.length===1?seeds[0]:null,reference:refs.length===1?refs[0]:null,
    stratify:/\bstratified/i.test(s)&&!/(?:no|without|not)\s+stratif/i.test(s),shuffle:/\bshuffl/i.test(s)&&!/(?:no|without|not)\s+shuffl/i.test(s),urls,evidence,conflicts}
}

const lab13=(()=>{
  let sources=[],controller
  let worker,active,sourcePaper,dataset,description,plan,recipe,output,epoch=0
  const css=addEl(document.head,'style')
  css.textContent='#study13 [hidden]{display:none!important}dialog:has(#study13){width:min(850px,96vw)}#study13 .demoActions{margin:15px 0}#study13 .source{margin:12px 0}#study13 label{display:block;margin:10px 0}#study13 .fields{gap:4px 16px}#study13 p{margin:10px 0}#study13 input[type=checkbox]{display:inline-block;width:auto;height:auto;margin:0 8px 0 0}#study13 input[type=file]{height:auto;padding:10px}#study13 .columns{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));max-height:195px;overflow:auto;background:#f7f8fd;padding:8px 14px;border-radius:10px}#study13 .columns label{margin:4px 0;overflow-wrap:anywhere}#study13 .pill{display:inline-block;margin-right:6px}#study13 .warn{color:#994810}#study13 details{margin:12px 0}#study13 summary{cursor:pointer;font-weight:600;color:#5142c3}#study13 .metric13{font-size:26px;font-weight:700;letter-spacing:-1px}#study13 .out13{display:flex;flex-wrap:wrap;gap:20px;padding:16px;background:#efefff;border-radius:12px}#study13 .out13 small{display:block}#study13 a{color:#5142c3;word-break:break-all}#study13 button:disabled{opacity:.55}'
  const el=addEl, button=action
  const base='/demo/assets/'
  function stop(){
    controller?.abort();controller=null
    epoch++;worker?.terminate();worker=null
    if(active)active.reject(Error('Canceled.'))
    active=null
  }
  function call(input,status){
    if(active)throw Error('An experiment is running. Wait or cancel the current run.')
    if(!worker)worker=new Worker(base+'lab-worker.js')
    return new Promise((resolve,reject)=>{
      active={resolve,reject}
      const timer=setTimeout(()=>{reject(Error('Runtime exceeded three minutes. Try less data or a smaller model.'));stop()},180000)
      const done=()=>{clearTimeout(timer);active=null}
      active.reject=err=>{clearTimeout(timer);reject(err)}
      worker.onmessage=({data})=>{
        if(data.stage){status.textContent=data.stage;return}
        done()
        if(data.error)reject(Error(data.error));else resolve(data.result)
      }
      worker.onerror=()=>{done();stop();reject(Error('Browser worker stopped. Try a smaller file or a current desktop browser.'))}
      worker.postMessage(input,input.file?[input.file]:[])
    })
  }
  const newPanel=title=>{
    const root=panel(title);root.id='study13'
    el(root,'small','PHASE 14   /   DATASET DISCOVERY','accent')
    return root
  }
  function field(root,label,value,type='text'){
    const input=el(el(root,'label',label),'input')
    input.type=type;input.value=value??''
    return input
  }
  function check(root,label,value){
    const parent=el(root,'label'),input=el(parent,'input')
    input.type='checkbox';input.checked=!!value;parent.append(label)
    return input
  }
  function choose(root,label,values,v){
    const s=pick(root,label,values)
    if(values.includes(v))s.value=v
    return s
  }
  const only=arr=>arr.length===1?arr[0]:''
  const error=(out,e)=>{out.className='warn';out.textContent=e.message}
  const short=n=>Number(n.toPrecision(6)).toString()
  function reset(){
    sources=[]
    stop();sourcePaper=dataset=description=plan=recipe=output=null
  }
  function fromPaper(doc,section,download){
    reset()
    sourcePaper=doc?.name||'Manual configuration'
    plan=inferStudy(section?.text||doc?.all||'')
    sources=discovery14.detect(doc?.all||'')
    open(download)
  }
  function open(download){
    if(!plan){fromPaper(paper);return}
    if(active){
      const root=newPanel('Experiment in progress')
      el(root,'p','Your worker is still running in this tab. Reopen the data lab to view results.')
      button(toolbar(root),'Cancel',()=>{reset();open()})
      return
    }
    if(output){results();return}
    if(description&&worker){configure();return}
    const root=newPanel('Find a dataset')
    el(root,'h3',sourcePaper)
    const tags=el(root,'div')
    for(const v of [...plan.tasks,...plan.models,plan.split,...plan.metrics].filter(Boolean))el(tags,'span',v,'pill')
    if(!plan.models.length)el(root,'p','No supported model was identified. Review the method before selecting an implementation. A different model is an exploratory run.','warn')
    if(plan.conflicts.length||plan.models.length>1||plan.metrics.length>1)el(root,'p','Multiple settings found. Select the intended experiment or analyze a single passage.','warn')
    const evidence=el(root,'details')
    el(evidence,'summary','Paper evidence & linked artifacts')
    plan.evidence.forEach(t=>el(evidence,'p',t))
    for(const url of plan.urls){
      const a=el(el(evidence,'p'),'a',url)
      a.href=url;a.target='_blank';a.rel='noreferrer noopener'
    }
    if(!plan.urls.length)el(evidence,'p','No dataset or repository links detected. Supply the original data below.')
    button(toolbar(evidence),'Export study plan',()=>saveJSON('paper-plan.json',{sourcePaper,plan,status:'Not executed'}))
    el(root,'p','Files stay on your device. First run loads about 37 MB of Python libraries. UTF-8 · 12 MB · up to 50,000 rows.')
    const auto=check(root,'Run automatically on an unambiguous match using inferred features and library defaults',!!download)
    const box=el(root,'div','','source')
    el(box,'strong','Public dataset discovery')
    el(box,'p','Choose a citation or search by exact OpenML name, ID or GitHub URL. GitHub receives direct requests. OpenML lookups may pass through ReplicaAI if blocked by the browser. Check the source, license and version before use.')
    const choices=el(box,'div')
    const query=field(box,'OpenML name, ID or GitHub link','')
    query.placeholder='penguins, 42585 or https://github.com/…'
    const look=toolbar(box)
    button(look,'Find dataset',()=>resolve(discovery14.parse(query.value)))
    const matches=el(box,'div')
    const data=field(root,'Or choose a local dataset','','file')
    data.accept='.csv,.tsv,.json,.jsonl,.ndjson,.txt,.arff'
    const format=choose(root,'Format',['Auto','CSV','TSV','Semicolon','JSON','JSONL','ARFF'],'Auto')
    const status=el(root,'p')
    status.role='status'
    const row=toolbar(root)
    button(row,'Choose a paper',()=>paperInput(),'link')
    button(row,'Try regression example',async()=>{
      fromExample()
    })
    const cancel=button(row,'Cancel loading',()=>{stop();open()})
    cancel.hidden=true
    function busy(value){
      data.disabled=format.disabled=auto.disabled=value;cancel.hidden=!value
      root.querySelectorAll('button').forEach(b=>{if(b!==cancel)b.disabled=value})
    }
    function list(parent,items){
      parent.replaceChildren()
      for(const ref of items){
        const row=toolbar(parent)
        const b=button(row,['id','file'].includes(ref.type)?'Download':'Search',()=>resolve(ref),'primary')
        b.setAttribute('aria-label',b.textContent+' '+ref.label)
        el(row,'span',ref.label).style.overflowWrap='anywhere'
      }
    }
    async function resolve(ref){
      if(!ref)return error(status,Error('Enter an exact OpenML name, a numeric dataset ID or a supported public GitHub URL without query parameters.'))
      const token=epoch,op=new AbortController()
      controller=op
      const timer=setTimeout(()=>op.abort(),30000)
      busy(true);status.className='note';status.textContent='Looking up '+ref.label+'…'
      try{
        if(['repo','name'].includes(ref.type)){
          matches.replaceChildren()
          const items=await discovery14.search(ref,op.signal)
          if(token!==epoch)return
          if(auto.checked&&items.length===1&&items[0].unique){
            clearTimeout(timer)
            await resolve(items[0])
            return
          }
          el(matches,'p',items.length?'Select the matching version or data file. Results are limited to 25 OpenML records or 50 GitHub files.':'No supported public files found. Try a different name or link.')
          list(matches,items);status.textContent=''
        }else{
          status.textContent='Downloading '+ref.label+'…'
          const {file,src}=await discovery14.download(ref,op.signal)
          if(token!==epoch)return
          clearTimeout(timer)
          await inspect(file,src.format,src)
        }
      }catch(e){
        if(token===epoch)error(status,Error((op.signal.aborted?'Download timed out.':e.message)+' Try another source or a local file.'))
      }finally{
        clearTimeout(timer)
        if(token===epoch){controller=null;busy(false)}
      }
    }
    list(choices,sources)
    if(['id','file','name'].includes(download?.type))resolve(download)
    async function inspect(file,fmt,src){
      if(file.size>12582912)return error(status,Error('File exceeds 12 MB.'))
      const token=epoch
      busy(true)
      status.textContent='Reading data locally…'
      try{
        const bytes=await file.arrayBuffer()
        if(token!==epoch)return
        const meta=await call({file:bytes,inspect:true,config:{format:fmt}},status)
        description=meta;dataset={name:file.name,format:fmt,src,file:src||sourcePaper==='Synthetic linear regression tutorial'?file:null}
        if(root.isConnected&&modal.open)configure(auto.checked)
      }catch(e){error(status,e)}
      finally{busy(false);data.value=''}
    }
    data.onchange=()=>{
      const file=data.files[0]
      if(!file)return
      const ext=file.name.toLowerCase().split('.').pop()
      const fmt=format.value==='Auto'?({arff:'arff',tsv:'tsv',json:'json',jsonl:'jsonl',ndjson:'jsonl'}[ext]||'csv'):format.value.toLowerCase()
      inspect(file,fmt)
    }
    function fromExample(){
      if(active)return
      plan=inferStudy('Linear regression on raw features. Target column: yield. Chronological 80/20 split, seed 42. RMSE was 0.')
      sourcePaper='Synthetic linear regression tutorial'
      const csv='x,yield\n'+Array.from({length:50},(_,i)=>i+','+(3*i+2)).join('\n')
      const file=new File([csv],'linear-example.csv',{type:'text/csv'})
      el(root,'p','Tutorial · y = 3x + 2. Last 20% reserved for testing.')
      inspect(file,'csv')
    }
  }
  function attribution(root){
    const src=dataset.src
    if(!src)return
    const box=el(root,'div','','note')
    el(box,'strong',src.label)
    el(box,'p','License · '+(src.license||'Check repository terms')+' · '+src.bytes.toLocaleString()+' bytes · '+src.retrieved.slice(0,10))
    const a=el(box,'a','View source')
    a.href=src.type==='id'?'https://www.openml.org/d/'+src.id:src.url
    a.target='_blank';a.rel='noreferrer noopener'
    button(toolbar(box),'Save dataset',()=>saveCode(dataset.name,dataset.file))
  }
  function configure(auto=false){
    const root=newPanel('Review & run')
    const d=description,p=plan,names=d.columns.map(c=>c.name)
    el(root,'h3',dataset.name+' · '+d.rows.toLocaleString()+' rows · '+names.length+' columns')
    attribution(root)
    const notes=el(root,'details')
    el(notes,'summary','Detected settings and assumptions')
    el(notes,'p',sourcePaper)
    el(notes,'p','Model candidates · '+(p.models.join(', ')||'None')+' / metric candidates · '+(p.metrics.join(', ')||'None'))
    el(notes,'p','Estimator settings use scikit-learn defaults unless overridden below. Numbers use median imputation, categories use one-hot encoding and selected text uses TF-IDF. Transformations fit on training rows only. Check data order and split identifiers.')
    p.evidence.forEach(t=>el(notes,'p',t))
    const inferredTask=only(p.tasks)||only(Object.keys(d.models).filter(k=>d.models[k].includes(only(p.models))))
    const fields=el(root,'div','','fields')
    const task=choose(fields,'Task',['',...Object.keys(d.models)],inferredTask)
    const model=choose(fields,'Estimator',[]),metric=choose(fields,'Evaluation metric',[])
    const findColumn=w=>names.find(x=>x.toLowerCase()===String(w||'').toLowerCase())
    const probable=findColumn(p.target)||findColumn(dataset.src?.target)||only(names.filter(x=>/^(target|label|outcome|class|response|y)$/i.test(x)))
    const target=choose(fields,'Target column',['',...names],probable)
    const reference=field(fields,'Paper score · use 0.95 for 95%',p.reference,'number')
    reference.step='any'
    const scale=choose(fields,'Numeric scaling',['Raw','Standardized','Min-max'],p.scale)
    const split=choose(fields,'Evaluation protocol',['','Holdout','Cross-validation','Chronological','Forward folds','Predefined','Group folds','Group holdout','Leave one out'],p.split)
    const seed=field(fields,'Random seed',p.seed??42,'number')
    const folds=field(fields,'Number of folds',p.folds??5,'number')
    const test=field(fields,'Test share (%)',p.testPercent??20,'number')
    const group=choose(fields,'Split or group column',['',...names],findColumn('split')||findColumn('group'))
    const avg=choose(fields,'Aggregate score',['Pooled predictions','Fold mean'])
    const stratify=check(fields,'Stratify by class',p.stratify)
    const shuffle=check(fields,'Shuffle before folding',p.shuffle)
    const text=choose(fields,'Text column · optional',['',...names],only(names.filter(x=>/^(text|review|document|sentence)$/i.test(x))))
    const params=field(root,'Estimator parameters · JSON',JSON.stringify(p.params))
    const tip=el(root,'details')
    el(tip,'summary','Parameter examples')
    el(tip,'p','Random forest {"n_estimators":100,"max_depth":6} · SVM {"C":1,"kernel":"rbf"} · Ridge {"alpha":0.5} · K-means {"n_clusters":3} · KNN {"n_neighbors":5}. Use {} for library defaults.')
    const alert=el(root,'p','','warn')
    const inputBox=el(root,'details')
    el(inputBox,'summary','Review features and categorical columns')
    el(inputBox,'p','Deselect IDs, post-outcome fields and other leakage. Check “category” to encode a numeric identifier as a category.')
    const featureGrid=el(inputBox,'div','','columns')
    const mapping=d.columns.map(col=>{
      const div=el(featureGrid,'div')
      const feature=check(div,col.name,!/^(id|index|row_id|unnamed: 0)$/i.test(col.name))
      el(div,'small',col.unique+' unique · '+col.missing+' missing')
      const category=col.numeric?check(div,'Category',false):null
      return {name:col.name,feature,category}
    })
    const sc=el(root,'p')
    function setTask(){
      for(const [control,items,detected] of [[model,d.models[task.value],only(p.models)],[metric,d.metrics[task.value],only(p.metrics)]]){
        control.replaceChildren(new Option('Choose…',''))
        for(const item of items||[])control.add(new Option(item,item))
        control.value=items?.includes(detected)?detected:''
      }
      update()
    }
    function update(){
      const clustering=task.value==='clustering', cv=['Cross-validation','Group folds','Forward folds'].includes(split.value)
      const visible=(input,show)=>{input.parentElement.hidden=!show;input.disabled=!show}
      visible(split,!clustering);visible(folds,!clustering&&cv);visible(avg,!clustering&&cv)
      visible(test,!clustering&&['Holdout','Chronological','Group holdout'].includes(split.value))
      visible(group,!clustering&&['Group folds','Group holdout','Predefined'].includes(split.value))
      visible(stratify,task.value==='classification'&&['Holdout','Cross-validation'].includes(split.value))
      visible(shuffle,!clustering&&split.value==='Cross-validation')
      for(const {name,feature,category} of mapping){
        feature.disabled=name===target.value||(!group.disabled&&name===group.value)
        if(category)category.disabled=feature.disabled||!feature.checked||name===text.value
      }
      const defaults=[]
      if(!p.scale)defaults.push('scaling')
      if(p.seed==null)defaults.push('seed')
      if(!folds.disabled&&!p.folds)defaults.push('folds')
      if(!test.disabled&&!p.testPercent)defaults.push('test share')
      if(!p.target)defaults.push('target selection')
      if(!stratify.disabled&&!p.stratify)defaults.push('stratification')
      if(!shuffle.disabled&&!p.shuffle)defaults.push('shuffle')
      alert.textContent=(defaults.length?'Check assumptions · '+defaults.join(', ')+'. ':'')+
        (p.conflicts.length?'Conflicting values · '+p.conflicts.join(', ')+'. ':'')+
        (clustering?'Clustering fits all rows. Silhouette samples at most 3,000 rows.':'Chronological and forward splits use the current row order.')
    }
    task.onchange=setTask
    for(const node of [split,target,group,text,featureGrid,metric])node.onchange=update
    setTask()
    if(recipe){
      task.value=recipe.task;setTask()
      for(const [node,key] of [[model,'model'],[metric,'metric'],[target,'target'],[reference,'reference'],[scale,'scale'],[split,'split'],[seed,'seed'],[folds,'folds'],[test,'testPercent'],[group,'splitColumn'],[text,'textColumn'],[avg,'average']])node.value=recipe[key]??''
      params.value=JSON.stringify(recipe.params);shuffle.checked=recipe.shuffle;stratify.checked=recipe.stratify
      mapping.forEach(({name,feature,category})=>{feature.checked=recipe.features.includes(name);if(category)category.checked=recipe.categorical.includes(name)})
      update()
    }
    function config(){
      if(!model.value||!metric.value||(!split.disabled&&!split.value))throw Error('Select a supported task, estimator, metric and protocol. Do not substitute a different method for an unsupported paper.')
      if(!group.disabled&&!group.value)throw Error('Choose the group or split indicator.')
      if(!target.value&&metric.value!=='Silhouette')throw Error('Select the paper’s outcome column.')
      const selected=mapping.filter(m=>m.feature.checked&&!m.feature.disabled)
      if(!selected.length)throw Error('Select at least one feature.')
      if(text.value&&!selected.some(m=>m.name===text.value))throw Error('Text column must be an included feature, separate from the outcome.')
      const args=JSON.parse(params.value||'{}')
      if(!args||typeof args!=='object'||Array.isArray(args))throw Error('Use a JSON object for the parameters.')
      if(!reference.validity.valid)throw Error('Check the reference score.')
      return {format:dataset.format,sha256:d.sha256,task:task.value,model:model.value,metric:metric.value,target:target.value,
        scale:scale.value,split:split.disabled?'All rows':split.value,seed:+seed.value,folds:+folds.value,testPercent:+test.value,
        splitColumn:group.disabled?'':group.value,textColumn:text.value,features:selected.map(m=>m.name),
        categorical:selected.filter(m=>m.category?.checked&&!m.category.disabled).map(m=>m.name),
        reference:reference.value===''?null:+reference.value,params:args,stratify:!stratify.disabled&&stratify.checked,
        shuffle:!shuffle.disabled&&shuffle.checked,average:avg.disabled?'Pooled predictions':avg.value}
    }
    const status=el(root,'p');status.role='status'
    const row=toolbar(root)
    const run=button(row,'Run experiment',async()=>{
      try{
        recipe=config()
        const attempt=JSON.stringify(recipe)
        status.className='note';status.textContent='Fitting the model and scoring locally…'
        run.disabled=true;cancel.hidden=false
        root.querySelectorAll('input,select').forEach(i=>i.disabled=true)
        output=await call({config:recipe},status)
        if(attempt!==JSON.stringify(recipe))throw Error('Configuration changed.')
        if(root.isConnected&&modal.open)results()
      }catch(e){
        if(run.disabled&&worker&&root.isConnected&&modal.open){configure();error($('study13').querySelector('[role=status]'),e)}
        else error(status,e)
      }finally{run.disabled=false;cancel.hidden=true}
    },'primary')
    button(row,'Change dataset',()=>{stop();dataset=description=recipe=output=null;open()},'link')
    const cancel=button(row,'Cancel run',()=>{stop();dataset=description=recipe=output=null;open()})
    cancel.hidden=true
    sc.textContent='Scores depend on your mapping. Agreement alone cannot establish an exact reproduction.'
    if(auto){
      const ready=only(p.tasks)&&model.value&&metric.value&&p.scale&&p.seed!=null&&!p.conflicts.length&&
        names.filter(n=>/^(target|label|outcome|class|response|y)$/i.test(n)&&n!==target.value).length===0&&
        findColumn(p.target)&&(!dataset.src?.target||findColumn(dataset.src.target)===target.value)&&!text.value&&group.disabled&&
        (['Holdout','Chronological'].includes(p.split)&&p.testPercent||p.split==='Cross-validation'&&p.folds||p.split==='Leave one out')&&
        !names.some(n=>/^(split|group|fold|partition|patient_id|subject_id)$/i.test(n))
      if(ready)run.click()
      else error(status,Error('Automatic run paused. Review the method, seed, scaling, protocol and column mapping.'))
    }
  }
  function results(){
    const root=newPanel('Experiment report')
    const r=output,c=recipe
    el(root,'h3',c.model+' · '+c.metric)
    el(root,'p',sourcePaper+' · '+dataset.name)
    attribution(root)
    const box=el(root,'div','','out13')
    for(const [k,v] of [['Measured',short(r.score)],['Reference',c.reference==null?'—':short(c.reference)],['Difference',r.gap==null?'—':short(r.gap)],['Scored rows',r.tested+' / '+r.rows]]){
      const col=el(box,'div');el(col,'small',k);el(col,'div',v,'metric13')
    }
    el(root,'p',c.task+' · '+c.split+' · '+c.features.length+' features · '+c.scale+' · seed '+c.seed)
    const mismatch=dataset.src?.query||!plan.models.includes(c.model)||!plan.metrics.includes(c.metric)||!plan.tasks.includes(c.task)||
      plan.models.length!==1||plan.tasks.length!==1||plan.metrics.length!==1||
      (plan.target||'').toLowerCase()!==c.target.toLowerCase()||(plan.folds&&plan.folds!==c.folds)||
      (plan.testPercent&&plan.testPercent!==c.testPercent)||plan.stratify!==c.stratify||
      (c.task!=='clustering'&&plan.split!==c.split)||plan.reference!==c.reference||plan.conflicts.length||
      (plan.seed!=null&&plan.seed!==c.seed)||(plan.scale&&plan.scale!==c.scale)||Object.keys(plan.params).some(k=>plan.params[k]!==c.params[k])
    el(root,'p',mismatch||c.reference==null?'Exploratory run. The paper details were incomplete, ambiguous or changed.':'Candidate replay. Verify the dataset version, preprocessing, hyperparameters and split assignments against the paper.','note')
    if(r.foldScores.length>1)el(root,'p',c.average+' · fold scores '+r.foldScores.map(short).join(' / '))
    if(r.positiveClass)el(root,'p','Positive label for ROC AUC · '+r.positiveClass)
    if(r.confusion&&r.labels.length<=12){
      const details=el(root,'details');el(details,'summary','Confusion matrix · true rows, predicted columns')
      el(details,'pre',r.labels.join(' | ')+'\n'+r.confusion.map(a=>a.join('\t')).join('\n'))
    }
    for(const warn of r.warnings)el(root,'p',warn,'warn')
    const details=el(root,'details')
    el(details,'summary','Data fingerprint & replay instructions')
    el(details,'p','SHA-256 · '+r.sha256)
    el(details,'p','Save both files beside your dataset. Install the dependencies listed in replay.py and run python replay.py study.json data.csv using your filename in place of data.csv. The script checks the file fingerprint before training.')
    el(details,'p','The report contains paper excerpts, links, predictions, class labels, column names and row indices. Review before sharing.')
    const row=toolbar(root)
    if(dataset.file&&!dataset.src)button(row,'Download example CSV',()=>{
      const a=document.createElement('a');a.href=URL.createObjectURL(dataset.file);a.download=dataset.name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),10000)
    })
    button(row,'Download study JSON',()=>saveJSON('study.json',{sourcePaper,dataset:dataset.name,source:dataset.src,config:c,result:r,detected:plan}),'primary')
    const link=el(row,'a','Download replay.py');link.href=base+'replay.py';link.download='replay.py'
    button(row,'Edit & rerun',()=>{output=null;configure()})
    button(row,'Clear data',()=>{reset();modal.close()},'link')
  }
  button(hero,'Use your dataset',()=>open())
  return {open,fromPaper,reset}
})()
