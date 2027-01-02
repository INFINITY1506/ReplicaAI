// Phase 38. The input, baseline and selected output class define the explanation.
const xai38=(()=>{
  const node=typeof module!=='undefined'&&module.exports
  const cnn=node?require('./xai_cnn.js'):xaiCNN38,math=node?require('./xai_math.js'):xaiMath38
  const methods=['SHAP','LIME','Grad-CAM','Integrated Gradients'],seeds=[42,5042,10042]
  const choices={dataset:['MNIST','Fashion-MNIST'],method:['Compare all',...methods],baseline:['Black','Mean'],
    epochs:[3,6,12],steps:[16,32,64,128,256]}
  const base={dataset:'MNIST',method:'Compare all',baseline:'Black',epochs:6,steps:64,seed:42}
  const names=c=>c.method==='Compare all'?methods:[c.method]
  const sum=xs=>xs.reduce((a,b)=>a+b,0),pct=x=>(x*100).toFixed(1)+'%',signed=x=>(x>0?'+':'')+x.toFixed(2)
  const assert=(ok,msg='Invalid explanation report')=>{if(!ok)throw Error(msg)}
  const classes=ds=>ds==='MNIST'?Array.from({length:10},(_,i)=>String(i)):
    ['T-shirt','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot']
  const argmax=a=>a.indexOf(Math.max(...a))
  const probability=(a,i)=>1/sum(a.map(v=>Math.exp(v-a[i])))
  const ranking=values=>values.map((_,i)=>i).sort((a,b)=>values[b]-values[a]||a-b)
  function validate(c){
    assert(c&&Object.keys(c).length===6,'Invalid explanation job')
    for(const [k,allowed] of Object.entries(choices))assert(allowed.includes(c[k]),'Choose '+k+' from '+allowed.join(', '))
    assert(Number.isInteger(c.seed)&&c.seed>=0&&c.seed<2147483648,'Choose a nonnegative 31-bit seed')
    return c
  }
  function infer(text){
    const t=text.replace(/[‐‑–—]/g,'-').replace(/\s+/g,' ').replace(/\bfashion[-_ ]?mnist\b/gi,'Fashion-MNIST')
    const c={...base},issues=[],defaults=[]
    const topic=/\b(?:explainable (?:ai|artificial intelligence)|xai|feature attribution|model interpretability|prediction explanations?|saliency maps?)\b/i.test(t)
    const flags=[/\b(?:SHAP|shapley (?:values|additive explanations))\b/i,
      /\b(?:LIME|local interpretable model[- ]agnostic explanations?)\b/,
      /\b(?:grad[- ]?cam|gradient[- ]weighted class activation mapping)\b/i,/\bintegrated[- ]gradients?\b/i]
    const selected=methods.filter((_,i)=>flags[i].test(t))
    if(!selected.includes('LIME')&&/\b(?:local interpretable model[- ]agnostic explanations?|lime)\b/i.test(t)
      &&(topic||selected.length||/\b(?:mnist|explain|explanation|interpretability|classifier)\b/i.test(t)))selected.push('LIME')
    const detected=topic||selected.length>0
    if(selected.length===1&&!/\bcompare all\b/i.test(t))c.method=selected[0]
    else if(selected.length<4)defaults.push('Compare all four methods')
    if(t.includes('Fashion-MNIST'))c.dataset='Fashion-MNIST'
    const plain=/\bmnist\b/i.test(t.replaceAll('Fashion-MNIST',''))
    if(plain&&c.dataset==='Fashion-MNIST')issues.push('Choose one dataset')
    if(!plain&&c.dataset==='MNIST')defaults.push(c.dataset)
    if(/\b(?:cifar(?:[- ]?\d+)?|image[ -]?net|svhn|usps|optdigits|iris|wine|adult|tabular|chest x[- ]?ray|resnet\d*|vgg\d*|inception|bert|vit|xgboost|random forest|decision tree|logistic regression|transformer)\b/i.test(t))
      issues.push('Only the two-layer image CNN on MNIST or Fashion-MNIST is supported')
    if(/\b(?:kernel[ -]?shap|tree[ -]?shap|deep[ -]?shap|gradient[ -]?shap|smoothgrad|guided backprop|score[- ]?cam|slic|superpixels|lime tabular)\b|grad[- ]?cam\+\+/i.test(t))
      issues.push('Review the supported explanation variants and fixed nine-region grid')
    const mean=/\b(?:mean|average)(?: training)?(?: image)? (?:reference|baseline)|\b(?:reference|baseline)(?: image)?(?: of| is)?[ :=-]+(?:mean|average)\b/i.test(t)
    const black=/\b(?:black|zero)(?: image)? (?:reference|baseline)|\b(?:reference|baseline)(?: image)?(?: of| is)?[ :=-]+(?:black|zero)\b/i.test(t)
    if(mean)c.baseline='Mean'
    if(!mean&&!black)defaults.push('Black baseline')
    if(mean&&black||/\b(?:white|blurred|gray|grey|noise|random)(?: image)? (?:reference|baseline)\b/i.test(t))issues.push('Choose one black or mean image baseline')
    function number(k,patterns){
      const values=new Set(patterns.flatMap(re=>Array.from(t.matchAll(re),m=>Number(m[1]))))
      if(values.size>1)issues.push('Specify one '+k+' value')
      if(values.size)c[k]=[...values][0]
      else if(k!=='steps'||names(c).includes('Integrated Gradients'))defaults.push(k+' '+c[k])
    }
    number('steps',[/(-?\d{1,10}(?:\.\d{1,5})?) (?:integration |ig |interpolation )?steps?\b/ig,/\b(?:n_steps|integration steps?|steps?)\s*[:=]\s*(-?\d{1,10}(?:\.\d{1,5})?)/ig])
    number('epochs',[/(-?\d{1,10}(?:\.\d{1,5})?) (?:training )?epochs?\b/ig,/\bepochs?\s*[:=]\s*(-?\d{1,10}(?:\.\d{1,5})?)/ig])
    number('seed',[/\bseed\s*(?:of|:|=)?\s*(-?\d{1,10}(?:\.\d{1,5})?)/ig])
    if(/\b(?:learning rate|batch size|kernel width|ridge penalty|n_samples)\s*(?:of|:|=)?\s*[\d.]|\b\d+ (?:lime samples|perturbations|regions|segments)\b/i.test(t.replace(/\b(?:512 perturbations|9 regions|9 segments)\b/ig,'')))
      issues.push('Review the fixed CNN and masking settings')
    try{validate(c)}catch(e){issues.push(e.message)}
    return {detected,config:c,defaults,issues}
  }
  function plan(text,args=[]){
    assert(args.every(x=>['--xai','--run','--cpu'].includes(x)),'Use --xai, --run or --cpu')
    const info=infer(text)
    assert(info.detected,'Supply a supported explanation method')
    assert(!info.issues.length,info.issues.join('. '))
    return validate(info.config)
  }
  function bytes(s,n){
    assert(typeof s==='string'&&s.length===4*Math.ceil(n/3),'Invalid image or prediction size')
    const a=Uint8Array.from(atob(s),ch=>ch.charCodeAt(0))
    assert(a.length===n)
    return a
  }
  function check(r){
    const c=validate(r.config),all=names(c),net=cnn.decode(r.weights)
    const predictions=bytes(r.predictions,1000),ids=new Set()
    const finite=x=>Number.isFinite(x)&&Math.abs(x)<1e12
    const vector=(a,n)=>Array.isArray(a)&&a.length===n&&a.every(finite)
    const close=(a,b)=>Math.abs(a-b)<1e-6
    assert(r.schema===38&&Array.isArray(r.cases)&&r.cases.length===50)
    const mean=bytes(r.meanImage,324),baseline=bytes(r.baseline,324)
    assert(baseline.every((v,i)=>v===(c.baseline==='Black'?0:mean[i])),'Baseline mismatch')
    assert(predictions.every(v=>v<10)&&r.correct===predictions.reduce((a,v,i)=>a+(v===Math.floor(i/100)),0),'Incorrect test accuracy')
    const ref=cnn.predict(baseline,net)
    r.cases.forEach((item,i)=>{
      const scores=cnn.predict(bytes(item.image,324),net),target=argmax(scores)
      assert(Number.isInteger(item.id)&&item.id>=0&&item.id<10000&&!ids.has(item.id))
      ids.add(item.id)
      assert(vector(item.logits,10)&&scores.every((x,k)=>close(x,item.logits[k])),'Checkpoint mismatch')
      assert(item.truth===Math.floor(i/5)&&target===predictions[item.truth*100+i%5])
      assert(finite(item.reference)&&close(ref[target],item.reference)&&Object.keys(item.methods).length===all.length)
      const diff=scores[target]-item.reference
      const curve=a=>vector(a,10)&&close(a[0],0)&&close(a[9],diff)
      assert(curve(item.randomDrops))
      for(const name of all){
        const row=item.methods[name]
        assert(vector(row.values,9)&&curve(row.drops))
        if(name==='SHAP'||name==='Integrated Gradients'){
          assert(finite(row.residual)&&close(row.residual,sum(row.values)-diff),'Invalid completeness check')
          if(name==='SHAP')assert(close(row.residual,0))
        }
        if(name==='LIME')assert(finite(row.intercept)&&(row.r2===null||finite(row.r2)&&row.r2<=1))
        if(name==='Grad-CAM'||name==='Integrated Gradients'){
          const side=name==='Grad-CAM'?9:18,areas=Array(9).fill(0)
          assert(vector(row.map,side*side))
          row.map.forEach((x,j)=>{
            if(side===9)assert(x>=0)
            areas[Math.floor(j/side/(side/3))*3+Math.floor(j%side/(side/3))]+=x
          })
          assert(row.values.every((x,j)=>close(x,areas[j])),'Region totals mismatch')
        }
      }
    })
    return r
  }
  function runner(src,c){
    assert(src.includes('JOB = None'),'Missing explanation template')
    return src.replace('JOB = None',()=>'JOB = json.loads('+JSON.stringify(JSON.stringify(validate(c)))+')')
  }
  function notebook(src,c,deps){
    const cell=source=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{},cells:[
      {cell_type:'markdown',metadata:{},source:'## ReplicaAI · '+c.method+' · '+c.dataset+'\nUse Python 3.12 on CPU. Train a compact CNN, explain test predictions and compare deletion scores.'},
      cell('%pip install -q torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu\n%pip install -q '+deps.trim().split(/\s+/).map(x=>"'"+x+"'").join(' ')),
      cell('import pathlib, tempfile, subprocess, sys, shutil, json\nfolder=pathlib.Path(tempfile.mkdtemp(dir=".",prefix="replica38-")).resolve()\nscript=folder/"xai_runner.py"\nscript.write_text('+JSON.stringify(runner(src,c))+',encoding="utf8")\nsubprocess.run([sys.executable,str(script),"--output",str(folder/"results")],check=True)\nreport=json.loads((folder/"results"/"xai-result.json").read_bytes())\nprint("Accuracy",report["correct"]/1000,"Cases",len(report["cases"]))\nprint(shutil.make_archive(str(folder),"zip",folder))')
    ]}
  }
  const positions=['top left','top center','top right','middle left','center','middle right','bottom left','bottom center','bottom right']
  function paint(canvas,image,heat=null){
    const ctx=canvas.getContext('2d'),raw=ctx.createImageData(18,18)
    const side=heat?Math.sqrt(heat.length):0,peak=heat?Math.max(...heat.map(Math.abs)):0
    image.forEach((v,i)=>{
      const h=peak?heat[Math.floor(i/18*side/18)*side+Math.floor((i%18)*side/18)]/peak:0
      const color=h<0?[66,176,255]:[255,126,34]
      const mix=Math.sqrt(Math.abs(h))*.91
      for(let j=0;j<3;j++)raw.data[4*i+j]=Math.round((heat?v*.72:v)*(1-mix)+mix*color[j])
      raw.data[4*i+3]=255
    })
    ctx.putImageData(raw,0,0)
  }
  async function localPixels(file){
    assert(file.size<=6000000&&['image/jpeg','image/png','image/webp'].includes(file.type),'Choose a PNG, JPEG or WebP up to 6 MB')
    const bitmap=await createImageBitmap(file,{resizeWidth:18,resizeHeight:18,resizeQuality:'high'})
    const canvas=document.createElement('canvas')
    canvas.width=canvas.height=18
    const ctx=canvas.getContext('2d')
    ctx.fillRect(0,0,18,18)
    ctx.drawImage(bitmap,0,0,18,18)
    bitmap.close()
    const data=ctx.getImageData(0,0,18,18).data
    return Uint8Array.from({length:324},(_,i)=>Math.round(.299*data[4*i]+.587*data[4*i+1]+.114*data[4*i+2]))
  }
  function viewer(root,r,state){
    root.replaceChildren()
    const c=r.config,all=names(c),labels=classes(c.dataset),net=cnn.decode(r.weights)
    const mean=bytes(r.meanImage,324),black=new Uint8Array(324)
    addEl(root,'h3',c.dataset+' · '+pct(r.correct/1000)+' test accuracy')
    addEl(root,'small','1,000 test images · '+c.epochs+' epochs · seed '+c.seed+' · 50 images selected for explanations')
    const controls=addEl(root,'div','','xaFields')
    const example=pick(controls,'Test image',r.cases.map((v,i)=>(i+1)+' · '+labels[v.truth]+(argmax(v.logits)===v.truth?'':' · error')))
    const localOption=new Option('Local image','local')
    localOption.disabled=true
    example.add(localOption)
    const method=pick(controls,'Explanation',all),target=pick(controls,'Explain class',['Predicted',...labels])
    if(all.includes(state.method))method.value=state.method
    const board=addEl(root,'div','','xaBoard'),headline=addEl(board,'div','','xaHead')
    const tiles=addEl(board,'div','','xaTiles')
    function tile(name){
      const wrap=addEl(tiles,'div'),frame=addEl(wrap,'div','','xaFrame')
      const canvas=addEl(frame,'canvas')
      canvas.width=canvas.height=18
      canvas.setAttribute('aria-label',name)
      addEl(wrap,'span',name)
      return canvas
    }
    const original=tile('Original'),overlay=tile('Attribution'),changed=tile('Masked')
    const grid=addEl(overlay.parentElement,'div','','xaGrid')
    const keys=positions.map((label,i)=>{
      const key=action(grid,'',()=>{mask^=1<<i;compare()})
      key.setAttribute('aria-label','Mask '+label)
      return key
    })
    const legend=addEl(board,'div','','xaLegend')
    const bar=addEl(board,'div','','xaBar'),beforeBar=addEl(bar,'div'),afterBar=addEl(bar,'div')
    const result=addEl(board,'div','','xaResult')
    const buttons=toolbar(root)
    const top=action(buttons,'Hide top two',()=>{mask=511;for(const i of order.slice(0,2))mask^=1<<i;compare()},'primary')
    action(buttons,'Restore image',()=>{mask=511;compare()})
    const mistake=action(buttons,'Next mistake',()=>{
      for(let k=1;k<=r.cases.length;k++){
        const i=(example.selectedIndex+k)%r.cases.length,v=r.cases[i]
        if(argmax(v.logits)!==v.truth){example.selectedIndex=i;useCase();break}
      }
    })
    mistake.disabled=r.cases.every(v=>argmax(v.logits)===v.truth)
    const why=addEl(root,'p','','xaWhy'),diag=addEl(root,'p')
    const settings=addEl(root,'div','','xaFields')
    const reference=pick(settings,'Mask baseline',choices.baseline)
    reference.value=c.baseline
    action(settings,'Save explanation',()=>{
      const encoded=arr=>btoa(String.fromCharCode(...arr))
      const masked=math.masked(pixels,baseline,mask)
      saveJSON('explanation.json',{dataset:c.dataset,seed:c.seed,testId:item?.id??null,truth:item?.truth??null,
        labels,target:focus,method:method.value,baseline:reference.value,steps:c.steps,visibleMask:mask,
        image:encoded(pixels),referenceImage:encoded(baseline),logits,maskedLogits:cnn.predict(masked,net),
        ...explanation,weights:r.weights})
    })
    const custom=addEl(root,'details')
    addEl(custom,'summary','Try your own image')
    addEl(custom,'p','Choose a tightly cropped digit or clothing item on a dark background. This tab reduces the image to 18×18 grayscale. The model always chooses one of its ten classes, even for unrelated pictures.')
    const file=addEl(addEl(custom,'label','Local image'),'input')
    file.type='file';file.accept='image/jpeg,image/png,image/webp'
    const msg=addEl(custom,'p')
    const imageActions=toolbar(custom)
    action(imageActions,'Invert colors',()=>{local=pixels.map(v=>255-v);useLocal()})
    action(imageActions,'Return to test image',()=>{example.selectedIndex=lastCase;useCase()})
    const audit=addEl(root,'details')
    addEl(audit,'summary','Inspect all nine region scores')
    const numbers=addEl(audit,'div','','xaNumbers')
    const explanationNote=addEl(audit,'p')
    addEl(root,'h3','Does the explanation predict a score drop?')
    addEl(root,'p','Compare the mean decrease in the original predicted class score (logit) when the highest-ranked regions are hidden. The random row averages every possible mask of that size.')
    const count=pick(root,'Regions removed',[1,2,3,4,5,6,7,8,9])
    count.value=2
    const summary=addEl(root,'div','','xaSummary')
    addEl(root,'small','This comparison uses the 50 saved test cases, their original predictions and the '+c.baseline.toLowerCase()+' baseline. Ties are averaged. A large drop shows sensitivity to this masking rule. It does not prove causation.')
    action(toolbar(root),'Save full report',()=>saveJSON('xai-result.json',r))
    let pixels,baseline,logits,focus,explanation,order,local,item,mask=511,version=0,lastCase=0
    function benchmark(){
      summary.replaceChildren()
      const n=+count.value
      const values=[...all,'Random'].map(k=>sum(r.cases.map(rec=>k==='Random'?rec.randomDrops[n]:rec.methods[k].drops[n]))/r.cases.length)
      const max=Math.max(.001,...values.map(Math.abs))
      ;[...all,'Random'].forEach((k,i)=>{
        const line=addEl(summary,'div','',k===method.value?'xaChosen':'')
        addEl(line,'span',k)
        const fill=addEl(addEl(line,'div'),'div')
        fill.style.width=(Math.abs(values[i])/max*100)+'%'
        if(k==='Random')fill.style.background='#929cb3'
        if(values[i]<0)fill.style.background='#ad3e2b'
        addEl(line,'b',signed(values[i]))
      })
      if(all.includes('Grad-CAM')){
        const flat=r.cases.filter(v=>v.methods['Grad-CAM'].values.every(x=>x===0)).length
        addEl(summary,'small','Grad-CAM found no positive activation on '+flat+' of 50 images. Those cases contribute the random expectation.')
      }
    }
    function compare(){
      const input=math.masked(pixels,baseline,mask),after=cnn.predict(input,net)
      const n=9-keys.filter((k,i)=>mask&(1<<i)).length
      paint(changed,input)
      keys.forEach((key,i)=>{
        const hidden=!(mask&(1<<i))
        key.setAttribute('aria-pressed',String(hidden))
        key.title=positions[i]+' · '+signed(explanation.methods[method.value].values[i])
      })
      const p=probability(logits,focus),q=probability(after,focus)
      beforeBar.style.width=pct(p);afterBar.style.width=pct(q)
      result.textContent=n?labels[focus]+' · '+pct(p)+' → '+pct(q)+' · '+signed(after[focus]-logits[focus])+' logits · now predicts '+labels[argmax(after)]:
        'Select a square on the attribution map to hide that region.'
    }
    function display(){
      const name=state.method=method.value,row=explanation.methods[name],cam=name==='Grad-CAM'
      order=ranking(row.values)
      const first=order[0],last=order[8],empty=row.values.every(x=>Math.abs(x)<1e-10)
      paint(overlay,pixels,row.map||row.values)
      legend.replaceChildren()
      addEl(legend,'span',cam?'● Positive activation':'● Supports '+labels[focus])
      if(!cam)addEl(legend,'span','● Opposes '+labels[focus])
      top.disabled=empty||row.values[order[1]]<=0
      const tie=Math.abs(row.values[order[1]]-row.values[order[2]])<1e-9
      if(tie)top.disabled=true
      const meaning={
        SHAP:'SHAP averages how much each region adds to the selected class score across all possible orders of revealing the image.',
        LIME:'LIME fits a weighted linear model to all 512 masks, giving more weight to images closer to the original.',
        'Grad-CAM':'Grad-CAM weights the last convolutional features by their average class gradients. Only positive activation is shown.',
        'Integrated Gradients':'Integrated Gradients follows a straight path from the reference image to this image using '+c.steps+' midpoint steps.'
      }
      const words=[]
      if(empty)words.push(cam?'No positive Grad-CAM signal for this class.':'All region scores are effectively zero.')
      else{
        if(row.values[first]>0)words.push('Strongest '+(cam?'activation':'support')+' for '+labels[focus]+' · '+positions[first]+'.')
        if(row.values[last]<0)words.push('Strongest opposing region · '+positions[last]+'.')
      }
      why.textContent=words.join(' ')+' '+meaning[name]
      if(cam)diag.textContent='The heatmap uses a 9×9 feature grid. It can stay unchanged when the mask baseline changes.'
      else if(name==='LIME')diag.textContent='Weighted fit R² · '+(row.r2===null?'undefined for a constant score':row.r2.toFixed(4))+'. This measures fit on the masks used for training.'
      else diag.textContent='Attribution sum · '+signed(sum(row.values))+' logits. Actual change from baseline · '+signed(logits[focus]-explanation.reference)+'. Residual · '+row.residual.toExponential(2)+'.'
      numbers.replaceChildren()
      row.values.forEach((v,i)=>{
        const cell=action(numbers,'',()=>{mask^=1<<i;compare()})
        addEl(cell,'small',positions[i]);addEl(cell,'b',(v>0?'+':'')+v.toPrecision(4))
      })
      explanationNote.textContent=(cam?'Positive activation units. ':'Signed contributions to the chosen logit. ')+'Heatmap colors scale independently within each explanation. The region ranking uses signed totals.'
      compare();benchmark()
    }
    function compute(){
      baseline=reference.value==='Black'?black:mean
      const pred=argmax(logits)
      focus=target.selectedIndex===0?pred:target.selectedIndex-1
      mask=511
      headline.replaceChildren()
      addEl(headline,'strong',labels[pred]+' · '+pct(probability(logits,pred)))
      addEl(headline,'span',item?'True class · '+labels[item.truth]+'   /   Test #'+item.id:'Local image')
      paint(original,pixels)
      // Always recompute in this tab, including when reviewing an imported checkpoint.
      explanation=math.explain(pixels,baseline,net,focus,c.steps,all)
      display()
    }
    function useCase(){
      version++
      msg.textContent=''
      file.value=''
      lastCase=example.selectedIndex
      item=r.cases[lastCase]
      pixels=bytes(item.image,324)
      logits=cnn.predict(pixels,net)
      target.selectedIndex=0
      compute()
    }
    function useLocal(){
      version++
      localOption.disabled=false
      item=null;pixels=local;example.value='local';target.selectedIndex=0
      logits=cnn.predict(pixels,net)
      msg.textContent='Local image loaded. Predictions and explanations run in this browser.'
      compute()
    }
    file.onchange=async()=>{
      const id=++version,f=file.files[0]
      if(!f)return
      try{
        const data=await localPixels(f)
        if(id===version){local=data;useLocal()}
      }catch(e){if(id===version)msg.textContent=e.message}
    }
    example.onchange=()=>example.value==='local'?useLocal():useCase()
    method.onchange=()=>{mask=511;display()}
    target.onchange=reference.onchange=compute
    count.onchange=benchmark
    useCase()
  }
  async function asset(name){
    const response=await fetch('/demo/assets/'+name)
    assert(response.ok,'Could not load '+name)
    return response
  }
  function open(text=paper?.all||''){
    const root=panel('Explainable AI lab'),info=infer(text),c=info.detected&&!info.issues.length?info.config:base
    addEl(root,'style',[
      '.xaFields,.xaTiles,.xaNumbers{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;align-items:center}.xaFields select,.xaFields input{width:100%;min-width:0}.xaFields label{min-width:0}.xaFields>button{grid-column:span 2;justify-self:start}',
      '.xaBoard{background:#15223a;color:#dce5fc;border-radius:16px;padding:16px 22px;margin-top:6px}.xaHead,.xaLegend{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}.xaHead strong{font-size:21px;color:white}.xaTiles{margin:14px 0 7px;align-items:start;text-align:center;font-size:13px}.xaFrame{position:relative;width:min(100%,162px);margin:0 auto 5px;border-radius:10px;overflow:hidden}.xaFrame canvas{width:100%;display:block;image-rendering:pixelated}',
      '.xaGrid{position:absolute;inset:0;display:grid;grid-template-columns:repeat(3,1fr);grid-template-rows:repeat(3,1fr)}#publicLab .xaGrid button{padding:0;height:100%;width:100%;margin:0;border-radius:0;background:transparent;border:1px solid #ffffff65;color:#fff;box-shadow:none;transform:none}#publicLab .xaGrid button:hover,#publicLab .xaGrid button:focus-visible{border:2px solid #fff;background:#ffffff25}#publicLab .xaGrid button[aria-pressed=true]{background:#1119369e}#publicLab .xaGrid button[aria-pressed=true]:after{content:"×";font-size:20px}',
      '.xaLegend{justify-content:center;gap:20px;font-size:13px;color:#ffac68}.xaLegend span+span{color:#68c4ff}.xaBar{margin:12px 0;background:#31435d}.xaBar div{height:5px;background:#abb1ff}.xaBar div+div{background:#63e5c6}.xaResult{text-align:center;font-variant-numeric:tabular-nums;color:white}.xaWhy{border-left:3px solid #6753df;padding:3px 12px}.xaNumbers{margin:12px 0}.xaNumbers b{display:block;font-size:14px;font-variant-numeric:tabular-nums}#publicLab .xaNumbers button{padding:7px 0;min-width:0}.xaSummary>div{display:grid;grid-template-columns:155px 1fr 58px;align-items:center;gap:10px;padding:7px;font-variant-numeric:tabular-nums}.xaSummary>div>div{background:#e9ebf6;border-radius:4px;overflow:hidden}.xaSummary>div>div>div{height:10px;background:#6652d8}.xaSummary b{text-align:right}.xaChosen{background:#f3f1ff;border-radius:8px}.xaSummary small{display:block;margin:10px 0}',
      '@media(max-width:560px){.xaFields{grid-template-columns:repeat(2,minmax(0,1fr));gap:4px 10px}.xaBoard{padding:12px}.xaTiles,.xaNumbers{gap:5px}.xaHead strong{font-size:17px}.xaHead,.xaResult,.xaTiles,.xaLegend{font-size:12px}.xaSummary>div{grid-template-columns:88px 1fr 44px;font-size:12px}.xaNumbers b{font-size:12px}.xaFields>button{grid-column:span 1}}'
    ].join(''))
    addEl(root,'p','Explore a trained CNN. Select a class, compare explanations and hide regions to test the prediction. Everything above the export settings runs in this tab.')
    const fields=addEl(root,'div','','xaFields')
    const dataset=pick(fields,'Recorded dataset',choices.dataset),seed=pick(fields,'Recorded seed',seeds)
    action(fields,'Training settings',()=>heading.scrollIntoView()).style.gridColumn='auto'
    dataset.value=c.dataset
    if(seeds.includes(c.seed))seed.value=c.seed
    const view=addEl(root,'div'),state={method:c.method==='Compare all'?'SHAP':c.method}
    let ticket=0
    async function load(){
      const id=++ticket,expected={...base,dataset:dataset.value,seed:+seed.value}
      view.textContent='Checking the checkpoint and attributions…'
      try{
        const r=check(await (await asset('xai-'+expected.dataset+'-'+expected.seed+'.json')).json())
        if(id!==ticket)return
        assert(Object.keys(base).every(k=>expected[k]===r.config[k]))
        viewer(view,r,state)
      }catch(e){if(id===ticket)view.textContent=e.message}
    }
    dataset.onchange=seed.onchange=load
    load()
    const details=addEl(root,'details')
    addEl(details,'summary','Inspect a local report')
    const upload=addEl(addEl(details,'label','Choose xai-result.json'),'input')
    upload.type='file';upload.accept='.json'
    const msg=addEl(details,'p')
    upload.onchange=async()=>{
      const file=upload.files[0]
      if(!file)return
      const id=++ticket
      try{
        assert(file.size<=5000000,'Choose a JSON file up to 5 MB')
        const r=check(JSON.parse(await file.text()))
        if(id!==ticket)return
        viewer(view,r,{method:c.method})
        view.prepend(Object.assign(document.createElement('h3'),{textContent:'Imported report · provenance unverified'}))
        msg.textContent='Checked prediction counts and checkpoint format. Use Python replay to verify the complete experiment.'
        view.scrollIntoView()
      }catch(e){if(id===ticket)msg.textContent=e.message}
    }
    action(toolbar(details),'Restore recorded runs',()=>{msg.textContent='';load()})
    const heading=addEl(root,'h3','Prepare an explanation run')
    addEl(root,'p','Train a new CNN on CPU with Python 3.12. Export settings are independent of the test images above. Open the generated xai-result.json here to inspect the new model.')
    const protocol=addEl(root,'details')
    addEl(protocol,'summary','Training protocol')
    addEl(protocol,'p','The CNN has two convolutional layers trained on 4,096 images with Adam at 0.003. We explain the original predicted logit for five test images per class. SHAP and LIME enumerate all 512 masks of a 3×3 grid. Grad-CAM uses the final convolutional layer. Integrated Gradients uses midpoint integration. Mean uses the rounded pixel average from training only.')
    if(info.detected){
      if(info.issues.length)addEl(root,'p',info.issues.join('. ')+'. The settings below use a separate public example.','error')
      else if(info.defaults.length)addEl(root,'p','Defaults · '+info.defaults.join(' / '))
    }
    const options=addEl(root,'div','','xaFields'),controls={}
    for(const [key,title] of Object.entries({dataset:'Training dataset',method:'Training report',baseline:'Job baseline',epochs:'Epochs',steps:'Integration steps'})){
      controls[key]=pick(options,title,choices[key])
      controls[key].value=c[key]
    }
    const input=addEl(addEl(options,'label','Run seed'),'input')
    input.type='number';input.min=0;input.max=2147483647;input.value=c.seed
    function job(){
      const cfg={seed:input.valueAsNumber}
      for(const [key,el] of Object.entries(controls))cfg[key]=typeof base[key]==='number'?+el.value:el.value
      return validate(cfg)
    }
    const hint=addEl(root,'p')
    function sync(){
      controls.steps.disabled=!['Compare all','Integrated Gradients'].includes(controls.method.value)
      try{
        const cfg=job()
        hint.textContent=cfg.dataset+' · '+cfg.epochs+' epochs · '+cfg.baseline+' baseline · '+(names(cfg).length*50)+' explanations'
      }catch(e){hint.textContent=e.message}
    }
    for(const el of Object.values(controls))el.onchange=sync
    input.oninput=sync
    sync()
    const actions=toolbar(root),status=addEl(root,'p')
    for(const type of ['Job','Python','Notebook','Dependencies'])action(actions,'Export '+type,async()=>{
      try{
        const cfg=job()
        if(type==='Job')saveJSON('xai-job.json',cfg)
        else if(type==='Dependencies')saveCode('requirements-xai.txt',await (await asset('requirements-xai.txt')).blob())
        else{
          const src=await (await asset('xai_runner.py')).text()
          if(type==='Python')saveCode('xai_runner.py',new Blob([runner(src,cfg)],{type:'text/plain'}))
          else saveJSON('xai.ipynb',notebook(src,cfg,await (await asset('requirements-xai.txt')).text()))
        }
        status.textContent='Exported '+type+' · '+cfg.method+' on '+cfg.dataset
      }catch(e){status.textContent=e.message}
    })
  }
  return {open,infer,plan,validate,check,names,bytes,runner,notebook,ranking,classes,probability}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=xai38
