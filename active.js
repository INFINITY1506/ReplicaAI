// Phase 36. Pool-based acquisition with a fixed annotation budget.
const active36=(()=>{
  const datasets=['MNIST','Fashion-MNIST'],methods=['Entropy','Margin','Least confidence','Committee','Diversity','Hybrid']
  const seeds=[42,5042,10042],choices={dataset:datasets,method:['Compare all','Random',...methods],
    initial:[10,25,50,100],batch:[10,25,50],rounds:[2,5,10,15],committee:[3,5]}
  const base={dataset:'MNIST',method:'Compare all',initial:50,batch:25,rounds:10,committee:3,seed:42}
  const assert=(ok,msg='Invalid active learning report')=>{if(!ok)throw Error(msg)}
  const names=c=>['Random',...(c.method==='Compare all'?methods:c.method==='Random'?[]:[c.method])]
  const pct=x=>(100*x).toFixed(1)+'%',sum=xs=>xs.reduce((a,b)=>a+b,0)
  const cost=c=>c.initial+c.batch*c.rounds
  function validate(c){
    assert(c&&Object.keys(c).length===7,'Invalid active learning job')
    for(const [k,values] of Object.entries(choices))assert(values.includes(c[k]),'Choose '+k+' from '+values.join(', '))
    assert(Number.isInteger(c.seed)&&c.seed>=0&&c.seed<2147483648,'Choose a nonnegative 31-bit seed')
    return c
  }
  function infer(text){
    const t=text.replace(/\s+/g,' ').replace(/[‐‑–]/g,'-').replace(/labelled/ig,'labeled')
    const c={...base},defaults=[],issues=[]
    const flags=[/\b(?:entropy (?:sampling|selection)|maximum entropy|predictive entropy)\b/i,
      /\b(?:margin sampling|smallest margin|minimum margin)\b/i,/\bleast[- ]confiden(?:t|ce)\b/i,
      /\b(?:query[- ]by[- ]committee|qbc|committee disagreement)\b/i,
      /\b(?:diversity sampling|farthest[- ]first|k[- ]?center|core[- ]?set selection)\b/i,
      /\bhybrid (?:acquisition|selection|sampling|strategy)\b/i]
    const detected=/\b(?:active learning|uncertainty sampling|query[- ]by[- ]committee|qbc|diversity sampling|annotation efficiency|pool[- ]based sampling)\b/i.test(t)
      ||/\b(?:entropy sampling|margin sampling|least[- ]confidence sampling|hybrid acquisition|k[- ]?center sampling|core[- ]?set selection)\b/i.test(t)
    const selected=methods.filter((_,i)=>flags[i].test(t))
    const uncertain=/\buncertainty sampling\b/i.test(t)
    if(uncertain&&!selected.some(x=>methods.slice(0,3).includes(x)))selected.push('Entropy')
    if(/\bcompare all\b/i.test(t)||selected.length===methods.length)c.method='Compare all'
    else if(selected.includes('Hybrid')&&selected.every(x=>['Hybrid','Entropy','Diversity'].includes(x)))c.method='Hybrid'
    else if(selected.length>1)issues.push('Choose one acquisition rule or compare all strategies')
    else if(selected.length===1){
      c.method=selected[0]
      if(uncertain&&!flags[0].test(t)&&c.method==='Entropy')defaults.push('Entropy uncertainty')
    }else if(/\brandom sampling\b/i.test(t))c.method='Random'
    else defaults.push('Compare all')
    const fashion=/\bfashion[-_ ]?mnist\b/ig,plain=/\bmnist\b/i.test(t.replace(fashion,''))
    if(fashion.test(t)){
      c.dataset=datasets[1]
      if(plain)issues.push('Choose one dataset')
    }else if(!plain)defaults.push('MNIST')
    if(/\b(?:imagenet\w*|cifar\w*|svhn|stl[- ]?10|emnist|omniglot|resnet\w*|vit|bald|batchbald|badge|coreset greedy with costs|vote entropy|monte carlo dropout|expected model change|k[- ]?means|per class|noisy oracle|cost[- ]sensitive)\b/i.test(t))
      issues.push('Review unsupported details. The protocol uses a dense classifier, uniform initial sampling and one unit per label')
    const values=re=>Array.from(t.matchAll(re),m=>Number(m[1].replaceAll(',','')))
    function field(k,...groups){
      const xs=[...new Set(groups.flat())]
      if(xs.length>1)issues.push('Choose one '+k+' value')
      if(xs.length)c[k]=xs[0]
      else if(k!=='committee'||names(c).includes('Committee'))defaults.push(k+' '+c[k])
      return xs.length
    }
    field('initial',values(/(-?\d[\d,]*) (?:initial(?:ly)? |seed )(?:labeled )?(?:images|examples|points|labels|samples)\b/gi),
      values(/\b(?:initial(?: labeled)? (?:pool|set|size|labels)|start(?:ing)? with|begin(?:ning)? with)\s*(?:of|=|:)?\s*(-?\d[\d,]*)/gi),
      values(/\b(\d[\d,]*) labeled (?:images|examples|samples) initially\b/gi))
    const hasBatch=field('batch',values(/(-?\d[\d,]*) (?:new )?(?:images|queries|labels|examples|annotations|samples) (?:per|each) (?:acquisition )?(?:round|iteration)\b/gi),
      values(/\b(?:query batch(?: size)?|acquisition batch(?: size)?|batches of|query|acquire|select)\s*(?:of|=|:)?\s*(-?\d[\d,]*)/gi))
    const hasRounds=field('rounds',values(/(-?\d+) (?:(?:active learning|acquisition|query|annotation) )?rounds?\b/gi),values(/\brounds?\s*[:=]\s*(-?\d+)/gi))
    field('committee',values(/\bcommittee(?: size)?\s*(?:of|=|:)?\s*(-?\d+)/gi),values(/(-?\d+)[- ](?:member committee|committee members|models in the committee)\b/gi))
    field('seed',values(/\b(?:random )?seed\s*[:=]?\s*(-?\d+)/gi))
    const budgets=[...new Set([...values(/\b(?:total )?(?:annotation |label(?:ing)? )?budget\s*(?:of|=|:)?\s*(-?\d[\d,]*)/gi),...values(/(-?\d[\d,]*) (?:total labels|labels in total|total annotations)\b/gi)])]
    if(budgets.length===1&&(!hasBatch||!hasRounds)){
      const k=hasBatch||!hasRounds?'rounds':'batch'
      const v=(budgets[0]-c.initial)/(k==='rounds'?c.batch:c.rounds)
      defaults.splice(defaults.indexOf(k+' '+c[k]),1,k+' '+v+' from total budget')
      c[k]=v
    }
    if(budgets.some(b=>b!==cost(c)))issues.push('The total label budget must include the initial labels and all queries')
    if(values(/\b(?:candidate )?pool (?:of |size )?(\d[\d,]*)/gi).some(x=>x!==2048)&&!/\binitial (?:labeled )?pool\b/i.test(t))issues.push('The fixed candidate pool contains 2,048 images')
    if(/\b(?:training batch size|learning rate|lr)\s*(?:of|:|=)?\s*[.0-9]|\b\d+ (?:training )?epochs\b/i.test(t))issues.push('Review the fixed full-batch training protocol')
    if(/\d+\.\d+ (?:rounds|queries|initial labels)|\bseed\s*[:=]?\s*-?\d+\.\d+/i.test(t))issues.push('Supply integer counts and seed')
    if(/\b(?:batch size|learning rate|epochs?|budget)\s*(?:of|:|=)?\s*\d+%|\d+% (?:labeled|initial)/i.test(t))issues.push('Use absolute annotation counts')
    try{validate(c)}catch(e){issues.push(e.message)}
    return {detected,config:c,issues,defaults}
  }
  function plan(text,args=[]){
    assert(args.every(x=>['--active','--run','--cpu'].includes(x)),'Use --active, --run or --cpu')
    const info=infer(text)
    assert(info.detected,'Supply active learning methods')
    assert(!info.issues.length,info.issues.join('. '))
    return validate(info.config)
  }
  function area(history){
    let total=0
    for(let j=1;j<history.length;j++){
      const a=history[j-1],b=history[j]
      total+=(b.correct+a.correct)*(b.labels-a.labels)
    }
    return total/(2000*(history.at(-1).labels-history[0].labels))
  }
  const first=(history,goal)=>history.find(h=>h.correct>=goal*10)?.labels??null
  function bytes(s,n){
    assert(typeof s==='string'&&s.length===4*Math.ceil(n/3),'Invalid checkpoint size')
    const v=Uint8Array.from(atob(s),x=>x.charCodeAt(0))
    assert(v.length===n)
    return v
  }
  function decode(arr,sizes){
    assert(Array.isArray(arr)&&arr.length===sizes.length)
    return arr.map((s,i)=>{
      const a=new Float32Array(bytes(s,sizes[i]*4).buffer)
      assert(a.every(x=>Number.isFinite(x)&&Math.abs(x)<1e6),'Nonfinite or out-of-range weight')
      return a
    })
  }
  function affine(x,w,b,relu=false){
    return Float64Array.from(b,(bias,i)=>{
      let z=bias
      for(let j=0;j<x.length;j++)z+=x[j]*w[i*x.length+j]
      return relu?Math.max(0,z):z
    })
  }
  const weights=run=>decode(run.weights,[96*196,96,96*10,10])
  function predict(image,[w,b,v,a]){
    const z=affine(affine(Float64Array.from(image,x=>x/255),w,b,true),v,a)
    const top=Math.max(...z)
    return {label:z.indexOf(top),confidence:1/sum(z.map(x=>Math.exp(x-top)))}
  }
  function check(r){
    const c=validate(r.config),all=names(c)
    const count=(x,max)=>Number.isInteger(x)&&x>=0&&x<=max
    const arr=(x,n)=>Array.isArray(x)&&x.length===n
    const finite=(x,max)=>Number.isFinite(x)&&x>=0&&x<=max
    assert(r.schema===36&&Object.keys(r.runs).length===all.length)
    const labels=new Map()
    for(const name of all){
      const run=r.runs[name],initial=r.runs.Random.history[0]
      weights(run)
      assert(arr(run.history,c.rounds+1))
      const used=new Set(),totals=[...initial.counts]
      run.history.forEach((h,j)=>{
        assert(h.labels===c.initial+j*c.batch&&count(h.correct,1000)&&(!j?h.correct===initial.correct:true))
        assert(arr(h.counts,10)&&sum(h.counts)===h.labels&&h.counts.every((x,i)=>count(x,h.labels)&&x===totals[i]),'Label counts disagree')
        assert(arr(h.queries,j===c.rounds?0:c.batch))
        for(const q of h.queries){
          assert(count(q.id,2047)&&q.id>=c.initial&&!used.has(q.id),'Repeated or invalid query')
          assert(count(q.truth,9)&&(!labels.has(q.id)||labels.get(q.id)===q.truth),'Inconsistent oracle label')
          assert(arr(q.votes,name==='Committee'?c.committee:1)&&q.votes.every(x=>count(x,9)))
          assert(finite(q.confidence,1)&&finite(q.entropy,2.303)&&(name==='Random'?q.score===null:finite(q.score,2.303)))
          if(name==='Entropy')assert(q.score===q.entropy)
          if(name==='Least confidence')assert(Math.abs(q.score+q.confidence-1)<1e-6)
          used.add(q.id);labels.set(q.id,q.truth);totals[q.truth]++
        }
      })
      assert(run.area===area(run.history),'Incorrect learning curve area')
      assert(arr(run.confusion,10)&&run.confusion.every(row=>arr(row,10)&&row.every(x=>count(x,100))&&sum(row)===100))
      assert(sum(run.confusion.map((row,i)=>row[i]))===run.history.at(-1).correct,'Incorrect final accuracy')
    }
    assert(Object.keys(r.images).length===labels.size)
    for(const id of labels.keys())bytes(r.images[id],196)
    return r
  }
  function runner(src,c){
    assert(src.includes('JOB = None'),'Missing active learning template')
    return src.replace('JOB = None',()=>'JOB = json.loads('+JSON.stringify(JSON.stringify(validate(c)))+')')
  }
  function notebook(src,c,deps){
    const cell=source=>({cell_type:'code',execution_count:null,metadata:{},outputs:[],source})
    return {nbformat:4,nbformat_minor:4,metadata:{},cells:[
      {cell_type:'markdown',metadata:{},source:'## ReplicaAI · '+c.method+' · '+c.dataset+'\nUse Python 3.12 on CPU. Compare active learning strategies at matched annotation costs.'},
      cell('%pip install -q torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu\n%pip install -q '+deps.trim().split(/\s+/).map(x=>"'"+x+"'").join(' ')),
      cell('import pathlib, tempfile, subprocess, sys, shutil, json\nfolder=pathlib.Path(tempfile.mkdtemp(dir=".",prefix="replica36-")).resolve()\nscript=folder/"active_runner.py"\nscript.write_text('+JSON.stringify(runner(src,c))+',encoding="utf8")\nsubprocess.run([sys.executable,str(script),"--output",str(folder/"results")],check=True)\nreport=json.loads((folder/"results"/"active-result.json").read_bytes())\nfor name, row in report["runs"].items(): print(name, row["history"][-1]["correct"]/1000,row["area"])\nprint(shutil.make_archive(str(folder),"zip",folder))')
    ]}
  }
  function chart(parent,run,ref,target,focus){
    parent.replaceChildren()
    function el(tag,attrs,text='',owner=svg){
      const child=document.createElementNS('http://www.w3.org/2000/svg',tag)
      for(const [k,v] of Object.entries(attrs))child.setAttribute(k,v)
      child.textContent=text;owner.append(child);return child
    }
    const svg=el('svg',{viewBox:'0 0 580 205',role:'img','aria-label':'Test accuracy by total annotations'},'',parent)
    const x=i=>52+498*i/(run.length-1),y=score=>171-150*score/1000
    function label(a,b,s){el('text',{x:a,y:b,'font-size':13,'text-anchor':'middle',fill:'#e0e8ff'},s)}
    for(const v of [0,250,500,750,1000]){
      el('line',{x1:52,x2:550,y1:y(v),y2:y(v),stroke:'#344362'})
      label(24,y(v)+4,v/10+'%')
    }
    for(const i of new Set([0,Math.floor(run.length/2),run.length-1,focus])){
      if(i!==focus&&Math.abs(x(i)-x(focus))<38)continue
      label(x(i),192,run[i].labels)
    }
    el('line',{x1:52,x2:550,y1:y(10*target),y2:y(10*target),stroke:'#f5c86d','stroke-dasharray':'4 4'})
    el('line',{x1:x(focus),x2:x(focus),y1:20,y2:171,stroke:'#abb6d7','stroke-dasharray':'3 3'})
    for(const [history,color,dash] of [[ref,'#b5baff','6 5'],[run,'#74eed7','none']]){
      el('polyline',{points:history.map((h,j)=>x(j)+','+y(h.correct)).join(' '),fill:'none',stroke:color,'stroke-width':3,'stroke-dasharray':dash})
      history.forEach((h,j)=>{
        const dot=el('circle',{cx:x(j),cy:y(h.correct),r:j===focus?6:3,fill:color})
        el('title',{},h.labels+' labels · '+pct(h.correct/1000),dot)
      })
    }
  }
  function viewer(root,r,state){
    root.replaceChildren()
    const c=r.config,all=names(c),ref=r.runs.Random.history
    const classes=c.dataset==='MNIST'?Array.from({length:10},(_,i)=>String(i)):
      ['T-shirt','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Boot']
    addEl(root,'h3',c.dataset+' · '+c.initial+' initial labels → '+cost(c)+' total · seed '+c.seed)
    addEl(root,'p','Each strategy starts with the same random labels. A simulated annotator reveals '+c.batch+' labels per round. Every point shows accuracy on 1,000 held-out images.')
    const fields=addEl(root,'div','','alFields')
    const method=pick(fields,'Strategy',[...all.slice(1),'Random']),round=pick(fields,'After round',ref.map((_,i)=>i))
    const goal=pick(fields,'Accuracy target (%)',[50,60,65,70,75,80,85,90,95])
    if(all.includes(state.method))method.value=state.method
    round.value=Math.max(0,Math.min(c.rounds,Math.round((state.budget-c.initial)/c.batch)))
    goal.value=state.goal
    const board=addEl(root,'div','','alBoard'),graph=addEl(root,'div','','alGraph')
    const caption=addEl(root,'p'),comparison=addEl(root,'div','','alTable')
    addEl(root,'small','Mean accuracy averages the full curve over the label budget using trapezoidal integration. First hit counts all labels at the earliest measured round meeting the target. A dash means the run never reached it.')
    const query=addEl(root,'div','','alPanel')
    const details=addEl(root,'details')
    addEl(details,'summary','Class balance and experiment design')
    const counts=addEl(details,'p')
    addEl(details,'p','The model restarts from matched initial weights at each budget. Committee members have independent initializations. Scores come from the primary classifier throughout. The oracle charges one unit per image. The curves exclude computation time and differences in annotation difficulty. Test results never guide the next query.')
    const why={
      Random:'The next images follow a fixed random permutation.',
      Entropy:'Choose the most spread-out class probabilities, ranked by predictive entropy in nats.',
      Margin:'Choose the smallest gap between the two most likely classes. The score is one minus the gap.',
      'Least confidence':'Choose the lowest top-class probability. The score is one minus that probability.',
      Committee:'Choose the greatest disagreement among '+c.committee+' classifiers using Jensen–Shannon divergence in nats. Votes show the top class of each member.',
      Diversity:'Choose the most distant hidden representation from the labeled set. Add each selection as a center before choosing the next.',
      Hybrid:'Shortlist the '+4*c.batch+' highest-entropy images, then use greedy farthest-first selection within that shortlist.'
    }
    function showQueries(run,j,name){
      query.replaceChildren()
      const index=Math.max(0,j-1),before=run.history[index],after=run.history[index+1]
      addEl(query,'h3',(j?'Inspect':'Preview')+' query batch '+(index+1)+' · '+before.labels+' → '+after.labels+' labels')
      addEl(query,'p',why[name])
      const toolbarRow=toolbar(query)
      const pickIndex=pick(toolbarRow,'Query rank',before.queries.map((_,i)=>i+1))
      const wrong=action(toolbarRow,'Find a surprise',()=>{
        for(let k=1;k<=c.batch;k++){
          const i=(pickIndex.selectedIndex+k)%c.batch,q=before.queries[i]
          if(q.truth!==q.votes[0]){pickIndex.selectedIndex=i;show();break}
        }
      })
      wrong.disabled=before.queries.every(q=>q.truth===q.votes[0])
      const w=weights(run),card=addEl(query,'div','','alPair')
      const reveal=action(toolbar(query),'Reveal label',()=>show(true),'primary')
      const answer=addEl(query,'div')
      addEl(query,'small','The query score comes from the model before this batch. Reveal the stored label to compare it with the final model trained on this image. Reveals do not change the recorded experiment.')
      function show(open=false){
        card.replaceChildren();answer.replaceChildren()
        const q=before.queries[pickIndex.selectedIndex],x=bytes(r.images[q.id],196)
        const canvas=addEl(card,'canvas')
        canvas.width=canvas.height=14
        canvas.setAttribute('aria-label','Pool image '+q.id)
        const ctx=canvas.getContext('2d'),im=ctx.createImageData(14,14)
        x.forEach((v,k)=>im.data.set([v,v,v,255],k*4));ctx.putImageData(im,0,0)
        const data=addEl(card,'div')
        addEl(data,'strong','Before query · '+classes[q.votes[0]]+' at '+pct(q.confidence))
        addEl(data,'div','Pool ID '+q.id+' · entropy '+q.entropy.toFixed(3))
        if(q.score!==null)addEl(data,'div','Selection score · '+q.score.toFixed(4))
        if(q.votes.length>1)addEl(data,'div','Votes · '+q.votes.map(i=>classes[i]).join(' / '))
        reveal.disabled=open
        if(open){
          const p=predict(x,w)
          addEl(answer,'strong','Oracle label · '+classes[q.truth])
          addEl(answer,'p','Final checkpoint · '+classes[p.label]+' at '+pct(p.confidence)+'. '+(p.label===q.truth?'Correct':'Incorrect')+' on this training image.')
        }
      }
      pickIndex.onchange=()=>show()
      show()
    }
    function draw(){
      const name=method.value,j=+round.value,target=+goal.value,run=r.runs[name],h=run.history[j]
      const hit=first(run.history,target),randomHit=first(ref,target)
      state.method=name;state.goal=target;state.budget=h.labels
      board.replaceChildren();comparison.replaceChildren()
      const gain=(h.correct-ref[j].correct)/10
      for(const [title,value] of [['Labels used',h.labels],['Test accuracy',pct(h.correct/1000)],['vs random',(gain>0?'+':'')+gain.toFixed(1)+' pp']]){
        const tile=addEl(board,'div')
        addEl(tile,'small',title);addEl(tile,'strong',String(value))
      }
      graph.replaceChildren()
      const plot=addEl(graph,'div')
      chart(plot,run.history,ref,target,j)
      const legend=addEl(graph,'div','','alLegend')
      addEl(legend,'span','━ '+name)
      if(name!=='Random')addEl(legend,'span','┄ Random')
      addEl(legend,'span','┄ Target '+target+'%')
      caption.textContent=(hit===null?name+' did not reach '+target+'%.':name+' first reached '+target+'% at '+hit+' labels.')+
        (name==='Random'?'':randomHit===null?' Random did not reach it.':hit===null?' Random first reached it at '+randomHit+' labels.':
        hit===randomHit?' Random reached it at the same cost.':' That took '+Math.abs(randomHit-hit)+(hit<randomHit?' fewer':' more')+' labels than random sampling.')
      const t=addEl(comparison,'table')
      function row(items,header=false,selected=false){
        const tr=addEl(t,'tr','',selected?'alActive':'')
        items.forEach(x=>addEl(tr,header?'th':'td',String(x)))
      }
      row(['Strategy','At '+h.labels,'Mean accuracy','First hit'],true)
      for(const m of all){
        const v=r.runs[m]
        row([m,pct(v.history[j].correct/1000),pct(v.area),first(v.history,target)??'—'],false,m===name)
      }
      counts.textContent=h.labels+' acquired labels · '+classes.map((x,i)=>x+' '+h.counts[i]).join(' / ')
      showQueries(run,j,name)
    }
    method.onchange=round.onchange=goal.onchange=draw
    draw()
    action(toolbar(root),'Save active learning report',()=>saveJSON('active-result.json',r))
  }
  async function asset(name){
    const response=await fetch('/demo/assets/'+name)
    assert(response.ok,'Could not load '+name)
    return response
  }
  function open(text=paper?.all||''){
    const root=panel('Active learning lab'),info=infer(text),c=info.detected&&!info.issues.length?info.config:base
    addEl(root,'style',[
      '.alFields,.alBoard{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}.alFields select{max-width:100%}.alBoard,.alGraph{background:#151e39;color:#e3e9fe}.alBoard{border-radius:16px 16px 0 0;padding:15px 18px 0}.alGraph{border-radius:0 0 16px 16px;padding:0 14px 15px}.alBoard strong{display:block;color:#77ecd3;font-size:22px;margin-top:4px;font-variant-numeric:tabular-nums}.alGraph svg{width:100%;display:block}.alLegend{display:flex;gap:12px;flex-wrap:wrap;justify-content:center;font-size:13px;color:#74eed7}.alLegend span+span{color:#b5baff}.alLegend span:last-child{color:#f5c86d}',
      '.alTable{overflow:auto;margin:12px 0}.alTable table{width:100%;font-size:14px;text-align:right;font-variant-numeric:tabular-nums}.alTable td,.alTable th{padding:8px 5px;border-bottom:1px solid #e3e5f3}.alTable tr>:first-child{text-align:left}.alActive{background:#edeaff;color:#463693;font-weight:600}',
      '.alPanel{background:#f3f5fc;border-radius:16px;margin:14px 0;padding:6px 16px 14px}.alPair{display:flex;align-items:center;gap:15px;line-height:1.6;font-size:14px}.alPair canvas{width:90px;border-radius:10px;flex-shrink:0}.alPair strong{display:block}',
      '@media(max-width:570px){.alFields{grid-template-columns:repeat(2,minmax(0,1fr))}.alBoard,.alPanel{padding:9px}.alBoard strong{font-size:15px}.alBoard small,.alLegend{font-size:11px}.alGraph{padding:0 3px 12px}.alTable td,.alTable th{padding:6px 2px;font-size:11px}.alPair canvas{width:66px}.alPair{font-size:12px;gap:8px}}'
    ].join(''))
    addEl(root,'p','Compare query strategies and inspect which images earned an annotation. Export a CPU job to run a new experiment.')
    action(toolbar(root),'Go to training settings',()=>heading.scrollIntoView())
    const fields=addEl(root,'div','','alFields'),dataset=pick(fields,'Recorded dataset',datasets),budget=pick(fields,'Recorded batch size',[25,50]),seed=pick(fields,'Recorded seed',seeds)
    dataset.value=c.dataset;budget.value=c.batch===50?50:25
    if(seeds.includes(c.seed))seed.value=c.seed
    const view=addEl(root,'div'),selectionState={method:c.method==='Compare all'?'Margin':c.method,budget:300,goal:75}
    let ticket=0
    async function load(){
      const id=++ticket,expected={...base,dataset:dataset.value,batch:+budget.value,rounds:250/(+budget.value),seed:+seed.value}
      view.textContent='Checking annotations and learning curves…'
      try{
        const r=check(await (await asset('active-'+expected.dataset+'-'+expected.batch+'-'+expected.seed+'.json')).json())
        if(id!==ticket)return
        assert(Object.keys(base).every(k=>expected[k]===r.config[k]))
        viewer(view,r,selectionState)
      }catch(e){if(id===ticket)view.textContent=e.message}
    }
    dataset.onchange=budget.onchange=seed.onchange=load
    load()
    const details=addEl(root,'details')
    addEl(details,'summary','Inspect a local report')
    const upload=addEl(addEl(details,'label','Choose active-result.json'),'input')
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
        viewer(view,r,{method:c.method,budget:cost(r.config),goal:75})
        view.prepend(Object.assign(document.createElement('h3'),{textContent:'Imported report · provenance unverified'}))
        msg.textContent='Checked counts, query uniqueness and curve arithmetic. Python replay verifies selections and model weights.'
        view.scrollIntoView()
      }catch(e){if(id===ticket)msg.textContent=e.message}
    }
    action(toolbar(details),'Restore recorded runs',()=>{msg.textContent='';load()})
    const heading=addEl(root,'h3','Prepare an active learning run')
    addEl(root,'p','Train with Python 3.12 on CPU. These settings are independent of the recorded comparison. Each job includes a random baseline.')
    const protocol=addEl(root,'details')
    addEl(protocol,'summary','Training protocol')
    addEl(protocol,'p','The 2,048-image pool includes the initial random sample. Every method trains the same 96-unit classifier from scratch for 60 full-batch Adam steps at 0.01 after each acquisition. Uncertainty defaults to entropy. Diversity uses normalized hidden features. The hybrid selects from an entropy shortlist four times the batch size.')
    if(info.detected){
      if(info.issues.length)addEl(root,'p',info.issues.join('. ')+'. The settings below use a separate public example.','error')
      else if(info.defaults.length)addEl(root,'p','Defaults · '+info.defaults.join(' / '))
    }
    const options=addEl(root,'div','','alFields'),controls={}
    for(const [key,title] of Object.entries({dataset:'Dataset',method:'Method',initial:'Initial labels',batch:'Queries per round',rounds:'Query rounds',committee:'Committee size'})){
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
      try{
        const cfg=job()
        controls.committee.disabled=!names(cfg).includes('Committee')
        hint.textContent=cost(cfg)+' total labels per strategy · '+(2048-cost(cfg))+' images left in pool · '+names(cfg).length+' strategies.'
      }catch(e){hint.textContent=e.message}
    }
    for(const el of Object.values(controls))el.onchange=sync
    input.oninput=sync
    sync()
    const actions=toolbar(root),status=addEl(root,'p')
    for(const type of ['Job','Python','Notebook','Dependencies'])action(actions,'Export '+type,async()=>{
      try{
        const cfg=job()
        if(type==='Job')saveJSON('active-job.json',cfg)
        else if(type==='Dependencies')saveCode('requirements-active.txt',await (await asset('requirements-active.txt')).blob())
        else{
          const src=await (await asset('active_runner.py')).text()
          if(type==='Python')saveCode('active_runner.py',new Blob([runner(src,cfg)],{type:'text/plain'}))
          else saveJSON('active.ipynb',notebook(src,cfg,await (await asset('requirements-active.txt')).text()))
        }
        status.textContent='Exported '+type+' · '+cfg.method+' on '+cfg.dataset
      }catch(e){status.textContent=e.message}
    })
  }
  return {open,infer,plan,validate,check,area,first,cost,runner,notebook,predict,weights}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=active36
