// Public dataset discovery. Network requests only follow an explicit user action.
const discovery14=(()=>{
  const openml='https://www.openml.org'
  const github='https://raw.githubusercontent.com/'
  const max=12*1024*1024
  const formats={csv:'csv',tsv:'tsv',json:'json',jsonl:'jsonl',ndjson:'jsonl',arff:'arff'}
  const validName=s=>/^[a-z0-9][a-z0-9._-]{0,79}$/i.test(s)
  const validPath=path=>path.split('/').every(s=>/^[\w .+-]{1,160}$/.test(s)&&s!=='.'&&s!=='..')
  const formatOf=path=>formats[/\.(csv|tsv|json|jsonl|ndjson|arff)$/i.exec(path)?.[1].toLowerCase()]
  const idRef=id=>({type:'id',id,label:'OpenML #'+id})
  const nameRef=name=>({type:'name',name,label:'OpenML search · '+name})
  function parse(input){
    const s=input.trim()
    if(/^[1-9]\d{0,7}$/.test(s))return idRef(s)
    if(validName(s))return nameRef(s)
    if(!/^https:\/\//i.test(s)||/[\\#]/.test(s))return
    let u,path
    try{u=new URL(s);path=decodeURIComponent(u.pathname.slice(1)).replace(/\/$/,'')}catch{return}
    if(u.username||u.password||u.port||!validPath(path))return
    if(['www.openml.org','openml.org'].includes(u.hostname)){
      if(path==='search'&&u.searchParams.get('type')==='data'&&/^[1-9]\d{0,7}$/.test(u.searchParams.get('id')))
        return idRef(u.searchParams.get('id'))
      const id=path.match(/^(?:d|search\/type\/data|datasets?)\/([1-9]\d{0,7})$/)?.[1]
      if(id)return idRef(id)
    }
    if(u.search)return
    const [owner,repo,...rest]=path.split('/')
    if(!owner||!repo||!validName(owner)||!validName(repo))return
    const project=owner+'/'+repo
    if(u.hostname==='github.com'){
      if(!rest.length)return {type:'repo',project,label:'GitHub · '+project}
      if(!['blob','raw'].includes(rest.shift()))return
    }else if(u.hostname!=='raw.githubusercontent.com')return
    const format=formatOf(path)
    if(rest.length<2||!format)return
    return {type:'file',format,url:github+project+'/'+rest.map(encodeURIComponent).join('/'),
      label:project+'/'+rest.join('/'),filename:rest.at(-1)}
  }
  function detect(text){
    const refs=new Map()
    const add=r=>{if(r&&refs.size<20)refs.set(r.label.toLowerCase(),r)}
    for(const m of text.matchAll(/\bOpenML\s*(?:data[ -]?set\s*)?(?:ID|DID|number)?\s*[:=#-]?\s*([1-9]\d{0,7})\b/gi))add(idRef(m[1]))
    for(const m of text.matchAll(/https:\/\/[^\s<>"']+/gi))add(parse(m[0].replace(/[.,;)\]]+$/,'')))
    const cleaned=text.replace(/https?:\/\/\S+/gi,' ')
    const stop=/^(?:the|a|an|was|is|used|available|our|this|full|same|public|each|training|test|original|following|these|that|real|benchmark|entire|standard|from|on|first|second|third|new|input|output|sample|classification|regression|validation|data|final|raw|tabular|custom|openml|uci|one|large|small|we|two|and|of|for|other|source|link|at|can|download|all)$/i
    for(const re of [/\b([a-z][\w-]{1,59})\s+data[ -]?set\b/gi,/\bdata[ -]?set\s*(?:named|called|:|=)\s*["']?([a-z][\w-]{1,59})/gi]){
      for(const m of cleaned.matchAll(re))if(!stop.test(m[1]))add(nameRef(m[1].toLowerCase()))
    }
    return [...refs.values()]
  }
  async function read(url,signal,limit=max,fallback){
    const options={signal,credentials:'omit',redirect:'error',referrerPolicy:'no-referrer',cache:'no-store'}
    let res
    try{res=await fetch(url,options)}
    catch(e){
      if(!fallback||signal?.aborted)throw e
      res=await fetch('/demo/openml/'+fallback,options)
    }
    if(res.status===413)throw Error('Dataset or metadata exceeds the size limit.')
    if(!res.ok||!res.body)throw Error('Source unavailable (HTTP '+res.status+'). Check access, dataset ID or rate limits.')
    const reader=res.body.getReader(),chunks=[]
    let size=0
    function check(n){
      if(n>limit){
        reader.cancel().catch(()=>{})
        throw Error(limit===max?'Dataset exceeds 12 MB.':'Search response too large. Use a direct file link.')
      }
    }
    check(Number(res.headers.get('content-length')))
    while(true){
      const {done,value}=await reader.read()
      if(done)break
      size+=value.length;check(size);chunks.push(value)
    }
    const blob=new Blob(chunks)
    if(!size||/^\s*(?:<!doctype html|<html|version https:\/\/git-lfs)/i.test(await blob.slice(0,256).text()))throw Error('Expected a public data file. Received an empty file, web page or large file pointer.')
    return blob
  }
  const json=async(url,signal,fallback)=>JSON.parse(await (await read(url,signal,2000000,fallback)).text())
  async function search(ref,signal){
    if(ref.type==='name'){
      const info=await json(openml+'/api/v1/json/data/list/data_name/'+ref.name+'/limit/25',signal,'name/'+ref.name)
      const records=info.data?.dataset||[]
      return records.filter(d=>d.status==='active'&&String(d.name).toLowerCase()===ref.name.toLowerCase()&&/^[1-9]\d{0,7}$/.test(d.did)&&/^arff$/i.test(d.format)).map(d=>{
        const rows=d.quality?.find(q=>q.name==='NumberOfInstances')?.value
        return {...idRef(String(d.did)),unique:records.length===1,query:ref.name,label:d.name+' v'+d.version+' · OpenML #'+d.did+(rows?' · '+rows+' rows':'')}
      })
    }
    if(ref.type!=='repo')throw Error('Choose a repository or OpenML name.')
    const info=await json('https://api.github.com/repos/'+ref.project+'/git/trees/HEAD?recursive=1',signal)
    if(!/^[a-f0-9]{40}$/.test(info.sha))throw Error('Missing GitHub revision.')
    return info.tree.filter(item=>item.type==='blob'&&item.size>0&&item.size<=max&&validPath(item.path)&&formatOf(item.path)&&!/(^|\/)(package(-lock)?|tsconfig|composer)\.json$/i.test(item.path))
      .sort((a,b)=>Number(/\.json$/i.test(a.path))-Number(/\.json$/i.test(b.path)))
      .slice(0,50).map(item=>({...parse(github+ref.project+'/'+info.sha+'/'+item.path),
        label:item.path+' · '+Math.ceil(item.size/1024)+' KB',revision:info.sha}))
  }
  async function download(ref,signal){
    let src
    if(ref.type==='id'){
      const id=ref.id
      const d=(await json(openml+'/api/v1/json/data/'+id,signal,'id/'+id)).data_set_description
      if(ref.query&&d?.name?.toLowerCase()!==ref.query.toLowerCase())throw Error('Dataset name changed. Review the source.')
      if(!d||String(d.id)!==id||d.visibility!=='public'||d.status!=='active'||!/^arff$/i.test(d.format))
        throw Error('This OpenML record is unavailable, restricted or outside the supported ARFF format.')
      const dir=Math.floor(Number(id)/10000).toString().padStart(4,'0')+'/'+id.padStart(4,'0')
      src={...ref,label:d.name+' v'+d.version+' · OpenML #'+id,license:d.licence||'unspecified',
        target:d.default_target_attribute,format:'arff',filename:'openml-'+id+'.arff',
        url:openml+'/s3/datasets/'+dir+'/dataset_'+id+'.arff'}
    }else if(ref.type==='file'&&parse(ref.url)?.url===ref.url)src={...ref}
    else throw Error('Use a public OpenML ID or GitHub data file.')
    const blob=await read(src.url,signal,max,src.type==='id'?'file/'+src.id:null)
    const file=new File([blob],src.filename)
    if(src.format==='csv'){
      const header=(await blob.slice(0,8192).text()).split(/\r?\n/)[0]
      if(!header.includes(',')&&header.includes(';'))src.format='semicolon'
    }
    return {file,src:{...src,bytes:blob.size,retrieved:new Date().toISOString()}}
  }
  return {detect,parse,search,download}
})()
