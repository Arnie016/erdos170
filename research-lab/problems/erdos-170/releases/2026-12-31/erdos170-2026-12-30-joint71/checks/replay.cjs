'use strict'
// Single bounded invocation per test. Load only the listed immutable proof inputs.
const fs=require("node:fs"),path=require("node:path")
const read=name=>fs.readFileSync(path.join(__dirname,'..',name),'utf8')
const parse=name=>JSON.parse(read('inputs/'+name+'.json'))
const raw=parse("partial71").windows
function need(p){if(!p)throw Error("input/coverage mismatch")}
const [task,slab,part]=process.argv.slice(2)
const id=Number(slab),chunk=Number(part),lines=[]
const env={raw,log:(...v)=>lines.push(v.join(" "))}
let modules=[],ref
if(task==="X"){
const receipts=['lower','restricted','upper'].map(tag=>{
 const txt=read('inputs/'+tag+'71.json')
 const charges=Array.from(txt.matchAll(/"star_charge"\s*:\s*(\d+)/g))
 if(charges.length!==Number(tag!=='upper'))throw Error('price encoding')
 const row=JSON.parse(txt),j=row.joint
 if(row.rect!==71||row.target!=='6091/2500'||j.word!=='1'.repeat(27))throw Error('wrong receipt')
 if(![row.shift||0,...j.T.flat(),j.margin,j.z].every(Number.isSafeInteger))throw Error("unsafe number")
 return [tag,charges[0]?.[1]||'0',row.shift||0,j.T,j.z,j.margin,j.bins]
})

  env.receipts=receipts
  env.pilot=parse('pilot71').wins.map(w=>w.p)
  env.alt=parse('X')
  modules=["inputs/arithmetic64.js","checks/X.js"]
  ref=read("logs/X.log")
}else{
  need(["joint","mark","band","bandMark"].includes(task))
  const narrow=task.startsWith("band")
  need(Number.isInteger(id)&&id>=0&&id<(narrow?2:4))
  env.id=id
  if(task==="band"||task==="joint")modules.push("inputs/arithmetic.js")
  modules.push("checks/"+task+".js")
  ref=read("logs/"+task+id+".log")
  if(narrow){
    need(Number.isInteger(chunk)&&chunk>=0&&chunk<19)
    env.chunk=chunk
    let c=parse("band"+id)
    c.anchors=[...parse("band"+id+"a"),...parse("band"+id+"b")]
    env.cert=c
    let size=task==="band"?1:9
    let logs=ref.trimEnd().split("\n")
    need(logs.length===size*19)
    ref=logs.slice(size*chunk,size*(chunk+1)).join("\n")+"\n"
  }else{
    env.cert=parse("cell"+id)
  }
}
new Function(...Object.keys(env),modules.map(read).join("\n"))(...Object.values(env))
let actual=lines.join("\n")+"\n"
if(actual!==ref)throw Error("receipt mismatch for "+task+"\n"+actual)
console.log("receipt match",task,lines.at(-1))
