'use strict'
// Single bounded invocation per test. Load only the listed immutable proof inputs.
const fs=require("node:fs"),path=require("node:path")
const read=name=>fs.readFileSync(path.join(__dirname,'..',name),'utf8')
const parse=name=>JSON.parse(read('inputs/'+name+'.json'))
const cert=parse('witness'),raw=parse('partial71').windows,pilot=parse('pilot71').wins.map(w=>w.p)
const alt=parse('second'),freed=parse('free'),newdual=parse('allcoeff')
const receipts=['lower','restricted','upper'].map(tag=>{
 const txt=read('inputs/'+tag+'71.json')
 const charges=Array.from(txt.matchAll(/"star_charge"\s*:\s*(\d+)/g))
 if(charges.length!==Number(tag!=='upper'))throw Error('price encoding')
 const row=JSON.parse(txt),j=row.joint
 if(row.rect!==71||row.target!=='6091/2500'||j.word!=='1'.repeat(27))throw Error('wrong receipt')
 if(![row.shift||0,...j.T.flat(),j.margin,j.z].every(Number.isSafeInteger))throw Error("unsafe number")
 return [tag,charges[0]?.[1]||'0',row.shift||0,j.T,j.z,j.margin,j.bins]
})
const names={
 'windows':['windows'],'separate':['separate'],'feasible':['feasible'],
 'feasibleB':['windowB','feasibleB'],'separateB':['windowB','separateB'],
 'sides':['windowB','sides'],'projection':['projection'],'free':['free'],
 'near-windows':['near-windows'],'near-separate':['near-separate'],'near-B':['near-B'],
 'cross':['cross'],'bernstein':['bernstein'],'stability':['stability'],
 'C':['C'],'weighted':['weighted'],'aux':['windowB','aux'],'pair':['pair'],'row':[]
}
const name=process.argv[2]
if(!Object.hasOwn(names,name))throw Error('specify one of '+Object.keys(names))
let modules=names[name].slice()
if(!['bernstein','pair','row'].includes(name))modules.unshift(name==='free'?'arithmetic64':'arithmetic')
let lines=[]
const third=parse('third')
const env={third,row:parse('TWO-GAPS-ROW'),cert,raw,pilot,alt:name==='free'?freed:name==='C'?third:alt,newdual,receipts,log:(...v)=>lines.push(v.join(' '))}
const compiled=new Function(...Object.keys(env),modules.map(s=>read('checks/'+s+'.js')).join('\n'))
if(name==='row'){
 const out={log:env.log}
 new Function("suppliedRow","console",read("inputs/twogaps.js"))(env.row,out)
 let second=""
 new Function("console",read("inputs/homogeneous.js"))({log:s=>second=s})
 if(JSON.stringify(JSON.parse(second))!==JSON.stringify(env.row)) throw Error("row mismatch")
 env.log("PASS second archived generator matches entire saved row")
}else compiled(...Object.values(env))
let text=lines.join('\n')+'\n'
if(text!==read('logs/'+name+'.log'))throw Error("log mismatch: "+name+"\n"+text)
console.log(name,'PASS',lines.at(-1))
