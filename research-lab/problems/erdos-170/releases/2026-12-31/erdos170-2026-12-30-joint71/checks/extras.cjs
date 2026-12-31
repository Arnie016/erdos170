'use strict'
const fs=require("node:fs"),path=require("node:path")
const read=s=>fs.readFileSync(path.join(__dirname,'..',s),'utf8')
const dat=s=>JSON.parse(read('inputs/'+s+'.json'))
function assert(v){if(!v)throw Error("audit failed")}
let outer=dat("partial71"),pilot=dat("pilot71")
for(let o of [outer,pilot])assert(o.target==="6091/2500"&&o.rect===71)
assert(outer.box.flat().join(",")==="531375000,29375000,562750000,60750000")
const [lo,hi]=outer.box
const pad=[lo[0]-531000000,lo[1]-29000000,563000000-hi[0],61000000-hi[1]]
assert(pad.every(x=>Number.isSafeInteger(x)&&x>=250000&&x>11000&&2*x>9*55000+2000))
assert(outer.windows.length===27&&pilot.wins.length===27)
for(let j=0;j<27;j++){
  let disk=r=>[r[0],r[1],r[8]].map(x=>{assert(Number.isSafeInteger(x));return BigInt(x)})
  let [x,y,r]=disk(outer.windows[j]),[a,b,u]=disk(pilot.wins[j].p)
  assert(u>0n&&u<r&&y>r&&(x-a)**2n+(y-b)**2n<(r-u)**2n)
  if(j>0){let [s,_,v]=disk(outer.windows[j-1]);assert(s+v<x-r)}
}
let m=0,n=0
for(let j=0;j<2;j++){
  let proof=dat("band"+j),anchors=[...dat("band"+j+"a"),...dat("band"+j+"b")]
  assert(anchors.length===152&&proof.min6.length===152)
  let checks=read("logs/band"+j+".log").trim().split("\n")
  let marks=read("logs/bandMark"+j+".log").trim().split("\n")
  assert(checks.length===19&&marks.length===171)
  for(let k=0;k<19;k++){
    let p=checks[k].split(" ")
    assert(p.slice(0,5).join(" ")==="PASS band "+j+" chunk "+k)
    assert(BigInt(p[7])>BigInt([7238160,2937049][j])*10n**23n)
    assert(BigInt(p[14])<311n*10n**17n)
    for(let h=0;h<8;h++){
      let i=k*8+h,r=marks[k*9+h].split(" ")
      assert(r[0]===String(i)&&r.at(-1)===String(proof.min6[i]))
      m+=Number(r[3])
    }
    assert(marks[k*9+8].startsWith("PASS band "+j+" chunk "+k+" mark settings 8 "))
  }
}
for(let i=0;i<=3;i++){
 let lines=read("logs/mark"+i+".log").trim().split("\n")
 let v=dat("cell"+i).anchors.length
 assert(v===[16,10,10,6][i]&&lines.length===v+1)
 for(let r of lines.slice(0,-1))n+=Number(r.split(" ")[3])
}
assert(m===77852&&n===10768)
console.log("PASS case 71, 27 nested and disjoint disk pairs, ordered slab receipts and mark leaves",m,n)
for(let k of ["penalty","charge"]){
 let logs=[],log=(...v)=>logs.push(v.join(" "))
 if(k==="penalty")new Function("log",read("inputs/arithmetic.js")+"\n"+read("checks/penalty.js"))(log)
 else new Function("require","console",read("checks/charge.cjs"))(s=>dat("TWO-GAPS-ROW"),{log})
 assert(logs.join("\n")+"\n"===read("logs/"+k+".log"))
 console.log(k,"receipt match")
}
