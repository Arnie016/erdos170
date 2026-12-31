'use strict'
// Changes exist only in the parsed copy. No file write.
const fs=require("node:fs"),path=require("node:path")
const read=s=>fs.readFileSync(path.join(__dirname,"..",s),"utf8")
const get=s=>JSON.parse(read("inputs/"+s+".json"))
const raw=get("partial71").windows
function reject(test,source,modify,expected){
  let cert=get("band0")
  cert.anchors=get("band0a").concat(get("band0b"))
  modify(cert)
  let fn=new Function("cert","raw","id","chunk","log",source)
  try{fn(cert,raw,0,0,()=>{})}catch(e){
     if(e.message!==expected)throw e
     console.log("REJECT",test,expected)
     return
  }
  throw Error("accepted bad copy "+test)
}
const band=read("inputs/arithmetic.js")+"\n"+read("checks/band.js")
reject("missing vertex",band,c=>c.anchors.pop(),"assertion")
reject("borrow last zero from another law",band,c=>c.anchors[0][3][26]=c.anchors[1][3][26],"center residual")
reject("inflate slope",band,c=>c.floors[0][1]=500,"slope")
reject("inflate minimum",read("checks/bandMark.js"),c=>c.min6[0]=990000,"Bernstein verification failed")
