'use strict'
const fs=require("node:fs"),path=require("node:path")
const read=name=>fs.readFileSync(path.join(__dirname,"..",name),"utf8")
const input=t=>JSON.parse(read("inputs/"+t+".json"))
const id=Number(process.argv[2]),chunk=Number(process.argv[3])
if(![0,1].includes(id)||!Number.isInteger(chunk)||chunk<0||chunk>9)throw Error("bad address")
let cert=input("band"+id),d=input("bridge"),seeds=input("seeds")
if(d.anchors.length!==80||d.min6[id].length!==80)throw Error("missing anchors")
cert.anchors=d.anchors
cert.min6=d.min6[id]
let logs=[]
for(let f of [read("inputs/arithmetic.js")+'\n'+read("checks/bridge.js"),read("checks/bandMark.js")])
 new Function("cert","raw","seeds","id","chunk","log",f)(cert,input("partial71").windows,seeds,id,chunk,(...v)=>logs.push(v.join(" ")))
let ref=read("logs/bridge"+id+".log").trimEnd().split("\n")
if(ref.length!==100||logs.length!==10||logs.join("\n")!==ref.slice(10*chunk,10*chunk+10).join("\n"))throw Error("bridge mismatch")
console.log("receipt match",logs[0])
