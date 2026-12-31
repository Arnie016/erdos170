// No file access. Run as node checks/twogaps.js.
// Exact rational verification of the separated interval bounds. Input probabilities are mathematical variables.
"use strict";
function gcd(a,b){a=a<0n?-a:a;while(b)[a,b]=[b,a%b];return a}
function q(x){
 if(Array.isArray(x))return x;
 if(typeof x==="number"&&!Number.isSafeInteger(x))throw Error("use a fraction");
 let [a,b=1n]=String(x).split("/").map(BigInt);
 if(b<=0n)throw Error("denominator");
 let d=gcd(a,b);return [a/d,b/d]
}
function neg(x){let [a,b]=q(x);return [-a,b]}
function add(...xs){return xs.map(q).reduce(([a,b],[c,d])=>q((a*d+b*c)+"/"+b*d),q(0))}
function mul(...xs){return xs.map(q).reduce(([a,b],[c,d])=>q((a*c)+"/"+b*d),q(1))}
function div(x,y){let [a,b]=q(y);if(a<=0n)throw Error("division");return mul(x,[b,a])}
function pow(x,n){let [a,b]=q(x);return [a**BigInt(n),b**BigInt(n)]}
function lt(x,y){if(add(y,neg(x))[0]<=0n)throw Error("expected "+q(x)+" < "+q(y))}
function same(x,y){if(add(x,neg(y))[0]!==0n)throw Error("mismatch")}
function str(x){return q(x).join("/")}
// The helper rational arithmetic is shared with annulus2.js. This is a different kernel.
const r="1/1000000000",tau="1/10000",f="2/100000",h="167/24000",c=mul(11,h)
const M="8/5",U="1/500",T="2239/500",m=1890,w=div(f,2),step=mul(2,f)
const area=mul(m,w),span=add(mul(m-1,step),w)
same(area,"189/10000"); lt(span,c);lt(mul(T,add("501/500",span)),6)
same(add(step,neg(w)),mul(3,w))
const var12=add(pow(w,2),mul(m*m-1,pow(step,2)))
lt(mul(pow(T,2),var12),mul(24,"5/1000"))
const b2=div("22/7",mul(2,T,pow("995/1000",2)))
// With W unchanged, the rest of the linear bound in comb.js is identical.
same(area,"189/10000");same(span,"7557/100000")
for(let j of [0,2]){
 same(add(mul(j,step),w),mul(j===0?1:9,w))
 same(add(mul(j+1,step),neg(w)),mul(j===0?3:11,w))
}
console.log("area, span, 12 variance",...[area,span,var12].map(str))
let b=div(1,1000),lower="198/100000",Mtotal=q(0)
let edges=[]
for(let [v,p,lo,hi] of [[1,"1/100000000","4/1000","6/1000"],[5,"9/100000000","1/1000","21/10000"]]){
 let l=mul(f,v,add(1,neg(b))),u=mul(f,v,add(1,b))
 lt(r,l);lt(u,h);lt(mul(add(v,"-1/2"),f),l);lt(u,mul(add(v,"1/2"),f))
 let min=div(mul(lower,p,2),pow(mul(T,u),2)),max=div(mul(U,p),mul(9,pow(l,2)))
 lt(lo,min);lt(max,hi)
 edges.push([l,u]);Mtotal=add(Mtotal,max)
 console.log("band",v,"bounds",str(min),str(max))
}
lt(mul(3,edges[0][1]),edges[1][0]);lt("15/1000",mul(20,"1/1000"))
lt(Mtotal,"8/1000")
lt(pow("62/100",2),add("1091/2500","-4/100",neg(Mtotal)))
lt("5/1000",add("1091/2500","-1/3",mul(-2,add("4/100",Mtotal))))
let a=div(r,f),C=400400000n,B="38/5",x=div(h,f),eps=div(1,10n**40n)
function R(v){return mul(pow(add(1,neg(v)),6),pow(add(1,neg(div(v,5))),8))}
function off(v){return mul(C,pow(v,2),R(v))}
lt(add(1,mul(B,a)),mul(C,pow(a,2)));lt(B,mul(2,C,a))
for(let X of [a,"1/2","3/2","9/2","11/2"])lt(1,off(X))
lt("11/2",x)
let cap1=mul(C,pow("1001/1000",2),pow(b,6))
let cap5=mul(C,pow("5005/1000",2),pow("4005/1000",6),pow(b,8))
lt(cap1,div(1,10n**9n));lt(cap5,div(1,10n**9n))
let corr=mul(add(1,mul(C,pow(x,16))),pow(div("5005/1000",x),16),2,eps,3000)
lt(corr,div(1,10n**16n))
lt(mul(Mtotal,add(1,mul(21,add(div(1,10n**9n),corr)))),"8/1000")
function bin(n,k){if(k<0||k>n)return 0n;let v=1n;for(let i=1;i<=k;i++)v=v*BigInt(n-i+1)/BigInt(i);return v}
function fac(n){let v=1n;for(let i=1;i<=n;i++)v*=BigInt(i);return v}
let raw=[]
for(let k=0;k<=14;k++){
 let ck=q(0)
 for(let j=0;j<=8;j++)ck=add(ck,mul(bin(6,k-j),bin(8,j),pow("-1/5",j), (k-j)%2?-1:1))
 raw.push(ck)
}
function coef(i){return raw[i]||q(0)}
const coefficientRows={}
for(let which of ["outer","total"]){
 let V=[],D0=[]
 for(let k=0;k<=16;k++){
  let a=mul(C,coef(k-2))
  if(which==="total")a=add(a,neg(mul(B,coef(k-1))),neg(coef(k)),k===0?1:0)
  V.push(mul(a,pow(x,k)))
  D0.push(!k||k%2?q(0):div(mul(k%4===2?1:-1,pow(mul(T,h),k)),fac(k)))
 }
function bern(a,i){
 return add(...a.slice(0,i+1).map((u,k)=>mul(u,div(bin(i,k),bin(16,k)))))
}
let row=[]
for(let i=0;i<=16;i++){
 let b=bern(V,i),d=bern(D0,i)
 if(i<2){same(b,0);same(d,0);continue}
 if(i===16){lt(0,b);d=add(d,neg(eps));lt("1/3000",d)}
 lt("1/1000000",d)
 row.push(div(b,d))
}
for(let j=0;j<=16;j++){
 let t=mul(x,div(j,16))
 let v=which==="outer"?off(t):add(1,mul(R(t),add(mul(C,pow(t,2)),neg(mul(B,t)),-1)))
 same(v,add(...V.map((a,k)=>mul(a,pow(div(j,16),k)))))
}
coefficientRows[which]=row
let top=row.map(([a,b])=>(a<0n?-a:a)/b).reduce((x,y)=>x>y?x:y)
console.log(which,"max price integer part",String(top))
}
console.log("PASS all single gaps of ratio three miss one band, two-gap linear charge <.008 vs .015")
// Optional exact comparison when the saved independent row is provided.
if(typeof suppliedRow!=="undefined"){
 same(suppliedRow.threshold,"3/200")
 same(suppliedRow.starAtMost,"93/500")
 same(suppliedRow.cells1Through10,105)
 same(suppliedRow.remainingAndStar,0)
 if(suppliedRow.relation!==">")throw Error("wrong strictness")
 for(let i=2;i<=16;i++){
  let e=div(add(coefficientRows.total[i-2],mul(20,coefficientRows.outer[i-2])),500)
  same(suppliedRow.cell0ByIndex[i],e)
 }
 console.log("PASS all 15 independent fractions and remaining row parameters")
}
