// No file access. Run as node checks/comb.js.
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
const r="1/1000000000",tau="1/10000",f="6/100000",h="167/24000",c=mul(11,h)
const M="8/5",U="1/500",T="2239/500",m=630,w=div(f,2),step=mul(2,f)
const area=mul(m,w),span=add(mul(m-1,step),w)
same(area,"189/10000"); lt(span,c);lt(mul(T,add("501/500",span)),6)
same(add(step,neg(w)),mul(3,w))
const var12=add(pow(w,2),mul(m*m-1,pow(step,2)))
lt(mul(pow(T,2),var12),mul(24,"5/1000"))
const smax="186/1000",E="9/1000",F="2/100000"
const K=add("1091/2500",neg(E),"-35/1000"),P=add(K,neg(mul(2,tau,M)))
const N=add(1,div(add(mul(tau,M),F),area))
lt(div(mul("22/7",N),mul(2,T)),pow(mul("995/1000","599/1000"),2))
lt(mul(U,smax),pow("193/10000",2))
let D=add(U,div(mul(12,r,M),tau))
function bound(a){return add("193/10000","599/1000",mul(T,r,M),div(D,a))}
lt(mul(M,"24/100"),K);lt(bound("24/100"),"628/1000")
lt(mul("628/1000","62/100"),P)
lt(bound("62/100"),"623/1000");lt(pow("623/1000",2),P)
console.log("area span variance*12",...[area,span,var12].map(str))
console.log("K P N D",...[K,P,N,D].map(str),"anchor caps",str(bound("24/100")),str(bound("62/100")))
const a=div(r,f),C=3603600000n,x=div(h,f),z="7/6",eps=div(1,10n**40n)
same(a,"1/60000")
lt(1,x);lt(add(1,mul(14,a)),mul(C,pow(a,2)));lt(14,mul(2,C,a))
function off(v){return mul(C,pow(v,2),pow(add(v,-1),14))}
lt(1,off(a));lt(1,off("1/2"));lt(1,off("3/2"))
let correction=mul(add(1,mul(C,pow(x,16))),pow(div(z,x),16),2,eps,3000)
lt(correction,div(1,10n**20n))
let common=div(mul(U,"1/10000000"),mul(9,pow("5/100000",2)))
let out=add(mul(common,correction),
 div(mul(U,"1/10000000",C),mul(9,pow(f,2),15,pow(6,14))))
lt(out,"19/1000000");lt(out,F);lt(add(out,common),E)
console.log("outer charge <19/10^6 and total charge <.009")
function bin(n,k){if(k<0||k>n)return 0n;let v=1n;for(let i=1;i<=k;i++)v=v*BigInt(n-i+1)/BigInt(i);return v}
function fac(n){let v=1n;for(let i=1;i<=n;i++)v*=BigInt(i);return v}
for(let which of ["outer","total"]){
 let V=[],D0=[]
 for(let k=0;k<=16;k++){
  let a=(k%2?-1n:1n)*(C*bin(14,k-2)+(which==="outer"?0n:14n*bin(14,k-1)-bin(14,k)))+(k===0&&which==="total"?1n:0n)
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
 let v=which==="outer"?off(t):add(1,mul(pow(add(t,-1),14),add(mul(C,pow(t,2)),mul(-14,t),-1)))
 same(v,add(...V.map((a,k)=>mul(a,pow(div(j,16),k)))))
}
let top=row.map(([a,b])=>(a<0n?-a:a)/b).reduce((x,y)=>x>y?x:y)
console.log(which,"max absolute price, integer part",String(top))
}
console.log("PASS disjunction constants, orthogonal gap of comb, both polynomial rows")
// Stronger: one linear condition, no disjunctive splitting.
const threshold="15/1000",b2=div("22/7",mul(2,T,pow("995/1000",2)))
const Nmax=add(1,div(add(mul(tau,M),div(threshold,20)),area))
const kmin=add("1091/2500","-35/1000",neg(threshold))
const pmin=add(kmin,neg(mul(2,tau,M)))
lt(mul(M,"24/100"),kmin)
lt(mul(b2,Nmax),pow("61/100",2))
lt(add("193/10000","61/100",mul(T,r,M),div(D,"24/100")),"64/100")
lt(mul("64/100","60/100"),pmin)
lt(add("193/10000",mul(T,r,M),div(D,"60/100")),"23/1000")
const l=mul(b2,add(1,div("23/1000","6/10")))
const intercept=add(mul(l,add(1,div(mul(tau,M),area))),mul("23/1000","623/1000"))
lt(div(l,area),20);lt(intercept,"386/1000");lt("386/1000",pmin)
lt(add(common,mul(21,out)),"94/10000")
console.log("affine majorant intercept and slope",str(intercept),str(div(l,area)))
console.log("PASS required linear charge >.015, model charge <.0094")
