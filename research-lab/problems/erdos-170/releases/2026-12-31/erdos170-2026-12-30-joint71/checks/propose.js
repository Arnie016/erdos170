"use strict"
// Floating point proposals. Rejection or acceptance is entirely in separate checks.
const Win=require('../inputs/partial71.json').windows
const T=4.478,R=6091/2500,delta=R-2+2*Math.sin(T)/T
const sum=(a,b)=>[a[0]+b[0],a[1]+b[1]],sc=(a,t)=>[a[0]*t,a[1]*t],sub=(a,b)=>sum(a,sc(b,-1)),mul=(a,b)=>[a[0]*b[0]-a[1]*b[1],a[1]*b[0]+a[0]*b[1]], inv=a=>sc([a[0],-a[1]],1/(a[0]**2+a[1]**2)),cpx=(x,y)=>[Math.cos(x)*Math.exp(-y),Math.sin(x)*Math.exp(-y)],cos=([x,y])=>[Math.cos(x)*Math.cosh(y),-Math.sin(x)*Math.sinh(y)],sin=([x,y])=>[Math.sin(x)*Math.cosh(y),Math.cos(x)*Math.sinh(y)]
function func(z,law){
 let u=inv(z),b=sc(mul(sin(z),u),2),v=sum([R-2,0],b),d=mul(sub(sc(cos(z),2),b),u)
 for(let [x,p] of law){
 let h=delta*p/(2*Math.sin(T*x/2)**2)
 v=sub(v,sc(sub([1,0],cos(sc(z,x))),h))
 d=sub(d,sc(sin(sc(z,x)),x*h))
 }
 return [v,d]
}
function roots(wins,law){return wins.map(w=>{let z=[w[0]/1e9,w[1]/1e9]; for(let k=0;k<6;k++){let [v,d]=func(z,law);z=sub(z,mul(v,inv(d)))}return z})}
function law71(s){let t=(s-.082)/.104;return [[.078,.220+.210*t],[.102,.698-.314*t-1e-7],[.000049,1e-7]]}
function column(x,Z){return [1,Math.cos(T*x),Math.sin(T*x),...Z.flatMap(([a,b])=>cpx(a*(1-x),b*(1-x)))]}
function dual(C,b,mn=C.length){
 let n=C.length,m=b.length
 let basis=Array.from({length:m-1},(_,i)=>Math.floor(i*(mn-1)/(m-1)));basis.push(n)
 const S=n+1+m+1
 let A=Array.from({length:m+1},(_,j)=>{let r=new Float64Array(S);if(j===m)r[n]=-1;else{
 for(let i=0;i<n;i++){r[i]=C[i][j];r[n]+=C[i][j]/n}
 r[n+1+j]=1;r[S-1]=b[j]
 }return r})
 function pivot(i,t){
 let r=A[i],p=r[t]; if(Math.abs(p)<1e-12)throw Error('singular '+i)
 for(let j=0;j<S;j++) r[j]/=p
 for(let k=0;k<=m;k++) if(k!==i){
 let f=A[k],c=f[t];if(c)for(let j=0;j<S;j++) f[j]-=c*r[j]
 }
 basis[i]=t
 }
 for(let i=0;i<m;i++){
 let t=basis[i],p=i
 for(let j=i+1;j<m;j++)if(Math.abs(A[j][t])>Math.abs(A[p][t]))p=j
 ;[A[i],A[p]]=[A[p],A[i]];pivot(i,t)
 }
 let cost=A[m]
 for(let step=0;step<3000;step++){
 let v=-1e-10,i=-1
 for(let j=0;j<m;j++) if(basis[j]!==n&&A[j][S-1]<v){i=j;v=A[j][S-1]}
 if(i<0){return {step,value:cost[S-1],u:Array.from(cost.slice(n+1,S-1)),p:basis.map((id,j)=>[id,A[j][S-1]]),min:Math.min(...cost.slice(0,n))}}
 let best=Infinity,t=-1
 for(let j=0;j<n;j++) if(A[i][j]<-1e-9){let c=Math.max(0,cost[j])/-A[i][j];if(c<best){t=j;best=c}}
 if(t<0)throw Error('no pivot')
 pivot(i,t)
 }
 throw Error('cycle')
}
function mix(a,b,f){
 let M=new Map;for(let [t,p] of a)M.set(t,p*(1-f));for(let [t,p] of b)M.set(t,(M.get(t)||0)+f*p);return Array.from(M).filter(([t,p])=>p>1e-12)
}
function evalDual(x,Z,u){
 let v=Math.cos(x*T)*u[1]+Math.sin(x*T)*u[2];
 for(let j=0;j<Z.length;j++){
 let y=1-x,a=Z[j][0]*y,s=Math.exp(-Z[j][1]*y)
 v+=s*(u[2*j+3]*Math.cos(a)+u[2*j+4]*Math.sin(a))
 }
 return v
}
function low(Z,u,n=2500){let k=0,m=Infinity;for(let i=0;i<=n;i++){let t=evalDual(i/n,Z,u);if(t<m){m=t;k=i}}return [m,k/n]}

let laws=[[[.078,.22],[.102,.698]],[[.078,.43],[.102,.384]],[[.07,.28865],[.1105,.5958999],[.0001,1e-7]],[[.077,.2663],[.109,.6386999],[.00002,1e-8],[.0001,9e-8]]]
function join(ls,n=231){
 let Zs=ls.map(l=>roots(Win,l));
 let C=Zs.flatMap(Z=>Array.from({length:n},(_,i)=>column(i/(n-1),Z)))
 let b=[1,.02854*Math.sqrt(.186)*Math.cos(.88),.02854*Math.sqrt(.186)*Math.sin(.88),...Zs[0].flatMap(()=>[0,0])]
 let res=dual(C,b,n)
 let cost=Math.hypot(res.u[1],res.u[2])*.02854*Math.sqrt(.186)
 return {c:res.u,steps:res.step,cost,obj:res.value,mins:Zs.map(Z=>low(Z,res.u,1001)[0]-cost),sum:Zs[0].reduce((s,z,j)=>s+Math.hypot(...res.u.slice(3+2*j,5+2*j)),0)}
}
// labels = laws[0], laws[1], B, C, E, and D
const E=[[.085,.79],[.98,.105]]
const D=[[.01,.048],[.102,.859]]
const L= laws.concat([E])
let mixd=(t,l)=>mix(l,D,t)
function slab(i,n){
 return [i/n,(i+1)/n].flatMap(t=>t===1?[D]:L.map(l=>mixd(t,l)))
}

function lawsFor(a,b,e0,e1){
 let vs=[]
 for(let d of [a,b])for(let e of [e0,e1]){
  for(let k=0;k<4;k++){
   if(e===1&&k!==0||d===1&&(k!==0||e!==e0))continue
   vs.push([d,e,k])
  }
 }
 return vs
}
function param([d,e,k]){return mixd(d,mix(laws[k],E,e))}
function candidate(args,t){
 let vs=lawsFor(...args),ls=vs.map(param)
 let {c,steps,mins,obj}=join(ls,t)
 let leaf={box:args,anchors:vs.map(v=>[...v,roots(Win,param(v)).map(z=>z.map(x=>Math.round(x*1e12)))]),coeff:c.slice(1).map(x=>Math.round(x*1e10))}
 return {leaf,c,ls,mins,steps,obj}
}
function proposed(index){
 let [d,e,a,b,n]=[[0,.25,0,.5,667],[0,.25,.5,1,667],[.25,.5,0,1,715],[.5,1,0,1,715]][index]
 let {leaf,c,ls}=candidate([d,e,a,b],n)
 const cap=Math.hypot(c[1],c[2])*.02854*Math.sqrt(.186)
 leaf.min6=ls.map(l=>Math.floor((low(roots(Win,l),c,32768)[0]-cap)*1e6)-1250)
 return leaf
}

console.log(JSON.stringify(proposed(Number(process.argv[2]))))
