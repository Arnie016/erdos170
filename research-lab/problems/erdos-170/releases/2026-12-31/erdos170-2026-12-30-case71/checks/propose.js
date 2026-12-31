'use strict'
// Exploratory proposals only. No acceptance test uses floating point or this generator.
const W=require('../inputs/partial71.json').windows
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
function solve(A,b){
 let n=A.length,M=A.map((row,i)=>[...row,b[i]])
 for(let i=0;i<n;i++){
 let t=i
 for(let j=i+1;j<n;j++)if(Math.abs(M[j][i])>Math.abs(M[t][i]))t=j
 ;[M[t],M[i]]=[M[i],M[t]]
 let p=M[i][i];if(Math.abs(p)<1e-15) throw Error("singular")
 for(let j=i;j<=n;j++)M[i][j]/=p
 for(let k=0;k<n;k++)if(k!==i){let a=M[k][i];for(let j=i;j<=n;j++)M[k][j]-=a*M[i][j]}
 }
 return M.map(r=>r[n])
}
function tryGrid(Z,s,n=Z.length*2+3,alpha=.82){
 let X=Array.from({length:n},(_,i)=>i/(n-1)),C=X.map(x=>column(x,Z)),phi=Math.sqrt(delta*s/R),p=solve(C[0].map((_,j)=>C.map(c=>c[j])),[1,phi*Math.cos(alpha),phi*Math.sin(alpha),...Z.flatMap(()=>[0,0])])
 return [Math.min(...p),Math.max(...p),p.filter(q=>q<0).length,p]
}
function dual(C,b){
 let n=C.length,m=b.length
 let basis=Array.from({length:m-1},(_,i)=>Math.floor(i*(n-1)/(m-1)));basis.push(n)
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
 for(let step=0;step<1500;step++){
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
function full(Z,s,angle=.82,n=401,X=null){
 X=X||Array.from({length:n},(_,i)=>i/(n-1))
 let phi=Math.sqrt(s*delta/R),C=X.map(x=>column(x,Z)),b=[1,phi*Math.cos(angle),phi*Math.sin(angle),...Z.flatMap(()=>[0,0])]
 return dual(C,b)
}

function predict(W){
 let Z=[],D=[]
 for(let i=0;i<=8;i++){
 let t=i/8,s=.082+.104*t,law=[[.078,.22+.21*t],[.102,.698-.314*t]],A=roots(W,law)
 Z.push(A.map(z=>z.map(x=>Math.round(x*1e12))))
 D.push(full(A.slice(0,16),s,.92,951).u.slice(1).map(v=>Math.round(v*1e10)))
 }
 let s=.134,L=[[.078,.325],[.102,.541-1e-7],[.00002,1e-8],[.00012,9e-8]],n=107
 let J=full(roots(W,L).slice(0,15),s,Math.atan2(243000,190951),n)
 return {centers12:Z,dual10:D,primal:J.p.map(([j])=>j)}
}
console.log(JSON.stringify(predict(W)))
