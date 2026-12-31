"use strict"
// Floating point proposals. Rejection or acceptance is entirely in separate checks.
const Win=require("../inputs/partial71.json").windows
const id=Number(process.argv[2])
if(id!==0&&id!==1)throw Error("slab 0 or 1")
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


const Ht=(t,w)=>((T/w)*Math.sin(w*t/2)/Math.sin(T*t/2))**2

function virtualGrid(L=.07,H=.112,m=3,r=6,af=.8,bf=.4,dx=0,qq=[.814,.918],xx=[.531,.563],yy=[.029,.061]){
 let lo=L+dx,hi=H-dx,mid=(lo+hi)/2
 let fac=(n)=>n>0?n*fac(n-1):1,bin=(n,k)=>fac(n)/fac(k)/fac(n-k)
 let V=Array.from({length:r+1},(_,i)=>Array.from({length:r+1},(_,j)=>bin(r,j)*(i/r)**j*(1-i/r)**(r-j)))
 for(let i=0;i<=r;i++)V[i]=V[i].concat(Array.from({length:r+1},(_,k)=>+(i===k)))
 for(let i=0;i<=r;i++){
 let q=V[i][i];V[i]=V[i].map(v=>v/q)
 for(let j=0;j<=r;j++)if(j!==i){let v=V[j][i]; V[j]=V[j].map((x,k)=>x-v*V[i][k])}
 }
 V=V.map(v=>v.slice(r+1))
 let G=[]
 for(let c=0;c<m;c++)for(let k=(c?1:0);k<=r;k++){
 let vs=V[k].map((f,j)=>[L+(H-L)*(c+j/r)/m,f]).filter(([t,p])=>Math.abs(p)>1e-10)
 vs=vs.map(([t,p])=>[t,p*(1-Math.cos(T*t))])
 let d=vs.reduce((s,[t,p])=>s+p,0)
 vs=vs.map(([t,p])=>[t,p/d])
 let [h0,h1]=[25,57].map(w=>vs.reduce((s,[t,p])=>s+p*Ht(t,w),0))
 let a=Ht(lo,25)-Ht(hi,25),b=Ht(lo,57)-Ht(hi,57),cc=Ht(mid,25)-Ht(hi,25),dd=Ht(mid,57)-Ht(hi,57)
 for(let q of qq)for(let x of xx)for(let y of yy){
 let X=x-q*h0,Y=y-q*h1,B=bf*(Y*a-X*b)/(a*dd-b*cc),A=(af*X-B*cc)/a
 G.push([...vs.map(([t,p])=>[t,p*q]),[lo,A],[mid,B],[hi,-A-B]])
 }
 }
 return G
}
function exchange(Z, it=12,n=417,alpha=.83,verbose=false){
 let C=Array.from({length:n},(_,k)=>column(k/(n-1),Z[0])),b=[1,.02854*Math.sqrt(starTop)*Math.cos(alpha),.02854*Math.sqrt(starTop)*Math.sin(alpha),...Z[0].flatMap(()=>[0,0])]
 let best=-1,bc
 for(let count=0;count<it;count++){
 let {u,step}=dual(C,b,n),cap=.02854*Math.sqrt(starTop)*Math.hypot(u[1],u[2])
 let loss=new Map, minimum=Infinity
 for(let i=0;i<Z.length;i++){
 let N=384,w=Z[i],a0=1e6,a1=1e6,lo=0
 let p=w.map(([x,y])=>cpx(x/N,y/N)),z=w.map(()=>[1,0])
 function add(f,k){
 let q=Math.round(k/4)
 if(!loss.has(q)||loss.get(q)[0]>f)loss.set(q,[f,k/N,i])
 }
 for(let k=0;k<=N;k++){
 let x=1-k/N,a=Math.cos(x*T)*u[1]+Math.sin(x*T)*u[2]+u[0]
 for(let j=0;j<27;j++){
 let b=z[j],q=p[j],r=b[0],s=b[1]
 a+=u[3+2*j]*r+u[4+2*j]*s;b[0]=r*q[0]-s*q[1];b[1]=s*q[0]+r*q[1]
 }
 if(k>0&&a1<=a0&&a1<a)add(a1,k-1)
 if(k===N&&a<=a1)add(a,k)
 a0=a1;a1=a
 }
 }
 for(let [val,y,i] of loss.values()){
 let w=Z[i],l=Math.max(0,1-y-1/384),r=Math.min(1,1-y+1/384)
 for(let j=0;j<20;j++){
 let a=l+(r-l)*.382,b=l+(r-l)*.618
 if(evalDual(a,w,u)<evalDual(b,w,u))r=b;else l=a
 }
 let x=(l+r)/2,d=evalDual(x,w,u)
 minimum=Math.min(minimum,d-cap)
 if(d+u[0]<-1e-5)C.push(column(x,w))
 }
 if(verbose)text([count,C.length,step,(-u[0]-cap).toFixed(4),minimum.toFixed(4)])
 if(minimum>best){best=minimum;bc=u}
 if(-u[0]-cap-minimum<.0004)break
 }
 return [best,bc]
}
function getball({leaf,c,ls},tau=.04){
 let Z=ls.map(l=>roots(Win,l)), n=ls.length
 let fs=Z.map(H=>low(H,c,6103)[0]-.02854*Math.sqrt(starTop)*Math.hypot(c[1],c[2]))
 let big=0,cst=0,mind=1,room=1
 let pair=Array.from({length:n},(_,k)=>Array(n).fill(0))
 for(let j=0;j<27;j++){
 let zs=Z.map(q=>q[j]),g=zs.map((z,i)=>sub(func(z,[])[1],func(z,ls[i])[1]))
 let minI=Math.min(...zs.map(z=>z[1])), slope=Math.min(...zs.map((z,i)=>func(z,ls[i])[1][1]))
 let clear=Math.min(...zs.map(z=>Win[j][8]/1e9-Math.hypot(...sub(z,Win[j].slice(0,2).map(x=>x/1e9)))))
 let B=Math.hypot(c[3+j*2],c[4+j*2])
 let ag=0,md=0
 for(let a=1;a<n;a++)for(let b=0;b<a;b++){
 let d=Math.hypot(...sub(zs[a],zs[b])),v=d*d*(.285+tau)+Math.hypot(...sub(g[a],g[b]))**2/(4*tau)
 ag=Math.max(ag,v);md=Math.max(md,d*d)
 }
 let sigma=slope-.30*md*.5-.020*Math.sqrt(md/2)-.01
 let r=(ag*.5+.00001)/sigma
 mind=Math.min(mind,sigma)
 let w=B*.289/minI/sigma
 cst+=w
 room=Math.min(room,clear-r)
 big=Math.max(big,r)
 for(let a=1;a<n;a++)for(let b=0;b<a;b++){
 let d=Math.hypot(...sub(zs[a],zs[b])),v=d*d*(.285+tau)+Math.hypot(...sub(g[a],g[b]))**2/(4*tau)
 pair[a][b]=pair[b][a]+=w*v+B*.271*d*d/(minI**2)
 }
 }
 let xx=Array(n).fill(1/n),y=0
 for(let i=0;i<600;i++){
 let p=pair.map((z,k)=>fs[k]-z.reduce((a,v,j)=>a+v*xx[j],0)),t=p.indexOf(Math.min(...p))
 y=xx.reduce((s,x,j)=>s+x*(p[j]+fs[j])*.5,0);xx=xx.map((x,j)=>x*i/(i+2)+2*(j===t)/(i+2))
 }
 let largest=xx.map((v,k)=>[k,v.toFixed(2)]).filter(v=>+v[1]>.02)
 let right=pair.map((p,i)=>fs[i]-p.reduce((s,q,k)=>s+q*xx[k],0));let val=xx.reduce((s,z,i)=>s+z*(fs[i]-right[i])*.5,0)
return {fs,worst:Math.min(...right)+val,xx,largest,min:Math.min(...fs),room,mind,big,cst,net:y,eps:y/cst,maxpair:Math.max(...pair.flat())}
}

const starTop=id ? .14 : .186
function gridWitness(){
 let ls=virtualGrid(.0698,.1121,3,6,1,1/3,0,id?[.86,.918]:[.814,.86])
 let Z=ls.map(l=>roots(Win,l))
 let [min0,c]=exchange(Z,15,417,.83)
 let m=getball({ls,c},.03)
 let coeff=c.slice(1).map(x=>Math.round(x*1e10))
 let anchors=Z.map((q,j)=>[0,0,0,q.map(z=>z.map(x=>Math.round(x*1e12)))])
 let ctr=Array.from({length:27},(_,j)=>{
   let pos=[0,0],vel=[0,0]
   for(let i=0;i<ls.length;i++){
     let z=Z[i][j],v=sub(func(z,[])[1],func(z,ls[i])[1])
     pos=sum(pos,sc(z,m.xx[i]));vel=sum(vel,sc(v,m.xx[i]))
   }
   return [pos,vel].map(u=>u.map(v=>Math.round(v*1e12)))
 })
 return {cert:{coeff,ctr,anchors,min6:m.fs.map(x=>Math.floor(1e6*x)-750)},report:[min0,m.worst,m.net,m.cst,m.big,m.mind,m.room]}
}
const result=gridWitness()
const {cert}=result
// Conservative candidates, subsequently checked by band.js with interval arithmetic.
const lawsG=virtualGrid(.0698,.1121,3,6,1,1/3,0,id?[.86,.918]:[.814,.86])
cert.floors=cert.ctr.map(([P],j)=>{
 let beta=Infinity,sigma=Infinity
 for(let i=0;i<cert.anchors.length;i++){
   let z=sc(cert.anchors[i][3][j],1e-12)
   beta=Math.min(beta,z[1])
   let I=func(z,lawsG[i])[1][1]
   sigma=Math.min(sigma,I-.5*Math.hypot(...sub(z,sc(P,1e-12)))**2-.0105)
 }
 return [beta,sigma].map(x=>Math.floor(1e3*x)-1)
})
console.log(JSON.stringify(cert))
