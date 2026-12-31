// Certificate for a fixed closed parameter cell. Run after inputs/arithmetic.js.
// The 27 frequencies in each row share the same six-component law.
// No approximate zeros or free grid locations are assumed to be transform zeros.
const seeds=[
 [[7800000,22000000],[10200000,69800000]],
 [[7800000,43000000],[10200000,38400000]],
 [[7000000,28865000],[11050000,59589990],[10000,10]],
 [[7700000,26630000],[10900000,63869990],[2000,1],[10000,9]],
 [[8500000,79000000],[98000000,10500000]],
 [[1000000,4800000],[10200000,85900000]]
].map(r=>r.map(pair=>pair.map(x=>I(x,100000000))))
const quarters=[[0,1,0,2],[0,1,2,4],[1,2,0,4],[2,4,0,4]]
const [d0,d1,e0,e1]=quarters[id]
ok(cert.box.every((x,i)=>x*4===quarters[id][i])&&cert.box.length===4)
const corners=[]
for(let d of [d0,d1])for(let e of [e0,e1])for(let k=0;k<4;k++){
 if((d===4&&(k!==0||e!==e0))||(e===4&&k!==0))continue
 corners.push([d,e,k])
}
const n=corners.length,arr=fn=>Array.from({length:n},(_,i)=>fn(i))
ok(cert.min6.length===n&&cert.anchors.length===n&&cert.coeff.length===56&&raw.length===27)
const laws=corners.map(([d,e,k],i)=>{
 let a=cert.anchors[i]
 ok(a[0]*4===d&&a[1]*4===e&&a[2]===k&&a[3].length===27)
 ok(Number.isSafeInteger(cert.min6[i])&&cert.min6[i]>0)
 return [[k,(4-d)*(4-e)],[4,(4-d)*e],[5,d*4]].flatMap(([l,w])=>!w?[]:
   seeds[l].map(([t,p])=>[t,div(times(p,w),16)]))
})
const thetaL=I(501,500),Y0=I(452,100)
const cosh=x=>trig(complex(0,x))[1][0]
const ed=x=>expi(complex(0,neg(x)))[0]
const deltaMax=I(1,500)
lt(9,minus(div(sq(theta),2),div(times(sq(sq(theta)),sq(I(16,100))),24)))
for(let [l,r,h] of [[I(16,100),I(4,10),I(24,100)],[I(4,10),thetaL,I(12,10)]]){
 lt(times(theta,plus(l,r)),I(628,100));lt(h,denominator(l))
}
for(let [t,cap] of [[I(16,100),I(13,10)],[I(4,10),4],[thetaL,47]])lt(cosh(times(Y0,t)),cap)
// Universal V, V', V'' bounds in the three lag ranges.
lt(I(180*180*13,10*500*18),5)
lt(I(180*13,10*500*9),I(8,100));lt(I(13,10*500*9),I(81,1000))
for(let [t,v,d] of [[I(4,10),4,I(24,100)],[thetaL,47,I(12,10)]]){
 for(let [r,b] of [[v+1,5],[times(t,v),I(8,100)],[times(sq(t),v),I(81,1000)]])
  lt(div(times(deltaMax,r),d),b)
}
function moment(t,w){return times(sq(div(theta,w)),div(minus(1,trig(complex(times(t,w)))[1][0]),denominator(t)))}
for(let row of seeds){
 const avg=f=>row.reduce((v,[t,p])=>plus(v,times(f(t),p)),I(0))
 let total=avg(()=>I(1))
 ok(total[0]>=I(814,1000)[0]&&total[1]<=I(918,1000)[1])
 lt(avg(t=>div(delta,denominator(t))),M)
 lt(avg(t=>div(times(delta,times(sq(t),cosh(times(Y0,t)))),denominator(t))),I(14,1000))
 for(let [w,l,u] of [[25,531375,562750],[57,29375,60750]]){
  let v=avg(t=>moment(t,w));lt(I(l,1000000),v);lt(v,I(u,1000000))
 }
}
lt(delta,times(times(sq(I(2854,100000)),R),sq(minus(1,div(sq(theta),6000000)))))
lt(ed(I(-128,100)),I(28,100))
lt(times(I(28,100),ed(I(3,100))),I(289,1000))
lt(times(2,ed(-2)),I(271,1000))
const pmax=(x,y)=>[max(x[0],y[0]),max(x[1],y[1])]
const pmin=(x,y)=>[min(x[0],y[0]),min(x[1],y[1])]
const eps=I(16,100000), anchorErr=I(1,10**9),budget=plus(eps,anchorErr)
let pay=arr(()=>arr(()=>I(0))),sens=I(0),worst=I(0),clear=I(1),minSlope=I(1)
for(let j=0;j<27;j++){
 const [w,r]=windowRow(raw[j])
 let Y=plus(w[1],r),Z=minus(norm(w),r),v=recip(Z)
 lt(0,r);lt(r,w[1]);lt(Y,Y0);lt(plus(norm(w),r),180);lt(10,Z)
 let B2=times(times(2,cosh(Y)),times(v,plus(1,times(2,plus(v,sq(v))))))
 let B3=times(times(2,cosh(Y)),times(v,plus(1,times(3,times(v,plus(1,times(2,plus(v,sq(v)))))))))
 lt(B2,I(53,100));lt(B3,I(7,10))
 lt(plus(times(B2,r),I(8,100)),norm(core(w).Bp))
 const points=arr(i=>cert.anchors[i][3][j].map(x=>I(x,10**12)))
 let space=I(1),slope=I(1),height=I(10)
 const vel=points.map((z,i)=>{
  space=pmin(space,minus(r,norm(sub(z,w))))
  height=pmin(height,z[1])
  let {B,Bp}=core(z),W=zero
  for(let [t,p] of laws[i]){
    let [sa,ca]=trig(scale(z,t)),q=div(times(p,delta),denominator(t))
    B=sub(B,scale(sub(one,ca),q));W=add(W,scale(sa,times(q,t)))
  }
  lt(norm(B),anchorErr,"anchor residual")
  slope=pmin(slope,minus(Bp[1],W[1]))
  return W
 })
 lt(1,height)
 let diam2=I(0),res=I(0),edges=[]
 for(let i=1;i<n;i++)for(let k=0;k<i;k++){
   let d2=norm2(sub(points[i],points[k]))
   let v=plus(times(I(272,1000),d2),times(sqrt(d2),norm(sub(vel[i],vel[k]))))
   diam2=pmax(diam2,d2);res=pmax(res,v);edges.push([i,k,d2,v])
 }
 let variance=div(diam2,2)
 let sigma=minus(slope,plus(plus(times(I(35,100),variance),times(I(14,1000),sqrt(variance))),I(1,100)))
 lt(I(1,4),sigma)
 let tube=div(plus(budget,div(res,2)),sigma)
 lt(tube,space,"containment");lt(tube,I(3,100))
 let c=norm(cert.coeff.slice(2*j+2,2*j+4).map(x=>I(x,10**10)))
 let weight=div(times(I(289,1000),c),times(height,sigma))
 let cost=div(times(c,I(271,1000)),sq(height))
 for(let [i,k,d2,v] of edges)pay[i][k]=pay[k][i]=plus(pay[i][k],plus(times(weight,v),times(cost,d2)))
 sens=plus(sens,weight);worst=pmax(worst,tube);clear=pmin(clear,minus(space,tube));minSlope=pmin(minSlope,sigma)
}
log("max radius, min clearance, min slope, weight sum in 1e-32",...[worst[1],clear[0],minSlope[0],sens[1]].map(String))
// Lower matrix scaled in 1e-32. Halve any edge with smallest off-diagonal entry.
// Simultaneous row and column averaging gives the exact restriction for that edge.
// Floor towards minus infinity, including on negative coefficients.
let H=arr(i=>minus(I(cert.min6[i],1000000),times(sens,budget))[0])
let initial=arr(i=>arr(k=>floor(H[i]+H[k]-pay[i][k][1],2n)))
let nodes=0,leaves=0,depth=0,margin=S,volume=0n
function cover(A,l){
 ok(++nodes<20000&&l<=28,"subdivision limit")
 let a=0,b=0,m=A[0][0]
 for(let i=0;i<n;i++){
  ok(A[i][i]>0n,"nonpositive vertex "+i+" depth "+l)
  for(let k=0;k<=i;k++)if(A[i][k]<m){a=i;b=k;m=A[i][k]}
 }
 if(m>0n){
   leaves++;depth=Math.max(depth,l);margin=min(margin,m);volume+=1n<<BigInt(28-l);return
 }
 ok(a!==b)
 let mid=floor(A[a][a]+2n*A[a][b]+A[b][b],4n)
 let row=arr(k=>floor(A[a][k]+A[b][k],2n))
 for(let t of [a,b]){
    let D=A.map(r=>r.slice())
    for(let k=0;k<n;k++)D[t][k]=D[k][t]=row[k]
    D[t][t]=mid
    cover(D,l+1)
 }
}
cover(initial,0)
ok(volume===(1n<<28n)&&nodes===2*leaves-1)
log("PASS cell",id,"vertices",n,"pairs",n*(n-1)/2,"leaves",leaves,"depth",depth,"strict margin in 1e-32",String(margin))
