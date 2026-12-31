// Example X, one explicit star value. The three entries represent uniform bands.
const bands=[[7500000,1,3425200],[11300000,1,5524799],[10000,1,1]].map(
 ([x,w,p])=>[I(x,10**8),I(w,x===10000?10**10:10**8),I(p,10**7)])
const sB=I(10500,100000),radiusB=I(2,10**11)
function zB(j){return alt.centers12[j].map(u=>I(u,10**12))}
function GB(z){
 let {B,Bp}=core(z)
 for(let [t,_,p] of bands){
   let [sin,cos]=trig(scale(z,t)),ratio=div(times(p,delta),denominator(t))
   B=sub(B,scale(sub(one,cos),ratio));Bp=sub(Bp,scale(sin,times(t,ratio)))
 }
 return [B,Bp]
}
function testB(){
 const d=I(48,1000),l=I(9999,10**8),shift=I(4,10**12)
 for(let [x,e,p] of bands.slice(0,2)){
   lt(plus(x,e),I(114,1000))
   lt(d,minus(denominator(x),times(e,5)))
 }
 let sum=bands.reduce((q,v)=>plus(q,v[2]),sB);ok(sum[0]===S&&sum[1]===S)
 lt(trig(complex(0,I(570,1000)))[1][0],2)
 let curve=I(2*180**2*21+4*180*5*21**2+3*21*21**2+6*25*21**3,500)
 lt(recip(d),21);lt(curve,9000)
 // For the short band use |U'| <= 32/t. On main bands use symmetry and variance.
 lt(I(180**2*(18+21),500*81),32)
 lt(plus(I(9000,6n*10n**16n),div(times(32,I(1,10n**17n)),l)),shift)
 // |V_z| <= .002*2*.114/.048 on main bands and .08 on the short one.
 lt(plus(div(I(2*114,500000),d),I(8,10**9)),I(96,10000))
 let gap=S,clear=S,best=S
 for(let j=0;j<27;j++){
   for(let row of [raw[j],pilot[j]]){
     let [z,h]=windowRow(row),Y=plus(z[1],h),iz=recip(minus(norm(z),h))
     let cur=times(times(2,trig(complex(0,Y))[1][0]),times(iz,plus(1,times(2,plus(iz,sq(iz))))))
     lt(plus(cur,I(11,10000)),I(6,10))
     let room=minus(h,norm(sub(zB(j),z)))
     let [centerVal,slope]=GB(zB(j))
     let v=minus(times(room,minus(norm(slope),times(I(6,10),h))),plus(norm(centerVal),shift))
     lt(0,v,"window "+j);gap=min(gap,v[0])
     lt(radiusB,room);clear=min(clear,room[0])
   }
   let [g,dp]=GB(zB(j)),q=minus(times(norm(dp),radiusB),plus(plus(norm(g),shift),times(sq(radiusB),I(3,10))))
   lt(0,q);best=min(best,q[0])
 }
 log("X boundary slack >",asDecimal(gap),"root-center clearance >",asDecimal(clear))
 log("X tight disk slack in units of 1e-64",String(best))
 log("PASS X unique zeros in 27 nested pairs, each inside a 2e-11 radius about its new center")
}
testB()

// Central models X. Uniform main bands, remaining 1e-7 split as in the notes.
const h=I(167,24000),p=I(1,10**7),Dhat=I(2853950952968340477122819290114903193n,10n**38n)
const gArc=I(1,500),tiny=I(1,10**12)
function axis(){
 // Nonstar mass <=.918 and support <= .114.
 const K=div(times(gArc,I(918,1000)),times(sq(theta),minus(1,div(sq(times(theta,I(114,1000))),12))))
 lt(plus(I(2,3),times(2,K)),1)
 lt(0,minus(M,times(9,K)))
 let v=S
 for(let j=300;j<=600;j++){
    let w=I(j,100),si=trig(complex(w))[0][0]
    let f=minus(plus(M,div(times(2,si),w)),times(K,sq(w)))
    v=min(v,f[0])
 }
 let l=minus([v,v],I(1,80000))
 lt(I(2,100000),l);log("real interval [3,6] strict lower >",asDecimal(l[0]))
}
function model(label,Band,s,ids){
 let q=Band.reduce((w,e)=>plus(w,e[2]),s);ok(q[0]===S&&q[1]===S)
 const W=Band.map(v=>v[2])
 lt(minus(1,s),I(918,1000))
 let excess=I(0),E=I(0),F=I(0)
 for(let k=0;k<Band.length;k++){
   let [t,w,P]=Band[k],l=minus(t,w),u=plus(t,w)
   lt(times(h,ids[k]),l);lt(u,times(h,ids[k]+1));lt(u,I(114,1000))
   let dm=k<2?minus(denominator(t),times(5,w)):times(9,sq(l))
   if(k<2)lt(I(48,1000),dm)
   excess=plus(excess,div(times(delta,P),dm))
   if(ids[k]<11){
     let H=div(times(delta,P),times(I(1,2),sq(times(theta,u))))
     lt(I(1,10**7),l);lt(u,times(11,h))
     E=plus(E,H)
     if((l[0]>I(3,10**5)[1]&&u[1]<I(9,10**5)[0])||l[0]>I(11,10**5)[1])F=plus(F,H)
   }
 }
 let J=plus(E,times(20,F))
 lt(I(15,1000),J);lt(I(275,100000),E);lt(I(5,1000),minus(minus(M,I(1,3)),times(2,excess)))
 lt(sq(I(62,100)),minus(M,excess));lt(times(delta,s),sq(I(2,100)))
 log(label,"excess upper (scaled integer)",String(excess[1]),"two-gap lower >",asDecimal(J[0]))
 let hh=I(48,1000)
 for(let [w,L,U] of [[25,531375,562750],[57,29375,60750]]){
   let d=times(sq(div(theta,w)),plus(div(w,hh),div(times(2,theta),sq(hh))))
   let c=I(0),err=times(2,p)
   for(let [x,width,P] of Band.slice(0,2)){
     let v=times(sq(div(theta,w)),div(minus(1,trig(complex(times(x,w)))[1][0]),denominator(x)))
     c=plus(c,times(P,v));err=plus(err,times(P,times(width,d)))
   }
   // Use the second-order error for X.
   if(label==="X"){
     // Second derivative via quotient rule and |d'|<=5, |d''|<=21, 1/d<21
     let bound=times(sq(div(theta,w)),21*w*w+2*w*5*21**2+2*21*21**2+4*25*21**3)
     err=plus(times(2,p),times(bound,I(1,6*10**12)))
   }
   let lo=minus(c,err),hi=plus(c,err),guard=I(20,10**9)
   lt(plus(I(L,10**6),guard),lo);lt(hi,minus(I(U,10**6),guard))
   log(label,w,"moment interval scaled by 1e64",String(lo[0]),String(hi[1]))
 }
 let phi=scale(complex(I(190951,309049),I(243000,309049)),sqrt(div(times(delta,s),R)))
 for(let [tag,charge,shift,T,Z,margin,bins] of receipts){
   ok(bins.join(",")===".02,.04,.06,.08,.10,.12,.16,.25,.50,1.002")
   let z=I(Z,10**9)
   function score(g){
     let c=T[g].map(t=>I(t,10**9))
     return minus(mul(phi,c)[0],times(div(Dhat,2),plus(div(norm2(c),z),times(z,s))))
   }
   let net=plus(times(s,score(10)),minus(tag==="upper"?times(I(shift,10**9),minus(1,s)):
       times(I(BigInt(charge),10n**27n),s),I(margin,10**9)))
   for(let i=0;i<W.length;i++){
     let lower=null
     for(let j=0;j<=16;j++){
       let t=times(h,plus(ids[i],I(j,16)))
       let g=[20,40,60,80,100,120,160,250,500,1002].filter(x=>t[0]>I(x,1000)[1]).length
       let v=score(g)[0]
       lower=lower===null?v:min(lower,v)
     }
     net=plus(net,times(W[i],[lower,lower]))
   }
   lt(I(1,10**6),net)
   log(label,tag,"averaged residual >",asDecimal(net[0]))
 }
}
axis()
model("X",bands,sB,[10,16,0])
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

let [w24]=windowRow(raw[24]),x24=GB(w24)[0][0]
let sep=S
for(let row of seeds){
 let r=core(w24).B
 for(let [t,p] of row)r=sub(r,scale(sub(one,trig(scale(w24,t))[1]),div(times(delta,p),denominator(t))))
 let diff=minus(minus(x24,r[0]),I(2,10**9))
 lt(I(5,1000),diff)
 sep=min(sep,diff[0])
}
log('X exceeds hull at center 24 in real part by >',asDecimal(sep))

// Validated inverse at the central node via outward interval elimination.
function invmat(A){
 const n=A.length
 let B=A.map((row,i)=>row.concat(Array.from({length:n},(_,j)=>I(+(i===j)))))
 for(let i=0;i<n;i++){
   let t=i
   for(let j=i+1;j<n;j++)if(abs(mid(B[j][i]))>abs(mid(B[t][i])))t=j
   ;[B[t],B[i]]=[B[i],B[t]]
   let r=B[i],f=r[i][1]<0n?neg(recip(neg(r[i]))):recip(r[i])
   r[i]=I(1)
   for(let j=i+1;j<2*n;j++)r[j]=times(r[j],f)
   for(let k=0;k<n;k++)if(k!==i){
    let a=B[k],x=a[i]
    a[i]=I(0)
    for(let j=i+1;j<2*n;j++)a[j]=minus(a[j],times(x,r[j]))
   }
 }
 return B.map(row=>row.slice(n))
}
function primalB(){
 let n=alt.n,k=17,s=sB
 let idx=alt.primal
 ok(new Set(idx).size===2*k+3&&idx.length===2*k+3&&idx.includes(n)&&idx.every(j=>Number.isInteger(j)&&j>=0&&j<=n))
 let Z=Array.from({length:k},(_,j)=>zB(j))
 let columns=Array.from({length:n},(_,i)=>{
    let x=I(i,n-1)
    return [I(1),...expi(complex(times(theta,x))),...Z.flatMap(z=>expi(scale(z,minus(1,x))))]
 })
 let A=columns[0].map((_,j)=>{
     let avg=div(columns.reduce((a,c)=>plus(a,c[j]),I(0)),n)
     return idx.map(i=>i===n?avg:columns[i][j])
 })
 let B=invmat(A)
 ok(190951**2+243000**2===309049**2)
 let r=sqrt(div(times(delta,s),R)),target=[I(1),times(r,I(190951,309049)),times(r,I(243000,309049))]
 let rad=[I(0),I(0),I(0)]
 for(let j=0;j<k;j++){
   let [w,h]=windowRow(raw[j]),E=div(radiusB,times(2,minus(w[1],h)))
   rad.push(E,E)
 }
 let margin=S,total=0n,maxErr=0n
 for(let i=0;i<B.length;i++){
   let p=I(0),err=0n
   for(let j=0;j<B.length;j++){
    if(j<3)p=plus(p,times(B[i][j],target[j]))
    err+=ceil(mag(B[i][j])*rad[j][1],S)
   }
   margin=min(margin,p[0]-err);maxErr=max(maxErr,err);total+=err
 }
 log("minimal basis weight after perturbation >",asDecimal(margin))
 log("contraction cap in units of 1e-64",String(total),"max row correction",String(maxErr))
 ok(margin>0n&&total<S)
 log("PASS positive auxiliary measure for the first 17 zeros and the prescribed mean at s=0.105")
}
primalB()

// A finite Farkas separator using the first 18 of 27 bit-one equations.
const ngrid=8192
const D=I(2854,100000)
// Allowed mark radius. Includes the smoothing factor for finite rulers in the reduction.
const kap=minus(1,div(sq(theta),6000000))
lt(delta,times(times(sq(D),R),sq(kap)))
function coefficient(i,k){let j=2*k;return alt.dual10.slice(j,j+2).map(x=>I(x,10**10))}
function weights(i){return sB}
function gamma(j){let [w,r]=windowRow(raw[j]);return minus(w[1],r)}
function proof18(i){
 let Z=[complex(neg(theta)),...Array.from({length:18},(_,j)=>zB(j))]
 let F=[expi(complex(theta)),...Z.slice(1).map(()=>one)]
 let coeff=Z.map((_,j)=>coefficient(i,j))
 // Each summand is c_R Re(exp) + c_I Im(exp).
 let sum=I(0),cur=I(0)
 for(let j=0;j<Z.length;j++){
   let h=norm(coeff[j]);sum=plus(sum,h);cur=plus(cur,times(h,norm2(Z[j])))
 }
 lt(sum,300);lt(cur,900000)
 let steps=Z.map(z=>expi(scale(z,I(1,ngrid))))
 for(let z of steps.concat(F))for(let c of z)ok(c[1]-c[0]<=S/10n**19n)
 let moves=steps.map(z=>z.map(mid)),states=F.map(z=>z.map(mid)),P=coeff.map(z=>z.map(x=>{ok(x[0]===x[1]);return x[0]}))
 // True phase factors have modulus <=1. Midpoints have modulus <=1+2e-19.
 // At norm <=2 step error <=4e-19+2e-32 <5e-19. Induction gives <1e-14.
 lt(times(ngrid+1,I(5,10n**19n)),I(1,10**14))
 let minimum=null,arg=-1
 for(let k=0;k<=ngrid;k++){
   let v=0n
   for(let j=0;j<Z.length;j++){
     let q=states[j],a=q[0],b=q[1],p=moves[j]
     v+=a*P[j][0]+b*P[j][1]
     q[0]=(a*p[0]-b*p[1])/S;q[1]=(a*p[1]+b*p[0])/S
   }
   if(minimum===null||minimum>v){minimum=v;arg=k}
 }
 let g=floor(minimum,S)
 let xerr=plus(I(3,10**12),div(cur,8*ngrid*ngrid))
 let H=minus(minus([g,g],xerr),times(times(D,sqrt(weights(i))),norm(coeff[0])))
 lt(0,H,"x subdivision")
 log("node",i,"minimum y-index",arg,"after interpolation and norm >",asDecimal(H[0]))
 return H
}

let lower18=proof18(0),cost=I(0)
for(let j=0;j<18;j++){
  cost=plus(cost,div(times(radiusB,norm(coefficient(0,j+1))),times(2,gamma(j))))
}
let gain=minus(lower18,cost)
lt(I(1,1000),gain)
log("PASS 18 equations impossible for X. Strict lower >",asDecimal(gain[0]))
