// Case C. Compare with the centers of the four bands of C-minus, also for C-plus.
const bands=[[7700000,100,26630000],[10900000,100,63869990],[2000,2,1],[10000,10,9]].map(
 ([x,w,p])=>[I(x,10**8),I(w,10**8),I(p,10**8)])
const sC=I(95,1000),radiusC=I(2,10**8)
function zC(j){return alt.centers12[j].map(u=>I(u,10**12))}
function GC(z){
 let {B,Bp}=core(z)
 for(let [t,_,p] of bands){
   let [sin,cos]=trig(scale(z,t)),ratio=div(times(p,delta),denominator(t))
   B=sub(B,scale(sub(one,cos),ratio));Bp=sub(Bp,scale(sin,times(t,ratio)))
 }
 return [B,Bp]
}
function testC(){
 const d=I(48,1000),shift=I(5,10**9)
 for(let [x,e,p] of bands.slice(0,2)){
   lt(plus(x,e),I(111,1000))
   lt(d,minus(denominator(x),times(e,5)))
 }
 let sum=bands.reduce((q,v)=>plus(q,v[2]),sC);ok(sum[0]===S&&sum[1]===S)
 lt(trig(complex(0,I(555,1000)))[1][0],2)
 let curve=I(2*180**2*21+4*180*5*21**2+3*21*21**2+6*25*21**3,500)
 lt(recip(d),21);lt(curve,9000)
 // For the short band use |U'| <= 32/t. On main bands use symmetry and variance.
 lt(I(180**2*(18+21),500*81),32)
 let cost=I(9000,6*10**12)
 for(let [x,e,p] of bands.slice(2))cost=plus(cost,div(times(32,times(e,p)),minus(x,e)))
 // An extra 10^-20 covers the 10^-46 perturbation of C-plus.
 lt(plus(cost,I(1,10n**20n)),shift)
 // |V_z| <= .002*2*.111/.048 on main bands and .08 on the short one.
 lt(plus(div(I(2*111,500000),d),I(8,10**9)),I(95,10000))
 let gap=S,clear=S,best=S
 for(let j=0;j<27;j++){
   for(let row of [raw[j],pilot[j]]){
     let [z,h]=windowRow(row),Y=plus(z[1],h),iz=recip(minus(norm(z),h))
     let cur=times(times(2,trig(complex(0,Y))[1][0]),times(iz,plus(1,times(2,plus(iz,sq(iz))))))
     lt(plus(cur,I(11,10000)),I(6,10))
     let room=minus(h,norm(sub(zC(j),z)))
     let [centerVal,slope]=GC(zC(j))
     let v=minus(times(room,minus(norm(slope),times(I(6,10),h))),plus(norm(centerVal),shift))
     lt(0,v,"window "+j);gap=min(gap,v[0])
     lt(radiusC,room);clear=min(clear,room[0])
   }
   let [g,dp]=GC(zC(j)),q=minus(times(norm(dp),radiusC),plus(plus(norm(g),shift),times(sq(radiusC),I(3,10))))
   lt(0,q);best=min(best,q[0])
 }
 log("C boundary slack >",asDecimal(gap),"root-center clearance >",asDecimal(clear))
 log("C tight disk slack in units of 1e-32",String(best))
 log("PASS C unique zeros in 27 nested pairs, each inside a 2e-8 radius about its new center")
}
testC()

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
function primalC(){
 let n=alt.n,k=16,s=sC
 let idx=alt.primal
 ok(new Set(idx).size===2*k+3&&idx.length===2*k+3&&idx.includes(n)&&idx.every(j=>Number.isInteger(j)&&j>=0&&j<=n))
 let Z=Array.from({length:k},(_,j)=>zC(j))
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
   let [w,h]=windowRow(raw[j]),E=div(radiusC,times(2,minus(w[1],h)))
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
 log("contraction cap in units of 1e-32",String(total),"max row correction",String(maxErr))
 ok(margin>0n&&total<S)
 log("PASS positive auxiliary measure for the first 16 zeros and the prescribed mean at s=0.095")
}
primalC()

// A finite Farkas separator using the first 17 of 27 bit-one equations.
const ngrid=8192
const D=I(2854,100000)
// Allowed mark radius. Includes the smoothing factor for finite rulers in the reduction.
const kap=minus(1,div(sq(theta),6000000))
lt(delta,times(times(sq(D),R),sq(kap)))
function coefficient(i,k){let j=2*k;return alt.dual10.slice(j,j+2).map(x=>I(x,10**10))}
function weights(i){return sC}
function gamma(j){let [w,r]=windowRow(raw[j]);return minus(w[1],r)}
function proof17(i){
 let Z=[complex(neg(theta)),...Array.from({length:17},(_,j)=>zC(j))]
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

let lower17=proof17(0),cost=I(0)
for(let j=0;j<17;j++){
  cost=plus(cost,div(times(radiusC,norm(coefficient(0,j+1))),times(2,gamma(j))))
}
let gain=minus(lower17,cost)
lt(I(1,1000),gain)
log("PASS 17 equations impossible for C. Strict lower >",asDecimal(gain[0]))
