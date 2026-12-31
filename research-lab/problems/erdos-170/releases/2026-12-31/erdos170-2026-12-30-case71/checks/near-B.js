// Second family, one explicit star value. The three entries represent uniform bands.
const bands=[[7000000,100,2886500],[11050000,100,5958999],[10000,1,1]].map(
 ([x,w,p])=>[I(x,10**8),I(w,10**8),I(p,10**7)])
const sB=I(11545,100000),radiusB=I(3,10**5)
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
 const d=I(48,1000),l=I(9999,10**8),shift=I(6002,10**9)
 for(let [x,e,p] of bands.slice(0,2)){
   lt(plus(x,e),I(111,1000))
   lt(d,minus(denominator(x),times(e,5)))
 }
 let sum=bands.reduce((q,v)=>plus(q,v[2]),sB);ok(sum[0]===S&&sum[1]===S)
 lt(trig(complex(0,I(555,1000)))[1][0],2)
 let curve=I(2*180**2*21+4*180*5*21**2+3*21*21**2+6*25*21**3,500)
 lt(recip(d),21);lt(curve,9000)
 // For the short band use |U'| <= 32/t. On main bands use symmetry and variance.
 lt(I(180**2*(18+21),500*81),32)
 lt(plus(I(9000,6*10**12),div(times(32,I(1,10n**15n)),l)),shift)
 // |V_z| <= .002*2*.111/.048 on main bands and .08 on the short one.
 lt(plus(div(I(2*111,500000),d),I(8,10**9)),I(95,10000))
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
 log("B boundary slack >",asDecimal(gap),"root-center clearance >",asDecimal(clear))
 log("B tight disk slack in units of 1e-32",String(best))
 log("PASS B unique zeros in 27 nested pairs, each inside a 3e-5 radius about its new center")
}
testB()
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
lt(norm(coefficient(0,0)),3);let gain=minus(minus(lower18,cost),I(1,10**7))
lt(I(1,1000),gain)
log("PASS 18 equations impossible for B. Strict lower >",asDecimal(gain[0]))
