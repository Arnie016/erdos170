// Second family, one explicit star value. The three entries represent uniform bands.
const bands=[[7000000,100,2886500],[11050000,100,5958999],[10000,1,1]].map(
 ([x,w,p])=>[I(x,10**8),I(w,10**8),I(p,10**7)])
const sB=I(11545,100000),radiusB=I(1,10**8)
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
 const d=I(48,1000),l=I(9999,10**8),shift=I(2,10**9)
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
 log("PASS B unique zeros in 27 nested pairs, each inside a 1e-8 radius about its new center")
}
testB()
