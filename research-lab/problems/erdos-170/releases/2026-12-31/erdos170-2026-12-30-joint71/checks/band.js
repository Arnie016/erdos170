// Independent of the old endpoint inequalities and all tree budgets.
// Only the original 27 disks, target and scalar arithmetic are shared.
const L=I(501,500),N=I(1,500),Y0=I(456,100)
const cosh=t=>trig(complex(0,t))[1][0], exp=t=>expi(complex(0,neg(t)))[0]
lt(I(9),minus(div(sq(theta),2),div(times(sq(sq(theta)),sq(I(16,100))),24)))
for(let [l,r,d] of [[I(16,100),I(4,10),I(24,100)],[I(4,10),L,I(12,10)]]){
 lt(times(theta,plus(l,r)),I(628,100))
 lt(d,denominator(l))
}
for(let [t,v] of [[I(16,100),I(13,10)],[I(4,10),4],[L,49]])lt(cosh(times(Y0,t)),v)
lt(I(180*180*13,10*500*18),5)
lt(I(180*13,10*500*9),I(85,1000))
lt(I(13,10*500*9),I(85,1000))
for(let [t,v,d] of [[I(4,10),4,I(24,100)],[L,49,I(12,10)]]){
 for(let [x,z] of [[v+1,5],[times(t,v),I(85,1000)],[times(sq(t),v),I(85,1000)]])lt(div(times(N,x),d),z)
}
lt(div(sq(theta),18),2);lt(div(times(2,sq(div(theta,25))),I(24,100)),2)
lt(delta,times(times(sq(I(2854,100000)),R),sq(minus(1,div(sq(theta),6000000)))))
lt(exp(I(-128,100)),I(28,100));lt(times(I(28,100),exp(I(3,100))),I(289,1000))
lt(times(2,exp(-2)),I(271,1000))
ok(raw.length===27)
const windows=raw.map(row=>{
 let [w,u]=windowRow(row),r=plus(u,I(3,100)),Y=plus(w[1],r),Z=minus(norm(w),r),v=recip(Z)
 lt(0,u);lt(r,w[1]);lt(Y,Y0);lt(plus(norm(w),r),180);lt(10,Z)
 let B2=times(times(2,cosh(Y)),times(v,plus(1,times(2,plus(v,sq(v))))))
 let B3=times(times(2,cosh(Y)),times(v,plus(1,times(3,times(v,plus(1,times(2,plus(v,sq(v)))))))))
 lt(B2,I(55,100));lt(B3,I(6,10))
 lt(plus(times(B2,r),I(85,1000)),norm(core(w).Bp))
 return [w,r]
})
const knots=Array.from({length:19},(_,i)=>I(6980+235*i,100000))
const width=I(141,10000)
const A=knots[0],C=knots[9],B=knots[18]
lt(I(48,1000),denominator(A));lt(times(B,theta),1);lt(cosh(times(B,Y0)),I(12,10))
// Products for the scalar interpolation error. Every subinterval is closed.
let peak=0n
for(let j=0n;j<600n;j++){
 let p=1n
 for(let k=0n;k<=6n;k++)p*=max(abs(j-100n*k),abs(j+1n-100n*k))
 peak=max(peak,p)
}
ok(peak*2000n<600n**7n)
function pow7(x){return times(x,times(sq(x),sq(sq(x))))}
function rem(z){return div(pow7(times(width,z)),2000*5040)}
lt(rem(theta),I(1,10n**14n))
lt(I(47,1000),minus(I(48,1000),rem(theta)))
// Ratio error for N/d versus interpolated N divided by interpolated d.
// The true ratios have modulus <=5, resp. <=2.
lt(div(plus(times(I(24,10000),rem(180)),times(5,rem(theta))),I(47,1000)),I(4,10**6))
for(let w of [25,57])lt(div(plus(times(sq(div(theta,w)),rem(w)),times(2,rem(theta))),I(47,1000)),I(1,10**6))
lt(plus(I(1,10**6),I(2*5,10**6)),I(375,10**6))
lt(plus(plus(I(4,10**6),I(10*5,10**6)),I(1,10**9)),I(6,10**5))
const T6=[[3600,0,0,0,0,0,0],[-5220,21600,-27000,24000,-13500,4320,-600],[5448,-31968,72360,-73920,44280,-14688,2088],[-4086,27216,-75330,108000,-75330,27216,-4086],[2088,-14688,44280,-73920,72360,-31968,5448],[-600,4320,-13500,24000,-27000,21600,-5220],[0,0,0,0,0,0,3600]]
const bin=[1n,6n,15n,20n,15n,6n,1n]
for(let i=0;i<=6;i++)for(let j=0;j<=6;j++){
 let s=0n
 for(let k=0;k<=6;k++)s+=bin[k]*BigInt(i)**BigInt(k)*BigInt(6-i)**BigInt(6-k)*BigInt(T6[k][j])
 ok(s===(i===j?6n**6n*3600n:0n))
}
const dens=knots.map(denominator)
function moment(t,w){return times(sq(div(theta,w)),div(minus(1,trig(complex(times(w,t)))[1][0]),denominator(t)))}
let hh=[25,57].map(w=>knots.map(t=>moment(t,w)))
const a1=minus(hh[0][0],hh[0][18]),b1=minus(hh[1][0],hh[1][18])
const c1=minus(hh[0][9],hh[0][18]),d1=minus(hh[1][9],hh[1][18])
const detNeg=minus(times(b1,c1),times(a1,d1))
lt(0,a1);lt(0,detNeg)
function sumTerms(terms,fn){return terms.reduce((s,[k,v])=>plus(s,times(v,fn(k))),I(0))}
function controls(chunk){
 let cell=chunk===0?0:Math.floor((chunk-1)/6),k=chunk-cell*6
 let row=T6[k].map((x,j)=>[cell*6+j,times(I(x,3600),dens[cell*6+j])]).filter(([j,y])=>mag(y)>0n)
 let den=sumTerms(row,()=>1)
 lt(I(4,100),den)
 let R=row.map(([j,w])=>[j,div(w,den)])
 let h=hh.map(u=>sumTerms(R,j=>u[j]))
 let layers=[]
 for(let q0 of (id?[860,918]:[814,860]))for(let x of [531,563])for(let y of [29,61]){
  let q=I(q0,1000),X=minus(I(x,1000),times(q,h[0])),Y=minus(I(y,1000),times(q,h[1]))
  let db=div(minus(times(X,b1),times(Y,a1)),times(3,detNeg)),da=div(minus(X,times(db,c1)),a1)
  let weights=R.map(([j,w])=>[j,times(q,w)]).concat([[0,da],[9,db],[18,neg(plus(da,db))]])
  let cur=I(0)
  for(let [j,v] of weights){
    let upper=times(N,div(times(sq(knots[j]),cosh(times(Y0,knots[j]))),dens[j]))
    cur=plus(cur,times([0n,mag(v)],upper))
  }
  lt(cur,I(2,100))
  layers.push(weights)
 }
 return layers
}
const laws=controls(chunk)
ok(cert.min6.length===152&&cert.anchors.length===152&&cert.coeff.length===56&&cert.ctr.length===27&&cert.floors.length===27)
const at=v=>v.map(u=>I(u,10**12))
let margin=S,worstK=0n,worstG=0n
const budget=I(6,10**5)
for(let i=0;i<8;i++){
 let row=i+chunk*8
 let J=I(cert.min6[row],10**6)
 let C=I(0),Z=cert.anchors[row][3]
 ok(Z.length===27)
 for(let j=0;j<27;j++){
   let z=at(Z[j]),[w,r]=windows[j], [u,v]=cert.ctr[j].map(at)
   let [beta,sigma]=cert.floors[j].map(x=>I(x,1000))
   lt(1,beta);lt(beta,z[1]);lt(I(35,100),sigma)
   lt(plus(norm(sub(z,w)),I(1,100)),r)
   let {B:G,Bp}=core(z),W=zero
   for(let [k,p] of laws[i]){
     let t=knots[k],[sa,ca]=trig(scale(z,t)),q=div(times(p,delta),dens[k])
     G=sub(G,scale(sub(one,ca),q));W=add(W,scale(sa,times(q,t)))
   }
   lt(norm(G),I(1,10**9),"center residual")
   worstG=max(worstG,norm(G)[1])
   const P=norm2(sub(z,u)),Q=norm2(sub(W,v))
   lt(plus(sigma,plus(div(P,2),I(105,10000))),minus(Bp[1],W[1]),"slope")
   const K=plus(times(I(315,1000),P),times(I(25,3),Q))
   worstK=max(worstK,K[1])
   lt(plus(K,budget),div(sigma,100),"root tube")
   let c=norm(cert.coeff.slice(2*j+2,2*j+4).map(x=>I(x,10**10)))
   let wave=div(times(I(271,1000),P),sq(beta))
   let motion=div(times(I(289,1000),plus(K,budget)),times(sigma,beta))
   C=plus(C,times(c,plus(wave,motion)))
 }
 let gap=minus(J,C)
 lt(0,gap,"mark contradiction at layer "+row)
 margin=min(margin,gap[0])
}
log("PASS band",id,"chunk",chunk,"minimum margin",String(margin),"max K",String(worstK),"max center residual",String(worstG),"in 1e-32")
