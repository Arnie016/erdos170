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

ok(seeds.length===80 && 0<=chunk && chunk<10)
let laws=seeds.slice(chunk*8,chunk*8+8).map((row,i)=>{
  ok(row.length===3)
  let total=0n,e=I(0),curv=I(0),m=[I(0),I(0)]
  let list=row.map(([x,p])=>{
    let t=I(x,10**7),v=I(p,10**7),d=denominator(t)
    lt(0,t);lt(t,L);lt(0,d);lt(0,v)
    total+=BigInt(p)
    e=plus(e,div(times(delta,v),d))
    curv=plus(curv,div(times(N,times(v,times(sq(t),cosh(times(Y0,t))))),d))
    for(let [j,w] of [25,57].entries()){
      let a=times(sq(div(theta,w)),div(minus(1,trig(complex(times(t,w)))[1][0]),d))
      m[j]=plus(m[j],times(v,a))
    }
    return [t,v]
  })
  ok(total>=8600000n&&total<=9180000n)
  lt(e,M);lt(curv,I(2,100))
  lt(I(531375,10**6),m[0]);lt(m[0],I(562750,10**6))
  lt(I(29375,10**6),m[1]);lt(m[1],I(60750,10**6))
  return list
})
ok(cert.min6.length===80&&cert.anchors.length===80&&cert.coeff.length===56&&cert.ctr.length===27&&cert.floors.length===27)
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
   for(let [t,p] of laws[i]){
     let [sa,ca]=trig(scale(z,t)),q=div(times(p,delta),denominator(t))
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
log("PASS bridge",id,"chunk",chunk,"minimum margin",String(margin),"max K",String(worstK),"max center residual",String(worstG),"in 1e-32")
