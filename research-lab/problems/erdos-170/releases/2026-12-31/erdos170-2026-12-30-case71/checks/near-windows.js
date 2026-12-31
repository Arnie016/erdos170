// Direct inclusion and analytic root controls. Data are the named rows of the previous snapshot.
function windows(){
 ok(raw.length===27&&pilot.length===27)
 const shift=I(72,10**7),rad=I(3,10**5),small=I(3,10**5),step=I(45,10000)
 const B2=I(60,100),S1=I(6,10000)
 for(let d of [da,db])lt(I(1,20),minus(d,I(5,100000)))
 lt(trig(complex(0,I(55,100)))[1][0],2)
 // 7923 bounds U_tt on the two main bands. Inverse denominator at most 20.
 let curve=I(2*180**2*20+4*180*5*400+3*21*400+6*25*8000,500)
 lt(curve,7923)
 lt(plus(times(curve,I(1,2*10**10)),times(I(1,10**7),plus(I(180**2,9*500),I(12,100)))),shift)
 lt(times(I(524,8000),I(9,1000)),S1)
 let surplus=S,clear=S,minDer=S,maxB2=0n,maxStep=0n,maxResid=0n
 for(let j=0;j<27;j++){
  const [w,r]=windowRow(raw[j]),[v,q]=windowRow(pilot[j])
  lt(plus(q,norm(sub(v,w))),r)
  if(j)lt(plus(windowRow(raw[j-1])[0][0],windowRow(raw[j-1])[1]),minus(w[0],r))
  for(let [z,h] of [[w,r],[v,q]]){
   lt(0,h);lt(h,z[1]);let Y=plus(z[1],h),Z=minus(norm(z),h)
   lt(Y,5);lt(10,Z);lt(plus(norm(z),h),180)
   let cosh=trig(complex(0,Y))[1][0],iz=recip(Z)
   let cur=times(times(2,cosh),times(iz,plus(1,times(2,plus(iz,sq(iz))))))
   maxB2=max(maxB2,cur[1]);lt(plus(cur,I(1,1000)),B2)
   const u=core(z)
   for(let i of [0,8]){
    let diff=minus(times(h,norm(u.Bp)),plus(plus(norm(evaluate(u,i)[0]),shift),times(h,plus(I(9,1000),times(h,times(cur,I(1,2)))))))
    lt(I(1,5000),diff,"boundary");surplus=min(surplus,diff[0])
   }
  }
  for(let i=0;i<=8;i++){
   let z=center(i,j),space=minus(q,norm(sub(z,v)))
   clear=min(clear,space[0]);lt(rad,space,"inner tube")
   let [g,d]=evaluate(core(z),i)
   maxResid=max(maxResid,norm(g)[1]);minDer=min(minDer,norm(d)[0])
   lt(norm(g),I(1,10**10));lt(I(38,100),norm(d))
   if(i){let d=norm(sub(z,center(i-1,j)));lt(d,step);maxStep=max(maxStep,d[1])}
  }
 }
 let tube=plus(plus(I(1,10**10),shift),times(I(1,8),plus(times(B2,sq(step)),times(2,times(S1,step)))))
 let slope=minus(I(38,100),plus(times(B2,step),S1))
 lt(plus(tube,times(times(B2,I(1,2)),sq(rad))),times(slope,rad))
 lt(plus(plus(I(1,10**10),shift),times(times(B2,I(1,2)),sq(small))),times(I(38,100),small))
 log("54 disks, 27 nested pairs, 243 centers. Boundary margin >",asDecimal(surplus))
 log("outer curvature upper in units of 1e-32",String(maxB2),"derivative >",asDecimal(minDer))
 log("center residual upper in units of 1e-32",String(maxResid),"inner clearance >",asDecimal(clear))
 log("max step in units of 1e-32",String(maxStep),"enlarged tube radius 3/100000; perturbation 6/1000000")
 log("PASS root constants and all closed intervals")
}
windows()
