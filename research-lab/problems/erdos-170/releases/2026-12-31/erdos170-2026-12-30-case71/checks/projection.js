function zB(j){return alt.centers12[j].map(u=>I(u,10**12))}
// Uniform analytic and projection budgets over all lags. No sampling in t.
function budgets(){
 let L=I(501,500),h=div(L,144),cut=times(11,h),T=theta
 function cosh(a){return trig(complex(0,a))[1][0]}
 // intervals [0,.16], [.16,.4], [.4,L] for V_z
 lt(9,minus(div(sq(T),2),div(times(sq(sq(T)),sq(I(16,100))),24)))
 for(let [x,y,d] of [[I(16,100),I(4,10),I(24,100)],[I(4,10),L,I(12,10)],[cut,L,I(58,1000)]]){
   lt(times(T,plus(x,y)),I(628,100))
   lt(d,denominator(x))
 }
 let maxY=I(452,100),U=I(1,500)
 lt(cosh(times(maxY,L)),47)
 lt(cosh(times(maxY,I(16,100))),I(13,10))
 lt(cosh(times(maxY,I(4,10))),4)
 lt(cosh(times(maxY,cut)),I(11,10))
 for(let v of [I(180*13,10*500*9),I(4*4*100,10*500*24),I(501*47*10,500*500*12)])lt(v,I(8,100))
 lt(I(180**2*13,10*500*18),5)
 lt(div(times(U,48),I(24,100)),5)
 let low=S,slack=S,room=S
 for(let j=0;j<27;j++){
   let [z,r]=windowRow(raw[j]),[v,q]=windowRow(pilot[j])
   let Y=plus(z[1],r),iz=recip(minus(norm(z),r))
   lt(Y,maxY);lt(plus(norm(z),r),180)
   let cur=times(times(2,cosh(Y)),times(iz,plus(1,times(2,plus(iz,sq(iz))))))
   lt(cur,I(53,100))
   let m=minus(norm(core(z).Bp),plus(times(cur,r),I(8,100)))
   lt(I(6,100),m);low=min(low,m[0])
   let seg=minus(q,norm(sub(v,zB(j))))
   lt(0,seg);lt(I(125,100000),minus(r,norm(sub(z,zB(j)))))
   lt(I(38,100),norm(core(zB(j)).Bp))
   room=min(room,minus(r,norm(sub(z,zB(j))))[0])
   for(let a of [raw[j],pilot[j]]){
     let rr=I(a[8],10**9),rho=I(a[7],10**9)
     let t=minus(times(minus(1,rho),expi(complex(0,neg(minus(rr,I(1,10**7)))))[0]),1)
     lt(0,t);slack=min(slack,t[0])
   }
 }
 log("all 27 lower Lipschitz constants >",asDecimal(low),"minimum outer clearance of B >",asDecimal(room))
 log("both log-radius checks have 1e-7 radial buffer")
 // Lower denominators and coefficient norms.
 const u=I(32,1000),v=I(126,100),theta2=sq(theta),small=times(9,sq(h))
 lt(times(T,h),u);lt(times(180,h),v)
 let X=times(T,cut);lt(X,I(344,1000))
 lt(18,times(theta2,minus(1,div(sq(X),6))))
 let lower=times(theta2,minus(div(minus(1,div(sq(X),2)),2),div(u,times(6,minus(1,div(u,4))))))
 lt(9,lower)
 let fac=1n,pw=u,qw=v;for(let j=2n;j<=17n;j++){fac*=j;pw=times(pw,u);qw=times(qw,v)}
 // direct integer test for the tiny d remainder, avoiding the interval grid
 ok(32n**17n*10n**39n<1000n**17n*fac)
 lt(div(times(times(U,47),qw),I(fac)),I(2,10**14))
 lt(I(4,10000),small);lt(I(3,10**6),div(small,120))
 lt(I(25,1000),minus(I(58,1000),minus(expi(complex(0,neg(u)))[0],1)))
 lt(expi(complex(0,neg(v)))[0],4)
 lt(div(times(U,div(sq(v),times(2,minus(1,div(v,3))))),small),7)
 lt(div(times(U,plus(1,times(I(11,10),4))),small),26)
 lt(div(times(U,1+47*4),I(25,1000)),26)
 lt(plus(times(26,I(2,10**7)),I(2,10**10)),I(6,10**6))
 lt(plus(times(26,I(13,10**6)),I(3,10**9)),I(36,10**5))
 lt(times(I(2854,100000),times(3,div(I(2,10**7),I(56,100)))),I(1,10**7))
 log("PASS projection norm 26, pointwise price error <1e-10, uniform transform derivative of V <.08")
}
budgets()
