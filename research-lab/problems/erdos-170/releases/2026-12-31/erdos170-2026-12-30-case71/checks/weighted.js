// Frequency-specific displacement and summed-wave obstruction.
// Inputs identical to the 27-mode check. No sampling in the lag variable.
function weighted(){
 let h=I(167,24000),eps=I(32,10**10),rho=I(1,3400)
 for(let [C,d] of [[I(13,10),I(25,1000)],[4,I(207,1000)],[47,I(1167,1000)]]){
   lt(div(plus(1,times(C,4)),times(500,d)),I(1,2))
 }
 let v=I(0),total=I(0),peak=0n
 for(let j=0;j<27;j++){
   let b=alt.centers12[j].map(x=>I(x,10**12))
   let c=newdual.slice(2*j+2,2*j+4).map(x=>I(x,10**10))
   let weight=div(norm(c),b[1])
   let Q=div(times(I(11,5000),norm2(b)),times(18,minus(1,div(times(h,norm(b)),3))))
   let m=max(S/2n,Q[1]),cap=[m,m]
   peak=max(m,peak);lt(cap,I(25,4))
   v=plus(v,times(weight,cap));total=plus(total,weight)
 }
 lt(v,I(1721,10));lt(total,126)
 const g=I(185,100000),d=I(7,1000),sum=I(512,10000)
 lt(plus(eps,times(I(25,4),rho)),g)
 lt(plus(times(126,eps),times(I(1721,10),rho)),sum)
 for(let [old,step] of [[I(776,1000),I(2,100)],[I(2,100),d]]){
   lt(g,times(step,minus(I(30,100),times(I(265,1000),old))))
 }
 lt(I(298,1000),minus(I(30,100),times(I(265,1000),d)))
 lt(times(I(28,100),expi(complex(0,neg(d)))[0]),I(282,1000))
 lt(times(sum,I(282,1000)),times(I(485,10000),I(298,1000)))
 log("upper endpoints in 1e-32. max price norm",String(peak),"sum of weights",String(total[1]),"weighted norms",String(v[1]))
 log("PASS every coupled 27-mode law in scope has max residual >.00185 or weighted sum >.0512")
 log("PASS sum-norm distance to B strictly greater than 1/3400 under the same hypotheses")
}
weighted()
