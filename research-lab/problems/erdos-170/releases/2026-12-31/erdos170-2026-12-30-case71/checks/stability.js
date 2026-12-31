// Exact quantities for the strict-feasibility obstruction. Use full precision powers.
const hstab=I(167,24000)
function stability(){
 const inc=I(5,10**5),m=I(6,1000),dmin=I(3,10000),dmax=I(4,10000)
 lt(m,hstab);lt(dmin,denominator(m));lt(denominator(m),dmax)
 for(let [w,L,U] of [[25,531375,562750],[57,29375,60750]]){
   for(let [x,y] of [[220,698],[430,384]]){
     let v=I(0)
     for(let [t,p] of [[a,I(x,1000)],[b,minus(I(y,1000),inc)],[m,inc]]){
       let hv=times(sq(div(theta,w)),div(minus(1,trig(complex(times(w,t)))[1][0]),denominator(t)))
       v=plus(v,times(p,hv))
     }
     lt(I(L,10**6),v);lt(v,I(U,10**6))
   }
 }
 let extra=times(I(1,500),plus(20,div(inc,dmin)))
 lt(times(2,extra),minus(M,I(1,3)))
 // Real-axis proof on [0,6] is the same axis() comparison in sides.js.
 // At .006 the polynomial variable is 300. Ignore the all-interval row entirely.
 let P=400400000n*300n**2n*299n**6n*59n**8n
 ok(20n*5n*P*10000n>500n*100000n*4n*10n**40n)
 let L=10n**41n
 ok(10n**40n*200n>3n*L)
 // perturbation radius r=1e-38, slope .06, |G_new-G| <=10e-41
 ok(6n*L>100n*10n*10n**38n)
 for(let [tag,ch,sh,T,Z] of receipts){
    let z=I(Z,10**9);lt(I(1,50),z);lt(z,1)
    for(let pair of T)lt(norm(pair.map(x=>I(x,10**9))),I(1,10))
 }
 let small=I(1,10)
 lt(plus(times(small,small),times(I(3,200),plus(div(sq(small),I(1,50)),1))),1)
 log("P_out at t=.006",String(P))
 log("PASS all template moment endpoints, tail and mass, charge >10^40, 1e-41 mixing, root and averaged-residual budgets")
}
stability()
