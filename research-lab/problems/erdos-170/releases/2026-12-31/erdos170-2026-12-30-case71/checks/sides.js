// Central models A0 and B. Uniform main bands, remaining 1e-7 split as in the notes.
const h=I(167,24000),p=I(1,10**7),Dhat=I(2853950952968340477122819290111903193n,10n**38n)
const A0=[
 [a,I(1,100000),I(325,1000)], [b,I(1,100000),I(5409999,10**7)],
 [I(2,100000),I(2,10**8),I(1,10**8)], [I(12,100000),I(12,10**8),I(9,10**8)]]
const gArc=I(1,500),tiny=I(1,10**12)
function axis(){
 // Nonstar mass <=.918 and support <= .111.
 const K=div(times(gArc,I(918,1000)),times(sq(theta),minus(1,div(sq(times(theta,I(111,1000))),12))))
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
   lt(times(h,ids[k]),l);lt(u,times(h,ids[k]+1));lt(u,I(111,1000))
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
 if(label!=='C-')lt(I(15,1000),J);lt(I(275,100000),E);lt(I(5,1000),minus(minus(M,I(1,3)),times(2,excess)))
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
   // Use the second-order error for B and C-.
   if(label==="B"||label==="C-"){
     // Second derivative via quotient rule and |d'|<=5, |d''|<=21, 1/d<21
     let bound=times(sq(div(theta,w)),21*w*w+2*w*5*21**2+2*21*21**2+4*25*21**3)
     err=plus(times(2,p),times(bound,I(1,6*10**12)))
   }
   let lo=minus(c,err),hi=plus(c,err),guard=I(20,10**9)
   lt(plus(I(L,10**6),guard),lo);lt(hi,minus(I(U,10**6),guard))
   log(label,w,"moment interval scaled by 1e32",String(lo[0]),String(hi[1]))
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
model("A0",A0,I(134,1000),[11,14,0,0])
model("B",bands,sB,[10,15,0])
model("C-",[[7700000,100,26630000],[10900000,100,63869990],[2000,2,1],[10000,10,9]].map(
 ([x,w,p])=>[I(x,10**8),I(w,10**8),I(p,10**8)]),I(95,1000),[11,15,0,0])
