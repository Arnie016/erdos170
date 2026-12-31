"use strict"
// Direct independent evaluator for the supplied signed row. Never reconstructs
// either two-gap polynomial. Group all cancellations before bounding the band.
const requireTrue=t=>{if(!t)throw Error('pair rational check')}
function rat(a,b=1n){
 requireTrue(b>0n)
 let g=a<0n?-a:a,h=b
 while(h!==0n)[g,h]=[h,g%h]
 return [a/g,b/g]
}
const abs=q=>[q[0]<0n?-q[0]:q[0],q[1]]
const neg=q=>[-q[0],q[1]]
const add=([x,y],[v,w])=>rat(x*w+y*v,y*w)
const mul=([x,y],[v,w])=>rat(x*v,y*w)
const div=(q,[x,y])=>mul(q,rat(y,x))
const pow=([x,y],k)=>rat(x**BigInt(k),y**BigInt(k))
const lt=([x,y],[v,w])=>requireTrue(x*w<v*y)
const dec=(q,k,up=false)=>{
 requireTrue(q[0]>0n)
 let z=(q[0]*10n**BigInt(k)+(up?q[1]-1n:0n))/q[1]
 return String(z)
}
const fac=n=>n<2?1n:BigInt(n)*fac(n-1)
const bin=(n,k)=>fac(n)/fac(k)/fac(n-k)
const zero=rat(0n),theta=rat(2239n,500n),h=rat(167n,24000n),eps=rat(1n,10n**47n)
const e=rat(1n,10n**40n),H=mul(h,theta),s=10n**8n
lt(H,rat(1n,32n));lt(div(pow(H,17),rat(fac(17))),e)
requireTrue(row.threshold==='3/200'&&row.relation==='>'&&row.cells1Through10==='105/1'&&row.remainingAndStar==='0/1'&&row.starAtMost==='93/500')
const price=i=>rat(...row.cell0ByIndex[i].split('/').map(BigInt))
const factor=[zero,zero]
for(let i=2;i<=16;i++){
 let D=zero
 for(let k=2;k<=i;k+=2){
    let entry=mul(pow(H,k),rat(bin(i,k),bin(16,k)*fac(k)))
    D=add(D,k%4?entry:neg(entry))
 }
 lt(e,D)
 factor.push(mul(mul(D,price(i)),rat(bin(16,i))))
}
// In the variable v in [-1,1], each factor is linear with denominator S.
function band(mid,r){
 const l=rat(mid-r,s),u=rat(mid+r,s)
 lt(zero,l);lt(u,h)
 const S=s*167n,m=mid*24000n,w=r*24000n
 const poly=Array(17).fill(zero)
 for(let i=2;i<=16;i++){
   let a=[1n]
   for(let j=0;j<16;j++){
     const [p,q]=j<i?[m,w]:[S-m,-w],b=Array(a.length+1).fill(0n)
     a.forEach((x,k)=>{b[k]+=p*x;b[k+1]+=q*x})
     a=b
   }
   a.forEach((x,k)=>poly[k]=add(poly[k],mul(factor[i],rat(x,S**16n))))
 }
 const tail=mul(mul(abs(price(16)),e),pow(div(u,h),16))
 const rest=poly.slice(1).map(abs).reduce(add,tail)
 const denHi=mul(pow(mul(theta,u),2),rat(1n,2n)),denLo=mul(rat(9n),pow(l,2))
 // On [0,h], d(t)>=9t^2 by the quartic cosine bound.
 lt(rat(9n),add(mul(pow(theta,2),rat(1n,2n)),neg(mul(pow(theta,4),mul(pow(h,2),rat(1n,24n))))))
 const lo=add(poly[0],neg(rest)),hi=add(poly[0],rest)
 lt(zero,lo)
 return [div(lo,denHi),div(hi,denLo),div(rat(1n,500n),denLo)]
}
const a=band(2000n,2n),b=band(10000n,10n),c=band(691000n,1000n)
const p=rat(1n,s),q=rat(9n,s),q2=add(q,neg(eps))
lt(zero,q2)
function weighted(i,move){
 return add(mul(a[i],p),move?add(mul(b[i],q2),mul(c[i],eps)):mul(b[i],q))
}
const bound=rat(8n,1000n),limit=rat(3n,200n)
for(const move of [false,true]){
 let lo=weighted(0,move),hi=weighted(1,move),extra=weighted(2,move)
 lt(extra,rat(79n,10000n))
 if(move){
   lt(rat(2888n,100000n),lo);lt(limit,lo)
   // H on the complement of the two gaps is at most the contribution of c.
   lt(add(extra,mul(rat(20n),mul(eps,c[2]))),bound)
 }else{lt(hi,bound);lt(hi,limit)}
 log(move?'A+':'A-', 'J endpoints rounded out in 1e-9',dec(lo,9),dec(hi,9,true),
      'short H upper in 1e-9',dec(extra,9,true))
}
lt(mul(mul(rat(2n),eps),add(b[2],c[2])),rat(1n,10n**42n))
log('PASS opposite signed-row outcomes at distance <=2e-47. Both direct two-gap excesses <.008.')
