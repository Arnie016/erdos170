// Independent homogeneous substitution. No imports. Prints the exact combined row.
"use strict";
function check(h){if(!h)throw Error("identity failed")}
function product(a,b){
 const out=Array(a.length+b.length-1).fill(0n)
 for(let i=0;i<a.length;i++)for(let j=0;j<b.length;j++)out[i+j]+=a[i]*b[j]
 return out
}
function power(a,k){let p=[1n];for(let i=0;i<k;i++)p=product(p,a);return p}
function fact(k){return k?BigInt(k)*fact(k-1):1n}
function reduced(a,b){
 check(b>0n)
 let x=a<0n?-a:a,y=b
 while(y)[x,y]=[y,x%y]
 return String(a/x)+"/"+String(b/x)
}
// z=u/(1-u), X=h/f=4175/12. Homogeneous degree-16 coefficients
// automatically carry binomial factors which cancel in the quotient.
const one=[1n,1n],base=power(one,16),U=4175n,V=12n, C=400400000n
check(U*24000n===V*167n*50000n)
const left=power([V,V-U],6), right=power([5n*V,5n*V-U],8)
const denA=V**6n*(5n*V)**8n*5n*V*V
const second=[-5n*V*V,-10n*V*V-38n*U*V,21n*C*5n*U*U-38n*U*V-5n*V*V]
const top=product(product(left,right),second).map((v,i)=>v+denA*base[i])
const H=2239n*167n,K=500n*24000n, scale=10n**40n
const denD=K**16n*fact(16)*scale
let bot=Array(17).fill(0n)
for(let k=2;k<=16;k+=2){
 const m=denD/(fact(k)*K**BigInt(k)),poly=power(one,16-k)
 check(m*fact(k)*K**BigInt(k)===denD)
 for(let j=0;j<=16-k;j++)bot[j+k]+=(k%4===2?1n:-1n)*poly[j]*H**BigInt(k)*m
}
bot[16]-=denD/scale
check(top[0]===0n&&top[1]===0n&&bot[0]===0n&&bot[1]===0n&&top[16]>0n)
let prices={}
for(let i=2;i<=16;i++){
 check(bot[i]*1000000n>denD*base[i])
 prices[String(i)]=reduced(top[i]*denD,500n*denA*bot[i])
}
console.log(JSON.stringify({basis:"canonical Qnu at trial R=6091/2500, h=167/24000",starAtMost:"93/500",cell0ByIndex:prices,cells1Through10:"105/1",remainingAndStar:"0/1",relation:">",threshold:"3/200"},null,2))
