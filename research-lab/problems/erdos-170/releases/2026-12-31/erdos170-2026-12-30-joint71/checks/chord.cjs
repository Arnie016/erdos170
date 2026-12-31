'use strict'
// Independent chord check. Rational Taylor at the tiny phase step computed
// by exact powers with one final division. No shared exponential routine.
const task=Number(process.argv[2])
if(![0,1,2].includes(task))throw Error('specify 0, 1 or 2')
const get=t=>require("../inputs/"+t+".json")
let c=task===2?get("cell0"):get("band"+task)
if(task<2)c.anchors=get("band"+task+"a").concat(get("band"+task+"b"))
const row=[133,125,10][task], s=[186n,140n,186n][task]
const Z=[[ -4478000000000,0],...c.anchors[row][3]]
const A=c.coeff
const N=32768n,S=10n**24n,F=10n**12n,T=10n**10n
const check=b=>{if(!b)throw Error('invalid chord certificate')}
check(Z.length===28&&A.length===56&&Z.flat().concat(A).every(Number.isSafeInteger))
function fac(k){let a=1n;for(let j=2n;j<=k;j++)a*=j;return a}
function wave(a,b,d,m){
  // Argument is (a+ib)/d. Sum the complex exponential with a shared denominator.
  let u=1n,v=0n,x=0n,y=0n,h=fac(m)
  for(let j=0n;j<=m;j++){
    let w=d**(m-j)*(h/fac(j))
    x+=w*u;y+=w*v
    ;[u,v]=[u*a-v*b,u*b+v*a]
  }
  return [x*S/(d**m*h),y*S/(d**m*h)]
}
check(3n**5n*5n**61n*S<fac(61n))
check(3n*180n**11n*S<fac(11n)*N**11n)
check(4n+7n*N<10n**7n)
const abs=a=>a<0n?-a:a
let l1=0n,curve=0n
let stages=Z.map(([x,y],j)=>{
  x=BigInt(x);y=BigInt(y)
  let a=BigInt(A[2*j]),b=BigInt(A[2*j+1])
  let v=x*x+y*y
  check(y>=0n&&v<180n**2n*F**2n)
  l1+=abs(a)+abs(b)
  curve+=v*(abs(a)+abs(b))
  return [...(j?[S,0n]:wave(0n,4478n,1000n,60n)),...wave(-y,x,F*N,10n),a,b]
})
check(l1<1000n*T)
let low=null,where=0
for(let k=0;k<=Number(N);k++){
  let t=0n
  for(let o of stages){
    let x=o[0],y=o[1]
    t+=x*o[4]+y*o[5]
    o[0]=(x*o[2]-y*o[3])/S
    o[1]=(x*o[3]+y*o[2])/S
  }
  if(low===null||t<low){low=t;where=k}
}
// Fraction lower = low/(S*T) - 1e-11 - curve/(8 F^2 T N^2) - min6/1e6
let m=BigInt(c.min6[row])
let den=S*T*8n*F*F*N*N
let num=low*8n*F*F*N*N-den/10n**11n-curve*S-den/10n**6n*m
check(num>0n)
let gap=num*num*10n**13n*T*T-den*den*2854n**2n*s*(BigInt(A[0])**2n+BigInt(A[1])**2n)
check(gap>0n)
console.log("PASS chord",task,"row",row,"min index",where,"intervals",String(N),"min6",String(m))
