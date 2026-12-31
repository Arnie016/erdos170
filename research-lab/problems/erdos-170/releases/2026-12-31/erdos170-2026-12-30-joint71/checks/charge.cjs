'use strict'
// Direct blossom restriction of the saved prices. Never regenerates the prices.
const row=require("../inputs/TWO-GAPS-ROW.json")
function assert(t){if(!t)throw Error("signed row check failed")}
function gcd(x,y){while(y)[x,y]=[y,x%y];return x>=0n?x:-x}
function lcm(x,y){return x/gcd(x,y)*y}
function fac(k){let x=1n;for(let j=1n;j<=k;j++)x*=j;return x}
function bin(n,k){return fac(n)/fac(k)/fac(n-k)}
assert(row.cells1Through10==="105/1" && row.remainingAndStar==="0/1")
assert(row.starAtMost==="93/500"&&row.threshold==="3/200"&&row.relation===">")
assert(Object.keys(row.cell0ByIndex).length===15)
const thetaNum=2239n,thetaDen=500n,hNum=167n,hDen=24000n
const a=hNum*thetaNum,b=hDen*thetaDen
const base=b**16n*fac(16n)
const values=[[0n,1n],[0n,1n]]
for(let j=2n;j<=16n;j++){
  // D0_j times base, since k! binom(16,k) = 16! / (16-k)!
  let D=0n
  for(let k=2n;k<=j;k+=2n){
    let part=bin(j,k)*a**k*b**(16n-k)*fac(16n-k)
    D+=k%4n===2n?part:-part
  }
  assert(D>0n)
  let [n,d]=row.cell0ByIndex[String(j)].split("/").map(BigInt)
  assert(d>0n)
  if(j===16n)assert(n>0n)
  values.push([n*D,d*base])
}
// Entire band [.0000999999,.0001000001] belongs to cell 0.
const low=999999n,high=1000001n,den=10n**10n
const v=den*hNum,l=low*hDen,u=high*hDen
assert(0n<l&&l<u&&u<v)
let S=values.reduce((z,[n,d])=>lcm(z,d),1n)
const w=values.map(([n,d])=>n*(S/d))
S*=v**16n
let minimum=null,maximum=null
for(let k=0;k<=16;k++){
  let p=w.slice()
  for(let i=0;i<16;i++){
    let t=i<k?u:l
    p=p.slice(1).map((y,j)=>p[j]*(v-t)+y*t)
  }
  assert(p.length===1&&p[0]>0n)
  if(minimum===null||p[0]<minimum)minimum=p[0]
  if(maximum===null||p[0]>maximum)maximum=p[0]
}
assert(1000000n*minimum>1980n*S)
const [n16,d16]=row.cell0ByIndex["16"].split("/").map(BigInt)
const E=(thetaNum*high)**18n*n16, F=(thetaDen*den)**18n*d16*fac(18n)
assert(1000000n*(maximum*F+E*S)<2020n*S*F)
// .0000001/ d(t) on this band bounded between .99 and 1.12
const dU=(thetaNum*high)**2n,dV=2n*(thetaDen*den)**2n
assert(99n*dU*10n**7n<100n*dV)
assert(112n*9n*low**2n*10n**7n>100n*den**2n)
// Two other bands lie in cells 10 and 16. Check a lower bound on their
// 17 adjusted denominator controls by a geometric sum.
for(let [center,j] of [[7500000n,10n],[11300000n,16n]]){
  assert((center-1n)*hDen>j*10n**8n*hNum)
  assert((center+1n)*hDen<(j+1n)*10n**8n*hNum)
  assert((j+1n)*hNum*100n<=16n*hDen)
  assert(9n*(j*hNum)**2n*(b-a)>hDen**2n*a)
}
const major=105n*34252n
let L=major*1000n+1980n*99n,H=major*1000n+2020n*112n
assert(L>3596650000n && H<3596700000n)
console.log("PASS raw signed row, 17 positive restricted coefficients. Strict bounds in 1e-8",String(L),String(H))
