// Independent integer-only check, no reads, writes or dependencies.
// Usage: node checks/real-axis.js
"use strict";
function check(b){if(!b)throw Error("certificate error")}
function fact(m){let y=1n;for(let j=1n;j<=m;j++)y*=j;return y}
function choose(n,k){return k>n?0n:fact(n)/fact(k)/fact(n-k)}
// For 0<=x<=6, delta <=.002, theta=2239/500 and lags <= .11,
// total nonstar <=.918, bound all U by a*x*x. a=A/B.
let A=918n*500n**2n*12n*500n**2n*100n**2n
let B=500n*1000n*2239n**2n*(12n*500n**2n*100n**2n-2239n**2n*11n**2n)
check(6n*A<B && 1091n*B>9n*A*2500n)
// Check R-2 + 2 sinc(x) - a*x*x > 43/10^6 at x=j/100.
// For nonnegative x<=6, truncate sinc at degree 38, ending with negative term.
// Alternating tail beginning with x^40/41! is nonnegative.
let E=fact(39n)*100n**38n
for(let j=300n;j<=600n;j++){
 let v=0n
 for(let k=0n;k<20n;k++)v+=(-1n)**k*j**(2n*k)*100n**(38n-2n*k)*(fact(39n)/fact(2n*k+1n))
 check((436400n-43n)*B*E+2000000n*B*v>100n*A*j*j*E)
}
// |second derivative|<1. Subtract 1/80000.
// x>=6 lower = 1091/2500 - 1/3 - 2*.043 > 3/100000
check(2n*43n-25n>60n && 3n*(436400n-86000n-30n)>1000000n)
// d(t)>=9t^2 on short band. perturbation fraction 10^-7.
// 0.00009..0.00011: between .001 and .003 of excess
check(198n*2n*500n**2n*10n**10n*1000n>10n**5n*10n**7n*2239n**2n*121n)
check(10n**10n*1000n<3n*500n*10n**7n*9n*81n)
// 0.00599..0.00601: p(t)=(t/r)^2(2*(t-t0)/t0)^6 +4*(t/t0)^2 < 4.1
check(10n*60100n**2n*600n**2n+40n*601n**2n*300n**6n<41n*600n**2n*300n**6n)
check(9n*599n**2n*10000n>3n*10n**10n)
check(41n*10000n*300000n<29n*10n**7n*500n)
// D0i via exact denominator clearing of all alternating terms.
let H=2239n*167n,K=500n*24000n // theta h
check(32n*H<K)
let Z=K**16n*fact(16n)
let last=0n
for(let i=2n;i<=16n;i++){
 let d=0n
 for(let k=2n;k<=i;k+=2n){
  let denom=fact(k)*choose(16n,k)
  check(fact(16n)%denom==0n)
  d+=(-1n)**(k/2n+1n)*H**k*K**(16n-k)*(fact(16n)/denom)*choose(i,k)
 }
 check(1000000n*d>Z)
 if(i===16n)last=d
}
// Only last price needs perturbation, with c16=P(h)<10^9, D16>1/2500.
check(1n*167n*1000n<7n*24000n)
check(2n*(7n-6n)*3n<=6n)
check(70000n**2n+16n*3n**6n<10n**9n*3n**6n)
check(last*2500n>Z)
check(10n**40n<32n**17n*fact(17n))
check(10n**9n*2500n*3000n*10n**17n<10n**40n)
check(2n*2500n*3000n<10n**40n)
// Atom >.62 and residue <=.6, incompatible with total <.02
check(4364n-400n-30n>3900n && 3900n>62n**2n)
check(22n*500n*100n<7n*2n*2239n*36n)
check(186n*2500n<500n*1000n)
console.log("PASS 301 exact nodes, tail and chord budgets, both short bands, 15 denominators, atom test")
