// No file access. Run as node checks/annulus2.js.
// Exact rational verification of the second cut. Input probabilities are mathematical variables.
"use strict";
function gcd(a,b){a=a<0n?-a:a;while(b)[a,b]=[b,a%b];return a}
function q(x){
 if(Array.isArray(x))return x;
 if(typeof x==="number"&&!Number.isSafeInteger(x))throw Error("use a fraction");
 let [a,b=1n]=String(x).split("/").map(BigInt);
 if(b<=0n)throw Error("denominator");
 let d=gcd(a,b);return [a/d,b/d]
}
function neg(x){let [a,b]=q(x);return [-a,b]}
function add(...xs){return xs.map(q).reduce(([a,b],[c,d])=>q((a*d+b*c)+"/"+b*d),q(0))}
function mul(...xs){return xs.map(q).reduce(([a,b],[c,d])=>q((a*c)+"/"+b*d),q(1))}
function div(x,y){let [a,b]=q(y);if(a<=0n)throw Error("division");return mul(x,[b,a])}
function pow(x,n){let [a,b]=q(x);return [a**BigInt(n),b**BigInt(n)]}
function lt(x,y){if(add(y,neg(x))[0]<=0n)throw Error("expected "+q(x)+" < "+q(y))}
function same(x,y){if(add(x,neg(y))[0]!==0n)throw Error("mismatch")}
function str(x){return q(x).join("/")}
const r="1/1000000000",tau="1/10000",ell="76/1000",E="275/100000",S="186/1000"
const M="8/5",U="1/500",T="2239/500",h="167/24000",c=mul(11,h)
lt(ell,c);lt(mul(T,add("501/500",ell)),6)
let K=add("1091/2500",neg(E),"-35/1000"),P=add(K,neg(mul(2,tau,M)))
lt(mul(M,"24/100"),K);lt("398/1000",P)
let N=add(1,div(add(mul(tau,M),E),ell))
let sc=add(1,neg(div(pow(mul(T,ell,"1/2"),2),6)))
lt("995/1000",sc)
lt(div(mul("22/7",N),mul(2,T)),pow(mul("995/1000","607/1000"),2))
lt(mul(U,S),pow("193/10000",2))
let D=add(U,div(mul(12,r,M),tau))
function bound(m){return add("193/10000","607/1000",mul(T,r,M),div(D,m))}
lt(bound("24/100"),"637/1000");lt(mul("637/1000","62/100"),P)
lt(bound("62/100"),"63/100");lt(pow("63/100",2),P)
console.log("K P N D",...[K,P,N,D].map(str))
console.log("two concentration caps",str(bound("24/100")),str(bound("62/100")))
const f="1/10000",C=10010000000n,y=div(r,f),x=div(h,f),z="11/10"
lt(1,x);lt(add(1,mul(14,y)),mul(C,pow(y,2)));lt(14,mul(2,C,y))
lt(mul(C,pow(z,2),pow("1/10",14)),"122/1000000")
// D16 has error below eps, so using D16^0-eps costs at most
// (1 + C*x^16)*(z/x)^16 * 2eps/(1/3000) at a lag t<=1.1 f.
let eps=div(1,10n**40n),de=mul(add(1,mul(C,pow(x,16))),pow(div(z,x),16),2,eps,3000)
lt(de,div(1,10n**20n))
let bill=div(mul(U,"1/10000000",add(1,"122/1000000",de)),mul(9,pow("9/100000",2)))
lt(bill,"2744/1000000");lt("2744/1000000",E)
console.log("bill < 2744/10^6, required > 2750/10^6")
// Build every signed coefficient as an integer ratio. D16 is decreased only once.
function bin(n,k){if(k<0||k>n)return 0n;let v=1n;for(let i=1;i<=k;i++)v=v*BigInt(n-i+1)/BigInt(i);return v}
function fac(n){let v=1n;for(let i=1;i<=n;i++)v*=BigInt(i);return v}
let V=[],D0=[]
for(let k=0;k<=16;k++){
 let a=(k%2?-1n:1n)*(C*bin(14,k-2)+14n*bin(14,k-1)-bin(14,k))+(k===0?1n:0n)
 V.push(mul(a,pow(x,k)))
 D0.push(!k||k%2?q(0):div(mul(k%4===2?1:-1,pow(mul(T,h),k)),fac(k)))
}
function bern(a,i){
 return add(...a.slice(0,i+1).map((u,k)=>mul(u,div(bin(i,k),bin(16,k)))))
}
let row=[]
for(let i=0;i<=16;i++){
 let b=bern(V,i),d=bern(D0,i)
 if(i<2){same(b,0);same(d,0);continue}
 if(i===16){lt(0,b);d=add(d,neg(eps));lt("1/3000",d)}
 lt("1/1000000",d)
 row.push(div(b,d))
}
for(let j=0;j<=16;j++){
 let t=mul(x,div(j,16)),v=add(1,mul(pow(add(t,-1),14),add(mul(C,pow(t,2)),mul(-14,t),-1)))
 same(v,add(...V.map((a,k)=>mul(a,pow(div(j,16),k)))))
}
let m=row.map(([a,b])=>(a<0n?-a:a)/b).reduce((x,y)=>x>y?x:y)
console.log("largest absolute coefficient, integer part",String(m))
console.log("PASS 15 exact prices with directed last denominator and all second-annulus constants")
