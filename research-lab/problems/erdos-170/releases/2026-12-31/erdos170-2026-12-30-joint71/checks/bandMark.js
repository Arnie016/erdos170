"use strict"
// Independent Taylor to Bernstein proof. No functions imported from arithmetic.js.
const S=10n**30n,N=256,d=14
function check(t,m){if(!t)throw Error(m||'assertion')}
function fac(n){let a=1n;for(let k=2;k<=n;k++)a*=BigInt(k);return a}
function comb(n,k){return fac(n)/fac(k)/fac(n-k)}
function down(a,b){return a/b-(a%b<0n?1n:0n)}
function times(z,w,D=S){return [(z[0]*w[0]-z[1]*w[1])/D,(z[0]*w[1]+z[1]*w[0])/D]}
function abs(z){return z<0n?-z:z}
function pair(m,r){return m.map(x=>{check(Number.isSafeInteger(x));return BigInt(x)*(S/r)})}
function powers(z){
 let step=[-z[1]/256n,z[0]/256n]
 check(step[0]*256n===-z[1]&&step[1]*256n===z[0])
 check(100n*(step[0]**2n+step[1]**2n)<49n*S*S)
 check(z[1]>=0n)
 let a=[[S,0n]],total=[S,0n]
 for(let i=1;i<=31;i++){
    let u=times(a[i-1],step,BigInt(i)*S);a.push(u)
    total=[total[0]+u[0],total[1]+u[1]]
 }
 let p=[[S,0n]]
 for(let j=1;j<=N;j++){
   let q=times(p[j-1],total)
   check(q[0]**2n+q[1]**2n<4n*S*S)
   p.push(q)
 }
 return [a,p]
}
function independent(Z,u,sNumerator,reserve){
 check(Z.length===27 && reserve>0&&Number.isSafeInteger(reserve))
 let rows=Array.from({length:N},()=>Array(d+1).fill(0n)),n=Z.length
 check(n*2+2===u.length)
 let weight=0n
 for(let j=0;j<=n;j++){
    let alpha=pair(u.slice(2*j,2*j+2),10n**10n)
    weight+=abs(alpha[0])+abs(alpha[1])
    let [a,p]=powers(j?pair(Z[j-1],10n**12n):[4478n*S/1000n,0n])
    for(let l=0;l<N;l++){
      let q=times([alpha[0],-alpha[1]],p[j?l:N-l])
      for(let i=0;i<=d;i++){
         let b=times(q,a[i])[0]
         rows[l][i]+=(!j&&i%2)?-b:b
      }
    }
 }
 check(weight<1000n*S)
 check(3n*S<fac(32))
 check(3000n*7n**15n*10n**11n<2n*10n**15n*fac(15))
 // D sqrt(s) norm of first pair. Obtain an upper cap by exact square comparison in ticks 1e-12.
 let lo=0n,hi=10n**12n
 const z=2854n**2n*BigInt(sNumerator)*(BigInt(u[0])**2n+BigInt(u[1])**2n)*10n**24n
 const den=10n**35n // D^2 denominator 1e10, s denominator 1e5, coefficients square 1e20
 while(hi-lo>1n){let m=(hi+lo)/2n;if(m*m*den>z)hi=m;else lo=m}
 check(hi*hi*den>z&&lo*lo*den<=z)
 let target=(hi+BigInt(reserve)*10n**6n+100n)*10n**18n
 let leaves=0,depth=0
 function visit(a,k){
   if(a.every(x=>x>target)){leaves++;depth=Math.max(k,depth);return}
   check(k<10&&a[0]>target&&a[d]>target,"Bernstein verification failed")
   let L=[a[0]],R=[a[d]]
   while(a.length>1){
      a=a.slice(1).map((x,i)=>down(a[i]+x,2n))
      L.push(a[0]);R.push(a[a.length-1])
   }
   visit(L,k+1);visit(R.reverse(),k+1)
 }
 for(let row of rows){
   let B=Array.from({length:d+1},(_,i)=>{
     let b=0n
     for(let k=0;k<=i;k++)b+=down(row[k]*comb(i,k),comb(d,k))
     return b
   })
   visit(B,0)
 }
 return [leaves,depth]
}

check(cert.min6.length===cert.anchors.length)
let total=0,level=0
for(let i=chunk*8;i<(chunk+1)*8;i++){
 const [leaves,depth]=independent(cert.anchors[i][3],cert.coeff,id===0?18600:14000,cert.min6[i])
 log(i,"mark leaves",leaves,"depth",depth,"margin 1e-6",cert.min6[i])
 total+=leaves;level=Math.max(level,depth)
}
log("PASS band",id,"chunk",chunk,"mark settings",8,"leaves",total,"depth",level)
