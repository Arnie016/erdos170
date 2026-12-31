"use strict"
// BigInt closed intervals in units of 10^-64. Division by zero fails closed.
const S=10n**64n
function ok(t,msg="assertion"){if(!t)throw Error(msg)}
const max=(a,b)=>a>b?a:b,min=(a,b)=>a<b?a:b,abs=x=>x<0n?-x:x
function floor(a,b){ok(b>0n);return a/b-(a%b<0n?1n:0n)}
function ceil(a,b){return -floor(-a,b)}
function root(n){
 ok(n>=0n)
 if(n<2n)return n
 let x=1n<<BigInt(Math.ceil(n.toString(2).length/2))
 for(;;){let y=(x+n/x)/2n;if(y>=x){ok(x*x<=n&&(x+1n)**2n>n);return x}x=y}
}
function I(x,y=1){
 if(Array.isArray(x))return x
 if(typeof x==="number")ok(Number.isSafeInteger(x))
 if(typeof y==="number")ok(Number.isSafeInteger(y))
 let v=S*BigInt(x),d=BigInt(y);return [floor(v,d),ceil(v,d)]
}
function plus(a,b){a=I(a);b=I(b);return [a[0]+b[0],a[1]+b[1]]}
function neg(a){a=I(a);return [-a[1],-a[0]]}
function minus(a,b){return plus(a,neg(b))}
function times(a,b){
 a=I(a);b=I(b);let p=a[0]*b[0],q=a[0]*b[1],r=a[1]*b[0],s=a[1]*b[1]
 return [floor(min(min(p,q),min(r,s)),S),ceil(max(max(p,q),max(r,s)),S)]
}
function recip(a){a=I(a);ok(a[0]>0n);return [floor(S*S,a[1]),ceil(S*S,a[0])]}
function div(a,b){return times(a,recip(b))}
function sqrt(a){a=I(a);return [root(S*a[0]),root(S*a[1])+1n]}
function mag(a){a=I(a);return max(abs(a[0]),abs(a[1]))}
function lt(a,b,m){ok(I(a)[1]<I(b)[0],m)}
function sq(a){a=I(a);let l=a[0]<=0n&&a[1]>=0n?0n:min(abs(a[0]),abs(a[1])),h=mag(a);return [floor(l*l,S),ceil(h*h,S)]}
function mid(a){a=I(a);return (a[0]+a[1])/2n}
const asDecimal=n=>{let u=abs(n);return (n<0n?"-":"")+String(u/S)+"."+String(u%S).padStart(64,"0").slice(0,12)}
function complex(x,y=0){return [I(x),I(y)]}
function add(a,b){return [plus(a[0],b[0]),plus(a[1],b[1])]}
function sub(a,b){return [minus(a[0],b[0]),minus(a[1],b[1])]}
function scale(a,t){return a.map(v=>times(v,t))}
function mul(a,b){return [minus(times(a[0],b[0]),times(a[1],b[1])),plus(times(a[1],b[0]),times(a[0],b[1]))]}
function norm2(z){return plus(sq(z[0]),sq(z[1]))}
function norm(z){return sqrt(norm2(z))}
function inverse(z){return scale([z[0],neg(z[1])],recip(norm2(z)))}
const one=complex(1),zero=complex(0)
function expi(z){
 lt(norm2(z),256*256)
 let v=scale([neg(z[1]),z[0]],I(1,256)),p=one
 for(let j=64;j>=1;j--)p=add(one,scale(mul(v,p),I(1,j)))
 // Taylor error <= 3/65! < 10^-64.
 let fac=1n;for(let j=2n;j<=65n;j++)fac*=j
 ok(3n*S<fac)
 p=p.map(t=>[t[0]-1n,t[1]+1n])
 for(let j=0;j<8;j++)p=mul(p,p)
 ok(p.every(t=>t[1]-t[0]<S/10n**19n),"wide exp")
 return p
}
function trig(z){
 let p=expi(z),q=expi(scale(z,-1)),d=scale(sub(p,q),I(1,2))
 return [[d[1],neg(d[0])],scale(add(p,q),I(1,2))]
}
const theta=I(2239,500),R=I(6091,2500),M=minus(R,2)
const delta=plus(M,div(times(2,trig(complex(theta))[0][0]),theta))
lt(I(198,100000),delta);lt(delta,I(2,1000))
const a=I(78,1000),b=I(102,1000)
function denominator(t){return minus(1,trig(complex(times(t,theta)))[1][0])}
const da=denominator(a),db=denominator(b)
function core(z){
 const [sin,cos]=trig(z),iz=inverse(z),sinc=mul(sin,iz)
 let B=add(complex(M),scale(sinc,2)),Bp=scale(mul(sub(cos,sinc),iz),2)
 function piece(t,d){
  let [p,q]=trig(scale(z,t)),v=div(delta,d)
  return [scale(sub(one,q),v),scale(p,times(t,v))]
 }
 return {B,Bp,A:piece(a,da),C:piece(b,db)}
}
function evaluate(c,j){
 let w=I(220*8+210*j,8000),v=I(698*8-314*j,8000)
 return [c.B,c.Bp].map((B,k)=>sub(sub(B,scale(c.A[k],w)),scale(c.C[k],v)))
}
function center(i,j){return cert.centers12[i][j].map(y=>I(y,10**12))}
function windowRow(w){return [w.slice(0,2).map(x=>I(x,10**9)),I(w[8],10**9)]}
