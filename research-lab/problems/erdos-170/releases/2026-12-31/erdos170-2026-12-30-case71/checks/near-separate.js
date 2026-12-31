// A finite Farkas separator using the first 16 of 27 bit-one equations.
const ngrid=8192
const D=I(2854,100000)
// Allowed mark radius. Includes the smoothing factor for finite rulers in the reduction.
const kap=minus(1,div(sq(theta),6000000))
lt(delta,times(times(sq(D),R),sq(kap)))
function coefficient(i,k){let j=2*k;return cert.dual10[i].slice(j,j+2).map(x=>I(x,10**10))}
function weights(i){return I(82+13*i,1000)}
function gamma(j){let [w,r]=windowRow(raw[j]);return minus(w[1],r)}
function nodeproof(i){
 let Z=[complex(neg(theta)),...Array.from({length:16},(_,j)=>center(i,j))]
 let F=[expi(complex(theta)),...Z.slice(1).map(()=>one)]
 let coeff=Z.map((_,j)=>coefficient(i,j))
 // Each summand is c_R Re(exp) + c_I Im(exp).
 let sum=I(0),cur=I(0)
 for(let j=0;j<Z.length;j++){
   let h=norm(coeff[j]);sum=plus(sum,h);cur=plus(cur,times(h,norm2(Z[j])))
 }
 lt(sum,300);lt(cur,360000)
 let steps=Z.map(z=>expi(scale(z,I(1,ngrid))))
 for(let z of steps.concat(F))for(let c of z)ok(c[1]-c[0]<=S/10n**19n)
 let moves=steps.map(z=>z.map(mid)),states=F.map(z=>z.map(mid)),P=coeff.map(z=>z.map(x=>{ok(x[0]===x[1]);return x[0]}))
 // True phase factors have modulus <=1. Midpoints have modulus <=1+2e-19.
 // At norm <=2 step error <=4e-19+2e-32 <5e-19. Induction gives <1e-14.
 lt(times(ngrid+1,I(5,10n**19n)),I(1,10**14))
 let minimum=null,arg=-1
 for(let k=0;k<=ngrid;k++){
   let v=0n
   for(let j=0;j<Z.length;j++){
     let q=states[j],a=q[0],b=q[1],p=moves[j]
     v+=a*P[j][0]+b*P[j][1]
     q[0]=(a*p[0]-b*p[1])/S;q[1]=(a*p[1]+b*p[0])/S
   }
   if(minimum===null||minimum>v){minimum=v;arg=k}
 }
 let g=floor(minimum,S)
 let xerr=plus(I(3,10**12),div(cur,8*ngrid*ngrid))
 let H=minus(minus([g,g],xerr),times(times(D,sqrt(weights(i))),norm(coeff[0])))
 lt(norm(coeff[0]),3);lt(I(1,10**7),H,"x subdivision")
 log("node",i,"minimum y-index",arg,"after interpolation and norm >",asDecimal(H[0]))
 return minus(H,I(1,10**7))
}
function bridge(i){
 let radius=I(3,100000),variation=I(0),root=I(0),curve=I(0)
 for(let j=0;j<16;j++){
  let a=coefficient(i,j+1),b=coefficient(i+1,j+1),c=max(norm(a)[1],norm(b)[1])
  let cap=[c,c],d=norm(sub(center(i,j),center(i+1,j)))
  let h=recip(times(2,gamma(j))) // y exp(-gamma*y) <= 1/(2 gamma), 0<=y<=1
  variation=plus(variation,times(h,times(norm(sub(a,b)),div(d,4))))
  curve=plus(curve,times(h,times(cap,div(sq(d),8))))
  root=plus(root,times(h,times(cap,radius)))
 }
 // Interpolating the norm cost. sqrt(s) has curvature <= 1/(4 s0^(3/2)).
 let s=weights(i),t=weights(i+1),u=norm(coefficient(i,0)),v=norm(coefficient(i+1,0))
 let e=max(u[1],v[1]),h=mag(minus(u,v))
 let chord=times(D,plus(times([e,e],div(sq(minus(t,s)),times(32,times(s,sqrt(s))))),times([h,h],div(minus(sqrt(t),sqrt(s)),4))))
 return plus(plus(variation,curve),plus(root,chord))
}
function allnodes(){
 ok(cert.dual10.length===9 && cert.dual10.every(r=>r.length===34))
 let H=Array.from({length:9},(_,i)=>nodeproof(i)),worst=S
 for(let i=0;i<8;i++){
  let b=bridge(i),v=min(H[i][0],H[i+1][0])-b[1]
  log("band",i,"strict lower in units of 1e-32",String(v))
  ok(v>0n,"band "+i);worst=min(worst,v)
 }
 log("PASS 16 equations impossible throughout the specified family, worst >",asDecimal(worst))
}
allnodes()
