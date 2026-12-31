// A finite Farkas separator using the full 27 of 27 bit-one equations.
const ngrid=16384
const D=I(2854,100000)
// Allowed mark radius. Includes the smoothing factor for finite rulers in the reduction.
const kap=minus(1,div(sq(theta),6000000))
lt(delta,times(times(sq(D),R),sq(kap)))
function coefficient(i,k){let j=2*k;return newdual.slice(j,j+2).map(x=>I(x,10**10))}
function weights(i){return I(186,1000)}
function gamma(j){let [w,r]=windowRow(raw[j]);return minus(w[1],r)}
function proof27(i){
 let Z=[complex(neg(theta)),...Array.from({length:27},(_,j)=>zB(j))]
 let F=[expi(complex(theta)),...Z.slice(1).map(()=>one)]
 let coeff=Z.map((_,j)=>coefficient(i,j))
 // Each summand is c_R Re(exp) + c_I Im(exp).
 let sum=I(0),cur=I(0)
 for(let j=0;j<Z.length;j++){
   let h=norm(coeff[j]);sum=plus(sum,h);cur=plus(cur,times(h,norm2(Z[j])))
 }
 lt(sum,500);lt(cur,4000000)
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
 let xerr=plus(I(5,10**12),div(cur,8*ngrid*ngrid))
 let H=minus(minus([g,g],xerr),times(times(D,sqrt(weights(i))),norm(coeff[0])))
 lt(0,H,"x subdivision")
 log("node",i,"minimum y-index",arg,"after interpolation and norm >",asDecimal(H[0]))
 return H
}

function zB(j){return alt.centers12[j].map(u=>I(u,10**12))}
function test(){
 let lo=proof27(0),r=I(125,100000),loss=I(0)
 lt(expi(complex(0,I(128,100)))[0],I(28,100))
 lt(times(I(28,100),expi(complex(0,neg(r)))[0]),I(281,1000))
 for(let j=0;j<27;j++){
   let z=zB(j),c=norm(coefficient(0,j+1))
   lt(1,z[1]);loss=plus(loss,div(times(c,I(281,1000)),z[1]))
 }
 let gap=minus(lo,times(loss,r))
 lt(0,gap)
 lt(plus(I(36,100000),plus(times(I(8,100),r),times(I(53,200),sq(r)))),times(I(38,100),r))
 log("27-mode variation factor in units 1e-32",String(loss[1]))
 log("PASS every admissible all-ones 27-root candidate with star <=.186 has at least one |G(zB)| > .00036, gap >",asDecimal(gap[0]))
}
test()
