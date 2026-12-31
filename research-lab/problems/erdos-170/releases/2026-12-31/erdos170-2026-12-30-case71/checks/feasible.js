// Validated inverse at the central node via outward interval elimination.
function invmat(A){
 const n=A.length
 let B=A.map((row,i)=>row.concat(Array.from({length:n},(_,j)=>I(+(i===j)))))
 for(let i=0;i<n;i++){
   let t=i
   for(let j=i+1;j<n;j++)if(abs(mid(B[j][i]))>abs(mid(B[t][i])))t=j
   ;[B[t],B[i]]=[B[i],B[t]]
   let r=B[i],f=r[i][1]<0n?neg(recip(neg(r[i]))):recip(r[i])
   r[i]=I(1)
   for(let j=i+1;j<2*n;j++)r[j]=times(r[j],f)
   for(let k=0;k<n;k++)if(k!==i){
    let a=B[k],x=a[i]
    a[i]=I(0)
    for(let j=i+1;j<2*n;j++)a[j]=minus(a[j],times(x,r[j]))
   }
 }
 return B.map(row=>row.slice(n))
}
function primal(){
 let n=107,k=15,s=I(134,1000)
 let idx=cert.primal
 ok(new Set(idx).size===2*k+3&&idx.length===2*k+3&&idx.includes(n)&&idx.every(j=>Number.isInteger(j)&&j>=0&&j<=n))
 let Z=Array.from({length:k},(_,j)=>center(4,j))
 let columns=Array.from({length:n},(_,i)=>{
    let x=I(i,n-1)
    return [I(1),...expi(complex(times(theta,x))),...Z.flatMap(z=>expi(scale(z,minus(1,x))))]
 })
 let A=columns[0].map((_,j)=>{
     let avg=div(columns.reduce((a,c)=>plus(a,c[j]),I(0)),n)
     return idx.map(i=>i===n?avg:columns[i][j])
 })
 let B=invmat(A)
 ok(190951**2+243000**2===309049**2)
 let r=sqrt(div(times(delta,s),R)),target=[I(1),times(r,I(190951,309049)),times(r,I(243000,309049))]
 let rad=[I(0),I(0),I(0)]
 for(let j=0;j<k;j++){
   let [w,h]=windowRow(raw[j]),E=div(I(4,10**6),times(2,minus(w[1],h)))
   rad.push(E,E)
 }
 let margin=S,total=0n,maxErr=0n
 for(let i=0;i<B.length;i++){
   let p=I(0),err=0n
   for(let j=0;j<B.length;j++){
    if(j<3)p=plus(p,times(B[i][j],target[j]))
    err+=ceil(mag(B[i][j])*rad[j][1],S)
   }
   margin=min(margin,p[0]-err);maxErr=max(maxErr,err);total+=err
 }
 log("minimal basis weight after perturbation >",asDecimal(margin))
 log("contraction cap in units of 1e-32",String(total),"max row correction",String(maxErr))
 ok(margin>0n&&total<S)
 log("PASS positive auxiliary measure for the first 15 zeros and the prescribed mean at s=0.134")
}
primal()
