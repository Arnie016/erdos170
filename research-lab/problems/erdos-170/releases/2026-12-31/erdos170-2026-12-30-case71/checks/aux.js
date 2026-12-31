// Explicit scalar checks supplementing the motion and control arguments.
let worst=0n,largest=0n
for(let j=0;j<27;j++){
  let [w,r]=windowRow(raw[j]);lt(r,I(388,1000));largest=max(largest,r[1])
  let g=norm(GB(zB(j))[0]);lt(g,I(1,10**9));worst=max(worst,g[1])
}
lt(plus(times(26,I(13,10**6)),plus(I(2,10**10),I(3,10**9))),I(36,10**5))
lt(plus(I(3,10**5),I(1,10**7)),I(6,10**4))
let cuts=0
for(let i of [0,10,11,14,15])for(let k=0;k<17;k++){
 let label=167*(16*i+k)
 for(let cutoff of [20,40,60,80,100,120,160,250,500,1002]){
    ok(label!==384*cutoff);cuts++
 }
}
log("Max outer radius in 1e-32",String(largest),"B atomic residual upper in 1e-32",String(worst))
log("PASS diameter, center error, control-neighborhood allowance and",cuts,"strict comparisons to rational cutoffs")
