// Exact integer cross-products for an example passing both annulus requirements.
// No external modules. Uses the generic short-band budgets from real-axis.js.
"use strict";
function check(b){if(!b)throw Error("annulus escape error")}
const lo=5n,hi=7n,unit=100000n
// .00198*10^-7 / ((2239/500)^2/2 * (7/10^5)^2) > .004
check(198n*2n*500n**2n*unit**2n*1000n>100000n*10n**7n*2239n**2n*hi**2n*4n)
// .002*10^-7 / (9*(5/10^5)^2) < .009
check(unit**2n*1000n<500n*10n**7n*9n*lo**2n*9n)
check(lo*10n**7n>unit && hi*24000n<unit*167n)
check(4000n>2750n && 4n*4500n>1000n)
// R-2 - 20*.002 - .009 > .62^2, positive-axis coarse tail > .005
check(4364n-400n-90n>62n**2n)
check(3n*(4364n-2n*(400n+90n)-50n)>10000n)
// Both windows and means use estimates valid for the entire interval (0,h).
check(2n*180n*180n<20n*2n*500n*9n)
check(2n*180n*100n<=8n*500n*9n)
check(2239n**2n<2n*500n**2n*18n)
console.log("PASS short band [5,7]/100000 gives excess in (.004,.009), atom above .62, real tail above .005")
