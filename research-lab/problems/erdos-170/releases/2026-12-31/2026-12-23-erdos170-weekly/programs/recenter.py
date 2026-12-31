import numpy as np, lawlp as LP
def recenter(wd,orc,t,R,iters=3):
    w,b=wd['w'],wd['b']
    for _ in range(iters):
        beta,gam=LP.window_funcs(w,b,t,R)
        hiR=orc.sup(np.real(beta))[0]; loR=-orc.sup(-np.real(beta))[0]
        hiI=orc.sup(np.imag(beta))[0]; loI=-orc.sup(-np.imag(beta))[0]
        mc=complex((hiR+loR)/2,(hiI+loI)/2)
        ghr=orc.sup(np.real(gam))[0]; glr=-orc.sup(-np.real(gam))[0]
        ghi=orc.sup(np.imag(gam))[0]; gli=-orc.sup(-np.imag(gam))[0]
        gc=complex((ghr+glr)/2,(ghi+gli)/2)
        # E gamma = 1 - G'(w)/b  =>  G'(w) ~ b(1-gc);  zero near w + v(mc), v(u)=i log(1-iu)
        Gp=b*(1-gc)
        w=w+1j*np.log(1-1j*mc)
        b=Gp
    return w,b
