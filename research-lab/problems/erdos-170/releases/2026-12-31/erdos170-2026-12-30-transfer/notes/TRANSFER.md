# A direct finite transfer for this particular continuous profile

Private working note · 30 December 2026

## Which object and which assumptions?

The input is [SeanSagait’s public coefficient file](https://github.com/SeanSagait/c1c-autocorrelation-certificate/blob/308005a40a6df640b4f2124ef7d812522b792f42/pwcert_p20_dps40_S120.json), SHA-256 8aa13b614c8a4751dca0a2dde7ad556b09d9b9f225e824b0774ee22d7518340f. I keep the endpoint atom and the clipped density from the earlier Claude project and [the previous review](../inputs/PROFILE.md). The present verification concerns the bridge from this input to a finite profile. It gives an explicit finite grid size without assuming monotonicity or appealing to a transfer theorem for arbitrary measures.

Let \(h\) be zero until the first knot, then use the first ten pieces up to 1 in powers of the local coordinate \(x-a\). The tenth piece is constant. Put \(m=1+\int_0^1h\). For the assertions below assume the previous two exact continuum computations give the lag floor
\[
 h(t)+\int_0^{1-t}h(x)h(x+t)\,dx\ \ge\ \lambda=T-12/10^{38}>0
 \quad\text{for almost every }0<t<1.
\]
This floor is imported from a previous run. It was not recomputed here. Values of \(h\) outside [0,1] are never used in the displayed integral. For a formal statement requiring a continuous function on the line one can extend by constant endpoint values and keep the cropped domain. A zero extension for the convolution on the line leads to the same overlap integral, though it need not be continuous at 1.

## New exact checks and a failed shortcut

[Regularity and price script](../checks/profile.py) recomputes each join exactly, including the initial zero. For \(P(v)=\sum p_k v^k\) on a piece of length \(w\), the degree-\(d\) Bernstein coefficients are
\(B_i=\sum_{k\le i}p_k w^k\binom{i}{k}/\binom{d}{k}\).
They are all nonnegative. On the nine nonconstant pieces the derivative coefficients are \(d(B_{i+1}-B_i)/w\). Their maximum absolute value is below 5.516. By continuity and summing along the finite partition, \(h\) is nonnegative and 6-Lipschitz. The overlap is continuous in \(t\), since varying the shared interval changes its integrand by at most \(6\|h\|_\infty |\Delta t|\) and the omitted strip contributes at most \(\|h\|_\infty^2|\Delta t|\). The assumed floor extends to both endpoints and every knot.

An apparently harmless stronger assumption is false. At
\(x=118191742342477/140737488355328\) the ninth piece has a strictly negative left derivative. Direct rational evaluation gives
\(h(x-10^{-36})-h(x)>0\), approximately \(4.29687\cdot10^{-70}\). The left derivative is approximately \(-4.35911\cdot10^{-34}\). Thus sampling only the right endpoint of every cell cannot be justified by monotonicity. This counterexample concerns a possible shortcut, without affecting the earlier essential-supremum argument. [Exact assertions, decimal displays](../logs/profile.log)

## Finite bridge

For a positive integer \(n\) put \(H_i=h(i/n)+6/n\), \(0\le i<n\). For **every** \(x\in[i/n,(i+1)/n]\),
\[
 h(x)\le H_i\le h(x)+12/n.
\]
In particular this holds for the grid lag \((i+e)/n\) with \(e=0,1\). For \(0\le k\le n\) partition \([0,1-k/n]\) at multiples of \(1/n\). Both factors are bounded by the corresponding nonnegative majorants on each closed cell, up to shared endpoints of length zero. Hence
\[
 \int_0^{1-k/n}h(x)h(x+k/n)\,dx\le
 A_k=\frac1n\sum_{j=0}^{n-k-1}H_jH_{j+k},\qquad A_n=0 .
\]
Thus \(H_i+A_{i+e}\ge\lambda\). Integrating the other side of the sandwich gives \(1+\sum H_i/n\le m+12/n\).

Choose rational \(\alpha>0\) with \(\alpha^2\lambda\ge1\), set \(b_L=\alpha,\ b_R=0,\ b_i=\alpha H_i/n\), and zero-pad the interior array. By [Eriksson’s forward score](https://github.com/lluiseriksson/erdos-170-autocorrelation/blob/5c0be5b9419ee06ef640023ea6cc2b61d3712e3d/AutocorrRulers/Profile.lean#L117-L119),
\[
 n\left(\sum_{j<n}b_j b_{j+i+e}+b_L b_i+b_R b_{n-1-i}\right)
 =\alpha^2(H_i+A_{i+e})\ge1.
\]
The left endpoint term uses \(i\) for **both** choices of \(e\). No nonexistent cell \(H_n\) is evaluated in the sum. All sampled profile entries are rational. The script takes
\(n=10^{40}\) and \(\alpha=(1+\lfloor\sqrt{10^{84}/\lambda}\rfloor)/10^{42}\).
It checks
\[
 \alpha^2(m+12/n)^2 <
 2436776637802091835934739846898604421/10^{36}
\]
by exact integration of the piece coefficients and rational arithmetic. The surplus is about \(7.37\cdot10^{-37}\). This is a symbolic construction uniform in the grid indices. No array of that size was built. The price is the same rounded target used in the previous checkpoint.

## What would still be required

To deduce an asymptotic conclusion one must instantiate the **actual** finite profile type, prove its nonnegativity, mass and scores, apply [Eriksson’s discrete existence theorem](https://github.com/lluiseriksson/erdos-170-autocorrelation/blob/5c0be5b9419ee06ef640023ea6cc2b61d3712e3d/AutocorrRulers/Main.lean#L30-L44) with arbitrary accuracy and cutoff, and relate those produced rulers to the minima. The strict price slack allows any smaller positive tolerance. Arbitrarily large spans give only a liminf result absent convergence. If the squared minima converge and their limit exceeded the finite price, choose a tolerance less than half the difference and a cutoff past which all ratios exceed price plus tolerance. Existence would then contradict the definition of the minimum. These premises were not kernel-linked here. The external source’s version and any sharper rational data or ε-lift must be distinguished.

The [integral source](../lean/Transfer.lean) is a draft. The two attempts were interrupted because of system pressure. No compiler verdict was obtained. It is excluded from the accepted proof set. See [the ledger](../RUN.md) for the scope of the lightweight [discrete file](../lean/Cropped.lean). Exact polynomial checks, integral reasoning and the external theorem are separate obligations.
