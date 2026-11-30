"""Build the submission manuscript: python -m pip install reportlab."""
from pathlib import Path
import os
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle

# Set ERDOS_FONT_DIR to a directory with DejaVuSerif, DejaVuSans and DejaVuSansMono,
# or use the standard macOS supplemental Times New Roman / Arial fonts.
user_font_dir = os.environ.get("ERDOS_FONT_DIR")
if user_font_dir or not Path("/System/Library/Fonts/Supplemental/Times New Roman.ttf").exists():
    font_dir = Path(user_font_dir or "/usr/share/fonts/truetype/dejavu")
    serif_files = ["DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf",
                   "DejaVuSerif-Italic.ttf", "DejaVuSerif-BoldItalic.ttf"]
    sans, sans_b, mono = "DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSansMono.ttf"
else:
    font_dir = Path("/System/Library/Fonts/Supplemental")
    serif_files = ["Times New Roman.ttf", "Times New Roman Bold.ttf",
                   "Times New Roman Italic.ttf", "Times New Roman Bold Italic.ttf"]
    sans, sans_b, mono = "Arial.ttf", "Arial Bold.ttf", "Courier New.ttf"
for name,file in zip(("NoteSerif","NoteSerifBold","NoteSerifItalic","NoteSerifBoldItalic",
                      "NoteSans","NoteSansBold","NoteMono"), (*serif_files,sans,sans_b,mono)):
    pdfmetrics.registerFont(TTFont(name, str(font_dir / file)))
addMapping("NoteSerif", 0, 0, "NoteSerif")
addMapping("NoteSerif", 1, 0, "NoteSerifBold")
addMapping("NoteSerif", 0, 1, "NoteSerifItalic")
addMapping("NoteSerif", 1, 1, "NoteSerifBoldItalic")

out = Path(__file__).with_name("erdos-170-lean-upper-bound-2918.pdf")
pin="eb74bbf7d1ce7d01d7e5081c29a399d186767ce6"
root="https://github.com/Arnie016/erdos170/tree/"+pin+"/research-lab/problems/erdos-170/runs/2026-11-30-exact-certificates"
blob=root.replace("/tree/","/blob/")
navy=colors.HexColor("#142339")
muted=colors.HexColor("#516076")
accent=colors.HexColor("#184e77")
style={
 "title":ParagraphStyle("title",fontName="NoteSerifBold",fontSize=24,leading=27,alignment=TA_CENTER,spaceAfter=12,textColor=navy),
 "author":ParagraphStyle("author",fontName="NoteSerif",fontSize=12,leading=17,alignment=TA_CENTER,spaceAfter=16,textColor=muted),
 "kicker":ParagraphStyle("kicker",fontName="NoteSansBold",fontSize=8,leading=12,alignment=TA_CENTER,spaceAfter=12,textColor=accent),
 "h":ParagraphStyle("heading",fontName="NoteSerifBold",fontSize=15.5,leading=19,spaceBefore=11,spaceAfter=7,textColor=navy),
 "p":ParagraphStyle("text",fontName="NoteSerif",fontSize=11.6,leading=15.4,spaceAfter=9,textColor=navy,allowWidows=0,allowOrphans=0),
 "eq":ParagraphStyle("eq",fontName="NoteSerif",fontSize=11,leading=15,alignment=TA_CENTER,spaceAfter=10,textColor=accent),
 "small":ParagraphStyle("small",fontName="NoteSerif",fontSize=10,leading=13,spaceAfter=7,textColor=navy),
}
s=[]
def put(txt,k="p"):s.append(Paragraph(txt,style[k]))
def h(t):put(t,"h")
def a(href,label):return f'<a href="{href}" color="#184e77"><u>{label}</u></a>'
def eq(t):put(t,"eq")
def br():s.append(PageBreak())

put("RESEARCH NOTE  /  ADDITIVE COMBINATORICS","kicker")
put("A Lean-checked squared upper bound<br/>of 2.918 for Erdős Problem 170","title")
put("Arnav Salkade<br/>30 November 2026","author")
put("<b>Abstract.</b> Let <i>F</i>(<i>N</i>) be the least cardinality of a set of marks in {0,…,<i>N</i>} that realizes every positive difference at most <i>N</i>. We prove that for every cutoff <i>L</i> there are an integer <i>N</i> &gt; <i>L</i> and a complete restricted sparse ruler <i>A</i> with 500 |<i>A</i>|<super>2</super> ≤ 1459 <i>N</i>. The resulting squared upper bound 1459/500 = 2.918 improves the fixed 73/25 = 2.920 statement in Eriksson’s formalization [2]. We keep the same parabolic geometry, replace the finite weight certificate, and adapt the concentration and final rounding constants. The entire new statement is checked in Lean 4.31.0 with Mathlib. The underlying exact LP coefficient 2.917738219251… is an input to the proof, not the claimed upper bound.")
h("1. Statement and comparison")
put("A <i>complete restricted sparse ruler</i> of span <i>N</i> is a finite set <i>A</i> contained in {0,…,<i>N</i>} such that, for all integers 1 ≤ <i>d</i> ≤ <i>N</i>, there is <i>x</i> in <i>A</i> with <i>x</i> + <i>d</i> in <i>A</i>. The restriction is literal: folding must yield marks inside the final interval, not just particular differences in a cyclic group.")
put("<b>Theorem.</b> For each natural number <i>L</i> there exist <i>N</i> &gt; <i>L</i> and a complete restricted sparse ruler <i>A</i> of span <i>N</i> such that 500 |<i>A</i>|<super>2</super> ≤ 1459 <i>N</i>.")
eq("Consequently, liminf<sub>N→∞</sub> <i>F</i>(<i>N</i>)<super>2</super>/<i>N</i> ≤ 1459/500.")
put("The method follows the parabolic baseline, weighted sampling, hyperplane cover, carry folding and patching construction in [1, 2]. Eriksson’s release uses 420 bins (M = 120), with a tagged theorem at 2.920 and a tighter exact LP input near 2.919568. His paper also reports an unformalized M = 240 value near 2.918163. Our contribution is a 1,680-bin certificate and an end-to-end port to 2.918. We do not claim to determine the constant, to establish optimality of the weights, or to improve any lower bound.")
put("<b>Artifact:</b> "+a(root,"pinned source, exact weights, independent rebuild and replay")+"  ·  "+a(blob+"/formal/SparseRulers/Main.lean#L174-L176","theorem declaration"),"small")
br()

h("2. Exact finite certificate")
put("Let M = 480, I = 600, and B = 1680. The aspect ratio and baseline start are B/M = 7/2 and I/M = 5/4, so B = 2I + M. Write b(j) for the indicator of I ≤ j &lt; B, including when j is outside the bin domain. The certificate consists of a nonnegative integer vector w = (w<sub>0</sub>,…,w<sub>1679</sub>) and a nonnegative integer c, all scaled by S = 10<super>7</super>.")
put("For every i in {0,…,B−1} and e in {0,1}, evaluate the following integer expression:")
eq("L(e,i) = M(w<sub>i</sub> + c b(i)) + Σ<sub>0≤j&lt;B</sub> w<sub>j</sub> [ b(j+i+e) + b(j−i−e) ].")
data=[
 ["Parameter","Exact value"],["c","5,441,093"],["Sum of w","3,480,965,834"],
 ["Maximum w","4,558,908"],["K = Mc + Σ w","6,092,690,474"],
 ["Minimum L(e,i)","4,800,000,172"],["Required MS","4,800,000,000"],
]
t=Table(data,colWidths=[242,181],hAlign="CENTER")
t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),navy),("TEXTCOLOR",(0,0),(-1,0),colors.white),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#f0f4f8"),colors.white]),("FONTNAME",(0,0),(-1,0),"NoteSansBold"),("FONTNAME",(0,1),(-1,-1),"NoteSans"),("FONTSIZE",(0,0),(-1,-1),9),("BOTTOMPADDING",(0,0),(-1,-1),6),("TOPPADDING",(0,0),(-1,-1),5),("LINEBELOW",(0,-1),(-1,-1),0.5,colors.HexColor("#b9c5d3"))]))
s.append(t);s.append(Spacer(1,13))
put("A linear-program search supplied a candidate. Upward rounding produced the published integer weights; no floating-point value is trusted by the verification. An independent Python checker directly sums all 3,360 constraints. Lean checks the prefix recurrence and the minimum inequality with kernel reduction, and proves the equivalence between the prefix evaluator and the finite-sum expression.")
eq("[1 + (B−I)/M + K/(MS)]<super>2</super> / (2B/M) = 16806172142884655167 / 5760000000000000000.")
put("This rational equals 2.917738219251… and is strictly below (1.70814)<super>2</super>. A small but positive minimum surplus, 172 in units of L, is essential for the sampling step; achieving the target just on the boundary would not justify the same concentration argument.")
br()

h("3. From the certificate to the ruler")
put("<b>Baseline and expected hits.</b> In the pinned Lean proof choose primes q ≥ 10<super>40</super> and p ≥ 10<super>40</super>q<super>2</super>, let ℓ = q<super>2</super>, put m = S(1 + floor(p/(MS))), and set n = Bm. In [0,n) × Z/pZ the baseline is the complete fiber at zero plus (j,j<super>2</super>) for Im ≤ j &lt; n. For an interior distance with d not divisible by p, the interval of possible parabola positions contains a complete residue system when d &lt; Im; for d ≥ Im the fiber supplies the match. This forms the even-parity coverage. The odd-parity side draws weighted partner tickets. The transcribed finite-sum inequality in <font name='NoteMono'>H_D_lower_bound</font> has an overlap loss of at most 8 maximum ticket multiplicities. The resulting expectation μ for an interior target is at least (1 + 10<super>−8</super>)q: the relative LP surplus 172/(MS) exceeds 10<super>−8</super> after that overlap loss.")
put("<b>Concentration and labeling.</b> Put ξ = μ/10<super>9</super>. Since q + 2ξ ≤ μ, if fewer than q+1 distinct baseline partners survive, then either the hit count is at least ξ below its mean or the collision count is at least ξ. The proof bounds these by a variance term at most 10<super>18</super>/q and a collision term at most 4·10<super>9</super>/q. Averaging supplies a single realization that, including the omitted boundary targets, keeps the exceptional fraction below 10<super>−20</super>. The surviving matchings with q+1 edges are converted to labels by the upstream simultaneous hyperplane-cover lemma. After division by the square root of the labeled ambient size, the mark count has ratio at most 1.70814, including the finite rounding of m.")
put("<b>Folding and patching.</b> The source folds the finite-field coordinates, parity, and the p coordinate by the upstream carry-free folding lemmas. The proof retains a normalized mark ratio of at most 1.70815 and bounds the exceptional fraction by 10<super>−18</super>. An Erdős–Gál patch gives a complete restricted ruler with |A|/√(N+1) ≤ 1.70816. The patching statement guarantees N &gt; L and supplies large enough N to absorb the factor (N+1)/N. In particular, 500·(1.70816)<super>2</super> &lt; 1459 by a strict margin. The Lean conclusion performs the remaining integer comparison.")
put("<b>Where the proof lives.</b> <font name='NoteMono'>Weights</font> and <font name='NoteMono'>ParabolaSampling</font> verify the certificate and witness estimate; <font name='NoteMono'>SamplingMain</font> constructs the labeled set with its quantitative bounds; <font name='NoteMono'>Main</font> invokes the folding and patching modules and proves <font name='NoteMono'>SparseRulers.restricted_rulers_1459_500</font>. The result asserts unbounded existence: the prime-size thresholds are deliberately conservative and do not produce a practical finite record.")
br()

h("4. Verification, attribution and limitations")
put("<b>Reproduce the kernel check.</b> From the artifact’s <font name='NoteMono'>formal/</font> directory run <font name='NoteMono'>lake exe cache get</font>, <font name='NoteMono'>lake build</font>, and <font name='NoteMono'>lake env lean CheckAxioms.lean</font>. The toolchain is Lean 4.31.0 and the Mathlib commit is pinned by the manifest. The reference rebuild from copied source completed and printed exactly the axiom dependencies <font name='NoteMono'>[propext, Classical.choice, Quot.sound]</font> for the top-level theorem. The Lean definition proves both literal containment and every positive difference; there is no axiom assuming the optimization output is feasible. The independently rebuilt upstream tag proves 73/25, which is not a premise of the new theorem.")
put("<b>Evidence links.</b> "+a(blob+"/formal/rebuild.log","Fresh build and axiom output")+"; "+a(blob+"/lp/candidate.json","machine-readable weight vector")+"; "+a(blob+"/lp/Lp480.lean","standalone constraint check")+"; "+a(blob+"/formal/M480-port.patch","exact patch against the cited upstream repository")+". The pinned GitHub artifact records the complete statements, including the formal upper bound and the distinct smaller LP value.")
put("<b>Attribution.</b> The formalization adapts Lluis Eriksson’s MIT-licensed v1.0.0 repository. The unchanged finite-field, folding, and patching framework is credited to that work and the earlier sub-3 construction it cites. The new finite certificate, constants and adapted proof are identified by the patch. The upstream MIT license is included with the source.")
put("<b>AI disclosure.</b> OpenAI models assisted with the LP search, proof port, audits and manuscript preparation. Exact finite verification and the Lean kernel build are reproducible technical checks, not independent editorial acceptance or peer review. No academic or institutional endorsement is claimed.")
put("<b>Limitations.</b> The rational LP value 2.917738219251… is not the value of the theorem. No claim is made about the sharp unrestricted constant, the optimal parabolic geometry or priority among all public and unpublished work. The repository contains a separate Wichmann edit analysis that is not used in this proof.")

h("References")
put("[1] Anonymous. <i>A strict upper bound for restricted sparse rulers</i>. AIRR.SCIENCE, 2026. "+a("https://doi.org/10.5281/zenodo.24646267","DOI 10.5281/zenodo.24646267")+".","small")
put("[2] L. Eriksson. <i>A Sharp Improvement and First Public Lean 4 Formalization for Erdős Problem #170: 25|A|² ≤ 73N</i>. AIRR.SCIENCE, v1, 2026. "+a("https://airr.science/papers/ARR-2026-2HF5FA61MH8CQVM7/","Preprint and source links")+". Tagged Lean source at commit 52f50fbbce0503d5d1af4abc076ee1d17593d467.","small")
put("[3] T. F. Bloom, ed. "+a("https://www.erdosproblems.com/170","Erdős Problem 170: The Sparse Ruler Problem")+". Erdős Problems.","small")
put("[4] B. A. Wichmann. A note on restricted difference bases. <i>Journal of the London Mathematical Society</i>, 38 (1963), 465–466.","small")

def footer(canvas, doc):
    W,H=A4
    canvas.setStrokeColor(colors.HexColor("#b9c5d3"))
    canvas.line(59,48,W-59,48)
    canvas.setFillColor(muted);canvas.setFont("NoteSans",8)
    canvas.drawString(59,34,"ERDŐS 170   /   RESEARCH NOTE")
    canvas.drawRightString(W-59,34,str(doc.page))
doc=SimpleDocTemplate(str(out),pagesize=A4,rightMargin=58,leftMargin=58,topMargin=52,bottomMargin=65,title="A Lean-checked squared upper bound of 2.918 for Erdos Problem 170",author="Arnav Salkade",subject="Restricted sparse rulers and formal verification")
doc.build(s,onFirstPage=footer,onLaterPages=footer)
print(out)
