#set document(title: "The ion-temperature dip at the separatrix", date: datetime(year: 2026, month: 12, day: 29))
#let ink = rgb("#122d42")
#let slate = rgb("#405c70")
#let blue = rgb("#006397")
#let rule = rgb("#ccdbe3")
#let sans = "DejaVu Sans"
#let vals = json("values.json")
#let repo = "https://github.com/spolu/tokamak/blob/main/"
#let ref(url, body) = link(url, text(fill: blue, body))
#let label(body) = text(font: sans, size: 8pt, fill: slate, body)
#let sub(body) = block(above: 12pt, below: 6pt, inset: (top: 2pt, bottom: 1pt), text(font: sans, weight: "bold", size: 10.5pt, fill: blue, body))
#set page(paper: "a4", margin: (x: 17mm, top: 20mm, bottom: 18mm),
  header: [#label[*GKEYLL*  /  TCV MILLER SCAN] #h(1fr) #label[FIGURE 2 FOLLOW-UP   ·   29 DEC 2026]
    #v(3pt)#line(length: 100%, stroke: 0.7pt + rule)],
  footer: [#line(length: 100%, stroke: 0.6pt + rule)
    #v(3pt)#label[Discussion draft  ·  Scientific review, not for publication] #h(1fr) #label[#ref(repo + "results/E3/hole/README.md")[Data and methods]]],
)
#set text(font: "Libertinus Serif", size: 11pt, fill: ink, lang: "en")
#set par(leading: 0.51em, spacing: 0.7em)
#text(size: 24pt, weight: "bold")[The ion-temperature dip at the separatrix]

Antoine Hoffmann noticed that the original forecast in #ref(repo + "results/E3/report/FAFT-TCV.pdf#page=2")[Figure 2] missed the ion-temperature “hole.” At 1 MW, *FAFT Deep XL MSE 3.2M predicts a 16.2 eV rebound*, versus 13.1 eV in Gkeyll. The largest rebound comes one 40 µs block early.

#block(above: 5pt, below: 1pt, image("hole.svg", width: 100%, alt: "Warm profiles and five 40 µs rebounds at 1 and 0.1 MW. Deep XL MSE peaks in block three, Gkeyll in block four at 1 MW. At 0.1 MW the two mean profiles nearly overlap."))
#block(above: 0pt, below: 4pt, [#set par(leading: 3pt);#text(font: sans, size: 8.2pt, fill: slate)[Outboard midplane · κ = 1.8, δ = +0.60. Warm starts: eight observed frames for Deep XL, four otherwise, then 200 µs of free prediction. Rebound = temperature 1.17 cm outside the separatrix minus temperature 0.50 cm inside.]])

#sub[Why the temperature turns upward]
The rebound is $(Delta T_(parallel)+2Delta T_(perp))/3$. The original XL 1M predicts too little perpendicular warming to offset the parallel drop. Deep XL predicts too much, even though its outer temperature is within 1 eV of Gkeyll’s.

#let names = ([Gkeyll], [Repeat four inputs], [FAFT L 400k], [FAFT XL 400k], [FAFT XL 1M · Fig. 2], [*FAFT XL 1.6M*], [*FAFT XXL 1.6M*], [Repeat eight inputs], [*FAFT Deep XL MSE 3.2M*])
#let cells = ()
#for (i, row) in vals.table.enumerate() {cells.push(names.at(i)); for n in row {cells.push(n)}}
#block(above: 8pt, below: 9pt, [
  #set text(font: sans, size: 8.8pt)
  #set par(leading: 2pt)
  #table(columns: (1fr, auto, auto, auto, auto, auto), align: (x,y) => if x == 0 {left} else {right},
    inset: (x: 7pt, y: 3pt), stroke: none,
    fill: (x,y) => if y == 0 {ink} else if y == 9 {rgb("#f2e6f4")} else if y == 6 {rgb("#e1f4ef")} else if y == 7 {rgb("#fcecdf")} else if calc.even(y) {rgb("#f1f5f8")},
    table.header(..([1 MW · all in eV], [Inside], [Outside], [ΔT∥], [ΔT⊥], [Rebound]).map(h => text(fill: white, weight: "bold", h))), ..cells)
])

Gkeyll’s 1 MW rebound drifts, so the #ref(repo + "PROTOCOL.md#ion-temperature-hole-test")[block test] is *inconclusive*. The #ref("https://github.com/spolu/tokamak/blob/88ea1e109aaa23e9b815e35cc059136cb5be11b4/results/E5/deep-xl/README.md")[12-block Deep XL] and the six-block 1.6M fits used 220 runs. History, sampling and training budgets differ; this does not isolate depth.

#sub[A close mean profile does not guarantee a resolved dip]
At *0.1 MW*, warm Deep XL gives #vals.low.at(3) eV against Gkeyll’s #vals.low.at(0) eV. From frame zero it gives #vals.deep_cold eV. Both rebounds are positive, but the drop on the inner side drifts in both forecasts. XXL 1.6M does resolve the dip from frame zero (#vals.cold eV), without later observations.

Across 16 runs, *Deep XL’s median absolute rebound error is #vals.median.at(2) eV* versus #vals.median.at(3) eV for repeating its eight inputs, #vals.median.at(0) eV for XL 1.6M and #vals.median.at(1) eV for XXL 1.6M. All three fail whole-grid stability checks.

#block(fill: rgb("#edf5f8"), stroke: (left: 2pt + blue), inset: (x: 10pt, y: 9pt), above: 12pt, below: 9pt)[
  *What keeps the outer ions hot?* Hoffmann et al. describe #ref("https://arxiv.org/pdf/2510.11874v2#page=10")[hot eddies] arriving along field lines. In the #ref("https://arxiv.org/pdf/2605.01117v3#page=11")[Miller scan] they propose that positive triangularity separates trapped ions from cold recycled ions, reducing cooling at low power. The profiles alone cannot distinguish these mechanisms.
]
#label[Hoffmann et al. · #ref("https://doi.org/10.5281/zenodo.20146930")[TCV Miller Geometry Parameter Scan]  ·  #ref("https://doi.org/10.1088/1741-4326/ae4eff")[Nuclear Fusion 66, 046022 (2026)]  ·  #ref("https://arxiv.org/abs/2605.01117v3")[arXiv:2605.01117v3, §VI]]
