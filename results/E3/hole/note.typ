#set document(title: "The ion-temperature dip at the separatrix", date: datetime(year: 2026, month: 12, day: 24))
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
  header: [#label[*GKEYLL*  /  TCV MILLER SCAN] #h(1fr) #label[FIGURE 2 FOLLOW-UP   ·   24 DEC 2026]
    #v(3pt)#line(length: 100%, stroke: 0.7pt + rule)],
  footer: [#line(length: 100%, stroke: 0.6pt + rule)
    #v(3pt)#label[Discussion draft  ·  Scientific review, not for publication] #h(1fr) #label[#ref(repo + "results/E3/hole/README.md")[Data and methods]]],
)
#set text(font: "Libertinus Serif", size: 11pt, fill: ink, lang: "en")
#set par(leading: 0.51em, spacing: 0.7em)
#text(size: 24pt, weight: "bold")[The ion-temperature dip at the separatrix]

Antoine Hoffmann pointed out the ion-temperature “hole” missing from the neural forecast in #ref(repo + "results/E3/report/FAFT-TCV.pdf#page=2")[Figure 2]. *Both 1.6M fits recover the rise across the separatrix.* At 1 MW, XL predicts 10.7 eV and XXL 15.5 eV, bracketing Gkeyll’s 13.1 eV. XXL rises earlier than Gkeyll but finishes close: 20.0 vs 20.6 eV in the last block.

#block(above: 5pt, below: 1pt, image("hole.svg", width: 100%, alt: "Mean ion temperature and rebound by 40 µs block at 1 MW and 0.1 MW. Both 1.6M fits show a rise at both powers; at low power XL matches the rebound more closely."))
#block(above: 0pt, below: 4pt, [#set par(leading: 3pt);#text(font: sans, size: 8.2pt, fill: slate)[Outboard midplane · κ = 1.8, δ = +0.60. Warm starts: four observed frames, then 200 µs without correction. Left: mean profiles; dots mark 0.50 cm inside and 1.17 cm outside the separatrix. Right: outside minus inside, in five consecutive 40 µs blocks.]])

#sub[The difference is in perpendicular ion temperature]
The rebound is $(Delta T_(parallel)+2Delta T_(perp))/3$. The original XL 1M captures the parallel drop but predicts too little perpendicular warming. Both new fits reduce that error despite predicting temperatures below Gkeyll’s at both radii.

#let names = ([Gkeyll], [Repeat four inputs], [FAFT L 400k], [FAFT XL 400k], [FAFT XL 1M · Fig. 2], [*FAFT XL 1.6M*], [*FAFT XXL 1.6M*])
#let cells = ()
#for (i, row) in vals.table.enumerate() {cells.push(names.at(i)); for n in row {cells.push(n)}}
#block(above: 8pt, below: 9pt, [
  #set text(font: sans, size: 8.8pt)
  #set par(leading: 2pt)
  #table(columns: (1fr, auto, auto, auto, auto, auto), align: (x,y) => if x == 0 {left} else {right},
    inset: (x: 7pt, y: 3.5pt), stroke: none,
    fill: (x,y) => if y == 0 {ink} else if y == 6 {rgb("#e1f4ef")} else if y == 7 {rgb("#fcecdf")} else if calc.even(y) {rgb("#f1f5f8")},
    table.header(..([1 MW · all in eV], [Inside], [Outside], [ΔT∥], [ΔT⊥], [Rebound]).map(h => text(fill: white, weight: "bold", h))), ..cells)
])

Gkeyll’s rebound grows from 3.8 to 22.5 eV between blocks two and four. This drift makes the 1 MW result *inconclusive* under our #ref(repo + "PROTOCOL.md#ion-temperature-hole-test")[block test]. The #ref(repo + "results/E5/physics/README.md")[1.6M fits] share 220 training runs and 1.6 million targets. Earlier fits used 32 runs and different schedules, so their comparison cannot isolate the effect of more data.

#sub[Can the dip develop without a turbulent starting profile?]
*Yes, in one case.* At 0.1 MW, the initial profile falls across the two radii (ΔT = #vals.initial eV). With no further observations, XXL predicts a resolved rise of #vals.cold eV in the final 200 µs against Gkeyll’s #vals.low.at(0) eV. XL’s cold result is inconclusive. Both warm starts resolve the dip: XL gives #vals.low.at(1) eV and XXL #vals.low.at(2) eV.

Across 16 runs, median absolute rebound errors for warm XL (#vals.median.at(0) eV) and XXL (#vals.median.at(1) eV) exceed input repetition (#vals.median.at(2) eV) and adjacent Gkeyll variation (#vals.median.at(3) eV). Neither model passes whole-grid stability checks.

#block(fill: rgb("#edf5f8"), stroke: (left: 2pt + blue), inset: (x: 10pt, y: 9pt), above: 12pt, below: 9pt)[
  *What could keep the outer ions hot?* Hoffmann et al. describe #ref("https://arxiv.org/pdf/2510.11874v2#page=10")[hot eddies] arriving along field lines. In the #ref("https://arxiv.org/pdf/2605.01117v3#page=11")[Miller scan] they propose that at low power, positive triangularity puts trapped ions farther along the field from cold recycled ions, reducing cooling. The temperature split tells us where the forecast errs, not which process caused the dip.
]
#label[Hoffmann et al. · #ref("https://doi.org/10.5281/zenodo.20146930")[TCV Miller Geometry Parameter Scan]  ·  #ref("https://doi.org/10.1088/1741-4326/ae4eff")[Nuclear Fusion 66, 046022 (2026)]  ·  #ref("https://arxiv.org/abs/2605.01117v3")[arXiv:2605.01117v3, §VI]]
