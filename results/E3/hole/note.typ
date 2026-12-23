#set document(title: "The ion-temperature dip at the separatrix", date: datetime(year: 2026, month: 12, day: 23))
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
  header: [#label[*GKEYLL*  /  TCV MILLER SCAN] #h(1fr) #label[FIGURE 2 FOLLOW-UP   ·   23 DEC 2026]
    #v(3pt)#line(length: 100%, stroke: 0.7pt + rule)],
  footer: [#line(length: 100%, stroke: 0.6pt + rule)
    #v(3pt)#label[Discussion draft  ·  Scientific review, not for publication] #h(1fr) #label[#ref(repo + "results/E3/hole/README.md")[Data and methods]]],
)
#set text(font: "Libertinus Serif", size: 11.4pt, fill: ink, lang: "en")
#set par(leading: 0.51em, spacing: 0.7em)
#text(size: 24pt, weight: "bold")[The ion-temperature dip at the separatrix]

In his feedback on #ref(repo + "results/E3/report/FAFT-TCV.pdf#page=2")[Figure 2], Antoine Hoffmann flagged the ion-temperature “hole” that FAFT XL 1M missed. At 1 MW, Gkeyll’s ion temperature falls just inside the separatrix, then rises by *13.1 eV*. Two other forecasts reproduce much of that rise: *9.4 eV for XL 400k and 8.6 eV for L 400k.*

#block(above: 5pt, below: 1pt, image("hole.svg", width: 100%, alt: "At 1 MW XL 400k has a dip and rebound, but misses the late rise in Gkeyll. XL 1M misses most of the rebound. At 0.1 MW both forecasts turn upward."))
#block(above: 0pt, below: 5pt, [#set par(leading: 3pt);#text(font: sans, size: 8.2pt, fill: slate)[Outboard midplane · κ = 1.8, δ = +0.60. Dotted lines mark the separatrix. Dots on the profiles mark the two radii used to measure the rebound. The middle panel shows five consecutive 40 µs averages. All models start from the same four observed frames per case and run freely for 200 µs.]])

#sub[What the original forecast missed]
We measure the rebound from 0.50 cm inside to 1.17 cm outside the separatrix. Ion temperature combines one parallel and two perpendicular degrees of freedom: $T_i=(T_(parallel)+2T_(perp))/3$. The original XL 1M forecast gets the parallel drop nearly right. Its perpendicular rise is too small to offset that drop.

#let names = ([Gkeyll], [Repeat four inputs], [FAFT L 400k], [FAFT XL 400k], [FAFT XL 1M · Fig. 2])
#let cells = ()
#for (i, row) in vals.table.enumerate() {cells.push(names.at(i)); for n in row {cells.push(n)}}
#block(above: 8pt, below: 9pt, [
  #set text(font: sans, size: 8.8pt)
  #set par(leading: 2pt)
  #table(columns: (1fr, auto, auto, auto, auto, auto), align: (x,y) => if x == 0 {left} else {right},
    inset: (x: 7pt, y: 4.8pt), stroke: none,
    fill: (x,y) => if y == 0 {ink} else if y == 4 {rgb("#e1f4ef")} else if calc.even(y) {rgb("#f1f5f8")},
    table.header(..([1 MW · all in eV], [Inside], [Outside], [ΔT∥], [ΔT⊥], [Rebound]).map(h => text(fill: white, weight: "bold", h))), ..cells)
])

The four input frames already show a 7.0 eV rise. XL 400k sustains a rebound of 8–10 eV, but misses the late increase. Gkeyll’s rebound grows from 3.8 to 22.5 eV between the second and fourth blocks. That drift makes the 1 MW comparison *inconclusive* under our #ref(repo + "PROTOCOL.md#ion-temperature-hole-test")[block test].

We checked the training data too. At the nearest training shape (κ = 1.7, δ = +0.60) and 1 MW, Gkeyll shows a #vals.train eV rise. Both XL models saw this example. They trained independently on the same 32 runs, with 400,000 or one million next-frame targets.

#sub[Where the evidence is stronger]
At *0.1 MW*, both Gkeyll and XL 400k show a resolved dip. XL 400k predicts #vals.low.at(1) eV against #vals.low.at(0) eV in Gkeyll, closer than repeating the inputs (#vals.low.at(2) eV). This is a local success: the same forecast fails the whole-grid check on perpendicular ion temperature.

*Neither XL model beats input repetition across the 16 validation runs.* Median absolute rebound errors are #vals.median.at(0) eV for XL 400k, #vals.median.at(1) eV for XL 1M and #vals.median.at(2) eV for repetition. XL 400k has one hit, one correct absence, #vals.false false positives and #vals.uncertain inconclusive cases.

#block(fill: rgb("#edf5f8"), stroke: (left: 2pt + blue), inset: (x: 10pt, y: 9pt), above: 12pt, below: 9pt)[
  *What could keep the outer ions hot?* Hoffmann et al. describe #ref("https://arxiv.org/pdf/2510.11874v2#page=10")[hot eddies] arriving along field lines. In the #ref("https://arxiv.org/pdf/2605.01117v3#page=11")[Miller scan] they propose that at low power, positive triangularity puts trapped ions farther along the field from cold recycled ions, reducing cooling. The temperature split tells us where the forecast errs, not which process caused the dip.
]
#label[Hoffmann et al. · #ref("https://doi.org/10.5281/zenodo.20146930")[TCV Miller Geometry Parameter Scan]  ·  #ref("https://doi.org/10.1088/1741-4326/ae4eff")[Nuclear Fusion 66, 046022 (2026)]  ·  #ref("https://arxiv.org/abs/2605.01117v3")[arXiv:2605.01117v3, §VI]]
