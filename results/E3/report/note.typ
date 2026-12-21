#set document(title: "A neural forecast captures the radial structure of TCV edge transport", date: datetime(year: 2026, month: 12, day: 21))
#let ink = rgb("#122d42")
#let slate = rgb("#405c70")
#let blue = rgb("#006397")
#let orange = rgb("#b54812")
#let tint = rgb("#edf5f8")
#let rule = rgb("#ccdbe3")
#let sans = "DejaVu Sans"
#let vals = json("values.json")
#let base = "https://github.com/spolu/tokamak/blob/main/results/"
#let site = ([Edge], [Separatrix], [SOL])
#let small(size, c, body) = text(font: sans, size: size, fill: c, body)
#let ref(path, body) = link(base + path, text(fill: blue, body))
#set page(paper: "a4", margin: (x: 17mm, top: 20mm, bottom: 18mm),
  header: context [
    #small(8pt, blue)[*GKEYLL* #h(4pt) / #h(4pt) TCV MILLER SCAN] #h(1fr) #small(8pt, slate)[NEURAL FORECASTS  #h(5pt) · #h(5pt)  21 DEC 2026]
    #v(3pt)#line(length: 100%, stroke: 0.7pt + rule)
  ],
  footer: context [
    #line(length: 100%, stroke: 0.6pt + rule)
    #v(3pt)#small(8pt, slate)[Discussion draft  ·  Scientific review, not for publication] #h(1fr) #small(8pt, blue)[*#counter(page).display("1 / 1", both: true)*]
  ],
)
#set text(font: "Libertinus Serif", size: 11.6pt, fill: ink, lang: "en")
#set par(leading: 0.58em, spacing: 0.95em, justify: false, first-line-indent: 0pt)
#show heading.where(level: 1): it => block(above: 0pt, below: 10pt, inset: (top: 2pt, bottom: 3pt), text(size: 24pt, weight: "bold", it.body))
#show heading.where(level: 2): it => block(above: 14pt, below: 6pt, inset: (top: 3pt, bottom: 3pt), small(11pt, blue, strong(it.body)))
#let section(s) = block(above: 0pt, below: 6pt, small(8.5pt, orange, text(tracking: 0.8pt, weight: "bold", upper(s))))
#let lead(body) = block(above: 2pt, below: 10pt, text(size: 13.4pt, body))
#let cap(body) = block(above: 4pt, below: 9pt, inset: (top: 2pt, bottom: 2pt), [#set par(leading: 4pt);#small(8.7pt, slate, body)])
#let callout(body) = block(width: 100%, inset: (x: 12pt, y: 9pt), fill: tint, stroke: (left: 2.4pt + blue), above: 9pt, below: 7pt, body)
#let fig(name, desc) = block(above: 10pt, below: 2pt, inset: (top: 4pt, bottom: 2pt), image(name + ".svg", width: 100%, alt: desc))
#let tab(headers, labels, numbers, focus: -1, size: 9pt, padding: 4.2pt) = {
  let content = ()
  for (i, title) in labels.enumerate() {
    content.push(title)
    for number in numbers.at(i) { content.push(if type(number) == type([]) {number} else {str(number)}) }
  }
  set text(font: sans, size: size)
  set par(leading: 3pt)
  table(
    columns: (1fr,) + (auto,) * (headers.len() - 1),
    align: (col, row) => if col == 0 {left + horizon} else {right + horizon},
    fill: (col, row) => if row == 0 {ink} else if row == focus + 1 {rgb("#e1f1f7")} else if calc.even(row) {rgb("#f4f7f9")},
    stroke: none, inset: (x: 6.2pt, y: padding),
    table.header(..headers.map(h => text(fill: white, size: size - 0.4pt, weight: "bold", h))),
    ..content,
  )
}

#section[Research note  /  Four plasma shapes held out of training]
= A neural forecast captures the radial #linebreak() structure of TCV edge transport
#lead[We trained a neural operator to predict Gkeyll fields 2 µs ahead. In 200 µs forecasts without correction, it captured the peak in turbulent particle flux near the separatrix and the change in density fluctuations across it.]

The network received no training target for particle flux, heat flux or skewness. We calculated all three from its predicted fields. The clearest result is the agreement in the *shape* of the radial profiles across 16 validation simulations, even where the model underestimates their height.

#fig("overview", "Median profiles across 16 simulations. Density skewness changes sign, particle flux peaks near the separatrix and electron heat flux declines in the scrape-off layer. Both forecast fluxes are lower near the separatrix.")
#cap[*Figure 1.* Outboard midplane. At each radius, lines show the median and shading spans the middle half of the 16 runs. The dotted line separates closed field lines from the scrape-off layer (SOL). Positive flux points outward. Particle flux here is turbulent electron transport; heat flux is conductive.]

#callout[*How closely do the profiles track Gkeyll?* The median radial correlation is *0.960 for particle flux* and *0.957 for electron heat flux*. We compare each forecast with its own Gkeyll run before taking the median. These scores do not come from the smoother curves above.]

== What the network saw
We trained the Field-Aligned Fourier Transformer (*FAFT zero-shift XL 1M*) on 32 simulations. We held out two combinations of elongation κ and triangularity magnitude |δ|, each with both signs of δ and four heating powers. These 16 runs informed short-forecast model selection. They are validation cases, not a blind test.

Each forecast began with four frames of established turbulence, the geometry and the heating power. All 16 completed 100 steps. From step five onward, every dynamic input was a prediction. This tests continuation; the initial profiles and turbulence can still influence the result.

== Where the agreement is strongest
FAFT gets the direction of turbulent particle flux right at *542 of 544* radial samples, including 15 of 16 inward fluxes. At the separatrix, it captures much of the coupling between density and radial velocity. The next target is fluctuation amplitude. There, FAFT underestimates particle flux by *23%* and electron heat flux by *29%* in the median paired comparison.

#pagebreak()
#section[01  /  Profiles across the scan]
= From mean profiles to turbulent fluxes
#lead[The mean density and temperature profiles stay close to Gkeyll. A harder test is whether the fluctuations around those means carry particles and heat to the right places.]

#fig("means", "Radial profiles of mean density and electron and ion temperatures for the four validation shapes at 1 MW.")
#cap[*Figure 2.* All four validation shapes at 1 MW. Each line averages 100 frames and 24 binormal cells. Shading shows ±1 block jackknife standard error where resolved. The table below includes all four heating powers.]

== Profile shape and magnitude answer different questions
For each run, compare the 34 interior radial cells with Gkeyll’s final 200 µs. Pearson correlation measures whether the profiles rise and fall together. To measure magnitude error, sum the absolute differences over radius and divide by the sum of absolute Gkeyll values. A profile at half the correct height everywhere would score 1 for correlation but 50% error.

#tab(([Radial profile], [Earlier corr.], [FAFT corr.], [Earlier error], [FAFT error]), ([Electron density], [Electron temperature], [Ion temperature], [Relative density RMS], [Normalized potential RMS], [Density skewness], [Density–velocity correlation], [Turbulent particle flux], [Turbulent flux skewness], [Electron heat flux], [Ion heat flux]), vals.profiles, size: 8.45pt, padding: 3.2pt)
#cap[Median of 16 within-run scores. Earlier compares the preceding 200 µs of Gkeyll with the same target. This measures time variation, not a lower bound on forecast error. These exploratory scores weight radial cells equally.]

Mean density, electron temperature and ion temperature have median profile errors of *3.4%, 5.3% and 4.1%*. For turbulent particle flux, the median error is 21.7%. The density–velocity correlation profile is closer, at 9.7%. That difference motivates the decomposition on page 4.

#pagebreak()
#section[02  /  Radial structure]
= FAFT captures the shift in density skewness
#lead[Density skewness is mostly negative inside the separatrix and positive outside. FAFT gets the sign right in all 16 runs at both the separatrix and the SOL sample.]

#fig("turbulence", "Four matched 1 MW shapes. Rows show relative density RMS, normalized potential RMS, density skewness and turbulent radial particle flux across the separatrix.")
#cap[*Figure 3.* The four diagnostics from the helical-case Figure 11 applied to the TCV Miller scan. Same runs and bands as Figure 2. Density RMS is relative to mean density. Potential RMS in volts is relative to mean electron temperature in eV. Positive particle flux points outward.]

== Why skewness matters
Root-mean-square (RMS) amplitude measures fluctuation size. Skewness measures asymmetry. At fixed radius, subtract the mean over binormal position and time, divide by the RMS, then average the cube:

$ S_n = chevron.l (frac(n_e - chevron.l n_e chevron.r, sigma_n))^3 chevron.r . $

Cubing emphasizes large excursions and keeps their sign. Positive skewness is consistent with density bursts; negative skewness suggests deep depletions. This statistic alone cannot count blobs.

At the separatrix, FAFT’s median absolute skewness error is *0.082*, smaller than the *0.119* change between adjacent Gkeyll windows. Farther out, the first column illustrates the next challenge: at the SOL sample, density RMS is 18.3% of the mean in Gkeyll and 18.0% in FAFT, but skewness falls from 0.665 to 0.363. Across all powers, SOL skewness is low in 15/16 runs, with a median paired ratio of 0.58.

#pagebreak()
#section[03  /  Particle transport]
= Density and radial flow stay coupled
#lead[Dense plasma moving outward can carry more particles than dilute plasma moving back in, even with zero mean radial velocity. What matters is the joint fluctuation of density and velocity.]

At each radius, define $delta f = f - chevron.l f chevron.r$. We derive the signed radial $bold(E) times bold(B)$ drift $v_r$ from each trajectory’s *own* potential. The turbulent component of the electron particle flux factors exactly:

$ Gamma_"turb" = chevron.l delta n_e thin delta v_r chevron.r = sigma_n thin sigma_v thin rho(n_e, v_r). $

The first two terms measure absolute fluctuation amplitudes. The last measures whether high density tends to coincide with outward motion. This is a correlation *within* one trajectory, not a correlation between the forecast and Gkeyll.

#fig("factors", "Ratios for all 16 runs at the separatrix. The radial velocity RMS shows the largest average shortfall; the correlation ratios cluster around one.")
#cap[*Figure 4.* Each circle is a paired ratio at the separatrix. The diamonds show geometric means. Density and velocity remain similarly correlated on average, with appreciable differences between runs.]

#tab(([C / B], [Density RMS], [Velocity RMS], [Correlation], [Particle flux]), site, vals.particles, focus: 1)
#cap[Geometric means across 16 runs, by radius. Density RMS here is in physical units before taking the ratio, not divided by mean density as in Figure 3. C is FAFT and B is the Gkeyll target.]

== Separating alignment from amplitude
The density–velocity correlation is close to Gkeyll on average. Radial velocity RMS is 14.4% low and density RMS 9.3% low. Together, $0.907 times 0.856 times 0.980 approx 0.761$. The geometric mean is slightly below the median flux ratio of 0.771. We use geometric means because averaging logarithms turns the product into an exact sum. Multiplying three medians would not preserve that identity.

#callout[*What 0.980 means.* The correlation itself is not 0.98. The median correlations are 0.381 in Gkeyll and 0.351 in FAFT. The 0.980 is the geometric mean of the 16 paired correlation ratios.]

== Why the median flux ratio is near one in the SOL
Higher density RMS and stronger alignment offset lower radial velocity RMS. The median flux ratio is 1.001, but the 10th to 90th percentiles run from 0.79 to 1.47. An accurate central value can coexist with substantial errors in individual runs.

#pagebreak()
#section[04  /  Intermittency and heat]
= Heat transport shows a similar pattern
#lead[FAFT also captures much of the correlation between temperature and particle flux. This is a separate test: a burst of dense plasma need not be hot.]

#fig("heat", "The three rows show the skewness of local turbulent particle transport, electron conductive heat flux and ion conductive heat flux, at four shapes.")
#cap[*Figure 5.* Same runs and bands as Figure 3. Top: skewness of the local product $delta n_e thin delta v_r$, before binormal averaging. At the first column’s SOL sample it is 5.84 in Gkeyll and 2.26 in FAFT.]

Both sets of profiles show positive flux skewness in the SOL, consistent with intermittent outward transport. At the SOL sample, the medians are 3.74 in Gkeyll and 2.85 in FAFT. FAFT is lower in 11/16 runs. Its median absolute error of 0.818 matches the change between neighboring Gkeyll windows, so the evidence for a systematic bias is weaker than for density skewness.

== Electron heat depends on a different covariance
For species $s$, use the scan’s signed particle flux $Gamma_s = n_s (v_r + v_(nabla B,s)^r)$, including the grad-$B$ drift. With $T_s = (T_(parallel,s) + 2 T_(perp,s))/3$ in eV and $e$ the elementary charge, the conductive heat flux is

$ Q_s = 3/2 e thin chevron.l delta T_s thin delta Gamma_s chevron.r = 3/2 e thin sigma_(T_s) thin sigma_(Gamma_s) thin rho(T_s, Gamma_s). $

#tab(([C / B], [Temperature RMS], [Particle-flux RMS], [Correlation], [Heat flux]), site, vals.heat, focus: 1, size: 8.6pt)
#cap[Electron quantities. Geometric means of paired FAFT/Gkeyll ratios. The second factor is the RMS of fluctuations in the full signed particle flux, not the mean turbulent flux on page 4.]

At the separatrix, the temperature–flux correlation ratio is *0.960*. Particle-flux fluctuations are 17.3% weaker and temperature fluctuations 9.6% weaker. Together, $0.904 times 0.827 times 0.960 approx 0.717$, close to the median heat-flux ratio of 0.710. Both decompositions point to fluctuation amplitudes as the first place to investigate. Neither identifies the cause.

#pagebreak()
#section[05  /  Shaping]
= FAFT tracks how profiles vary with shape
#lead[When triangularity changes sign, FAFT gets the direction of the density difference right in *23 of 24* comparisons. For electron temperature, it gets *21 of 24* right.]

At fixed heating power and fixed $(kappa, |delta|)$, subtract the negative-triangularity statistic from the positive one. Four powers and two shape groups give eight pairs. We cannot isolate the effect of elongation, because triangularity magnitude changes with it.

#fig("shape", "Positive minus negative triangularity for mean density, electron temperature and turbulent particle flux at 1 MW; also shown is the contrast already in the four starting frames.")
#cap[*Figure 6.* At κ = 1.8, the positive-triangularity case has a higher edge electron temperature by 51.3 eV in Gkeyll and 50.7 eV in FAFT. The four starting frames already show a 55.3 eV difference.]

== How much does forecasting add to the four starting frames?
#tab(([Median absolute contrast error], [Zero], [Input], [Earlier], [FAFT], [Sign]), ([Electron density (10¹⁸ m⁻³)], [Electron temperature (eV)], [Ion temperature (eV)], [Density skewness], [Particle flux (10²⁰ m⁻² s⁻¹)], [Flux skewness], [Electron heat flux (kW m⁻²)]), vals.shapes, size: 8.45pt, padding: 3.5pt)
#cap[Eight pairs × three radii = 24 correlated comparisons. Zero predicts no shape effect. Input repeats the four starting frames. Earlier uses the preceding 200 µs of Gkeyll. Sign counts FAFT contrasts with the correct sign, including small differences. Particle flux here is turbulent.]

Compared with repeating the input frames, FAFT reduces median contrast error by *41% for density* and *16% for electron temperature*. It improves 19/24 and 16/24 individual comparisons, respectively.

Predicting the shape dependence of transport remains harder. FAFT beats the input estimate for turbulent particle flux, flux skewness and electron heat flux, but not a prediction of zero contrast. Even earlier Gkeyll gets the particle-flux contrast sign right only 11/24 times. Longer windows or repeated starts would help resolve small differences.

#pagebreak()
#section[06  /  Interpretation]
= Patterns change faster than profiles
#lead[The network can reproduce the radial distribution of transport without following each eddy for 200 µs. A short restart comparison shows how quickly the two tasks diverge.]

In a separate check, we initialized both Gkeyll and FAFT at matched times in two 0.5 MW cases, one per geometry group. Gkeyll restarted from the full kinetic state. FAFT saw only four frames of moments and potential. We compared both with the archived continuation. This is a check on two starting states, not a predictability bound for the scan.

#fig("memory", "Correlation with the archived spatial fluctuations over 32 microseconds for two starts. Gkeyll restart stays near one while FAFT decorrelates.")
#cap[*Figure 7.* At each lead, subtract each field’s instantaneous binormal mean at every radial and parallel cell. Correlate spatial patterns with the archive, then average the nine field correlations. Curves average the two starts; shading spans them. This is distinct from the density–velocity correlation on page 4.]

At +2 µs, the mean fluctuation correlation between FAFT and the archive was *0.9875*. Across 16 steps, the mean squared change per step was 0.114 for FAFT and 0.122 for Gkeyll in standardized units. The forecast continued to evolve at a similar scale as the spatial patterns diverged.

At +32 µs, the mean correlation with the archive was *0.999 for the restart and 0.025 for FAFT*. On the same two starts at +8 µs, the binormal mean accounted for 99.7% of the restart error, but fluctuations accounted for 88.1% of the model error. Both percentages refer to standardized mean squared error. The restart discrepancy does not, by itself, explain the forecast error.

The reference is the archived solver, not the physical plasma. These data do not establish timestep convergence. In particular, the 2 µs output cadence cannot resolve the frequency of a possible high-frequency mode, and we did not vary the $omega_H$ timestep constraint.

== Can the network develop turbulence from a smooth start?
The 200 µs averages include the early interval when FAFT still follows individual structures. The model may also carry forward turbulence present in its inputs. To separate these effects, compare a repeated initial frame with short and longer Gkeyll initializations at the same simulation age.

#callout[*A question for the simulation team.* Would a breakdown of particle flux by binormal wavenumber be the best way to locate the velocity deficit? Conditioning flux on large density excursions would instead test whether rare bursts account for the difference.]

== Model and physical validity
#text(size:10.4pt)[FAFT has 28.05M parameters. We minimized standardized squared error on one million sampled one-step targets: four velocity moments per species and potential on a 36 × 24 × 16 grid. The model mixes binormal Fourier modes and connects closed parallel endpoints without a binormal shift. This does not establish a solver boundary convention.

We kept all samples without clipping. Every forecast has at least one nonpositive directional temperature. The largest count is for parallel ion temperature: 1,185 of 1,305,600 midplane samples versus 7 for Gkeyll. Numerical completion does not guarantee physical validity.]

#pagebreak()
#section[Reference  /  Measurement and uncertainty]
= Transport across all 16 simulations
#fig("ratios", "Ratios grouped by four shapes and four heating powers. Both flux ratios lie below one in the same 15 of 16 cases.")
#cap[*Figure 8.* At the separatrix, FAFT underpredicts both fluxes in the same 15 runs. The exception is 5 MW at κ = 1.8, δ = +0.60. Median paired ratios are 0.771 and 0.710, not ratios of group medians.]

*A* is the preceding 200 µs of Gkeyll, *B* its final 200 µs, and *C* the forecast at B’s timestamps. We report medians across runs. A–B measures variability between windows, not an error floor.

#let names = ([Density skewness], [Flux skewness], [Particle flux¹], [Electron heat flux²])
#let labels = ()
#let values = ()
#for (i, group) in vals.comparison.enumerate() {
  for (j, row) in group.enumerate() {
    labels.push(if j==0 {strong(names.at(i))} else {[]})
    values.push((site.at(j),..row))
  }
}
#tab(([Statistic], [Location], [B], [C], [|A−B|], [|C−B|], [C < B]), labels, values, size: 8.5pt, padding: 2.8pt)
#cap[¹ Turbulent electron E×B flux in 10²⁰ m⁻² s⁻¹.  ² Conductive heat flux in kW m⁻². At the separatrix the median particle and heat errors are respectively 2.57 and 1.97 times the corresponding A–B changes.]

#v(3pt)
#tab(([Sign matches out of 544], [Always positive], [Earlier Gkeyll], [FAFT]), ([Density skewness], [Flux skewness], [Turbulent particle flux], [Electron heat flux], [Ion heat flux]), vals.signs, size: 8.35pt, padding: 3pt)
#cap[16 runs × 34 radial cells, not 544 independent trials. FAFT matches 94.7% of density-skewness signs and 99.6% of particle-flux signs. Electron heat flux is positive in 543/544 targets, making its direction less informative.]

#text(size:10.4pt)[At each radius, we average over 24 binormal cells with Jacobian and trapezoidal weights and 100 equally weighted times. Edge, separatrix and SOL denote samples near $r\/a = 0.9, 1.0, 1.2$. Bands in Figures 2, 3 and 5 omit one 40 µs block at a time. We omit bands for unresolved autocorrelation. Drift flags affect 14/16 separatrix particle-flux comparisons.]

#cap[*Data and credit.* A. C. D. Hoffmann et al., #link("https://doi.org/10.5281/zenodo.20146930")[TCV Miller Geometry Parameter Scan] and #link("https://doi.org/10.1088/1741-4326/ae4eff")[Nuclear Fusion, doi:10.1088/1741-4326/ae4eff]. Figure 3 follows Antoine C. D. Hoffmann’s suggestion. Scientific review only. Publication requires his approval and co-authorship.]
#small(8.5pt, blue)[#ref("E3/fig11.md")[All powers and tables]   ·   #ref("E3/report/heat.csv")[Heat factors]   ·   #ref("E3/shaping.md")[Shape contrasts]   ·   #ref("E3/restart-correlations.md")[Restart controls]   ·   #ref("E2d/FAFT.md")[Model]]
