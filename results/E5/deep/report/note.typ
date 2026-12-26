#set document(title: "TCV edge transport and shaping: three XXL neural forecasts", date: datetime(year: 2026, month: 12, day: 26))
#let ink = rgb("#142e4a")
#let slate = rgb("#415e72")
#let teal = rgb("#007465")
#let rust = rgb("#ac4c12")
#let rule = rgb("#c7d8df")
#let vals = json("values.json")
#let sans = "DejaVu Sans"
#let small(size, c, body) = text(font: sans, size: size, fill: c, body)
#let base = "https://github.com/spolu/tokamak/tree/xxl-deep-2512/results/E5/deep/"
#let ref(path, body) = link(base + path, text(fill:teal,body))
#set page(paper:"a4", margin:(x:16mm, top:19mm, bottom:17mm),
  header: context [#small(8pt,teal)[*GKEYLL*   /   TCV MILLER SCAN] #h(1fr) #small(8pt,slate)[FAFT  ·  THREE XXL MODELS   /   26 DEC 2026]
    #v(3pt)#line(length:100%,stroke:0.65pt+rule)],
  footer: context [#line(length:100%,stroke:0.65pt+rule)
    #v(3pt)#small(8pt,slate)[Discussion draft  ·  Scientific review only  ·  Not for publication] #h(1fr) #small(8pt,teal)[*#counter(page).display("1 / 1",both:true)*]],
)
#set text(font:"Libertinus Serif",size:11.2pt,fill:ink,lang:"en")
#set par(leading:0.51em,spacing:0.77em,justify:false)
#show heading.where(level:1): it => block(above:0pt,below:7pt,inset:(top:2pt,bottom:6pt),text(size:23pt,weight:"bold",it.body))
#show heading.where(level:2): it => block(above:10pt,below:4pt,inset:(top:2pt,bottom:2pt),small(10.5pt,teal,strong(it.body)))
#let section(s)=block(above:0pt,below:6pt,small(8.4pt,rust,text(tracking:0.7pt,weight:"bold",upper(s))))
#let lead(body)=block(above:1pt,below:9pt,inset:(bottom:3pt),text(size:12.9pt,body))
#let cap(body)=block(above:4pt,below:7pt,inset:(top:1pt,bottom:1pt),[#set par(leading:3.6pt);#small(8.45pt,slate,body)])
#let boxnote(body)=block(width:100%,inset:(x:10pt,y:7.5pt),fill:rgb("#edf6f5"),stroke:(left:2.1pt+teal),above:8pt,below:6pt,body)
#let fig(name,desc)=block(above:6pt,below:2pt,image(name+".svg",width:100%,alt:desc))
#let tab(headers,labels,numbers,focus:-2,size:8.6pt,padding:3.65pt,px:5pt)={
  let content=()
  for (i,title) in labels.enumerate(){content.push(title);for n in numbers.at(i){content.push(if type(n)==type([]){n}else{str(n)})}}
  set text(font:sans,size:size)
  set par(leading:3pt)
  table(columns:(1fr,)+(auto,)*(headers.len()-1),align:(col,row)=>if col==0{left+horizon}else{right+horizon},
    fill:(col,row)=>if row==0{ink}else if row==focus+1{rgb("#daf0eb")}else if calc.even(row){rgb("#f1f5f7")},
    stroke:none,inset:(x:px,y:padding),
    table.header(..headers.map(h=>text(fill:white,size:size - 0.3pt,weight:"bold",h))),..content)
}
#let labels=([XXL MSE],[XXL Rel. L2],[Deep XXL])

#section[01  /  Three models, four held-out shapes]
= TCV edge transport and shaping #linebreak() with three XXL neural forecasts
#lead[*Deep XXL has the lowest warm radial errors for particle and electron heat flux.* Only six-block relative L2 passes the warm physical screen. Only MSE keeps outward flux in all 16 final windows after starting from frame zero.]

#fig("overview", "Warm radial medians of density skewness, turbulent particle flux and electron conductive heat flux for Gkeyll and three XXL models.")
#cap[*Figure 1.* Warm forecasts. Lines: median of 16 simulations at each radius. Shading: middle 50% of Gkeyll runs. The vertical dotted line marks the separatrix. Positive particle flux points outward.]

#tab(([Terminal comparison],..labels), ([Blocks  /  batch  /  targets],[Optimizer GPU-hours],[One-step MSE  ·  +2 µs],[Validation / training MSE  ·  +2 µs],[Fourth-step MSE  ·  +8 µs],[Warm radial error  ·  particle flux],[Warm radial error  ·  electron heat],[Warm whole-grid passes],[Cold final flux ≥ half Gkeyll],[Cold final flux reversals]),
  (([6 / 4 / 1.6M],[6 / 4 / 1.6M],[12 / 8 / 3.2M]),([28.1],[24.1],[140.3]),([0.002887],[0.002461],[0.002373]),([1.16×],[1.16×],[2.81×]),([0.014851],[0.011088],[0.008766]),([14.0%],[13.9%],[12.5%]),([18.1%],[16.1%],[13.1%]),([0 / 16],[16 / 16],[3 / 16]),([16 / 16],[9 / 16],[15 / 16]),([0],[6],[1])),focus:8)
#cap[Full validation errors use the same nine standardized fields. Radial errors are medians of within-run relative L1 errors. Cold flux refers to turbulent electron particle flux at the outboard separatrix.]

Deep XXL cuts fourth-step error by *41% versus MSE* and *21% versus six-block relative L2*. It uses 5.0 and 5.8 times as many optimizer GPU-hours, respectively.

== What the comparison tests
Each Field-Aligned Fourier Transformer (FAFT) predicts four moments per species and the electric potential 2~µs ahead on a 36 × 24 × 16 grid. None uses transport as a training target. All used 220 training runs, one seed and 400,000 AdamW updates. *XXL MSE* minimizes standardized squared error. *XXL Rel. L2* and *Deep XXL* minimize per-field relative L2 error. Deep XXL also changes batch, learning rate, exposure and numerical policy. This is not a depth-only comparison.

*Warm:* four observed turbulent frames, then 100 predictions without resets. *Cold:* frame zero and three empty history slots, then predictions alone to the end of each run. Both score the same final 200 µs. Pages 2–5 use warm forecasts; page 6 compares starts.

#boxnote[*Validation, not a blind test.* We held out two pairs of elongation and triangularity magnitude: (1.2, 0.15) and (1.8, 0.60). Both signs of δ and four powers (0.1, 0.5, 1 and 5 MW) give 16 runs. The reference is archived Gkeyll, not an experiment.]

#pagebreak()
#section[02  /  Radial structure]
= Mean profiles are easier than transport
#lead[Deep XXL’s median radial error is 1.4% for ion temperature but 30.3% for ion heat flux. High profile correlation can coexist with a large magnitude error.]
#fig("means","Mean density, electron temperature and ion temperature at 1 MW, split by elongation and signed triangularity.")
#cap[*Figure 2.* Pages 2–4 show all four shapes at 1 MW. Lines average 24 binormal cells and 100 times at the outboard midplane. Bands: ±1 jackknife standard error from five 40 µs blocks, omitted where the correlation time reaches a block. Tables include all four powers.]

== Radial correlation  ·  relative error
#tab(([Profile], [Earlier Gkeyll], ..labels), ([Electron density],[Electron temperature],[Ion temperature],[Relative density RMS],[Potential RMS / mean Te],[Density skewness],[Density–velocity corr.],[Turbulent particle flux],[Flux skewness],[Electron heat flux],[Ion heat flux]),vals.profiles,size:8.05pt,padding:3.2pt,px:4pt,focus:7)
#cap[Compare 34 interior radial cells per run. Each entry gives median Pearson correlation and median Σ|forecast − target| / Σ|target| over 16 runs. Earlier Gkeyll uses the preceding 200 µs; this measures variability, not an error floor.]

Deep XXL’s median radial correlations are *0.989 for turbulent particles* and *0.982 for electron heat*. A profile with the right shape at half the height would score 1 for correlation but 50% error.

== Does the ion temperature dip survive?
At 0.1 MW, κ = 1.8 and δ = +0.60, Gkeyll’s ion temperature rises *7.94 eV* from radial cell 10 to 15. MSE gives 12.68 eV, relative L2 gives 16.83 eV and Deep XXL gives 7.45 eV. The first two reproduce the dip, but drift makes the closer Deep XXL estimate inconclusive. Across all 16 runs the median absolute rebound errors are 3.98, 4.99 and 1.43 eV. #ref("physics")[Hole test and limitations.]

#pagebreak()
#section[03  /  Figure 11 analogue]
= Turbulence across the separatrix
#lead[All three forecasts capture the shift from negative to positive density skewness. They differ in the amount of particle flux near the separatrix.]
#fig("turbulence","Figure 11 analogue at 1 MW. Four profiles by four geometries: density RMS, normalized potential RMS, density skewness and signed turbulent particle flux.")
#cap[*Figure 3.* TCV analogue of Hoffmann’s Figure 11. Density RMS is relative to mean density. Potential RMS in volts is relative to mean electron temperature in eV. Skewness is the standardized third central moment over binormal position and time. Positive skewness indicates asymmetry, not a count of bursts.]

== Local errors across all 16 runs
#tab(([Statistic], [Gkeyll], [Earlier], ..labels), ([Density RMS  ·  %],[Potential RMS  ·  %],[Density skewness],[Density skewness  ·  SOL],[Flux skewness  ·  SOL],[Particle flux],[Electron heat]),vals.sites,size:8.35pt,padding:3.3pt,focus:5)
#cap[Separatrix unless marked SOL. Gkeyll: median target. Other columns: median absolute paired error, not differences of medians. RMS errors are percentage points. Flux units: 10²⁰ m⁻² s⁻¹ and kW m⁻².]

MSE, relative L2 and Deep XXL match the sign of density skewness in *524, 522 and 527* of 544 radial samples. They match particle-flux direction in *544, 540 and 543*, including 16, 15 and 16 of the 16 inward values. These are correlated samples. At the separatrix, six-block relative L2 underestimates flux in 15/16 runs despite getting its direction right.

#boxnote[*At the separatrix,* median paired ratios to Gkeyll are 1.08, 0.84 and 1.04 for particle flux and 1.07, 0.81 and 0.99 for electron heat (MSE, relative L2, Deep XXL).]

#pagebreak()
#section[04  /  Transport and intermittency]
= How fluctuations carry particles and heat
#lead[At the separatrix, MSE overstates radial velocity fluctuations by 11%. Six-block relative L2 understates them by 9%. Deep XXL comes within 2%.]
#fig("heat","Density and velocity correlation, skewness of local turbulent particle flux, and electron and ion conductive heat flux at 1 MW.")
#cap[*Figure 4.* Correlation is between density and radial velocity within each trajectory, not between model and archive. Flux skewness uses the local product of their fluctuations before binormal averaging. Each forecast supplies its own potential for the radial E×B drift.]

== Separatrix factors  ·  model / Gkeyll
#tab(([Flux  /  model], [RMS 1], [RMS 2], [Correlation], [Flux ratio]),([Particle  /  MSE],[Particle  /  Rel. L2],[Particle  /  Deep],[Electron heat  /  MSE],[Electron heat  /  Rel. L2],[Electron heat  /  Deep]),vals.factors,size:8.5pt,padding:3.2pt)
#cap[Geometric means of 16 positive within-run ratios preserve the product. A correlation ratio of 1 means equal correlations, not perfect correlation. Products use unrounded factors.]

*Particles.* Turbulent electron flux is the covariance of density and radial velocity: their absolute RMS fluctuations (1, 2) times their correlation. Deep XXL’s product is 1.004, but its individual flux ratios span 0.71–1.32.

*Heat.* Electron conductive heat is $Q_e = (3/2)e thin "cov"(T_e, Gamma_e)$. RMS 1 measures electron temperature fluctuations in eV. RMS 2 uses the full signed electron particle flux, including grad-B drift. For six-block relative L2, the correlation ratio is 1.004 but the two lower amplitudes leave heat transport 17% low. This identity does not establish a cause.

#pagebreak()
#section[05  /  Positive versus negative triangularity]
= What changes when triangularity flips?
#lead[In Gkeyll, ion temperature is higher at positive triangularity in *24/24 comparisons* and particle flux is lower in *18/24*. Deep XXL gets the direction of the flux change right in 20/24.]
#fig("shaping","Positive minus negative triangularity at fixed heating and elongation. Density, electron temperature, ion temperature and particle flux, including the contrast present in the four input frames.")
#cap[*Figure 5.* Compute each observable first, then subtract negative δ from positive δ at fixed κ, |δ| and power. Grey: contrast already present in the four starting frames. The two geometry groups cannot separate the effects of elongation and triangularity magnitude.]

== Median absolute contrast error  ·  correct signs out of 24
#tab(([Positive − negative], [Zero], [Input], [Earlier], ..labels),([Density  ·  10¹⁸ m⁻³],[Electron T  ·  eV],[Ion T  ·  eV],[Density skewness],[Particle flux  ·  10²⁰],[Flux skewness],[Electron heat  ·  kW/m²]),vals.shapes,size:8.15pt,padding:3.05pt,px:4pt,focus:4)
#cap[Eight pairs × three sites: edge, separatrix and SOL. Zero assumes no contrast. Input holds the four observed frames. Earlier uses the preceding Gkeyll window. Only model columns include sign counts. Particle flux in 10²⁰ m⁻² s⁻¹.]

*At κ = 1.8 and 1 MW,* Gkeyll’s edge electron temperature rises 51.3 eV. The four inputs already show +55.3 eV. MSE, relative L2 and Deep XXL give +40.9, +57.2 and +56.7 eV. At the separatrix, Gkeyll’s particle flux falls by 3.29 in table units. MSE predicts a drop of 1.87, relative L2 3.52 and Deep XXL only 0.26.

*Deep XXL gets all eight separatrix flux contrast signs right.* Across all sites, predicting zero change beats Deep XXL on median flux contrast error. Six-block relative L2 narrowly beats zero. Only four contrasts keep their sign across Gkeyll windows and pass the sampling and two-standard-error checks. Both relative L2 fits match all four; MSE matches three. The 24 comparisons are correlated.

#pagebreak()
#section[06  /  Startup, memory and physical limits]
= Starting from frame zero changes the result
#lead[Warm forecasts can inherit turbulence. The cold test asks whether the network can sustain it without seeing any developed turbulence.]
#fig("flux","Warm and cold signed separatrix flux ratios for all 16 simulations and all three models. Six relative L2 cold predictions reverse direction and one deep trajectory reverses.")
#cap[*Figure 6.* Final separatrix particle flux / Gkeyll. From left to right within each power: MSE, relative L2 and Deep XXL. Final simulation ages differ. The cold and warm rows use different vertical scales.]

Six cold XXL Rel. L2 cases at κ = 1.2 fall to weak inward flux. Deep XXL reverses only at κ = 1.2, δ = −0.15 and 5 MW. There, density–velocity correlation changes from +0.34 in Gkeyll to −0.13 cold and +0.33 warm. Nonpositive density blocks one final cold radial profile for each relative L2 fit. Bounds on median radial flux error are 77.5–86.9% for six-block relative L2 and 17.92–19.41% for Deep XXL. The latter overlaps MSE’s measured 19.39%. No missing values were imputed.

*Shaping from frame zero.* Correct particle-flux contrast signs fall to 14, 16 and 13 out of 24 for MSE, relative L2 and Deep XXL. For ion temperature the counts are 10, 24 and 17. The four warm input frames already contain all 24 ion-temperature signs.

== Spatial patterns lose memory sooner than radial statistics
#tab(([Correlation with archive], [+2 µs], [+8 µs], [+16 µs], [+32 µs], [+64 µs]),labels,vals.memory,size:8.6pt,padding:3.5pt)
#cap[Warm starts. Remove the instantaneous binormal mean at each radial and parallel cell. Correlate the remaining spatial patterns, then average the nine fields and 16 runs. This differs from centering over a full window for transport.]

In the one matching 0.5 MW kinetic restart (κ = 1.2, δ = −0.15), Gkeyll retains correlation 0.9994 at +32 µs. The three forecasts retain 0.013, 0.021 and 0.382. The other available restart starts one frame earlier and is not paired here. One state cannot establish a predictability bound.

#boxnote[*Physical limits.* All 96 trajectories finished. All models pass 21 warm fluctuation power checks. Only six-block relative L2 meets the grid limits on nonpositive densities and temperatures in all 16 warm runs. In 13/16 runs, too many Deep XXL cells have nonpositive parallel electron temperature. No full cold trajectory passes. No clipping or repairs.]

#cap[*Method and credit.* Outboard midplane; Jacobian and trapezoidal binormal weights, equal time weights. Native cells 5, 12 and 26 sample edge, separatrix and SOL. Drift flags retained. Solver convergence was not tested. A. C. D. Hoffmann et al., #link("https://doi.org/10.5281/zenodo.20146930")[TCV Miller Geometry Parameter Scan] and #link("https://doi.org/10.1088/1741-4326/ae4eff")[Nuclear Fusion, doi:10.1088/1741-4326/ae4eff]. Figure 3 follows Antoine C. D. Hoffmann’s suggestion. Publication requires his approval and co-authorship.]
#small(8.5pt,teal)[#ref("report")[Tables and source]  ·  #ref("")[Training and forecasts]  ·  #ref("physics")[Physical checks and ion-temperature hole]]
