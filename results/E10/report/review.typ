#set document(title: "Ion transport at the TCV edge: what can a neural operator tell us?", date: datetime(year: 2026, month: 12, day: 23))
#let ink = rgb("#142e43")
#let slate = rgb("#425e71")
#let teal = rgb("#006e65")
#let rust = rgb("#ac461b")
#let pale = rgb("#edf6f4")
#let hair = rgb("#ccdbdf")
#let sans = "DejaVu Sans"
#let vals = json("tables.json")
#let root = "https://github.com/spolu/tokamak/blob/5270da49035d87e5c8482d15e9b25f342b7f7804/"
#let small(size, c, body) = text(font: sans, size: size, fill: c, body)
#let ext(url, body) = link(url, text(fill:teal,body))
#let src(path, body) = ext(root + "results/" + path,body)
#let jump(label, body) = link(label,text(fill:teal,body))
#let cov = math.op("cov")
#set page(paper:"a4",margin:(x:17.5mm,top:20mm,bottom:19mm),
  header: context [
    #small(8pt,teal)[*GKEYLL* #h(4pt) / #h(4pt) TCV MILLER SCAN] #h(1fr) #small(8pt,slate)[ION TRANSPORT #h(5pt) · #h(5pt) E10 + E9 #h(5pt) · #h(5pt) 23 DEC 2026]
    #v(3pt)#line(length:100%,stroke:.7pt+hair)
  ],
  footer: context [
    #line(length:100%,stroke:.65pt+hair)
    #v(3pt)#small(8pt,slate)[Scientific discussion draft  ·  For review, not for publication] #h(1fr) #small(8pt,teal)[*#counter(page).display("1 / 1",both:true)*]
  ],
)
#set text(font:"Libertinus Serif",size:11.6pt,fill:ink,lang:"en")
#set par(leading:.55em,spacing:.82em,justify:false,first-line-indent:0pt)
#show heading.where(level:1):it=>block(above:0pt,below:9pt,inset:(top:1pt,bottom:2pt),text(size:23pt,weight:"bold",it.body))
#show heading.where(level:2):it=>block(above:13pt,below:6pt,inset:(top:2pt,bottom:1pt),small(10.7pt,teal,strong(it.body)))
#let section(s)=block(above:0pt,below:6pt,small(8.5pt,rust,text(tracking:.7pt,weight:"bold",upper(s))))
#let lead(body)=block(above:3pt,below:10pt,text(size:13.3pt,body))
#let caption(body)=block(above:4pt,below:8pt,inset:(top:2pt,bottom:2pt),[#set par(leading:4pt);#small(8.7pt,slate,body)])
#let note(body)=block(width:100%,inset:(x:12pt,y:9pt),fill:pale,stroke:(left:2.4pt+teal),above:10pt,below:7pt,body)
#let fig(name,desc)=block(above:8pt,below:2pt,inset:(top:4pt,bottom:2pt),image(name+".svg",width:100%,alt:desc))
#let tab(headers,labels,values,focus:-1,size:9pt,pad:4pt)={
  let content=()
  for (i,title) in labels.enumerate() {
    content.push(title)
    for number in values.at(i) {content.push(number)}
  }
  set text(font:sans,size:size)
  set par(leading:3pt)
  table(columns:(1fr,)+(auto,)*(headers.len()-1),align:(c,r)=>if c==0 {left+horizon} else {right+horizon},
    fill:(c,r)=>if r==0 {ink} else if r==focus+1 {rgb("#dff1ed")} else if calc.even(r) {rgb("#f1f5f7")},
    stroke:none,inset:(x:6pt,y:pad),table.header(..headers.map(h=>text(fill:white,size:size - 0.35pt,weight:"bold",h))),..content)
}

#section[Briefing  /  What can a neural operator tell us?]
= Ion transport at the TCV edge <summary>
#lead[*A local rule estimates how strongly two ion heat contributions oppose each other. It does not predict their sum.* The most promising next question is whether a burst of particles crossing the plasma edge gives advance warning of turbulence farther out.]

The separatrix marks the boundary between closed magnetic field lines and the open lines of the scrape-off layer (SOL). In Gkeyll simulations of the TCV tokamak edge, outer fluctuations correlate more strongly with *earlier* than with later separatrix transport.

#fig("timing","Two radius–delay maps of Gkeyll correlations. A band of positive correlation moves to later times at radii outside cell 12 for velocity and ion density fluctuations.")
#caption[*Figure 1   /   Time ordering, not a causal test.* Mean within-run Pearson correlation with instantaneous turbulent ion particle flux at cell 12 (horizontal line). Each row is a ring at the outboard midplane. Color measures correlation, not transport magnitude. Circles mark delays chosen on eight pilots before this 16-run comparison. RMS denotes root-mean-square fluctuation amplitude.]

#note[*Four cells outward, about 13 mm in the simulation coordinate,* the velocity amplitude correlated more strongly with flux 14 µs earlier than 14 µs later in *15 of 16 runs*. The average correlations were only 0.186 and 0.008. The order is more convincing than the predictive strength.]

== What is useful today?
*Heat diagnostic.* A local gradient estimate had *9.2%* normalized absolute error for the opposing component of ion conductive heat, given the particle flux in the same interval. One interval ahead it did not beat repeating the last observation.

*Short forecast.* Adding local fluctuation amplitudes to density, temperature and their gradients cut mean squared error (MSE) for the next 20~µs of particle flux by *5.1% for ridge regression* and *9.5% for a small transformer*. Longer histories and distant rings did not help consistently.

*Model check.* A frozen neural operator reproduced the average outward timing in its own forecasts. It missed individual details. This is a useful test of model behavior, not a causal law.

*What would make this a closure?* A cheaper solver would have to supply its own fluctuation state, predict fluxes and keep profiles and energy balances accurate without resets. We still need observed turbulence. We have not demonstrated a speedup.

#v(1fr)
#caption[*Reading path* #h(5pt) #jump(<discovery>)[Discovery  2]  ·  #jump(<heat>)[Heat  3–4]  ·  #jump(<flux>)[Particle flux  5–6]  ·  #jump(<network>)[Network  7]  ·  #jump(<decision>)[Decisions  8]  ·  #jump(<audit>)[Evidence  9]]

#pagebreak()
#section[E10  /  Discovery method]
= From a weight pattern to a physical test <discovery>
#lead[Start with a physical effect whose direction we already know. Can we find it in the weights, change it in the network, then recover a useful rule for the simulation? These are three different tests.]

== 1   Find a pattern in the weights
The first probe used *Axial-T*, an earlier one-step model, on eight training simulations. Its encoder reads a 2 × 2 × 2 patch of nine fields. Two directions in that 72-dimensional input stood out: differences in electric potential $phi$ across opposite radial and binormal faces. These are the directions needed to estimate the transverse electric field.

The leading two input directions of the encoder had *78.8% subspace overlap* with that contrast pair, up from 2.0% at initialization. They accounted for only 8.3% of squared encoder weight. Overlap is not a fraction of forecast skill.

== 2   Change the model and look for the expected response
Restoring just those two directions to initialization raised nine-field MSE by 40.0% on different histories. On the discovery histories, the increase was 41.5% versus 0.9–2.5% for 16 random changes of the same size on each input. Restoring the patch mean hurt more. Weight size alone does not rank importance.

Varying potential by ±1.5 V moved predicted electron density in the expected transverse direction in 8/8 runs for both drives. Ion density moved similarly, consistent with charge-independent $bold(E) times bold(B)$ drift. This identifies a computation in the model, not a new plasma effect.

#fig("pilot","Left: resetting transverse potential differences raises forecast error by 40 percent. Right: physical electric drift forecasts interior fluctuations as well as a normalized neural lag rule.")
#caption[*Figure 2   /   Two distinct tests.* Left: revert selected potential inputs to their initial encoder mapping on check histories. Right: predict interior electron-density fluctuations 2 µs ahead on 3,582 other origins. Unit-sum lags rescale the eight network response coefficients to sum to one. Lower MSE is better.]

== 3   Take the proposed rule out of the model
Three temporal attention heads carried 72.2% of the signed previous-frame correction. Blocking their access to earlier values reduced that correction by 72.5% and raised full-field MSE 2.38-fold. Yet using the inferred time weights directly was *57% worse* than ordinary instantaneous drift. The latter already cut fluctuation MSE by 63% versus persistence.

#note[*Engineering lead, not a law.* Averaging the original forecast with a one-cell binormal shift, undone after prediction, reduced MSE 6.18% on 256 pilot windows. A two-cell shift gained 0.01%. This points to patch alignment. It costs two passes and has no demonstrated rollout benefit.]

#pagebreak()
#section[E10  /  A hypothesis from FAFT XL]
= What cancels in the ion heat flux? <heat>
#lead[Hoffmann et al. already reported opposing contributions in 99% of their scan. Our question was different: can a simple measurement predict *how large* that opposition is?]

Let $a=T_(i,parallel)$ and $b=T_(i,perp)$ in eV. Parallel and perpendicular describe temperature components; *both fluxes are radial*. Let $Gamma_i$ be local ion particle flux from electric and magnetic-gradient drifts, and $e$ the elementary charge. With outward positive, define

$ A = e/2 cov(a,Gamma_i), quad B = e cov(b,Gamma_i), quad Q_i = A + B. $

Mean values across 320 validation blocks, in kW/m²: *A = +4.06, B = −5.42, net = −1.35*. This is conductive heat, not total ion energy transport. Rewrite the same two terms as

$ P = (2A-B)/3 = -e/3 cov(b-a, Gamma_i), quad A=P+Q_i/3, quad B=-P+2Q_i/3. $

*This is an identity.* $P$ is the part that enters with opposite signs. It cancels exactly in the sum. A perfect estimate of $P$ alone cannot give $Q_i$.

== The conjecture is a product, not the identity
Let $D=overline(b-a)$ be the temperature gap and $G=cov(n_i,v_E^x)$ the turbulent ion particle flux. Unlike $Gamma_i$, $G$ omits mean flow and magnetic-gradient drift. We asked if $P approx C e D G$.

We varied the strength of the learned change since initialization of one Fourier map at a time in the original *Field-Aligned Fourier Transformer (FAFT) XL 400k*. Write $X=e D G$ and let $partial_j$ denote the response of the next prediction to edit $j$. For each pilot we fit a line through the origin using four histories and 36 nonzero-bin gates (six per block):

$ C_r = (sum_j (partial_j X)(partial_j P))/(sum_j (partial_j X)^2), quad C = "median"_r C_r = 0.5691. $

We froze this coefficient before transfer. No Gkeyll heat labels entered the slope; pilot physics did inform the choice of relationship.

#fig("slopes","Run-paired FAFT derivative and Gkeyll block slopes. The two geometry groups have Pearson correlation 0.89 and minus 0.05, respectively.")
#caption[*Figure 3   /   Do the slopes track each other run by run?* Vertical: fit $P$ against $e D G$ through zero over 20 Gkeyll blocks per run. Horizontal: the analogous slope of model responses. Dashed line: equality. Dotted line: frozen pilot coefficient. κ denotes elongation and δ triangularity.]

#note[*Post-hoc check for this review.* The validation medians agree (FAFT 0.533, Gkeyll 0.544). Pooled correlation is 0.62, but the two eight-run groups disagree. Dropping one run at a time gives pooled correlations of 0.31–0.69. Do not treat the coefficient as a universal constant or a reliable run-specific calibration.]

#pagebreak()
#section[E10  /  Test on unmodified Gkeyll simulations]
= A diagnostic is not a forecast <diagnostic>
#lead[If a common radial displacement moves density and temperature anisotropy together, their fluctuations should approximately follow the ratio of their mean gradients. This gives a simpler estimate than the network coefficient.]

Write $d=b-a$. Suppose $delta d approx frac(partial_x D, partial_x overline(n_i)) delta n_i$. Keep the leading $overline(n_i) delta v_E^x$ contribution to the fluctuation of $Gamma_i$. Inserting these two approximations into $P$ gives

$ P approx -e/3 overline(n_i) (partial_x D)/(partial_x overline(n_i)) G. $

Use the two neighboring cells for both gradients. There is *no fitted coefficient*. This requires nonzero density slope. It is an approximation to a covariance, not evidence that moving plasma elements conserve their temperature gap.

#fig("heat","The local gradient approximation estimates the opposing heat term with 9.2 percent same-block error. All four estimates fail to beat 32 percent persistence error in the next block.")
#caption[*Figure 4   /   Error for P, not net heat.* Divide each run’s mean absolute error (MAE) by its mean absolute target, then average the 16 ratios. Same block: 320 observed 20 µs intervals. Next block: 304 pairs, with inputs only from the preceding interval. Controls replace the temperature gap with scalar temperature or G with full signed mean particle flux.]

The gradient estimate beat the FAFT coefficient on 14/16 runs in the same block. It also tracked variation *within* runs (centered skill 0.91). Ahead, error rose from *9.2% to 32.2%*, versus *32.0%* for persistence. The fixed 0.5691 coefficient gave 13.3% locally but 222% at the inner edge sample and 200% in the outer SOL.

== Which part must be current?
#tab(([Profile factor], [G from target block], [G from earlier 200 µs]), ([From target block], [From earlier 200 µs]), vals.stale,focus:1)
#caption[*Post-hoc substitution, 160 blocks.* Estimate the gradient factor once over the preceding 200 µs, then reuse it for ten 20 µs intervals. Current G still comes from the target. An older profile did little harm; an older flux did.]

In these 160 blocks, the leading term in the exact expansion of $P$ averaged +4.668~kW/m² versus +4.577 for $P$ itself. This supports the approximation in the mean; the triple-fluctuation term still averaged 0.333~kW/m² in absolute value.

#note[*Two failures matter.* A separate net-heat rule got only 69/320 signs right and lost to predicting zero (MAE 2.08 vs 1.66 kW/m²). In FAFT, changing the central temperature gap at fixed thermal energy produced a response slope of 0.069 instead of 0.569. The statistical rule is not a response law.]

#pagebreak()
#section[E9  /  Forecast the missing quantity]
= What predicts the next 20 µs of particle flux? <flux>
#lead[The useful addition to local profiles was the *current size of fluctuations*. The gain was modest. At 20 µs it reduced root-mean-square error by about 5% for a small transformer and 3% for ridge regression.]

For each of 22 input sets, we fit ridge regression and a transformer with three seeds on eight pilot simulations. We transferred them unchanged. The baseline uses local electron and ion densities, temperatures, their gradients and triangularity. Six RMS amplitudes add the four fields’ fluctuations, potential and radial velocity. This model never sees the density–velocity covariance that defines $G$.

#fig("skill","Percentage MSE reductions for seven additions across three forecast lengths. Both methods improve with local amplitudes at 10 and 20 microseconds. Extra history and distant measurements have inconsistent effects.")
#caption[*Figure 5   /   MSE reduction in percent.* Teal means better, rust worse. Each row has its own matched baseline (page 9). Nearby means 1–2 cells away; distant means 6–10 on both sides. The last row updates only distant observations delayed by 80 µs. Columns measure averages over the next interval, not a single endpoint.]

#tab(([20 µs forecast of G], [RMSE], [MAE], [Skill], [Within]), ([Pilot mean], [Repeat previous 20 µs], [Ridge · profiles], [Ridge · profiles + RMS], [Transformer · profiles], [Transformer · profiles + RMS], [Transformer · rich local history + neighbors]), vals.scores,focus:3,size:8.7pt,pad:3.65pt)
#caption[*Errors in 10²⁰ m⁻² s⁻¹.* Skill: MSE reduction versus the pilot mean. Within: remove each run’s mean from forecast and target before measuring skill against within-run variation. This is a retrospective check, not an input.]

*What holds up?* At 20 µs, the transformer's 9.5% MSE gain ranged from 8.4% to 11.5% across seeds and stayed at 7.8% on disjoint targets. Both models gained in each geometry group but lost at 0.5 MW. Ridge with RMS beat the pilot mean on 13/16 runs. Its within-run skill fell to −3.8% at 50 µs.

*Which fluctuations?* In a post-hoc check, we kept the ridge coefficients fixed. Supplying current potential and velocity amplitudes instead of their 80~µs-old values cut 20~µs MSE by 7.3% (15/16 wins). This breaks correlations with the other inputs; it is not a physical intervention.

*What fails?* Of 159 overlapping windows above the pilot 90th percentile, ridge with RMS flagged none. The richer nearby transformer caught 13.2% on average at a 1.3% false-positive rate. No 20 µs turbulent-flux reversals occurred. Small average error does not imply useful burst warnings.

#pagebreak()
#section[E9  /  A different question about distant radii]
= Which side leads? <timing>
#lead[Outer measurements did not reliably improve forecasts of separatrix transport. A better question may run in the other direction: does separatrix transport precede fluctuations farther out?]

*Inside the boundary,* velocity RMS two cells inward had the strongest average correlation with the next 20 µs of $G$ on both panels. Validation $r$ was 0.277, positive in 15/16 cases. Two cells lie within the velocity half-correlation distance of 2.38 cells. A one-variable linear forecast from that amplitude still failed to beat the pilot mean. This was not a distant predictor.

#fig("lead","The pilot and validation correlations peak near cell 10. For velocity in cells 16 and 26, positive delays tend to give larger correlations with separatrix flux than negative delays.")
#caption[*Figure 6   /   Two time conventions.* Left: correlate a current measurement with the next block. Right: compare the ring at time $t$ with instantaneous binormal covariance at $t - tau$. Filled points mark pilot delays, open points their reversals. The curves show mean within-run Pearson r, not predictive skill.]

== The outer signal is later more often than earlier
After the forecast comparisons, we chose delays by scanning the pilots. We recorded the choices before measuring these instantaneous correlations on validation. Positive delay means the outer ring follows the flux. We repeated the comparison at fixed flux times instead of fixed ring times. Separately, we removed a linear trend from each series.

#tab(([Outer RMS · cell], [Delay, µs], [r], [Reverse r], [Detrended Δr], [Wins]), ([Velocity · 16], [Velocity · 19], [Velocity · 26], [Ion density · 16], [Ion density · 19], [Ion density · 26]), vals.order,focus:0,size:8.65pt,pad:3.6pt)
#caption[*Wins:* runs with higher r at the chosen delay than its negative, before detrending. Δr is the difference of the two correlations. Cells 16, 19 and 26 lie about 13, 23 and 47 mm beyond cell 12 in the simulation coordinate.]

At cell 16, the velocity ordering held in 16/16 runs after detrending. At cell 26, a separate check on 24 other training simulations favored the chosen delay for ion density in 18/24 and velocity in 14/24. Exact peaks varied. Shared forcing and time-varying turbulence could also produce an asymmetry.

#note[*A clue, not a speed measurement.* The six comparisons share the same flux series. We have not followed the same structure from ring to ring. Nor have we shown that earlier flux adds information after conditioning on the outer ring’s own past. That is the next forecast test.]

#pagebreak()
#section[E10 + E9  /  Back to the frozen model]
= Does FAFT reproduce the same ordering? <network>
#lead[*On average, yes.* In the final 200 µs, the mean forward-minus-reversed correlation across the six outer checks was *+0.130 in Gkeyll* and *+0.121 in FAFT*. The ordering held in 13/16 and 14/16 runs respectively.]

Each forecast began with four observed frames of established turbulence and then ran for 100 steps without correction. Each trajectory supplies *both* its own flux and outer amplitudes. After detrending, the two differences were +0.139 and +0.114. FAFT understated the cell-16 velocity contrast (+0.072 vs +0.197). Matching an average does not mean matching individual events.

#fig("network","Local gradients dominate the response to the first step; sensitivity broadens over ten steps. Cutting temporal head 9 in block 2 raises the one-step error in the opposing component P more than cutting any other head in that block.")
#caption[*Figure 7   /   Model interventions.* Left: fraction of squared sensitivity to standardized dynamic inputs. Right: change in next-frame P MAE after replacing one head’s newest output with its current-value-only contribution. This tests the network, not the plasma.]

== Two routes recur, but neither proves a transport mechanism
For both $P$ and $G$, the first block’s zero-frequency Fourier map and block 2 head 9 ranked first among 42 Fourier maps and 102 temporal heads respectively. Cutting the head increased $P$ MAE from 0.476 to 0.618 kW/m², while nine-field MSE rose just 2.3%. Over 20~µs, the map and head accounted for 52.3% and 21.9% of squared $G$ sensitivity within their respective groups of first-step edits. The zero bin belongs to the learned patch grid, not necessarily a physical zonal mode.

Cells 10–14 accounted for 91.4% of squared sensitivity for the next step but only 54.4% over ten steps. Repeated local updates can widen the response. Scaling the observed cell-10 potential pattern produced no exceptional response versus matched random phases.

== Can the full network forecast G better?
#tab(([RMSE at one warm start per run], [10 µs], [20 µs], [50 µs]), ([Pilot mean], [Repeat preceding interval], [Local ridge with RMS], [FAFT XL 400k]), vals.warm,focus:3,size:8.8pt,pad:3.6pt)
#caption[*10²⁰ m⁻² s⁻¹.* The same 16 starts for every row, not the rolling origins of page 5. FAFT had 32 training runs and power as input. All runs completed; only 11/16 met the E3 whole-grid physical checks. No exclusions.]

FAFT fell short at 50 µs: mean $G$ of 6.77 versus 9.10. Using predicted $G$ and an observed gap to reconstruct $P$ gave 20 µs MAE of 1.270 versus 1.278 kW/m² from FAFT directly, winning only 7/16 cases. Neither a reliable gain nor a cheaper forecast.

#pagebreak()
#section[Decision  /  What to try next]
= Which findings are worth pursuing? <decision>
#lead[*Keep the heat estimate as a diagnostic. Test the outward timing as a forecast.* Neither requires us to call the coefficient universal or to treat a network intervention as a plasma experiment.]

#note[*Use now.* Check a surrogate’s ability to reproduce the magnitude of the opposing heat terms, the lag pattern and rare events separately. A low field error can hide a transport error. If the full simulation is available, compute the original fluxes directly: the approximation adds interpretation, not speed.]

== 1   Test whether the outward signal is useful
*First choice. No new solver run needed if suitable unused records are available.* Freeze the six radius–delay pairs on page 6. On fresh geometry groups, predict each outer amplitude from its own history, local profiles, geometry and power. Add only earlier separatrix $G$. Give every model the same time support and fitting budget. Include persistence, stale flux, local velocity RMS and a same-run time-shift control that preserves serial dependence.

*Decision:* look for lower held-out error within runs and more bursts detected at the same false-alarm rate across shapes, not just better pooled correlation. If gains vanish against local history, keep the pattern as a descriptive diagnostic. Do not call it a transport channel.

== 2   Model the missing part of the particle flux
For the same averaging window, $G = sigma_n sigma_v rho_(n v)$ exactly: two amplitudes times density–velocity correlation. *Forecast the three future factors from the past*, rather than supplying any target-window factor. Compare their product with a direct forecast of $G$. Check whether the sign and relative phase of density and potential fluctuations add skill beyond RMS. In particular, test the largest events that current models miss.

*Decision:* require gains against local ridge and the nearby transformer on disjoint windows and unseen geometries. If the factors are not predictable separately, prefer the direct model. A profile-only solver must also evolve its own turbulence state without resets.

== 3   Try to falsify the displacement explanation
First test whether measured fluctuations of the temperature gap follow the density displacement on fresh runs, before multiplying by velocity. If they do, plan matched kinetic restarts: change the gap at fixed radial gradient and vice versa, preserving density, flow and total thermal energy. Include unchanged controls and monitor source feedback. Measure $P$ and $Q_i$ separately.

*Decision:* failure of the sign or scale under controlled intervention rejects the proposed mechanism, even if the same-window fit survives. These restarts require a separate decision.

== 4   Study the heat that does not cancel
The analogous displacement estimate for scalar ion temperature, $3/2 e overline(n_i) frac(partial_x overline(T_i), partial_x overline(n_i)) G$, gave mean heat of +0.009 instead of −1.248~kW/m² on 160 blocks. Subtract the displacement component from the temperature fluctuations and measure the residual covariance with full particle flux by wavelength. Which scales carry the missing heat? Can earlier fields predict its sign?

#v(1fr)
#caption[*Independent engineering lead:* repeat the one-cell shift control on FAFT, then test a shift-consistent architecture only if the effect recurs. Compare equal compute, physical validity and multi-step transport, not just one-step loss. None of these follow-ups has been run for this review.]

#pagebreak()
#section[Appendix  /  Scope, controls and evidence]
= How to audit the claims <audit>
#lead[The simulations are the reference, not measurements from a discharge. The tests below ask whether information transfers to other simulated plasma shapes. They do not establish a causal mechanism or experimental validation.]

== What was held out?
Gkeyll simulated the TCV edge in Miller geometry. Both signs of triangularity and four powers (0.1, 0.5, 1 and 5 MW) give eight runs per shape group. The discovery group used $(kappa,abs(delta))=(1.7,0.60)$. Validation used $(1.2,0.15)$ and $(1.8,0.60)$. These shapes were absent from training but familiar from prior model development. The sealed tests remain untouched. Group differences cannot isolate the effect of elongation alone.

The FAFT checkpoint was the original nine-field, zero-shift XL trained on 400,000 sampled targets, not the startup-trained or million-target model. It predicted one 2 µs step from four frames and was never optimized for the transport quantities studied here. The earlier Axial-T result used eight input frames and training histories only. These are different models, not replications of the same experiment.

== How were the forecasts compared?
We used the final 400 µs at outboard midplane cell 12. Covariances use normalized Jacobian and trapezoidal binormal weights, centered jointly over space and time within each interval. Timing scans center each snapshot separately. The median integrated autocorrelation time was 4.25 µs for instantaneous $G$ and 53 µs for mean ion temperature. Four flux series showed drift and twelve temperature series were undersampled. We retained all runs.

E9 scored 126 rolling origins per run, or 2,016 overlapping validation windows per horizon. The disjoint check used six per run. We averaged losses over three transformer seeds, not predictions. Each 62,345-parameter probe used 512 updates. The 22 input sets shared targets and draws. Figure 5 compares, in row order, #src("E9/PLAN.md")[views A→D, F0→F, R0→R, F→Fall, R→Near, Near→Both and Stale→Both]. The last comparison changes only the distant measurements. The two geometry groups, not thousands of windows, limit generalization.

== What guards against circular reasoning?
The opposing heat component and the product $e D G$ share a drift velocity. Holding it fixed in both readout derivatives still gave median response cosine 0.880 versus 0.370–0.716 for 16 norm-matched map rotations. The velocity-only cosine (0.977) fell inside its control range. Independent reductions from stored drift diagnostics reproduced the heat comparisons. The run-paired slope correlations on page 3 are a new descriptive check of published aggregates, not a fresh validation panel.

== Was a network necessary?
No. The displacement model follows from a physical approximation; lagged correlations can be measured directly. The network suggested which quantities to connect and gave us a second way to check the timing. The decisive comparisons use unmodified Gkeyll data and simpler baselines. No priority claim follows from finding an effect this way.

#v(1fr)
#caption[*Review trail   /   linked evidence at the analysis revision* #linebreak()
#src("E10/README.md")[Axial-T pilot]  ·  #src("E10/xl/PLAN.md")[FAFT plan]  ·  #src("E10/xl/README.md")[Ion heat]  ·  #src("E9/PLAN.md")[Forecast and delay plans]  ·  #src("E9/README.md")[Ion transport]  ·  #src("E3/README.md")[Physical screen]  ·  #ext(root+"e9/README.md")[Reproduction]]
#caption[*Data and credit.* A. C. D. Hoffmann et al., #ext("https://arxiv.org/pdf/2605.01117v3#page=11")[High-throughput full-f gyrokinetics of the tokamak boundary, Eqs. 12–13]; #ext("https://doi.org/10.5281/zenodo.20146930")[TCV Miller Geometry Parameter Scan, doi:10.5281/zenodo.20146930]; #ext("https://doi.org/10.1088/1741-4326/ae4eff")[Nuclear Fusion, doi:10.1088/1741-4326/ae4eff]. Scientific, non-commercial review only. Approval and co-authorship with Antoine C. D. Hoffmann for publication or presentation remain outstanding.]
