#set page(
  paper: "a4",
  margin: 2.5cm,
)

#set text(
  font: "New Computer Modern",
  size: 12pt,
  lang: "en",
)

#set par(
  justify: true,
  leading: 0.65em,
  first-line-indent: 0pt,
)

#set page(numbering: "1")

#set heading(numbering: "1.")

#let nb(body) = block(
  fill: rgb("#eaf3ff"),
  stroke: (paint: rgb("#4a90e2"), thickness: 1.2pt),
  radius: 6pt,
  inset: 12pt,
  width: 100%,
  [
    #text(weight: "bold")[NB :] #body
  ],
)

#let rslt(body) = block(
  fill: rgb("#fff8af"),
  stroke: (paint: rgb("#ffdc00"), thickness: 1.2pt),
  radius: 6pt,
  inset: 12pt,
  width: 100%,
  [
    #text(weight: "bold")[Result :] #body
  ],
)

#let impt(body) = block(
  fill: rgb("#fc9494"),
  stroke: (paint: rgb("#ff1900"), thickness: 1.2pt),
  radius: 6pt,
  inset: 12pt,
  width: 100%,
  [
    #text(weight: "bold")[Important :] #body
  ],
)
#align(right)[
  #datetime.today().display("Last version : [day]/[month]/[year]")
]
#align(center)[
  #text(size: 19pt, weight: "bold")[
    Finding chaos in randomness
  ]
]
#import "@preview/diverential:0.3.0": *
#outline()

= Introduction
[explanations]

== Datasets
- frac_alea : random gaussian white noises, 10 000 points, 10 samples
- ruido_blanco : atmospheric noise, 10 000 points, 10 samples

==> *$m=6,tau=1$*

= Decomposition methods

== Empirical Mode Decomposition (EMD)

== Theory
Apply for: non stationary and nonlinear data

Each component stays in the time domain and is the same lenght as the original signal.

=== The decomposition
- Same idea as the Fourier or Wavelet Transform
- Perfect reconstruction with finite number of components
- Each component is called an Intrinsic Mode Function (IMF). They are locally orthogonal and a simple oscillatory mode.
- The first IMF carries the most oscillating component

An IMF $c(t)$ is a function that admits a well-behaved Hilbert transform (yielding a physically meaningful instantaneous frequency $omega(t)=dv(phi(t), t)$

To guarante this, $c(t)$ must satisfy two conditions over its domain [t_0,t_N]:
1. Extrema and zero-crossing balance: The number of local extrema $N_("ext")$ (total of local maxima and local minima) and the number of zero-crossings $N_("zc")$ must either be equal or differ by at most one: $|N_("ext")-N_("zc")| <= 1$

2. Local zero-mean symmetry: At every instant $t$, the mean of the upper envelope $e_("max")(t)$ (interpolating the local maxima) and the lower envelope $e_("min")(t)$ (interpolating the local minima) is zero: $m(t) = (e_"max" (t) - e_"min" (t))/2 ) 0 forall t$

The procedure of extracting an IMF is called sifting. The sifting process is as follows:
- Identify all the local extrema in the test data
- Connect all the local maxima by a *cubic spline line* as the upper envelope
- Repeat the procedure for the local minima to produce the lower envelope

The upper and lower envelopes should cover all the data between them. Their mean is noted $m_1$. The difference between the data and $m_1$ is the first component $h_1$:
$ X(t) - m_1 = h_1 $

Ideally, $h_1$ should satisfy the definition of an IMF, since the construction of $h_1$ described above should have made it symmetric and having all maxima positive and all minima negative. After the first round of sifting, a crest may become a local maximum. New extrema generated in this way actually reveal the proper modes lost in the initial examination.

In the subsequent sifting process, $h_1$ can only be treated as a proto-IMF. In the next step, $h_1$ is treated as data:
$ h_1 - m_11 = h_11 $

After repeated sifting up to $k$-times, $h_1$ becomes an IMF, that is $h_(1(k-1))-m_(1k) = h_(1k)$

Then, $h_1k$ is designated as the first IMF component of the data:
$ c_1 = h_1k $

Stoppage criteria of the sifting process:
- *Standard deviation*
- *S-number criterion*
- *Threshold method*
- *Energy differenece tracking*

Overall, $c_1$ should contain the finest scale or the shortest period component of the signal. We can, then, separate $c_1$ from the rest of the data by $X(t)-c_1=r_1$.Since the residue, $r_1$, still contains longer period variations in the data, it is treated as the new data and subjected to the same sifting process as described above.

This procedure can be repeated for all the subsequent $r_j$ and the result is $r_(n-1)-c_n=r_n$

The sifting process finally stops when the residue $r_n$ becomes a monotonic function from which no more IMF can be extracted. From the above equations, we can induce that
$ X(t) = sum c_j + r_n $

Thus, a decomposition of the data into n_empirical modes is achieved.

=== Dyadic Filter-Bank Behavior on Broadband Noise
As shown by Flandrin, Rilling & Gonçalvès (2004), when EMD is applied to fractional Gaussian noise (fGn) or white noise, it behaves spontaneously like a dyadic wavelet filter bank:
- Each successive IMF $c_(k+1) (t)$ has roughly halt the mean frequency of $c_k (t)$: $f_(k+1) "env" = f_k /2$


=== Hilbert Spectral Analysis (HSA)
The HSA is a method for examining each IMF's instantaneous frequency, defined as "as the time derivative of the signal's phase angle.":
$ phi(t) = arg(s(t)) $ then instantaneous frequency is defined as as the time derivative of the signal's phase angle
$ f(t) = 1/(2pi) omega(t) = 1/(2pi) dv(phi(t), t) $

Having obtained the intrinsic mode function components, the instantaneous frequency can be computed using the Hilbert transform. After performing the Hilbert transform on each IMF component, the original data can be expressed as the real part, Real, in the following form:

$ X(t) = "Real" sum a_j (t)exp(i integral w_j (t) "dt") $

Once $c_k (t)$ is extracted, its analytic signal $z_k (t)$ is formed via the Hilbert transform $H$:
$
  z_k (t) = c_k (t) + i H(c_k (t)) = A_k (t) exp(i phi_k (t)),
  H(c_k (t)) = 1/pi P.V. integral(-inf, inf) (c_k(tau))/(t-tau) d tau
$
yielding the instantaneous $A_k (t)=sqrt(c_k (t)² +H(c_k (t))²)$ and instantaneous frequency $omega_k (t)= dv(phi_k (t), t)$ which together form the time-frequency-energy Hilbert-Huang Spectrum $H(omega,t)$

=== Mathematical Properties of IMFs That Govern LLE Estimation

==== Dyadic Timescale Scaling & Takens' Delay Collapse

By the Flandrin–Rilling–Gonçalvès filter-bank property, EMD partitions a broadband signal $x(t)$ of length $T$ into modes $c_k(t)$ whose characteristic frequencies decay roughly dyadically:

$ overline(f)_k approx overline(f)_1 / 2^(k-1) ==> overline(P)_k approx 2^(k-1) overline(P)_1 $

When reconstructing a state vector $bold(y)_t = [c_k(t), c_k(t - d L), dots, c_k(t - (m - 1) d L)]^top in RR^m$ with decimation $d$ and lag $L$:

- The *delay angle* per lag step on an oscillation of period $overline(P)_k$ is $Delta phi = (2 pi d L) / overline(P)_k$.
- If $d = 1$ and $L in {1, dots, 5}$ on higher-order IMFs ($k >= 3$), then $Delta phi << 1$, so $c_k(t - i d L) approx c_k(t) - i d L dot(c)_k(t)$. All embedded points collapse onto a thin 1-D diagonal manifold in $RR^m$.
- *Consequence for the Jacobian:* Along a collapsed diagonal, variations transverse to the trajectory are pure numerical/spline residual, while the neural network learns a local Taylor interpolant $f(bold(y)_t) approx y_(t,0) + cal(O)(d L)$. Its companion matrix Jacobian has eigenvalues clustered on the unit circle ($|mu_i| approx 1$), forcing $lambda_"step" = lim_(K -> oo) 1/K sum_(t=1)^K ln |R_(00)(t)| approx 0$ (or slightly negative due to $L^2$ shrinkage).
- *Optimal unfolding condition:* To make the coordinates orthogonal ($EE[c_k(t) c_k(t - d L)] approx 0$), the effective delay must match a quarter-period:

$ d dot L_"opt" approx tau_k^* approx overline(P)_k / 4 $

==== Smoothness Bias in Global Relative NMSE Screening

In `NLS_consensus.py`, Screening 1a filters configurations globally across all $(L, m, q)$ via:

$ "NMSE"_"val"(L, m, q) <= max("nmse_rel" dot min_(L', m', q') "NMSE"_"val"(L', m', q'), "nmse_floor") $

Because each IMF $c_k(t)$ is constructed by subtracting $C^2$ cubic splines, $c_k in C^2$ is locally smooth. For a smooth trajectory with curvature $kappa$, the one-step Taylor prediction error scales with the step size $Delta t_"eff" = d L Delta t$ as:

$ "NMSE"_"val"(L) prop (d L)^(2 p) + sigma_"noise"^2 $

When $d$ is too small, $min "NMSE"_"val"$ occurs at $L = 1$ ($tilde 10^(-6)$), and the multiplicative bound $"nmse_rel" dot "NMSE"_"val"(L = 1)$ eliminates every $L > 1$ configuration before DLC or consensus ever runs. Rescaling $d approx tau_k^* / 2$ equalizes the dynamical step across IMFs so $L in {1, 2, 3}$ spans the true folding timescale.

==== Invariance of $lambda$ Under Smooth Diffeomorphisms vs. Band-Pass Filtering

By Oseledets' multiplicative ergodic theorem, the Lyapunov spectrum ${lambda_1 >= lambda_2 >= dots >= lambda_m}$ is invariant under smooth diffeomorphisms $Phi: cal(M) -> Phi(cal(M))$ of the attractor:

$ lambda_i (Phi compose F compose Phi^(-1)) = lambda_i (F) $

However, EMD is not a diffeomorphism—it is a nonlinear, data-adaptive *band-pass filter*:

- *Chaotic broadband systems* (e.g., Lorenz, Rössler) spread their unstable manifold across a continuous frequency band. Filtering out high or low frequencies projects the dynamics onto a sub-band; if the positive Lyapunov exponent is driven by cross-scale coupling (e.g., fast stretching + slow reinjection), isolating a single narrowband IMF can reduce or destroy the apparent divergence rate.
- *Noise-dominated first IMFs ($c_1$):* Because EMD sifts out the highest-frequency extrema first, $c_1(t)$ absorbs almost all additive broadband/measurement noise. For $c_1(t) = s_1(t) + eta(t)$ with low SNR, the conditional expectation $EE[c_1(t) | bold(y)_(t-1)]$ contracts toward zero, yielding $"NMSE"_"val" gt.approx 0.5$, $"DLC" approx 1$, and strictly contractive Jacobians ($lambda < 0$).

==== The $q = 1$ Quasi-Linear Oscillator Trap

With $q = 1$ hidden neuron, the fitted map is:

$ f(bold(y)) = alpha_0 + alpha_1 tanh(beta_0 + bold(beta)^top bold(y)) $

Because $tanh(dot)$ is strictly monotonic and maps $RR -> (-1, 1)$ without folding, a $q = 1$ map cannot create the stretching-and-folding topology (horseshoe map) required for chaos. When a narrowband IMF oscillates quasi-periodically, the parsimony rule in `NLS_consensus.py` (`min n_par`) selects $q = 1$ ($p = m + 3$), locking $lambda_"phy" <= 0$.

==== Absolute Consensus Tolerance Scaling with $tau = "dt" dot d$

In `NLS_consensus.py`, the consensus gate checks:

$ |lambda_("phy", i) - lambda_("phy", j)| <= "consensus_tol" quad ("default" 0.05 "time"^(-1)) $

Since $lambda_"phy" = lambda_"step" / (L dot "dt" dot d)$, changing $d$ (or $"dt"$) rescales $lambda_"phy"$ inversely with $tau = "dt" dot d$. A fixed `consensus_tol = 0.05` in raw sample units ($"dt" = 1$) corresponds to $0.05 times tau$ per step: for large $tau$ it becomes overly permissive (lumping $lambda < 0$ and $lambda > 0$ into one cluster, as happened on `IMF_4` with range `[-0.040, +0.007]`), whereas for small $"dt"$ (e.g., $"dt" = 0.02$) it becomes overly strict.

== MATLAB implementation

IMF = Intrinsic Mode Function

==> MATLAB implementation with `Signal Multiresolution Analyzer` app and inline function:
`[imf,residula,info] = emd(data,varagin{:})`

Parameters:
- SiftRelativeTolerance - Convergence criterion threshold (default: 0.2).
- SiftMaxIterations     - Maximum sifting iterations per IMF (default: 100).
- MaxNumIMF             - Maximum number of IMFs to extract (default: 10).
- MaxNumExtrema         - Extrema count in residual to stop sifting (default: 1).
- MaxEnergyRatio        - Maximum signal-to-residual energy ratio (default: 20).
- Interpolation         - Envelope interpolation method: "spline" or "pchip".
- Display               - Toggle sifting diagnostic table: 0 or 1 (default: 0).
- SampleRate            - Sampling frequency of signal in Hz.

According to the bibliography `Empirical_Mode_Decomposition_-_an_introduction`, we first use emd with `MaxNumIMF = 8` (3 spikes in the residual) and `Interpolation = spline`, others parameters still at default. #highlight(fill: yellow)[(empirical quality criteria, to discuss)]

Finally we generated `MaxNumIM = 10`

= Tools for IMF characterization

== runstest
Run test for *randomness*. For now, we just use `runstest(data,'Alpha')` with Alpha the significance level. #highlight(fill: yellow)[criterias to be discussed]

All parameters:
- x (Required Data Input): Vector containing the sequence of data values to be tested for randomness.

- v (Threshold / Cutoff Value): Scalar threshold value used to convert continuous data into a binary sequence of runs (values above vs. values at or below v). If not specified, the sample median of x is used as the default baseline.

- Alpha (Significance Level): Scalar value between 0 and 1 that defines the significance level of the hypothesis test. The default value is 0.05 (5% significance level).

- Method (P-Value Computation Method): String or character vector specifying how the p-value is computed:

  - 'exact' — Computes the exact p-value based on the exact permutation distribution of runs.

  - 'approximate' — Computes the p-value using a normal distribution approximation (recommended for larger datasets).

- Tail (Alternative Hypothesis): String or character vector indicating the direction of the two-sample hypothesis test:

  'both' (Default) — Two-tailed test testing whether the number of runs is significantly higher or lower than expected.

  'right' — One-tailed test testing whether the number of runs is significantly greater than expected.

  'left' — One-tailed test testing whether the number of runs is significantly less than expected.

*Example of output:*
File: IMF_1.mat       | h: 1 | p-value: 0.0000 | Runs: 6570 | Decision: REJECT Null (Non-Random)

with:
- h (Hypothesis Decision)
This is a binary indicator representing the final verdict of the statistical test. h = 0: the test fails to reject the null hypothesis. This means there is not enough evidence to say the data is non-random; the sequence behaves like random noise. h = 1: the test rejects the null hypothesis. This means the data is highly unlikely to be random and contains a distinct pattern, trend, or structured oscillation.
- p-value (Probability Value)
The p-value measures the probability of observing your specific sequence of data assuming the null hypothesis (that the data is perfectly random) is true.A p-value below your chosen significance level (e.g., < 0.05) means the observation is extremely rare for random data, prompting you to reject the assumption of randomness (h = 1).A higher p-value means the data is consistent with randomness.

- Runs
A "run" is an uninterrupted sequence of consecutive data points that all fall on the same side of a cutoff line (typically the sample median). For example, if a signal's values relative to the median are (+, +, -, -, -, +), that represents exactly 3 runs: one group of positives, one group of negatives, and one final positive. A perfectly random signal has a predictable, average number of runs; too many runs indicates high-frequency oscillation, while too few runs indicates a slow trend or flatline.

== chaostest
Run test for *chaos* using Bensaïda MATLAB function.
[Explanations of every parameters]

== Deter test

This test implements *Recurrence Quantification Analysis (RQA)* that measures the determinism of a 1-dimensional time series.

The method works in 3 parts:
1. Phase space reconstruction: To analyze the hidden, underlying dynamics of a 1D signal, the algorithm mathematically reconstructs a multi-dimensional phase space. It does this using time-delay embedding, which requires an Embedding Dimension ($m$) (set to 3 in the code) to define the number of dimensions in the new space, and a Time Delay ($tau$) (set to 2) to define the sample gap. This transforms the 1D time series into a matrix of multi-dimensional state vectors, capturing the system's trajectory over time

2. Recurrence Plots
Dynamical systems theory assumes that deterministic systems will eventually revisit previous states or regions in their phase space. The code computes a distance matrix by measuring the Euclidean distance between every pair of reconstructed state vectors. A threshold ($epsilon$, set to 10% of the maximum distance) is applied to this matrix. If two states are closer than $epsilon$, they are considered a "recurrence." This translates into a binary matrix visualized as a Recurrence Plot, where recurrences are plotted as black dots.

3. Quantifying determinism
The core theory of RQA states that the visual structures within a Recurrence Plot correlate to the system's physical behavior. Random noise produces isolated, scattered recurrence points. Conversely, deterministic systems produce points that organize into diagonal lines, which occur when two distinct segments of the phase space trajectory evolve similarly over consecutive time steps. The algorithm calculates the Determinism (DET) metric by dividing the number of recurrence points that form diagonal lines by the total number of recurrence points (excluding the main identity diagonal). A DET above 40% is classified here as primarily deterministic, while a lower score indicates random or noisy behavior. #highlight[Where the 40% criteria  comes from?]

== The Lyapunov exponent
Well-known criteria to identify chaotic behaviour but how to compute it given the fact that we don't now the sampling frequency $F_s$ of the reconstructed components IMFs?

=== Going back on the working of the EMD MATLAB function
The initial decomposition into IMFs keeps the same sampling frequency as the input signal. What changes for every IMF is the instantaneous frequency (characteristic oscillation frequency).

=== Rosenstein's algorithm and `lyapunovExponent` MATLAB function
Algorithms that calculate Lyapunov Exponents (like Rosenstein's or Wolf's) are strictly designed for stationary deterministic systems. Real-world signals (like atmospheric noise) are highly non-stationary. If you apply the LLE algorithm directly to raw, non-stationary data, the reconstructed phase-space attractor is mathematically invalid.

EMD solves this. By decomposing the signal into IMFs, EMD acts as an adaptive filter that isolates components which satisfy the conditions of stationarity (zero local mean, symmetric envelopes). Therefore, calculating the LE on an IMF is mathematically sounder than calculating it on the raw signal.

#impt[
  When you run the code above on pure white noise, you will likely get positive Lyapunov exponents for the IMFs. You must cite Flandrin et al. (2004) "Empirical Mode Decomposition as a Filter Bank" to explain this. EMD forces broadband white noise into narrow-band IMFs. Because these IMFs become band-limited, they exhibit short-term predictability, which algorithms misinterpret as chaos (a positive LE). You can use your white noise results as a baseline to prove that the Lyapunov exponents of your atmospheric noise are statistically different from pure stochastic artifacts.
]


= Experiments

== First tests

We first generate the EMDs with standard parameters `EMD_gen(frac_alea(1,:),'database/frac_alea/frac_alea_EMD_1','MaxNumIMF',8);`
Then we plot the decomposition of the first frac_alea signal on the HxC plane, leading to:

#figure(
  image("figures/HxC_fracalea_1.png"),
  caption: [IMFs positionning on the Entropy-Complexity plane from the decomposition of frac_alea_1],
)

RQ: IMF_frac_alea_1 is the original signal.

Observations: 3 types of IMF: random (1), chaotic (2 and 3 maybe), deterministic (4 ->8)

*Next step:* Categorize each IMF (random/chaotic/deterministic) and check the labelling with `runstest`, `chaostest` and maybe Lyapunov Exponent (which $F_s$?)

=== Randmoness test
For now, `alpha =0.05`

#figure(
  table(
    columns: (1fr, 1fr, 1fr, 1fr, 1fr),
    table.header([File], [h], [p-value], [runs], [Decision]),
    [IMF_1], [1], [0], [6749], [Non-Random],
    [IMF_2], [1], [0], [2696], [Non-Random],
    [IMF_3], [1], [0], [1130], [Non-Random],
    [IMF_4], [1], [0], [472], [Non-Random],
    [IMF_5], [1], [0], [204], [Non-Random],
    [IMF_6], [1], [0], [84], [Non-Random],
    [IMF_7], [1], [0], [34], [Non-Random],
    [IMF_8], [1], [0], [16], [Non-Random],
  ),
  caption: [Randomness classification for the EMD of frac_alea_1],
)
Quite accurate, nobody is random

=== Chaos test
For now we just tried with default parameters ie:
- ActiveFN:'tanh' Activation function used in the neural network estimation ('tanh', 'logistic', or 'sigmoid')
- maxOrders[5, 6, 5] Vector specifying maximum model orders $[L, m, q]$.
- alpha: 0.05 Significance level for the test ($5\%$).
- flag: 'VARY' Mode specifying whether to vary order triplets $[L, m, q]$ ('VARY') or fix them ('FIX').#highlight(fill: yellow)[To be discussed]
Nb : the lyapunov exponent is computed without the use of the associated matlab function => no sampling frequency

We obtain
#figure(
  table(
    columns: (1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    table.header([File], [h], [p-value], [$lambda$], [Orders], [Decision]),
    [IMF_1], [1], [0], [-0.2858], [[1, 6, 4]], [Non-Chaotic],
    [IMF_2], [1], [0], [-0.0800], [[1, 3, 1]], [Non-Chaotic],
    [IMF_3], [0], [0.2123], [-0.0102], [[1, 3, 2]], [Chaotic],
    [IMF_4], [0], [1], [0.0401], [[1, 4, 1]], [Chaotic],
    [IMF_5], [0], [1], [0.6365], [[2, 3, 1]], [Chaotic],
    [IMF_6], [0], [1], [0.7834], [[3, 5, 1]], [Chaotic],
    [IMF_7], [0], [1], [0.7817], [[2, 3, 1]], [Chaotic],
    [IMF_8], [0], [1], [0.7834], [[5, 3, 1]], [Chaotic],
  ),
  caption: [Chaos classification for the EMD of frac_alea_1],
)

Observations: Efficient for rejecting randomness but not deterministic behavior. #highlight(fill: yellow)[Need to tune it]

=== Deter test
To give a first idea, we run the deter test on the EMD of a random atmospherical signal `frac_alea_EMD_2` with $m=3, tau=2 "and" epsilon=0.1$

#figure(
  table(
    columns: (auto, auto, auto),
    inset: 8pt,
    align: (left, right, left),
    stroke: none,
    table.hline(),
    table.header([*File Name*], [*DET (%)*], [*Classification*]),
    table.hline(stroke: 0.5pt),
    [`IMF_1.mat`], [20.701], [Random/Noisy],
    [`IMF_2.mat`], [81.011], [Deterministic],
    [`IMF_3.mat`], [99.106], [Deterministic],
    [`IMF_4.mat`], [99.332], [Deterministic],
    [`IMF_5.mat`], [99.998], [Deterministic],
    [`IMF_6.mat`], [99.999], [Deterministic],
    [`IMF_7.mat`], [100], [Deterministic],
    [`IMF_8.mat`], [100], [Deterministic],
    [`IMF_9.mat`], [100], [Deterministic],
    [`IMF_10.mat`], [100], [Deterministic],
    [`IMF_frac_alea_2.mat`], [2.8544], [Random/Noisy],
    table.hline(),
  ),
  caption: [Determinism classification results $m=3, tau=2 "and" epsilon=0.1$],
)

The $epsilon$ seems too lose here, as almost every component of the decomposition are classified as deterministic. This does not align with the HxC feature plane:

#figure(
  image("figures/HxC_fracalea_EMD_2.png"),
  caption: [Complexity Entropy plane for the EMD of frac_alea_2],
)

With $epsilon = 0.05$ and $epsilon=0.01$

#figure(
  table(
    columns: (auto, auto, auto),
    inset: 8pt,
    align: (left, right, left),
    stroke: none,
    table.hline(),
    table.header([*File Name*], [*DET (%)*], [*Classification*]),
    table.hline(stroke: 0.5pt),
    [`IMF_1.mat`], [8.9129], [Random/Noisy],
    [`IMF_2.mat`], [54.478], [Deterministic],
    [`IMF_3.mat`], [97.672], [Deterministic],
    [`IMF_4.mat`], [98.162], [Deterministic],
    [`IMF_5.mat`], [99.743], [Deterministic],
    [`IMF_6.mat`], [99.998], [Deterministic],
    [`IMF_7.mat`], [99.999], [Deterministic],
    [`IMF_8.mat`], [100], [Deterministic],
    [`IMF_9.mat`], [100], [Deterministic],
    [`IMF_10.mat`], [100], [Deterministic],
    [`IMF_frac_alea_2.mat`], [0.45311], [Random/Noisy],
    table.hline(),
  ),
  caption: [Determinism classification results $m=3, tau=2 "and" epsilon=0.05$],
)

#figure(
  table(
    columns: (auto, auto, auto),
    inset: 8pt,
    align: (left, right, left),
    stroke: none,
    table.hline(),
    table.header([*File Name*], [*DET (%)*], [*Classification*]),
    table.hline(stroke: 0.5pt),
    [`IMF_1.mat`], [0.44798], [Random/Noisy],
    [`IMF_2.mat`], [6.898], [Random/Noisy],
    [`IMF_3.mat`], [80.276], [Deterministic],
    [`IMF_4.mat`], [95.757], [Deterministic],
    [`IMF_5.mat`], [97.557], [Deterministic],
    [`IMF_6.mat`], [98.069], [Deterministic],
    [`IMF_7.mat`], [99.673], [Deterministic],
    [`IMF_8.mat`], [99.999], [Deterministic],
    [`IMF_9.mat`], [99.999], [Deterministic],
    [`IMF_10.mat`], [99.999], [Deterministic],
    [`IMF_frac_alea_2.mat`], [0], [Random/Noisy],
    table.hline(),
  ),
  caption: [Determinism classification results $m=3, tau=2 "and" epsilon=0.01$],
)

Finally, with $epsilon=0.001$, each means a difference in the trajectory of 0.1%, we obtains a classification correlated with the HxC feature plane:

#figure(
  table(
    columns: (auto, auto, auto),
    inset: 8pt,
    align: (left, right, left),
    stroke: none,
    table.hline(),
    table.header([*File Name*], [*DET (%)*], [*Classification*]),
    table.hline(stroke: 0.5pt),
    [`IMF_1.mat`], [0], [Random/Noisy],
    [`IMF_2.mat`], [0], [Random/Noisy],
    [`IMF_3.mat`], [18.627], [Random/Noisy],
    [`IMF_4.mat`], [68.901], [Deterministic],
    [`IMF_5.mat`], [90.939], [Deterministic],
    [`IMF_6.mat`], [97.876], [Deterministic],
    [`IMF_7.mat`], [98.187], [Deterministic],
    [`IMF_8.mat`], [98.808], [Deterministic],
    [`IMF_9.mat`], [99.489], [Deterministic],
    [`IMF_10.mat`], [98.658], [Deterministic],

    [`IMF_frac_alea_2.mat`], [NaN], [Random/Noisy],
    table.hline(),
  ),
  caption: [Determinism classification results $m=3, tau=2 "and" epsilon=0.01$],
)

Fine tuning only $epsilon$ might not be enough to distinguish determinist from other signals. To also optimize $m "and" tau$, we will need a pre-classify set of signal as a training reference. #highlight[TO DO NEXT]

=== Fine-tuning deter test parameters
To proceed the most efficient sweep in the parameters ($m, tau, epsilon$) of deter test, we generated 10 000 points synthetical signals and labelled them:
- Deterministic: Chirp, exxponential, henon map, linera, logistic map, lorenz map, polynomial, quadratic, rossler map, sawtooth, sinusoid, two tone
- Random: AR1 colored, random binary, random walk, smoothed noise, white gaussian, white uniform

We used the following quality parameters:
- Accuracy, BalancedAccuracy, TPR (deterministic recall),
- TNR (random recall)  -> at the fixed opts.Threshold
- AUC                  -> threshold-free separability
- OptThreshold, OptBalAccuracy -> best achievable threshold
- MeanDET_Det, MeanDET_Rnd     -> mean DET of each class
- Margin = min(DET of deterministic) - max(DET of random);-> 0 means a perfect separating threshold exists

We generated 3 independent realisations of each signal, leading to 54 labelled timeseries to be used. We swept for $m in [2:6], tau in [1:3] "and" epsilon in [0.01,0.03,0.05,0.07,0.1]$. To shorten the computation time, we first used only 2000 points for the first try:

#table(
  columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto),
  align: center,
  inset: 5pt,
  stroke: 0.5pt,

  [*m*],
  [*tau*],
  [*eps*],
  [*Accuracy*],
  [*Balanced Accuracy*],
  [*TPR*],
  [*TNR*],
  [*AUC*],
  [*OptThreshold*],
  [*OptBalAccuracy*],
  [*MeanDET_Det*],
  [*MeanDET_Rnd*],
  [*Margin*],

  [5], [2], [0.01], [1], [1], [1], [1], [1], [50.034], [1], [96.092], [3.1745], [50.263],
  [6], [2], [0.01], [1], [1], [1], [1], [1], [47.22], [1], [96.16], [2.1236], [48.964],
  [4], [2], [0.01], [1], [1], [1], [1], [1], [52.834], [1], [96.078], [4.7419], [46.886],
  [3], [2], [0.01], [1], [1], [1], [1], [1], [55.905], [1], [95.599], [7.5883], [38.093],
  [4], [3], [0.01], [1], [1], [1], [1], [1], [45.167], [1], [96.114], [5.1], [31.859],
)

#rslt[
  At first sight, the best configuration seems to be $(m=5,tau=2,epsilon=0.01)$
]

We did the computation again but with 10 000 points:

#text(weight: "bold")[Top parameter sets (ranked by BalancedAccuracy, threshold = 40%):]

#table(
  columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto),
  align: center,
  inset: 5pt,
  stroke: 0.5pt,

  [*m*],
  [*tau*],
  [*eps*],
  [*Accuracy*],
  [*BalancedAccuracy*],
  [*TPR*],
  [*TNR*],
  [*AUC*],
  [*OptThreshold*],
  [*OptBalAccuracy*],
  [*MeanDET_Det*],
  [*MeanDET_Rnd*],
  [*Margin*],

  [6], [2], [0.01], [0.96296], [0.94444], [1], [0.88889], [1], [71.027], [1], [96.149], [7.9543], [11.912],
  [5], [2], [0.01], [0.96296], [0.94444], [1], [0.88889], [1], [71.696], [1], [95.992], [8.8499], [9.0605],
  [4], [2], [0.01], [0.96296], [0.94444], [1], [0.88889], [1], [73.043], [1], [95.852], [10.334], [6.355],
  [5], [3], [0.01], [0.96296], [0.94444], [1], [0.88889], [0.99846], [71.094], [0.98611], [95.808], [8.7746], [-7.3647],
  [4], [3], [0.01], [0.96296], [0.94444], [1], [0.88889], [0.99846], [72.814], [0.98611], [95.744], [10.498], [-8.2438],
)
This time, we got some misclassification:

#figure(
  image("figures/deter_test_10000.png"),
)

But given the type of application, we can remove the binary and the random walk from the candidates and redo a parameter research.

It leads to

#text(weight: "bold")[Top parameter sets (ranked by BalancedAccuracy, threshold = 40%):]

#table(
  columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto),
  align: center,
  inset: 5pt,
  stroke: 0.5pt,

  [*m*],
  [*tau*],
  [*eps*],
  [*Accuracy*],
  [*BalancedAccuracy*],
  [*TPR*],
  [*TNR*],
  [*AUC*],
  [*OptThreshold*],
  [*OptBalAccuracy*],
  [*MeanDET_Det*],
  [*MeanDET_Rnd*],
  [*Margin*],

  [6], [2], [0.01], [1], [1], [1], [1], [1], [38.492], [1], [96.149], [0], [76.983],
  [5], [2], [0.01], [1], [1], [1], [1], [1], [38.113], [1], [95.992], [0], [76.227],
  [4], [2], [0.01], [1], [1], [1], [1], [1], [38.291], [1], [95.852], [0.041086], [75.858],
  [3], [2], [0.01], [1], [1], [1], [1], [1], [37.999], [1], [95.22], [0.20137], [74.399],
  [2], [2], [0.01], [1], [1], [1], [1], [1], [39.74], [1], [93.821], [1.4215], [71.468],
  [6], [2], [0.03], [1], [1], [1], [1], [1], [36.588], [1], [95.899], [0.37637], [69.935],
  [5], [2], [0.03], [1], [1], [1], [1], [1], [38.124], [1], [96.06], [0.80833], [69.479],
  [4], [2], [0.03], [1], [1], [1], [1], [1], [41.003], [1], [95.917], [1.9378], [67.218],
  [3], [1], [0.01], [1], [1], [1], [1], [1], [56.279], [1], [94.885], [12.998], [62.955],
  [4], [1], [0.01], [1], [1], [1], [1], [1], [56.155], [1], [96.327], [13.248], [62.062],
)

#rslt[
  Perfect classification! The optimized parameters to be used for deter test on signal of 10 000 samples will be $(m=6,tau=2,epsilon=0.01)$
]

=== Classifying the EMD with optimized deter test
We now apply `deter_test_batch` to `frac_alea_EMD_2` with the optimized parameters $m=6,tau=2,epsilon=0.01$

#figure(
  table(
    columns: (auto, auto, auto),
    inset: 8pt,
    align: (left, right, left),
    stroke: none,
    table.hline(),
    table.header([*File Name*], [*DET (%)*], [*Classification*]),
    table.hline(stroke: 0.5pt),
    [`IMF_1.mat`], [0], [Random/Noisy],
    [`IMF_2.mat`], [11.765], [Random/Noisy],
    [`IMF_3.mat`], [85.82], [Random/Noisy],
    [`IMF_4.mat`], [97.08], [Deterministic],
    [`IMF_5.mat`], [99.633], [Deterministic],
    [`IMF_6.mat`], [99.706], [Deterministic],
    [`IMF_7.mat`], [99.844], [Deterministic],
    [`IMF_8.mat`], [99.964], [Deterministic],
    [`IMF_9.mat`], [99.999], [Deterministic],
    [`IMF_10.mat`], [99.999], [Deterministic],
    [`IMF_frac_alea_2.mat`], [0], [Random/Noisy],
    table.hline(),
  ),
  caption: [Determinism classification results $m=6, tau=2 "and" epsilon=0.01$],
)

== Checking the trustfullness of runstest
As we see, the rejection of randomness on chaotic signals works pretty well. We tried for each decomposition if runstest's results are consistent.

*frac_alea (atmospheric noise)*

#figure(
  image("figures/Random IMF Components per Subfolder fracalea.png"),
  caption: [Number of random signals for each EMD],
)

For every decomposition, the only random signal detected is the original signal itself (except for the first one that is somehow not considered as random)

*ruido_blanco (white noise)*

#figure(
  image("figures/Random IMF Components per Subfolder ruidoblanco.png"),
  caption: [Number of random signals for each EMD],
)

This time every original signal is well-detected and there is still no random sub-signals.

== Trying recursive decomposition
Given the fact that some tests sometimes struggle to characterize the first components of the decomposition (usually L1 and L2), we tried to apply a second time the EMD on them
to be more precise.

#figure(
  image("figures/frac_alea_EMD_2.1_energy.png", width: 130%),
  caption: [Repartition of energy in the EMD of L1, the first component of the frac_alea EMD],
)
It appears that the first component of the sub-decomposition, noted L1.1, concentrated for 99.17% of the total energy of L1.

When plotting the sub-decomposition on the HxC plane, we obtained:

#figure(
  image("figures/HxC_frac_alea_IMF_1_EMD_2.png"),
  caption: [EMD of L1, the first component of the EMD of frac_alea, on the HxC plane ($m=6,tau=1$)],
)

The L1.1 component appears clearly chaotic and we might conclude that L1 is also chaotic. #highlight(fill: yellow)[might need to confirm it with others metrics]

== Autocorrelation

First approach with $tau$ from 0 to 2000 (N#sub[sample]/4)
#figure(
  image("figures/autocorrelation_frac_alea_EMD_2.png", width: 120%),
  caption: [ACF for the components of the EMD of frac_alea_2],
)
All of them cross 0: at least partially chaotic. Difficult to use as a precise tool to distinguish determinist and chaotic behavior

#pagebreak()

== Correlation dimension
Type of fractal dimension #highlight[Why not also try fractal dimension as a chaotic classifier]


=== Phase Space Reconstruction

Given a discrete scalar time series ${x_1, x_2, ..., x_N}$ sampled at uniform time intervals, the underlying multidimensional dynamics of the system can be reconstructed using Takens' delay-coordinate embedding theorem. By choosing an embedding dimension $m$ and a time delay $tau$, a sequence of state vectors $bold(X)_i in RR^m$ is constructed as:

$ bold(X)_i = (x_i, x_(i + tau), ..., x_(i + (m - 1)tau)) in RR^m, quad i = 1, 2, ..., N_m $

where $N_m = N - (m - 1)tau$ is the total number of reconstructed vectors in the embedded phase space. According to Takens' theorem, if $m > 2 D_2 + 1$, the reconstructed trajectory preserves the topological and metric invariants of the original attractor without self-intersections.

=== The Correlation Integral

To quantify the spatial distribution of points on the reconstructed attractor, the Grassberger-Procaccia algorithm defines the empirical *correlation integral* (or correlation sum) $C(r)$ as the fraction of all distinct point pairs separated by a distance less than or equal to a threshold radius $r$:

$ C(r) = frac(2, N_m (N_m - 1)) sum_(i=1)^(N_m - 1) sum_(j=i+1)^(N_m) Theta(r - norm(bold(X)_i - bold(X)_j)) $

where $norm(dot)$ denotes the Euclidean norm in $RR^m$, and $Theta(dot)$ is the Heaviside step function:

$
  Theta(u) = cases(
    1 & "if" u >= 0,
    0 & "if" u < 0
  )
$

=== Power-Law Scaling and Dimension Estimation

For a self-similar attractor in the limit of infinitely many data points ($N -> infinity$) and vanishingly small length scales ($r -> 0$), the correlation integral obeys a power-law scaling relation:

$ C(r) prop r^(D_2) $

The correlation dimension $D_2$ is formally defined as the scaling exponent:

$ D_2 = lim_(r -> 0) lim_(N -> infinity) frac(ln C(r), ln r) $

In practical applications with finite, noisy datasets, the limit $r -> 0$ cannot be evaluated directly. Instead, taking the logarithm of the scaling relation yields a linear relationship over an intermediate range of radii known as the *scaling region*:

$ ln C(r) approx D_2 ln r + c $

where $c$ is a constant. Consequently, $D_2$ is estimated as the slope $frac(d ln C(r), d ln r)$ obtained via linear regression within this intermediate linear regime—bounded below by the measurement noise floor and finite-sample depopulation, and bounded above by the overall diameter of the attractor.

=== Embedding Saturation and System Classification

Because the true dimension of the system is unknown _a priori_, $D_2$ is computed iteratively across increasing embedding dimensions $m$. The asymptotic behavior of $D_2(m)$ distinguishes the dynamical nature of the signal:

- *Deterministic Regular Signals (Periodic / Quasi-periodic):* As $m$ increases, $D_2$ rapidly converges and saturates at an integer value corresponding to the topological dimension of the manifold (e.g., $D_2 = 1$ for a simple limit cycle, or $D_2 = 2$ for a two-frequency torus).
- *Deterministic Chaotic Signals:* $D_2$ initially increases with $m$ until the attractor is fully unfolded ($m > 2 D_2 + 1$), at which point it plateaus and saturates at a finite, non-integer (fractal) value.
- *Stochastic Signals (Random Noise):* Because uncorrelated noise uniformly fills any space in which it is embedded, $D_2$ does not saturate and instead grows linearly with the embedding dimension ($D_2 approx m$).

=== Let's test it
One more time, we will try this test by comparing the classification result with the HxC feature plane associated with the used signal. We stil use the EMD of `frac_alea_2`

#figure(
  image("figures/HxC_fracalea_EMD_2.png"),
  caption: [Complexity Entropy plane for the EMD of frac_alea_2],
)

#figure(
  {
    set text(size: 8.5pt)
    table(
      columns: (auto, auto, auto, auto, auto, auto, 1fr),
      align: (left, center, center, center, center, center, left),
      inset: (x: 5pt, y: 6pt),
      stroke: 0.5pt + luma(180),
      fill: (_, y) => if y < 2 { luma(235) } else if calc.even(y) { white } else { luma(248) },
      table.header(
        table.cell(rowspan: 2, align: bottom + left)[*File Name*],
        table.cell(colspan: 5, align: center)[*Correlation Dimension ($D_2$)*],
        table.cell(rowspan: 2, align: bottom + left)[*Signal Classification*],
        [$m = 2$], [$m = 3$], [$m = 4$], [$m = 5$], [$m = 6$],
      ),
      [`IMF_1.mat`], [1.7750], [2.2492], [2.7087], [3.2104], [3.7157], [Random / Stochastic Noise],
      [`IMF_2.mat`], [1.9160], [2.2544], [2.5353], [2.7800], [3.0706], [Chaotic (Deterministic Chaos)],
      [`IMF_3.mat`], [1.8346], [1.9050], [1.9716], [2.0912], [2.2023], [Chaotic (Deterministic Chaos)],
      [`IMF_4.mat`], [1.5571], [1.7325], [1.8016], [1.8468], [1.8916], [Chaotic (Deterministic Chaos)],
      [`IMF_5.mat`], [1.3123], [1.4246], [1.5107], [1.5846], [1.6781], [Chaotic (Deterministic Chaos)],
      [`IMF_6.mat`], [1.1158], [1.2223], [1.2654], [1.3252], [1.3913], [Chaotic (Deterministic Chaos)],
      [`IMF_7.mat`], [1.0229], [1.0671], [1.1028], [1.1353], [1.1574], [Chaotic (Deterministic Chaos)],
      [`IMF_8.mat`],
      [0.9614],
      [0.9728],
      [0.9806],
      [1.0038],
      [1.0183],
      [Deterministic Regular (Periodic / Quasi-periodic)],

      [`IMF_9.mat`],
      [0.8223],
      [0.8256],
      [0.8354],
      [0.8402],
      [0.8444],
      [Deterministic Regular (Periodic / Quasi-periodic)],

      [`IMF_10.mat`],
      [0.8940],
      [0.8951],
      [0.8945],
      [0.8984],
      [0.8992],
      [Deterministic Regular (Periodic / Quasi-periodic)],

      [`IMF_frac_alea_2.mat`], [1.8882], [2.7148], [3.4541], [4.1162], [4.7309], [Random / Stochastic Noise],
    )
  },
  caption: [Evolution of the correlation dimension $D_2$ across embedding dimensions $m in [2, 6]$ and resulting signal classifications.],
)
#nb[
  The classification thresold of `cor_dim_batch.m` are approximative, one should always check the behaviour of the correlation dimension to really classify the signal.
]

*Ideas of improvements:*
- use greate values of m_max like 8 or 10 for chaotic signals to fully unfold and reach the plateau
- Try with a bit greater $tau$ for example 2 or 3.
- Reduce the saturation slop threshold `saturation_slope_thresh`
- Reduce a bit also the saturation flat threshold `integer_tol`

#rslt[
  After applying the above improvement suggestions, the only change is sometimes the classification of IMF_2 and IMF_3 as random rather than chaotic.

  At least, the correlation dimension is a very good candidate as a deterministic test.
]

=== Improving the computation of Correlation dimension
Despite the test seems already pretty efficient, we want it to be perfect on the signal classification.
To achieve this goal, we need to calibrate the different thresold. For this purpose, we will one more time use synthetic signals:
- Deterministic: Chirp, exxponential, henon map, linera, logistic map, lorenz map, polynomial, quadratic, rossler map, sawtooth, sinusoid, two tone
- Random: AR1 colored, smoothed noise, white gaussian, white uniform

First approach with a light $m=6$ (`cor_dim_sweep('database/generated_sig/deter_test_sweep',6,'auto',true);`)
Then the best parameters are:
- slope threshold = 0.6133
- integer tolerance = 0.0089

#figure(
  {
    set text(size: 8pt)
    table(
      columns: (auto, auto, auto, auto, auto, auto, auto, auto, 1fr),
      align: (left, center, center, center, center, center, center, center, left),
      inset: (x: 4pt, y: 6pt),
      stroke: 0.5pt + luma(180),
      fill: (_, y) => if y < 2 { luma(235) } else if calc.even(y) { white } else { luma(248) },
      table.header(
        table.cell(rowspan: 2, align: bottom + left)[*File Name*],
        table.cell(colspan: 7, align: center)[*Correlation Dimension ($D_2$)*],
        table.cell(rowspan: 2, align: bottom + left)[*Signal Classification*],
        [$m = 2$], [$m = 3$], [$m = 4$], [$m = 5$], [$m = 6$], [$m = 7$], [$m = 8$],
      ),
      [`IMF_1.mat`],
      [1.7750],
      [2.2491],
      [2.7086],
      [3.2103],
      [3.7157],
      [4.2578],
      [4.7511],
      [Chaotic (Deterministic Chaos)],

      [`IMF_2.mat`],
      [1.9160],
      [2.2545],
      [2.5356],
      [2.7806],
      [3.0716],
      [3.2206],
      [3.4551],
      [Chaotic (Deterministic Chaos)],

      [`IMF_3.mat`],
      [1.8357],
      [1.9064],
      [1.9733],
      [2.0934],
      [2.2050],
      [2.2917],
      [2.3822],
      [Chaotic (Deterministic Chaos)],

      [`IMF_4.mat`],
      [1.5845],
      [1.7361],
      [1.8060],
      [1.8520],
      [1.8976],
      [1.9433],
      [1.9405],
      [Chaotic (Deterministic Chaos)],

      [`IMF_5.mat`],
      [1.3163],
      [1.4298],
      [1.5092],
      [1.6351],
      [1.6892],
      [1.7175],
      [1.7411],
      [Chaotic (Deterministic Chaos)],

      [`IMF_6.mat`],
      [1.1042],
      [1.2291],
      [1.2834],
      [1.3332],
      [1.4115],
      [1.4361],
      [1.4747],
      [Chaotic (Deterministic Chaos)],

      [`IMF_7.mat`],
      [1.0255],
      [1.0656],
      [1.1011],
      [1.1564],
      [1.1565],
      [1.2046],
      [1.2063],
      [Chaotic (Deterministic Chaos)],

      [`IMF_8.mat`],
      [0.9688],
      [0.9804],
      [0.9927],
      [1.0056],
      [1.0139],
      [1.0263],
      [1.0580],
      [Chaotic (Deterministic Chaos)],

      [`IMF_9.mat`],
      [0.8287],
      [0.8298],
      [0.8399],
      [0.8430],
      [0.8503],
      [0.8537],
      [0.8582],
      [Deterministic Regular (1D Periodic / Trend)],

      [`IMF_10.mat`],
      [0.8991],
      [0.9008],
      [0.9025],
      [0.9069],
      [0.9069],
      [0.9075],
      [0.9084],
      [Deterministic Regular (1D Periodic / Trend)],

      [`IMF_frac_alea_2.mat`],
      [1.8882],
      [2.7148],
      [3.4541],
      [4.1162],
      [4.7309],
      [5.3553],
      [5.9842],
      [Random / Stochastic Noise],

      [`residual.mat`],
      [0.8371],
      [0.8364],
      [0.8399],
      [0.8426],
      [0.8402],
      [0.8385],
      [0.8432],
      [Deterministic Regular (1D Periodic / Trend)],
    )
  },
  caption: [Evolution of the correlation dimension $D_2$ across embedding dimensions $m in [2, 8]$ and resulting signal classifications.],
)
#rslt[
  The correlation dimension coefficient works well as a tool to detect chaoticity. Moreover, it may be ablet to distinguish between deterministic chaos and deterministic regular behaviour.
]

#pagebreak()

= Stochastic analysis workflow
Let's summarize the aim of this work : demonstrating that stochastic ie random/pseudo-random signals can be decomposed into chaotic and deterministic components.

== Why ?
Achieving to demonstrate that we can generate "non-artifical" chaotic signals (in opposite to deterministic-generated chaotic signals like Hennon map,etc) from random (and maybe pseudo-random) samples.

== Potential applications
To give a new and simple way to generate unpredictable cryptographic keys

== Roadmap
1. 2 datasets: Random samples from atmospheric measurements (`frac_alea`) and pseudo-random samples generated from white noise (`ruido_blanco`)
2. Apply a decomposition: for now we only used Empirical Mode Decomposition (EMD) because it is simple and complete (we can fully recover the original signal)
3. We now need to characterize the elements of the EMD to prove that we obtained chaotic sub-signals. There are different criterias:

  3.1 `runtest` : as shown before, `runstest` is a reliable MATLAB function to detect the randomness of a signal, with a given trust interval.

  3.2 As the sub-components {$L_k$} cannot be random, they are rather deterministic or chaotic. We now need to measure the efficiency of different tools to complete the characterization. Good candidates are :
  - Autocorrelation : A chaotic signal is not correlated.
  - Phase-space (2D and maybe 3D): showing the existence of chaotic behavior as well as attractor is a very good sign of chaoticity.
  - HxC plane: an other visual way to decide between chaotic and deterministic behavior
  - Lyapunov exponent: obivous metric to detect chaotic behavior, it nevertheless requires a sampling frequency difficult to detect after the decomposition that implies interpolation. Severals techniques have to be tested to bypass this limit:
    - Using only the sign of the `LyapunovExponent`MATLAB function: as we just need a boolean attribution, getting the sign is enought to chose between deterministic and chaotic #highlight(fill: yellow)[Needs to be demonstrate that the sign is still right]
    - Using the `chaostest` function from Dr. Bensaïda: By applying A LOT of maths and a small neural network, the algorithm is able to compute the Lyapnuov Exponent without the sampling frequency of the input. Nevertheless, it appears that it didn't work that much in our case. Parameters need probably a fine tuning but the idea of this work is also to keep the parameters set as small as possible. #highlight(fill: yellow)[Nevertheless, we can try to implement a simpler version of this approach using dedicated tools like PyTorch lib rather then MATLAB hardcoding]
  - `deterministic test`: function from a previous work #highlight[To be tested]

== Final framework
After many tests, we offer the following framework to analyse the components of the decomposition of random signals:
- Apply the runtest -> To test the stochasticity of the component
- Apply the detertest -> To test the determinism of the component (can be chaotic or not)
- Compute the correlation dimension -> To test the chaoticity of the component
- Place the component on the complexity-entropy plane to visually validate the supposed behavior
- Approximate the largest lyapunov (LLE) exponent with the FNN approach -> To corroborate the chaoticity of the component
- Test the sign of the LLE with un-tuned Rosenstein approahc -> To confirm the trend
#pagebreak()

#page(flipped: true)[
= Results for the Empirical Mode Decomposition (EMD)

== Atmospheric Noise and White Noise
#figure(
  caption: [EMD analysis of `frac_alea_EMD_2`],
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    inset: 6pt,
    align: (left, center, center, left, center, right, right),
    stroke: (x, y) => if y == 0 { (bottom: 1pt + black, top: 1pt + black) } else if y == 10 { (bottom: 1pt + black) } else { (y: 0.4pt + luma(180)) },
    fill: (x, y) => if y == 0 { luma(240) } else if calc.odd(y) { none } else { luma(250) },
    table.header(
      [*#text(size: 8.5pt)[Signal]*],
      [*#text(size: 8.5pt)[runstest (H; P; N\_runs) \[alpha = 0.05\]]*],
      [*#text(size: 8.5pt)[detertest (DET; classification) \[m = 6; tau = 1; epsilon = 0.0100\]]*],
      [*#text(size: 8.5pt)[cor\_dim classification \[m\_max = 8; tau = 1\]]*],
      [*#text(size: 8.5pt)[(H; C) \[m = 6; tau = 1\]]*],
      [*#text(size: 8.5pt)[LLE\_FNN \[MaxLag = 5; MaxDim = 6\]]*],
      [*#text(size: 8.5pt)[raw\_LP]*],
    ),
    [#text(size: 8.5pt)[IMF\_1.mat]],
    [#text(size: 8.5pt)[(1, 0.0000, 6776)]],
    [#text(size: 8.5pt)[(40.00%, Deterministic)]],
    [#text(size: 8.5pt)[Chaotic (Deterministic Chaos)]],
    [#text(size: 8.5pt)[(0.9547, 0.1054)]],
    [#text(size: 8.5pt)[0.1087]],
    [#text(size: 8.5pt)[0.2373]],
    [#text(size: 8.5pt)[IMF\_2.mat]],
    [#text(size: 8.5pt)[(1, 0.0000, 2774)]],
    [#text(size: 8.5pt)[(49.61%, Deterministic)]],
    [#text(size: 8.5pt)[Chaotic (Deterministic Chaos)]],
    [#text(size: 8.5pt)[(0.6393, 0.4387)]],
    [#text(size: 8.5pt)[0.1517]],
    [#text(size: 8.5pt)[0.3660]],
    [#text(size: 8.5pt)[IMF\_3.mat]],
    [#text(size: 8.5pt)[(1, 0.0000, 1170)]],
    [#text(size: 8.5pt)[(85.19%, Deterministic)]],
    [#text(size: 8.5pt)[Chaotic (Deterministic Chaos)]],
    [#text(size: 8.5pt)[(0.3858, 0.3423)]],
    [#text(size: 8.5pt)[0.1451]],
    [#text(size: 8.5pt)[0.5919]],
    [#text(size: 8.5pt)[IMF\_4.mat]],
    [#text(size: 8.5pt)[(1, 0.0000, 480)]],
    [#text(size: 8.5pt)[(96.05%, Deterministic)]],
    [#text(size: 8.5pt)[Chaotic (Deterministic Chaos)]],
    [#text(size: 8.5pt)[(0.2470, 0.2289)]],
    [#text(size: 8.5pt)[0.3339]],
    [#text(size: 8.5pt)[0.5782]],
    [#text(size: 8.5pt)[IMF\_5.mat]],
    [#text(size: 8.5pt)[(1, 0.0000, 193)]],
    [#text(size: 8.5pt)[(97.84%, Deterministic)]],
    [#text(size: 8.5pt)[Chaotic (Deterministic Chaos)]],
    [#text(size: 8.5pt)[(0.1719, 0.1639)]],
    [#text(size: 8.5pt)[0.2907]],
    [#text(size: 8.5pt)[0.4423]],
    [#text(size: 8.5pt)[IMF\_6.mat]],
    [#text(size: 8.5pt)[(1, 0.0000, 79)]],
    [#text(size: 8.5pt)[(98.23%, Deterministic)]],
    [#text(size: 8.5pt)[Chaotic (Deterministic Chaos)]],
    [#text(size: 8.5pt)[(0.1366, 0.1321)]],
    [#text(size: 8.5pt)[0.2169]],
    [#text(size: 8.5pt)[0.3398]],
    [#text(size: 8.5pt)[IMF\_7.mat]],
    [#text(size: 8.5pt)[(1, 0.0000, 35)]],
    [#text(size: 8.5pt)[(99.65%, Deterministic)]],
    [#text(size: 8.5pt)[Chaotic (Deterministic Chaos)]],
    [#text(size: 8.5pt)[(0.1196, 0.1168)]],
    [#text(size: 8.5pt)[0.1950]],
    [#text(size: 8.5pt)[0.3233]],
    [#text(size: 8.5pt)[IMF\_8.mat]],
    [#text(size: 8.5pt)[(1, 0.0000, 16)]],
    [#text(size: 8.5pt)[(100.00%, Deterministic)]],
    [#text(size: 8.5pt)[Chaotic (Deterministic Chaos)]],
    [#text(size: 8.5pt)[(0.1109, 0.1091)]],
    [#text(size: 8.5pt)[0.1918]],
    [#text(size: 8.5pt)[0.3066]],
    [#text(size: 8.5pt)[IMF\_9.mat]],
    [#text(size: 8.5pt)[(1, 0.0000, 7)]],
    [#text(size: 8.5pt)[(100.00%, Deterministic)]],
    [#text(size: 8.5pt)[Deterministic Regular (1D Periodic / Trend)]],
    [#text(size: 8.5pt)[(0.1093, 0.1078)]],
    [#text(size: 8.5pt)[0.1981]],
    [#text(size: 8.5pt)[0.3230]],
    [#text(size: 8.5pt)[IMF\_10.mat]],
    [#text(size: 8.5pt)[(1, 0.0000, 4)]],
    [#text(size: 8.5pt)[(100.00%, Deterministic)]],
    [#text(size: 8.5pt)[Deterministic Regular (1D Periodic / Trend)]],
    [#text(size: 8.5pt)[(0.1024, 0.1015)]],
    [#text(size: 8.5pt)[0.2067]],
    [#text(size: 8.5pt)[0.1602]],
  )
)

#figure(
  caption: [EMD analysis of `ruido_blanco_EMD_2`],
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    inset: 6pt,
    align: (left, center, center, left, center, right, right),
    stroke: (x, y) => if y == 0 { (bottom: 1pt + black, top: 1pt + black) } else if y == 9 { (bottom: 1pt + black) } else { (y: 0.4pt + luma(180)) },
    fill: (x, y) => if y == 0 { luma(240) } else if calc.odd(y) { none } else { luma(250) },
    table.header(
      [*#text(size: 8.5pt)[Signal]*],
      [*#text(size: 8.5pt)[runstest (H; P; N\_runs) \[alpha = 0.05\]]*],
      [*#text(size: 8.5pt)[detertest (DET; classification) \[m = 6; tau = 1; epsilon = 0.0100\]]*],
      [*#text(size: 8.5pt)[cor\_dim classification \[m\_max = 8; tau = 1\]]*],
      [*#text(size: 8.5pt)[(H; C) \[m = 6; tau = 1\]]*],
      [*#text(size: 8.5pt)[LLE\_FNN \[MaxLag = 5; MaxDim = 6\]]*],
      [*#text(size: 8.5pt)[raw\_LP]*],
    ),
    [#text(size: 8.5pt)[IMF\_1.mat]],
    [#text(size: 8.5pt)[(1, 0.0000, 6769)]],
    [#text(size: 8.5pt)[(0.00%, Random/Noisy)]],
    [#text(size: 8.5pt)[Chaotic (Deterministic Chaos)]],
    [#text(size: 8.5pt)[(0.9518, 0.1128)]],
    [#text(size: 8.5pt)[0.1095]],
    [#text(size: 8.5pt)[0.2293]],
    [#text(size: 8.5pt)[IMF\_2.mat]],
    [#text(size: 8.5pt)[(1, 0.0000, 2731)]],
    [#text(size: 8.5pt)[(50.51%, Deterministic)]],
    [#text(size: 8.5pt)[Chaotic (Deterministic Chaos)]],
    [#text(size: 8.5pt)[(0.6354, 0.4395)]],
    [#text(size: 8.5pt)[0.1440]],
    [#text(size: 8.5pt)[0.3685]],
    [#text(size: 8.5pt)[IMF\_3.mat]],
    [#text(size: 8.5pt)[(1, 0.0000, 1128)]],
    [#text(size: 8.5pt)[(84.51%, Deterministic)]],
    [#text(size: 8.5pt)[Chaotic (Deterministic Chaos)]],
    [#text(size: 8.5pt)[(0.3814, 0.3379)]],
    [#text(size: 8.5pt)[0.0876]],
    [#text(size: 8.5pt)[0.5942]],
    [#text(size: 8.5pt)[IMF\_4.mat]],
    [#text(size: 8.5pt)[(1, 0.0000, 462)]],
    [#text(size: 8.5pt)[(96.00%, Deterministic)]],
    [#text(size: 8.5pt)[Chaotic (Deterministic Chaos)]],
    [#text(size: 8.5pt)[(0.2423, 0.2254)]],
    [#text(size: 8.5pt)[0.3342]],
    [#text(size: 8.5pt)[0.5828]],
    [#text(size: 8.5pt)[IMF\_5.mat]],
    [#text(size: 8.5pt)[(1, 0.0000, 187)]],
    [#text(size: 8.5pt)[(97.80%, Deterministic)]],
    [#text(size: 8.5pt)[Chaotic (Deterministic Chaos)]],
    [#text(size: 8.5pt)[(0.1704, 0.1621)]],
    [#text(size: 8.5pt)[0.2818]],
    [#text(size: 8.5pt)[0.4201]],
    [#text(size: 8.5pt)[IMF\_6.mat]],
    [#text(size: 8.5pt)[(1, 0.0000, 78)]],
    [#text(size: 8.5pt)[(98.90%, Deterministic)]],
    [#text(size: 8.5pt)[Chaotic (Deterministic Chaos)]],
    [#text(size: 8.5pt)[(0.1357, 0.1313)]],
    [#text(size: 8.5pt)[0.2163]],
    [#text(size: 8.5pt)[0.3343]],
    [#text(size: 8.5pt)[IMF\_7.mat]],
    [#text(size: 8.5pt)[(1, 0.0000, 35)]],
    [#text(size: 8.5pt)[(99.66%, Deterministic)]],
    [#text(size: 8.5pt)[Chaotic (Deterministic Chaos)]],
    [#text(size: 8.5pt)[(0.1206, 0.1177)]],
    [#text(size: 8.5pt)[0.1980]],
    [#text(size: 8.5pt)[0.3091]],
    [#text(size: 8.5pt)[IMF\_8.mat]],
    [#text(size: 8.5pt)[(1, 0.0000, 14)]],
    [#text(size: 8.5pt)[(100.00%, Deterministic)]],
    [#text(size: 8.5pt)[Chaotic (Deterministic Chaos)]],
    [#text(size: 8.5pt)[(0.1114, 0.1097)]],
    [#text(size: 8.5pt)[0.1994]],
    [#text(size: 8.5pt)[0.3083]],
    [#text(size: 8.5pt)[IMF\_9.mat]],
    [#text(size: 8.5pt)[(1, 0.0000, 5)]],
    [#text(size: 8.5pt)[(100.00%, Deterministic)]],
    [#text(size: 8.5pt)[Deterministic Regular (1D Periodic / Trend)]],
    [#text(size: 8.5pt)[(0.1033, 0.1022)]],
    [#text(size: 8.5pt)[0.2007]],
    [#text(size: 8.5pt)[0.2166]],
  )
)

== Statistical results for Atmospheric Noise  
#figure(
  caption: [Average EMD analysis of `frac_alea_EMD`],
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto, auto),
    inset: 6pt,
    align: (left, center, center, left, center, center, center, center),
    stroke: (x, y) => if y == 0 { (bottom: 1pt + black, top: 1pt + black) } else if y == 10 { (bottom: 1pt + black) } else { (y: 0.4pt + luma(180)) },
    fill: (x, y) => if y == 0 { luma(240) } else if calc.odd(y) { none } else { luma(250) },
    table.header(
      [*#text(size: 8.5pt)[Signal]*],
      [*#text(size: 8.5pt)[runstest\_avg (H; P; N\_runs) \[alpha = 0.05\]]*],
      [*#text(size: 8.5pt)[detertest\_avg (DET; classification) \[m = 6; tau = 1; epsilon = 0.0100\]]*],
      [*#text(size: 8.5pt)[cor\_dim classification \[m\_max = 8; tau = 1\]]*],
      [*#text(size: 8.5pt)[H \[m = 6; tau = 1\]]*],
      [*#text(size: 8.5pt)[C \[m = 6; tau = 1\]]*],
      [*#text(size: 8.5pt)[LLE\_FNN \[MaxLag = 5; MaxDim = 6\]]*],
      [*#text(size: 8.5pt)[raw\_LP]*],
    ),
    [#text(size: 8.5pt)[IMF\_1.mat]],
    [#text(size: 8.5pt)[(10 H1, 0 H0; 0.0000; 6762)]],
    [#text(size: 8.5pt)[(15.763%, Random/Noisy)]],
    [#text(size: 8.5pt)[10/10 Chaotic #linebreak() (Deterministic Chaos)]],
    [#text(size: 8.5pt)[0.9538 ± 2.23E-06]],
    [#text(size: 8.5pt)[0.1079 ± 9.96E-06]],
    [#text(size: 8.5pt)[0.1104 ± 6.07E-06]],
    [#text(size: 8.5pt)[0.2349 ± 7.66E-06]],
    [#text(size: 8.5pt)[IMF\_2.mat]],
    [#text(size: 8.5pt)[(10 H1, 0 H0; 0.0000; 2737)]],
    [#text(size: 8.5pt)[(51.23%, #linebreak() Deterministic)]],
    [#text(size: 8.5pt)[10/10 Chaotic #linebreak() (Deterministic Chaos)]],
    [#text(size: 8.5pt)[0.6397 ± 2.57E-05]],
    [#text(size: 8.5pt)[0.4389 ± 7.81E-07]],
    [#text(size: 8.5pt)[0.1443 ± 1.15E-05]],
    [#text(size: 8.5pt)[0.3722 ± 1.65E-05]],
    [#text(size: 8.5pt)[IMF\_3.mat]],
    [#text(size: 8.5pt)[(10 H1, 0 H0; 0.0000; 1144.10)]],
    [#text(size: 8.5pt)[(84.37%, #linebreak() Deterministic)]],
    [#text(size: 8.5pt)[10/10 Chaotic #linebreak() (Deterministic Chaos)]],
    [#text(size: 8.5pt)[0.3836 ± 1.21E-05]],
    [#text(size: 8.5pt)[0.3400 ± 7.86E-06]],
    [#text(size: 8.5pt)[0.1415 ± 2.70E-04]],
    [#text(size: 8.5pt)[0.5942 ± 8.77E-06]],
    [#text(size: 8.5pt)[IMF\_4.mat]],
    [#text(size: 8.5pt)[(10 H1, 0 H0; 0.0000; 473.50)]],
    [#text(size: 8.5pt)[(96.60%, #linebreak() Deterministic)]],
    [#text(size: 8.5pt)[10/10 Chaotic #linebreak() (Deterministic Chaos)]],
    [#text(size: 8.5pt)[0.2463 ± 4.22E-06]],
    [#text(size: 8.5pt)[0.2283 ± 2.83E-06]],
    [#text(size: 8.5pt)[0.3359 ± 3.47E-06]],
    [#text(size: 8.5pt)[0.5783 ± 9.10E-06]],
    [#text(size: 8.5pt)[IMF\_5.mat]],
    [#text(size: 8.5pt)[(10 H1, 0 H0; 0.0000; 198.90)]],
    [#text(size: 8.5pt)[(97.80%, #linebreak() Deterministic)]],
    [#text(size: 8.5pt)[10/10 Chaotic #linebreak() (Deterministic Chaos)]],
    [#text(size: 8.5pt)[0.1740 ± 3.69E-06]],
    [#text(size: 8.5pt)[0.1654 ± 2.43E-06]],
    [#text(size: 8.5pt)[0.2857 ± 2.30E-05]],
    [#text(size: 8.5pt)[0.4290 ± 1.03E-04]],
    [#text(size: 8.5pt)[IMF\_6.mat]],
    [#text(size: 8.5pt)[(10 H1, 0 H0; 0.0000; 82.50)]],
    [#text(size: 8.5pt)[(98.39%, #linebreak() Deterministic)]],
    [#text(size: 8.5pt)[10/10 Chaotic #linebreak() (Deterministic Chaos)]],
    [#text(size: 8.5pt)[0.1376 ± 2.98E-06]],
    [#text(size: 8.5pt)[0.1329 ± 2.27E-06]],
    [#text(size: 8.5pt)[0.2150 ± 4.78E-06]],
    [#text(size: 8.5pt)[0.3383 ± 1.79E-05]],
    [#text(size: 8.5pt)[IMF\_7.mat]],
    [#text(size: 8.5pt)[(10 H1, 0 H0; 0.0000; 35.20)]],
    [#text(size: 8.5pt)[(99.53%, #linebreak() Deterministic)]],
    [#text(size: 8.5pt)[10/10 Chaotic #linebreak() (Deterministic Chaos)]],
    [#text(size: 8.5pt)[0.1204 ± 1.08E-06]],
    [#text(size: 8.5pt)[0.1176 ± 8.17E-07]],
    [#text(size: 8.5pt)[0.1976 ± 2.91E-06]],
    [#text(size: 8.5pt)[0.3210 ± 3.78E-05]],
    [#text(size: 8.5pt)[IMF\_8.mat]],
    [#text(size: 8.5pt)[(10 H1, 0 H0; 0.0000; 15.30)]],
    [#text(size: 8.5pt)[(100.00%, #linebreak() Deterministic)]],
    [#text(size: 8.5pt)[9/10 Chaotic #linebreak() (Deterministic Chaos), #linebreak() 1/10 Deterministic Regular #linebreak() (1D Periodic / Trend)]],
    [#text(size: 8.5pt)[0.1118 ± 1.10E-06]],
    [#text(size: 8.5pt)[0.1100 ± 8.54E-07]],
    [#text(size: 8.5pt)[0.1975 ± 1.18E-05]],
    [#text(size: 8.5pt)[0.3129 ± 2.48E-04]],
    [#text(size: 8.5pt)[IMF\_9.mat]],
    [#text(size: 8.5pt)[(10 H1, 0 H0; 0.0000; 6.80)]],
    [#text(size: 8.5pt)[(100.00%, #linebreak() Deterministic)]],
    [#text(size: 8.5pt)[1/10 Chaotic #linebreak() (Deterministic Chaos), #linebreak() 9/10 Deterministic Regular (1D Periodic / Trend)]],
    [#text(size: 8.5pt)[0.1075 ± 5.36E-06]],
    [#text(size: 8.5pt)[0.1063 ± 4.46E-06]],
    [#text(size: 8.5pt)[0.2006 ± 3.41E-05]],
    [#text(size: 8.5pt)[0.2557 ± 6.90E-03]],
    [#text(size: 8.5pt)[IMF\_10.mat]],
    [#text(size: 8.5pt)[(9 H1, 0 H0; 0.0000; 3.44)]],
    [#text(size: 8.5pt)[(100.00%, #linebreak() Deterministic)]],
    [#text(size: 8.5pt)[9/9 Deterministic Regular #linebreak() (1D Periodic / Trend)]],
    [#text(size: 8.5pt)[0.1845 ± 7.23E-02]],
    [#text(size: 8.5pt)[0.0944 ± 7.51E-04]],
    [#text(size: 8.5pt)[0.1858 ± 1.81E-03]],
    [#text(size: 8.5pt)[0.1317 ± 9.85E-03]],
  )
)

== Statistical results for white noise

#figure(
  caption: [Average EMD analysis of `ruido_blanco_EMD`],
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto, auto),
    inset: 6pt,
    align: (left, center, center, left, center, center, center, center),
    stroke: (x, y) => if y == 0 { (bottom: 1pt + black, top: 1pt + black) } else if y == 10 { (bottom: 1pt + black) } else { (y: 0.4pt + luma(180)) },
    fill: (x, y) => if y == 0 { luma(240) } else if calc.odd(y) { none } else { luma(250) },
    table.header(
      [*#text(size: 8.5pt)[Signal]*],
      [*#text(size: 8.5pt)[runstest\_avg (H; P; N\_runs) \[alpha = 0.05\]]*],
      [*#text(size: 8.5pt)[detertest\_avg (DET; classification) \[m = 6; tau = 1; epsilon = 0.0100\]]*],
      [*#text(size: 8.5pt)[cor\_dim classification \[m\_max = 8; tau = 1\]]*],
      [*#text(size: 8.5pt)[H \[m = 6; tau = 1\]]*],
      [*#text(size: 8.5pt)[C \[m = 6; tau = 1\]]*],
      [*#text(size: 8.5pt)[LLE\_FNN \[MaxLag = 5; MaxDim = 6\]]*],
      [*#text(size: 8.5pt)[raw\_LP]*],
    ),
    [#text(size: 8.5pt)[IMF\_1.mat]],
    [#text(size: 8.5pt)[(10 H1, 0 H0; 0.0000; 6798.00)]],
    [#text(size: 8.5pt)[(18.04%, Random/Noisy)]],
    [#text(size: 8.5pt)[10/10 Chaotic #linebreak() (Deterministic Chaos)]],
    [#text(size: 8.5pt)[0.9527 ± 2.34E-06]],
    [#text(size: 8.5pt)[0.1086 ± 1.09E-05]],
    [#text(size: 8.5pt)[0.1098 ± 1.02E-06]],
    [#text(size: 8.5pt)[0.2269 ± 3.02E-05]],
    [#text(size: 8.5pt)[IMF\_2.mat]],
    [#text(size: 8.5pt)[(10 H1, 0 H0; 0.0000; 2745.30)]],
    [#text(size: 8.5pt)[(49.04%, #linebreak() Deterministic)]],
    [#text(size: 8.5pt)[10/10 Chaotic #linebreak() (Deterministic Chaos)]],
    [#text(size: 8.5pt)[0.6394 ± 2.74E-05]],
    [#text(size: 8.5pt)[0.4379 ± 3.17E-06]],
    [#text(size: 8.5pt)[0.1449 ± 1.36E-05]],
    [#text(size: 8.5pt)[0.3695 ± 4.76E-06]],
    [#text(size: 8.5pt)[IMF\_3.mat]],
    [#text(size: 8.5pt)[(10 H1, 0 H0; 0.0000; 1130.50)]],
    [#text(size: 8.5pt)[(83.62%, #linebreak() Deterministic)]],
    [#text(size: 8.5pt)[10/10 Chaotic #linebreak() (Deterministic Chaos)]],
    [#text(size: 8.5pt)[0.3815 ± 1.30E-05]],
    [#text(size: 8.5pt)[0.3381 ± 6.17E-06]],
    [#text(size: 8.5pt)[0.1296 ± 8.18E-04]],
    [#text(size: 8.5pt)[0.5950 ± 4.54E-06]],
    [#text(size: 8.5pt)[IMF\_4.mat]],
    [#text(size: 8.5pt)[(10 H1, 0 H0; 0.0000; 467.50)]],
    [#text(size: 8.5pt)[(96.74%, #linebreak() Deterministic)]],
    [#text(size: 8.5pt)[10/10 Chaotic #linebreak() (Deterministic Chaos)]],
    [#text(size: 8.5pt)[0.2445 ± 4.81E-06]],
    [#text(size: 8.5pt)[0.2269 ± 3.36E-06]],
    [#text(size: 8.5pt)[0.3343 ± 4.43E-06]],
    [#text(size: 8.5pt)[0.5775 ± 2.21E-05]],
    [#text(size: 8.5pt)[IMF\_5.mat]],
    [#text(size: 8.5pt)[(10 H1, 0 H0; 0.0000; 194.40)]],
    [#text(size: 8.5pt)[(97.81%, #linebreak() Deterministic)]],
    [#text(size: 8.5pt)[10/10 Chaotic #linebreak() (Deterministic Chaos)]],
    [#text(size: 8.5pt)[0.1728 ± 5.96E-06]],
    [#text(size: 8.5pt)[0.1645 ± 5.02E-06]],
    [#text(size: 8.5pt)[0.2842 ± 1.07E-05]],
    [#text(size: 8.5pt)[0.4252 ± 4.00E-05]],
    [#text(size: 8.5pt)[IMF\_6.mat]],
    [#text(size: 8.5pt)[(10 H1, 0 H0; 0.0000; 80.60)]],
    [#text(size: 8.5pt)[(98.51%, #linebreak() Deterministic)]],
    [#text(size: 8.5pt)[10/10 Chaotic #linebreak() (Deterministic Chaos)]],
    [#text(size: 8.5pt)[0.1372 ± 5.04E-06]],
    [#text(size: 8.5pt)[0.1327 ± 3.99E-06]],
    [#text(size: 8.5pt)[0.2132 ± 1.62E-05]],
    [#text(size: 8.5pt)[0.3344 ± 4.09E-05]],
    [#text(size: 8.5pt)[IMF\_7.mat]],
    [#text(size: 8.5pt)[(10 H1, 0 H0; 0.0000; 33.90)]],
    [#text(size: 8.5pt)[(99.60%, #linebreak() Deterministic)]],
    [#text(size: 8.5pt)[10/10 Chaotic #linebreak() (Deterministic Chaos)]],
    [#text(size: 8.5pt)[0.1202 ± 1.61E-06]],
    [#text(size: 8.5pt)[0.1174 ± 1.23E-06]],
    [#text(size: 8.5pt)[0.1958 ± 1.30E-05]],
    [#text(size: 8.5pt)[0.3182 ± 5.39E-05]],
    [#text(size: 8.5pt)[IMF\_8.mat]],
    [#text(size: 8.5pt)[(10 H1, 0 H0; 0.0000; 14.60)]],
    [#text(size: 8.5pt)[(99.98%, #linebreak() Deterministic)]],
    [#text(size: 8.5pt)[7/10 Chaotic #linebreak() (Deterministic Chaos), #linebreak() 3/10 Deterministic Regular #linebreak() (1D Periodic / Trend)]],
    [#text(size: 8.5pt)[0.1116 ± 1.32E-06]],
    [#text(size: 8.5pt)[0.1098 ± 1.14E-06]],
    [#text(size: 8.5pt)[0.1962 ± 2.23E-05]],
    [#text(size: 8.5pt)[0.3069 ± 4.13E-04]],
    [#text(size: 8.5pt)[IMF\_9.mat]],
    [#text(size: 8.5pt)[(10 H1, 0 H0; 0.0000; 6.60)]],
    [#text(size: 8.5pt)[(100.00%, #linebreak() Deterministic)]],
    [#text(size: 8.5pt)[10/10 Deterministic Regular #linebreak() (1D Periodic / Trend)]],
    [#text(size: 8.5pt)[0.1063 ± 5.60E-06]],
    [#text(size: 8.5pt)[0.1052 ± 5.23E-06]],
    [#text(size: 8.5pt)[0.1991 ± 3.52E-05]],
    [#text(size: 8.5pt)[0.2433 ± 2.82E-03]],
    [#text(size: 8.5pt)[IMF\_10.mat]],
    [#text(size: 8.5pt)[(9 H1, 0 H0; 0.0000; 3.67)]],
    [#text(size: 8.5pt)[(100.00%, #linebreak() Deterministic)]],
    [#text(size: 8.5pt)[9/9 Deterministic Regular #linebreak() (1D Periodic / Trend)]],
    [#text(size: 8.5pt)[0.1060 ± 5.36E-07]],
    [#text(size: 8.5pt)[0.1052 ± 4.28E-07]],
    [#text(size: 8.5pt)[0.1999 ± 4.00E-05]],
    [#text(size: 8.5pt)[0.0807 ± 8.10E-03]],
  )
)

]

