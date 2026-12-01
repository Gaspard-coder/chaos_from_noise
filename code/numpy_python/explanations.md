# Explanations of how the numpy implementation work

# main_jacobian_v4.py

## Variables

- `th`: theta parameter vector
- `fn`: activation function

## Functions

### Parallel computation

- available_cpus: check the number of avaible cpus
- _init_worker
- _screen_task: Runs many cheap, coarse(grossière) optimizations (--starts, default 10) for each (L, m, q) combination. Each start gets a deterministic seed, picks a fast random-feature initialization (_rf_init), and runs Levenberg-Marquardt with a low evaluation budget (screen_nfev=300) and looser tolerance (screen_tol=1e-10). It returns only (sse, th) and does not compute the Lyapunov exponent.
- _polish_task: Takes only the top --topk (default 2) lowest-SSE parameter vectors from screening for each (L, m, q) and refines them with a much larger evaluation budget (polish_nfev=2000) and tighter tolerance (polish_tol=1e-12). Only after this high-precision convergence does it compute lyapunov_orb

[QUESTION] What are the particularities of the screening and the polishing parts?
=> optmizing the starting point

NLS approach on a NN is non-convex and easily gets trapped in bad local minima. So the code implements two-stage funnel:

1. **Screening** with the _screen_task function that quickly approximate the best candidates
2. **Polishing** with keeping the best candidate and running more precise lyapunov exponent estimation.

### Utilities

- load_series(path,key,column): Load a 1-D float64 time series from .mat (v5/v7 or v7.3 HDF5), .npy, or text.
- inter_dt_decimate: manage decimation and sampling rate of the input.

[QUESTION]Why do I need to modifiy the decimation and the sampling rate?

Continuous dynamical systems (such as Lorenz or Rössler ODEs) are typically integrated with a very small step size (dt = 0.02 or 0.1). If you feed raw, densely sampled points directly into a delay embedding:

- **Collinearity**: Consecutive samples x_t and x_t-1 are almost identical, which forces you to use huge lag values $L$ (throwing away data and increasing model complexity) just to unfold the attractor. Downsampling by decimate (x = x_raw[::d]) spaces out the points so small lags L = 1, 2 capture meaningful geometric evolution.
- **Physical Time Normalization**: Lyapunov exponents for continuous flows are defined per unit of continuous time (e.g., $\lambda_1 \approx 0.9056\text{ s}^{-1}$ for Lorenz), whereas the neural network estimates divergence per discrete map step. Tracking both dt and decimate gives the effective sampling interval $\tau = \text{dt} \times \text{decimate}$, allowing lyapunov_orb to divide by $L \cdot \tau$ and report comparable per-time-unit exponents across all signals.

- buil_grid: build the grid search
- fit_and_estimate: calls _screen_task and _polish_task to optimize the computation of the best starting candidates
- process_one_file: Load one file, run grid search, and return its full result dictionary
- collect_mat_files: process multiple .mat inputs
- _make_summary_row: generate the summary of the computation to the associated output file

### Python function

- parse_args: define the arguments of the function
- _json_default: json-python type converter
- run_single: proceed a .mat file according to the input arguments and generate the outputs
- main: the main function to run the signal

### Lyapunov computation

- n_params(q,m): check the number of parameters in a 1-hidden-layer network with m inputs and q hiddent units
- _problem(L,m,q,x) : Build delay-embedding matrices (X, y) for map `X_t` > `X_{t+L}`.
- lyapunov(X,th,q,fn,stride): Largest Lyapunov exponent PER MAP STEP along `X[stride-1::stride]` via QR decomposition of companion Jacobians.

[QUESTION] Why do I need QR decomposition?
To find the largest Lyapunov exponent, you must multiply a long chain of K local Jacobian matrices: $T_K = J_{K-1} ... J_1 J_0$.

- **Numerical Overflow & Collapse**: Multiplying $K$ matrices directly causes all vectors to align with the single most unstable direction, while the entries grow exponentially (exp(lambda_1 K)) and overflow floating-point precision (Inf/NaN).
- How QR Solves It: At every step $t$, lyapunov multiplies the current Jacobian into an orthonormal basis $Q$ and factors the result into $Z_mat = Q R$. $Q$ stays orthogonal (preventing vector collapse and overflow), while the diagonal entries $|R_{ii}|$ record the local stretching factors along each orthogonal direction. Summing $ln |R_{00}|$ and dividing by $K$ stably yields the largest Lyapunov exponent without overflow.

- lyapunov_orb(X,th,q,fn,Ln,tau):

[QUESTION]What is the orbit-consistent approach?

When L >1, the fitted neural network models an L-step-ahead map: $X_t -> X_{t+L}$. Because the map jumps forward by $L$ samples per application, chaining Jacobians at every consecutive row ($t = 0, 1, 2, ...$) would evaluate derivatives along interleaved, disconnected trajectories rather than a true dynamical orbit.

- How lyapunov_orb fixes this: It slices the dataset with stride=L (X[r::L]) so each chain follows an actual $L$-step orbit ($r, r+L, r+2L, \dots$). Because starting at offset $r in \{0, 1, ..., L-1\}$ gives $L$ distinct interleaved sub-orbits that cover the whole dataset, it computes lyapunov on all $L$ sub-orbits, averages them, and divides by $L \cdot \tau$ to convert the $L$-step divergence rate into a per-time-unit exponent.

- select_bensaida(rows,tau,max_spread): Largest lambda_orb among models whose spread across polished starts (per sample) <= max_spread.

[QUESTION] What is the spread?
For each (L,m,q) combination, topk candidate parameter vectors are kept and polished.
We define spread = max(lambda_orb) - min(lambda_orb) across those polished runs for the same (L,m,q) tuple.
Why? Even if two different local minima achieve similar low SSE, one of them may have steep, poorly constrained derivatives off the attractor manifold that produce a wildly inflated spurious $hat{lambda}$. Filtering by spread * tau <= max_spread rejects unstable models whose Lyapunov estimate depends heavily on the random initialization before picking the maximum $hat{lambda}$.

### Neural network

- _unpack(th,q,m):
- _activate(Z,fn): choose of the activation function (tanh,logistic,sigmoid)
- _eval_res_and_jac(prob,th,fn): Compute residual r = y_hat - y and analytic parameter Jacobian J_th.
- _eval_sse(prob,th,fn): Compute the Sum of Squarred Errors
- _rf_init: Pick the best random-feature initialization among n_cand candidates.

[QUESTION] What does it mean?
Instead of starting Levenberg-Marquardt from completely random weights (which often start with huge SSE and diverge), _rf_init uses Extreme Learning Machine / random-feature regression. It randomly draws the hidden-layer weights (W, c) n_cand times, solves for the optimal linear output weights (b0, w) analytically in one step using ridge regression ((Phi.T @ Phi + ridge * I) \ (Phi.T @ y)), and returns the parameter vector th with the lowest initial SSE.

- run_lm: Damped Levenberg-Marquardt nonlinear least-squares solver with analytic Jacobian.

# dynamical_jacobian.py

We will just explain what differs from the `main_jacobian_v4.py` implementation.

## Functions

### Logging

- setup_logger

### Pre-processing inputs

- estimate_dominant_period: Estimate the dominant period and decimate adaptively:
  - Using the peak of the signal's Power Spectral Density
  - Using its mean zero-crossing period
- adaptive_decimate: Downsampling the input signal with the dominant period and apply an anti-aliasing low-pass filter

### Estimate optimized L and m parameters

- estimate_lag: estimate optimal delya lag L on the decimated signal using Average Mutual Information (AMI)
- _delay_embed: construct the 2-D dealy-embeding state matrix of shape (T,m)
- estimate_dim_cao and estimate_dim_fnn: apply respectively CAO's and Fake Nearest Neighbour heuristic to estimate embedding dimension

### Neural network

- _build_problem: Build the different timeseries to be computed?

### Lyapunov exponent estimation

- lyapunov_step: lyapunov_step is identical to lyapunov() in main_jacobian_v4.py: it computes the largest Lyapunov exponent per $L$-step map application along a single strided subsequence X[stride - 1 :: stride] via QR decomposition.
- analyze_single_imf: apply the entire selection pipeline

### Lyapunov selection

- fit_single_model: it uses a single chronological 70/30 holdout split (not $k$-fold cross-validation), and it uses that validation split for model selection across (L, m, q), not for parameter screening
  [QUESTION] How it works?
  Instead of BenSaïda’s rule of picking the maximum $hat{lambda}$ across the whole grid (which risks selecting overfitted models with spurious exponents), fit_single_model selects $(L^*, m^*, q^*)$ using a chronological 70/30 train/validation split (without shuffling, to preserve temporal order):
  - x_train: first 70%, Runs multi-start screening and polishing via Levenberg-Marquardt to fit the neural network parameters $theta$.
  - x_val: last 30%, Evaluates the trained network on unseen future data (normalized using x_train’s mean and standard deviation to prevent data leakage) and computes nmse_val and bic_val
  - Full Refit (x_full, optional): Once the winning $(L^*, m^*, q^*)$ is chosen by lowest bic_val, it refits the polished starts on the entire decimated series to compute the final lambda_orb and multi-start spread [TO BE EXPLAINED]

[QUESTION] What are NMSE and BIC?

- NMSE: normalized Mean Squarred Error : SSE/(T_val*Var(y_val))
- Bayesian Information Criterion BIC= N*ln(NMSE)+ p ln(Nval) with p = 1+q(m+2).
  BIC penalizes model complexity ($p$, the number of free network weights) against out-of-sample fit error. Minimizing bic_val prevents choosing bloated $(m, q)$ architectures that overfit noise and generate spurious Lyapunov exponents.

- rosenstein_trajectory_le: Non-Jacobian largest Lyapunov exponent (per decimated sample) computed from the divergence rate of nearest-neighbor trajectories on the reconstructed attractor.
  [QUESTION] Why? If this method works, I don't need to try the Jacobian method? And this method does not work, why should we use it as a validation tool?

  Rosenstein too noisy to provide an accurate value but gives a trend so it might be used to exclude largely over-estimated lyapunov exponent

- generate_iafft_surrogates: Iterative Amplitude Adjusted Fourier Transform (IAAFT) surrogates (de substitution):preserves exact power spectrum and exact amplitude distribution while destroying nonlinear phase coupling.

### Utilities

- _init_grid_worker: Worker initializer for ProcessPoolExecutor during the BIC grid search; stores x_train, x_val, and cfg in the worker-process global dictionary _G so large arrays are not re-serialized for every task
- _grid_combo_task: Parallel worker function executed for one (L, m, q) combination; unpacks the tuple and calls fit_single_model on _G["x_train"] and _G["x_val"] (with x_full=None)
- _surrogate_task: Parallel worker function for Gate 6 (IAAFT surrogate test). For surrogate index idx, it splits the surrogate series chronologically (70/30), normalizes it, offsets the RNG seed (seed + 10000 + idx), fits the winning (L*, m*, q*) model via fit_single_model, and returns (idx, nmse_val, lambda_orb) to compute empirical p-values against the real signal
- _rejected_record: output the rejected records
