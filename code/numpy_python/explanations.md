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
