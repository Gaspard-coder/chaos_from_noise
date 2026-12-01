# Explanations of how the numpy implementation work

## Functions

### Parallel computation

- available_cpus: check the number of avaible cpus

### Utilities

- load_series(path,key,column): Load a 1-D float64 time series from .mat (v5/v7 or v7.3 HDF5), .npy, or text.
- inter_dt_decimate: manage decimation and sampling rate of the input

### Computation

- n_params(q,m): check the number of parameters in a 1-hidden-layer network with m inputs and q hiddent units
- _problem(L,m,q,x) : Build delay-embedding matrices (X, y) for map `X_t` > `X_{t+L}`.

### Neural network

- _unpack(th,q,m): Initiate computation matrix?
- _activate(Z,fn): choose of the activation function (tanh,logistic,sigmoid)
- _eval_res_and_jac(prob,th,fn): Compute residual r = y_hat - y and analytic parameter Jacobian J_th.
- _eval_sse(prob,th,fn):
