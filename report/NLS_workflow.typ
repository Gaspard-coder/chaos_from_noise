#import "@preview/cetz:0.4.2" as cetz

#set page(
  width: 17in,
  height: 11in,
  margin: (x: 0.42in, y: 0.35in),
  fill: white,
)
#set text(font: "New Computer Modern", size: 11pt, fill: rgb("#233247"))
#set par(leading: 0.58em)

#let ink = rgb("#20344F")
#let muted = rgb("#61748B")
#let blue = rgb("#EAF2FC")
#let teal = rgb("#E7F5F2")
#let yellow = rgb("#FFF5D9")
#let red = rgb("#FCEBE9")
#let green = rgb("#EAF5E8")
#let grey = rgb("#F0F2F5")
#let blue-line = rgb("#35618E")
#let teal-line = rgb("#287B70")
#let red-line = rgb("#A64B43")

#let page-heading(kicker, title, subtitle) = [
  #text(size: 8pt, weight: "bold", fill: blue-line)[#kicker]
  #v(2pt)
  #text(size: 19pt, weight: "bold", fill: ink)[#title]
  #v(2pt)
  #text(size: 8.5pt, fill: muted)[#subtitle]
  #v(7pt)
]

// -----------------------------------------------------------------------------
// PAGE 1 — INPUT, PRE-PROCESSING, AND GRID CONSTRUCTION
// -----------------------------------------------------------------------------
#page-heading("NLS.PY WORKFLOW  •  01 / 04", "Input and construction of the search problem", "The script accepts one time series or a folder of MATLAB files, then creates the common per-series estimation problem.")

#cetz.canvas({
  import cetz.draw: *

  let node(name, x, y, w, h, heading, detail, fill-col: blue, border-col: blue-line) = {
    rect((x, y), (x + w, y + h), radius: 0.16, fill: fill-col,
      stroke: (paint: border-col, thickness: 0.9pt), name: name)
    content((x + w / 2, y + h / 2),
      box(width: w * 1cm, height: h * 1cm, inset: 4pt)[
        #align(center + horizon)[
          #text(size: 8pt, weight: "bold", fill: border-col)[#heading]
          #v(2pt)
          #text(size: 6.5pt, fill: ink)[#detail]
        ]
      ]
    )
  }
  let arrow(a, b) = line(a, b, mark: (end: ">"), stroke: (paint: muted, thickness: 0.85pt))

  node("cli", 11.3, 16.0, 8.2, 1.35,
    [CLI arguments],
    [--input, file/folder options, time-step settings, grid ranges, optimizer and screening thresholds.])

  node("exists", 12.0, 13.65, 6.8, 1.25,
    [Does the input path exist?],
    [File or directory?], fill-col: yellow, border-col: rgb("#98752B"))
  node("missing", 23.8, 13.65, 6.4, 1.25,
    [No: stop with an error],
    [Input path does not exist.], fill-col: red, border-col: red-line)

  node("single", 0.8, 10.35, 13.6, 2.0,
    [Single-file mode],
    [Load one .mat, .npy, .csv, .txt or .dat series. For MATLAB files, select the variable with --key; for 2-D data, select --column. Invalid shape or NaN/Inf values cause an error.])
  node("batch", 17.6, 10.35, 13.8, 2.0,
    [Batch-folder mode],
    [Collect matching .mat files (--pattern, default \*.mat; optionally --recursive). No matches: stop. With --resume, skip files whose per-file JSON already exists. Each remaining file enters the same per-series pipeline.], fill-col: teal, border-col: teal-line)

  node("perfile", 8.6, 7.25, 14.8, 1.85,
    [Process one time series],
    [Read and validate the 1-D series. Determine dt and decimation d: defaults are 1 and 1; --auto-dt may infer them from the filename; explicit --dt / --decimate override inferred values.], fill-col: teal, border-col: teal-line)

  node("prepare", 8.6, 4.35, 14.8, 1.95,
    [Decimate, split, and standardise],
    [x = x_raw[::d]; T = length(x); n_split = round(train_frac × T), 70/30 by default. Compute mean and standard deviation on TRAINING samples only, then standardise the full series. Constant / invalid standard deviation causes an error. Effective interval: tau = dt × d.], fill-col: blue, border-col: blue-line)

  node("grid", 6.3, 1.05, 18.5, 2.25,
    [Build the delay-embedding problem and the (L, m, q) grid],
    [For each configuration, construct X from delayed samples (newest lag first) and target y = x at t + mL. Use --lags / --ms / --qs or the --max-l / --max-m / --max-q ranges. Keep only configurations with n_train > p + 1 and at least 20 validation targets, where p = 1 + q(m + 2).], fill-col: blue, border-col: blue-line)

  node("nogrid", 25.5, 1.05, 6.0, 2.25,
    [No admissible grid],
    [Stop with an error: the series is too short for the requested (L, m, q) candidates.], fill-col: red, border-col: red-line)

  arrow("cli.south", "exists.north")
  arrow("exists.east", "missing.west")
  content((21.6, 14.25), text(size: 6.5pt, fill: red-line)[no])
  line("exists.south", (15.4, 12.75), (7.5, 12.75), "single.north",
    mark: (end: ">"), stroke: (paint: muted, thickness: 0.85pt))
  line("exists.south", (17.8, 12.75), (24.3, 12.75), "batch.north",
    mark: (end: ">"), stroke: (paint: muted, thickness: 0.85pt))
  content((7.0, 12.95), text(size: 6.5pt, fill: teal-line)[file])
  content((24.4, 12.95), text(size: 6.5pt, fill: teal-line)[folder])
  line("single.south", (7.5, 9.65), (13.8, 9.65), "perfile.north",
    mark: (end: ">"), stroke: (paint: muted, thickness: 0.85pt))
  line("batch.south", (24.4, 9.65), (18.2, 9.65), "perfile.north",
    mark: (end: ">"), stroke: (paint: muted, thickness: 0.85pt))
  arrow("perfile.south", "prepare.north")
  arrow("prepare.south", "grid.north")
  arrow("grid.east", "nogrid.west")
  content((25.0, 2.55), text(size: 6.5pt, fill: red-line)[if grid is empty])
})

#align(center)[#text(size: 7pt, fill: muted)[A valid grid continues to Page 2. Batch mode repeats Pages 1–4 for each selected file.]]

#pagebreak()

// -----------------------------------------------------------------------------
// PAGE 2 — RANDOM FEATURES, RESTART SCREENING, AND LM POLISHING
// -----------------------------------------------------------------------------
#page-heading("NLS.PY WORKFLOW  •  02 / 04", "Random initialisation and Levenberg–Marquardt fitting", "Each (L, m, q) configuration receives independent reproducible starts. The --search option controls how starts are screened before the polishing pass.")

#cetz.canvas({
  import cetz.draw: *

  let node(name, x, y, w, h, heading, detail, fill-col: blue, border-col: blue-line) = {
    rect((x, y), (x + w, y + h), radius: 0.16, fill: fill-col,
      stroke: (paint: border-col, thickness: 0.9pt), name: name)
    content((x + w / 2, y + h / 2),
      box(width: w * 1cm, height: h * 1cm, inset: 4pt)[
        #align(center + horizon)[
          #text(size: 8pt, weight: "bold", fill: border-col)[#heading]
          #v(2pt)
          #text(size: 6.5pt, fill: ink)[#detail]
        ]
      ]
    )
  }
  let arrow(a, b) = line(a, b, mark: (end: ">"), stroke: (paint: muted, thickness: 0.85pt))

  node("config", 11.2, 16.0, 8.8, 1.3,
    [For each admissible (L, m, q)],
    [p = 1 + q(m + 2) parameters. Fit only on the chronological TRAINING rows.])

  node("init", 8.0, 12.9, 15.2, 2.25,
    [One independent random start: \_rf_init],
    [SeedSequence([seed, L, m, q, start]) makes the start reproducible and worker-order independent. Draw rf-cand hidden layers: random unit-sphere directions; gains log-uniform in [0.3, 3]; biases place activation transitions near random TRAINING states. Solve (alpha_0, A) by ridge least squares for each candidate; keep the candidate with the smallest training SSE as theta_0.])

  node("screen", 0.7, 9.15, 14.0, 2.25,
    [--search screen  (default)],
    [For every start: run a SHORT LM fit using --screen-nfev / --screen-tol. Discard non-finite results. Within each (L, m, q), rank starts by the resulting training SSE and retain the top --topk starts.], fill-col: blue, border-col: blue-line)

  node("full", 17.3, 9.15, 14.0, 2.25,
    [--search full],
    [First pass: run LONG LM on every start (topk = starts). All starts are retained for the next stage. This is the exhaustive / slower branch.], fill-col: yellow, border-col: rgb("#98752B"))

  node("polish", 8.0, 5.55, 15.2, 2.0,
    [Polishing pass: long-budget LM],
    [Run LM again from each retained theta_0, with --polish-nfev / --polish-tol. LM uses the analytic parameter Jacobian J = dr/dtheta and accepts a trial step only when training S(theta) decreases. Non-finite / failed tasks can be skipped.], fill-col: teal, border-col: teal-line)

  node("group", 8.0, 2.25, 15.2, 1.85,
    [Collect polished restarts by configuration],
    [For each (L, m, q), keep the polished restart with the lowest S_train as its representative (NOT the lowest validation error). Also record the range of lambda_phy over the polished restarts as restart spread. If no finite polished restart exists, omit that configuration.], fill-col: blue, border-col: blue-line)

  node("fullnote", 25.0, 5.6, 6.2, 1.9,
    [Implementation detail],
    [In this code, --search full sets the first LM budget to the long budget AND still sends every start through the polishing pass. Thus each full-search start receives two long LM passes.], fill-col: yellow, border-col: rgb("#98752B"))

  arrow("config.south", "init.north")
  line("init.south", (15.5, 12.2), (7.7, 12.2), "screen.north",
    mark: (end: ">"), stroke: (paint: muted, thickness: 0.85pt))
  line("init.south", (16.0, 12.2), (24.3, 12.2), "full.north",
    mark: (end: ">"), stroke: (paint: muted, thickness: 0.85pt))
  line("screen.south", (7.7, 8.65), (13.1, 8.65), "polish.north",
    mark: (end: ">"), stroke: (paint: muted, thickness: 0.85pt))
  line("full.south", (24.3, 8.65), (18.1, 8.65), "polish.north",
    mark: (end: ">"), stroke: (paint: muted, thickness: 0.85pt))
  content((7.0, 8.8), text(size: 6pt, fill: blue-line)[top-k starts])
  content((24.5, 8.8), text(size: 6pt, fill: rgb("#98752B"))[all starts])
  line("polish.east", "fullnote.west", stroke: (paint: rgb("#98752B"), thickness: 0.8pt))
  arrow("polish.south", "group.north")
})

#align(center)[#text(size: 7pt, fill: muted)[A configuration-level representative and restart spread continue to Page 3.]]

#pagebreak()

// -----------------------------------------------------------------------------
// PAGE 3 — METRICS AND SUCCESSIVE CONFIGURATION SCREENINGS
// -----------------------------------------------------------------------------
#page-heading("NLS.PY WORKFLOW  •  03 / 04", "Evaluate each fitted mapping and screen the grid", "The representative restart is evaluated using predictive fit, local derivative consistency, and its Lyapunov exponent; configurations then pass through successive filters.")

#cetz.canvas({
  import cetz.draw: *

  let node(name, x, y, w, h, heading, detail, fill-col: blue, border-col: blue-line) = {
    rect((x, y), (x + w, y + h), radius: 0.16, fill: fill-col,
      stroke: (paint: border-col, thickness: 0.9pt), name: name)
    content((x + w / 2, y + h / 2),
      box(width: w * 1cm, height: h * 1cm, inset: 4pt)[
        #align(center + horizon)[
          #text(size: 8pt, weight: "bold", fill: border-col)[#heading]
          #v(2pt)
          #text(size: 6.35pt, fill: ink)[#detail]
        ]
      ]
    )
  }
  let arrow(a, b) = line(a, b, mark: (end: ">"), stroke: (paint: muted, thickness: 0.85pt))

  node("polished", 11.2, 16.0, 8.8, 1.2,
    [Each long-LM polished restart],
    [Evaluate all reported metrics from the fitted theta.])

  node("fitmetric", 0.4, 12.55, 9.7, 2.3,
    [Predictive fit: NMSE and BIC],
    [Compute NMSE_train and NMSE_val on the chronological split. Compute validation BIC = N_val ln(NMSE_val) + p ln(N_val), p = q(m + 2) + 1. Lower BIC is better.], fill-col: blue, border-col: blue-line)

  node("dlcmetric", 11.15, 12.55, 9.7, 2.3,
    [Local Derivative Consistency (DLC)],
    [On validation states, compare observed secant slopes with network directional derivatives. Use non-adjacent neighbours (Theiler window defaults to mL), several radii, and take the minimum valid relative RMS mismatch across scales.], fill-col: teal, border-col: teal-line)

  node("lammetric", 21.9, 12.55, 9.7, 2.3,
    [Largest Lyapunov exponent],
    [Differentiate the network w.r.t. its inputs; build companion Jacobians; chain along the true L-step orbit with QR re-orthogonalisation; average over all L interleaved sub-orbits. Convert to per-time-unit lambda_phy = mean(lambda_step) / (L × tau). Uses the FULL embedded orbit.], fill-col: green, border-col: teal-line)

  node("representative", 8.3, 9.35, 15.4, 1.8,
    [One representative row per (L, m, q)],
    [Choose the polished restart with the lowest S_train; validation metrics do not choose between restarts. Record spread = max(lambda_phy) - min(lambda_phy) across polished restarts. Configurations without finite polished training SSE are omitted.], fill-col: blue, border-col: blue-line)

  node("nmse", 0.1, 5.65, 7.45, 2.35,
    [Screen 1a: finite + NMSE],
    [First require finite NMSE_val, BIC and lambda_phy (otherwise status = nofit). Keep if NMSE_val <= nmse-rel × min(NMSE_val) over valid configurations. Otherwise status = nmse.], fill-col: yellow, border-col: rgb("#98752B"))

  node("bic", 8.15, 5.65, 7.45, 2.35,
    [Screen 1b: optional BIC filter],
    [If active, keep if BIC <= best BIC among NMSE survivors + bic-delta; otherwise status = bic. Default bic-delta = infinity, so BIC does not filter. --no-bic-screen disables filtering, not calculation.], fill-col: yellow, border-col: rgb("#98752B"))

  node("dlc", 16.2, 5.65, 7.0, 2.35,
    [Screen 2: DLC],
    [Keep if DLC is finite and <= dlc-max. If too few neighbour pairs exist at every scale, DLC is NaN and the configuration is rejected (status = dlc).], fill-col: teal, border-col: teal-line)

  node("stability", 23.8, 5.65, 7.8, 2.35,
    [Stability across grid neighbours],
    [Compare lambda_phy with surviving neighbours in (L, m, q). Require median relative deviation <= stab-tol and enough surviving neighbours. If the configuration has no neighbours in the grid at all, it is accepted as untestable; otherwise failure gives status = unstable.], fill-col: green, border-col: teal-line)

  node("reject1", 0.25, 2.65, 7.15, 1.3,
    [Rejected: nofit / nmse],
    [Non-finite metrics or validation NMSE too high.], fill-col: red, border-col: red-line)
  node("reject2", 8.3, 2.65, 7.15, 1.3,
    [Rejected: bic],
    [Only when the optional BIC filter is active and the gap is exceeded.], fill-col: red, border-col: red-line)
  node("reject3", 16.25, 2.65, 6.9, 1.3,
    [Rejected: dlc],
    [Derivative mismatch exceeds the threshold or cannot be computed.], fill-col: red, border-col: red-line)
  node("reject4", 23.85, 2.65, 7.7, 1.3,
    [Rejected: unstable],
    [Lyapunov estimate changes too much across surviving neighbours.], fill-col: red, border-col: red-line)

  node("next", 10.8, 0.55, 10.5, 1.2,
    [Stable set and last non-empty screening stages],
    [Continue to final choice or fallback on Page 4.], fill-col: green, border-col: teal-line)

  line("polished.south", (15.6, 15.0), (5.2, 15.0), "fitmetric.north", mark: (end: ">"), stroke: (paint: muted, thickness: 0.8pt))
  line("polished.south", "dlcmetric.north", mark: (end: ">"), stroke: (paint: muted, thickness: 0.8pt))
  line("polished.south", (15.6, 15.0), (26.7, 15.0), "lammetric.north", mark: (end: ">"), stroke: (paint: muted, thickness: 0.8pt))
  line("fitmetric.south", (5.2, 11.8), (12.1, 11.8), "representative.north", mark: (end: ">"), stroke: (paint: muted, thickness: 0.8pt))
  line("dlcmetric.south", "representative.north", mark: (end: ">"), stroke: (paint: muted, thickness: 0.8pt))
  line("lammetric.south", (26.7, 11.8), (19.9, 11.8), "representative.north", mark: (end: ">"), stroke: (paint: muted, thickness: 0.8pt))
  arrow("representative.south", "nmse.north")
  arrow("nmse.east", "bic.west")
  arrow("bic.east", "dlc.west")
  arrow("dlc.east", "stability.west")

  arrow("nmse.south", "reject1.north")
  arrow("bic.south", "reject2.north")
  arrow("dlc.south", "reject3.north")
  arrow("stability.south", "reject4.north")

  line("stability.east", (32.2, 6.8), (32.2, 1.15), "next.east", mark: (end: ">"), stroke: (paint: teal-line, thickness: 0.9pt))
  content((31.9, 4.3), text(size: 6pt, fill: teal-line)[pass])
})

#align(center)[#text(size: 7pt, fill: muted)[The stability test uses the survivors after NMSE, optional BIC, and DLC screening. Fallback logic is shown on Page 4.]]

#pagebreak()

// -----------------------------------------------------------------------------
// PAGE 4 — FINAL CHOICE, FALLBACK, AND OUTPUT MODES
// -----------------------------------------------------------------------------
#page-heading("NLS.PY WORKFLOW  •  04 / 04", "Final selection, fallback, and outputs", "A stable configuration is preferred. If none survives, the script can optionally return a less strictly screened candidate and explicitly flag the fallback.")

#cetz.canvas({
  import cetz.draw: *

  let node(name, x, y, w, h, heading, detail, fill-col: blue, border-col: blue-line) = {
    rect((x, y), (x + w, y + h), radius: 0.16, fill: fill-col,
      stroke: (paint: border-col, thickness: 0.9pt), name: name)
    content((x + w / 2, y + h / 2),
      box(width: w * 1cm, height: h * 1cm, inset: 4pt)[
        #align(center + horizon)[
          #text(size: 8pt, weight: "bold", fill: border-col)[#heading]
          #v(2pt)
          #text(size: 6.5pt, fill: ink)[#detail]
        ]
      ]
    )
  }
  let arrow(a, b) = line(a, b, mark: (end: ">"), stroke: (paint: muted, thickness: 0.85pt))

  node("stableq", 11.7, 16.0, 8.5, 1.3,
    [Any stable configurations?],
    [Input from the final stability screen.], fill-col: yellow, border-col: rgb("#98752B"))

  node("stableyes", 0.7, 12.6, 14.0, 2.25,
    [YES: choose among stable configurations],
    [--final-choice=simplest (default): choose the fewest parameters p = q(m + 2) + 1; ties: smaller m, then q, then L, then lower BIC. --final-choice=bic: choose the lowest validation BIC.], fill-col: green, border-col: teal-line)

  node("fallback", 17.0, 12.6, 14.3, 2.25,
    [NO: fallback branch],
    [If --no-fallback is set, return no selected estimate. Otherwise choose the lowest-BIC candidate from the last non-empty stage, in order: after DLC (failed stability), after BIC (failed DLC), after NMSE (failed BIC), then finite-metric candidates (failed NMSE). Mark the result with a fallback flag.], fill-col: yellow, border-col: rgb("#98752B"))

  node("selected", 1.5, 8.9, 12.5, 1.7,
    [Selected result],
    [Return selected L, m, q, lambda_phy per physical time unit, diagnostics, screening status, and fallback flag if applicable.], fill-col: green, border-col: teal-line)

  node("none", 18.0, 8.9, 11.5, 1.7,
    [No valid estimate],
    [This occurs when fallback is disabled or no candidate survives even the finite-metric stage. Single-file mode reports that no finite Lyapunov estimate was produced.], fill-col: red, border-col: red-line)

  node("dispatch", 9.2, 5.75, 13.0, 1.55,
    [Return to caller: single-file or batch mode],
    [The input path determines the output branch. Batch mode handles each file separately.], fill-col: blue, border-col: blue-line)

  node("singleout", 0.6, 2.0, 14.2, 2.45,
    [Single input file],
    [Print the per-configuration table (sorted by validation BIC) and the selected estimate, or a no-estimate message. If --out is given, save the full per-file result as JSON.], fill-col: blue, border-col: blue-line)

  node("batchout", 17.0, 2.0, 14.4, 2.45,
    [Input folder / batch],
    [Continue through all matching files; a file-level exception is logged and recorded without aborting the batch. With --out as a directory: write per-file JSON plus batch_summary.json and batch_summary.csv. With --out ending in .json: write one aggregate batch JSON.], fill-col: teal, border-col: teal-line)

  arrow("stableq.south", "stableyes.north")
  line("stableq.south", (20.0, 14.9), (24.0, 14.9), "fallback.north",
    mark: (end: ">"), stroke: (paint: muted, thickness: 0.85pt))
  content((8.3, 15.0), text(size: 6.5pt, fill: teal-line)[yes])
  content((23.7, 15.0), text(size: 6.5pt, fill: rgb("#98752B"))[no])

  line("stableyes.south", (7.6, 11.5), (7.6, 10.6), "selected.north",
    mark: (end: ">"), stroke: (paint: teal-line, thickness: 0.9pt))
  line("fallback.south", (24.2, 11.5), (24.2, 10.6), "none.north",
    mark: (end: ">"), stroke: (paint: muted, thickness: 0.85pt))
  // Fallback can also produce a selected result when a pre-stability stage is non-empty.
  line("fallback.south", (24.2, 11.4), (7.75, 11.4), "selected.north",
    mark: (end: ">"), stroke: (paint: teal-line, thickness: 0.8pt))
  content((16.0, 11.65), text(size: 6pt, fill: teal-line)[candidate exists])
  content((25.5, 10.85), text(size: 6pt, fill: red-line)[otherwise])

  line("selected.south", (7.7, 8.2), (15.7, 8.2), "dispatch.north",
    mark: (end: ">"), stroke: (paint: muted, thickness: 0.85pt))
  line("none.south", (23.7, 8.2), (18.0, 8.2), "dispatch.north",
    mark: (end: ">"), stroke: (paint: muted, thickness: 0.85pt))
  line("dispatch.south", (15.7, 5.35), (7.7, 5.35), "singleout.north",
    mark: (end: ">"), stroke: (paint: muted, thickness: 0.85pt))
  line("dispatch.south", (16.2, 5.35), (24.0, 5.35), "batchout.north",
    mark: (end: ">"), stroke: (paint: muted, thickness: 0.85pt))
  content((7.1, 5.55), text(size: 6pt, fill: blue-line)[file input])
  content((24.4, 5.55), text(size: 6pt, fill: teal-line)[folder input])
})

#v(3pt)
#align(center)[#text(size: 7pt, fill: muted)[Key distinction: restart selection within a configuration uses polished training SSE; configuration screening uses validation NMSE/BIC, DLC, and Lyapunov stability.]]
