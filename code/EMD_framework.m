function results = EMD_framework(folder_input, folder_output)
% EMD_FRAMEWORK Executes the full nonlinear time-series analysis pipeline
% on .mat files inside folder_input, exports a summary CSV and HxC plot to
% folder_output, and logs progress and summary metrics to the Command Window.

total_timer = tic;

%% Input & Output Directory Setup
folder_input  = char(folder_input);
folder_output = char(folder_output);

if ~isfolder(folder_input)
    error('Input folder does not exist: %s', folder_input);
end

if ~exist(folder_output, 'dir')
    mkdir(folder_output);
end

% Extract the origin folder name cleanly (ignoring any trailing slash)
clean_input_path = strip(folder_input, 'right', filesep);
[~, origin_folder_name] = fileparts(clean_input_path);
if isempty(origin_folder_name)
    origin_folder_name = clean_input_path;
end

mat_files = sort_files_natural(dir(fullfile(folder_input, '*.mat')));
num_files = numel(mat_files);
if num_files == 0
    error('No .mat files found in input folder: %s', folder_input);
end
all_filenames = string({mat_files.name}');

fprintf('\n====================================================================\n');
fprintf('  EMD NONLINEAR ANALYSIS FRAMEWORK\n');
fprintf('  Origin Folder : %s\n', origin_folder_name);
fprintf('  Input Path    : %s\n', folder_input);
fprintf('  Output Path   : %s\n', folder_output);
fprintf('  Files Found   : %d .mat file(s)\n', num_files);
fprintf('====================================================================\n\n');

%% Step 1: Randomness Runs Test (test_rd.m)
step_timer = tic;
alpha_runtest = 0.05;
fprintf('[Step 1/6] Running Randomness Runs Test (alpha = %.2f)...\n', alpha_runtest);
runtest_results = test_rd(folder_input, 'Alpha', alpha_runtest);
fprintf('[Step 1/6] Completed in %.2f s.\n\n', toc(step_timer));

%% Step 2: Determinism RQA Test (deter_test_batch.m)
step_timer = tic;
m_detertest       = 6;
tau_detertest     = 1;
epsilon_detertest = 0.01;
fprintf('[Step 2/6] Running Determinism RQA Test (m = %d, tau = %d, eps = %.4f)...\n', ...
    m_detertest, tau_detertest, epsilon_detertest);
detertest_results = deter_test_batch(folder_input, m_detertest, tau_detertest, epsilon_detertest);
fprintf('[Step 2/6] Completed in %.2f s.\n\n', toc(step_timer));

%% Step 3: Correlation Dimension (cor_dim_batch_v2.m)
step_timer = tic;
m_max_correlation_dim = 8;
tau_correlation_dim   = 1;
fprintf('[Step 3/6] Computing Correlation Dimension (m_max = %d, tau = %d)...\n', ...
    m_max_correlation_dim, tau_correlation_dim);
correlation_dimension_results = cor_dim_batch_v2(folder_input, m_max_correlation_dim, tau_correlation_dim);
set(0, 'DefaultFigureVisible', 'off'); % Ensure figure visibility is active for HxC plot
fprintf('[Step 3/6] Completed in %.2f s.\n\n', toc(step_timer));

%% Step 4: Complexity-Entropy Plane Visualization (plot_multiple_HXC_cached.m)
step_timer = tic;
m_HXC   = 6;
tau_HXC = 1;
fprintf('[Step 4/6] Computing Complexity-Entropy Plane (m = %d, tau = %d)...\n', m_HXC, tau_HXC);
[HXC_results, hxc_fig] = plot_multiple_HXC_cached(m_HXC, tau_HXC, folder_input);

hxc_plot_path = fullfile(folder_output, sprintf('%s_HxC_plane.png', origin_folder_name));
saveas(hxc_fig, hxc_plot_path);
fprintf('[Step 4/6] HxC plot saved to: %s (%.2f s).\n\n', hxc_plot_path, toc(step_timer));

%% Step 5: Largest Lyapunov Exponent via FNN + Rosenstein (LP_FNN.m)
step_timer = tic;
MaxLag_FNN = 5;
MaxDim_FNN = 6;
fprintf('[Step 5/6] Estimating LLE via FNN (MaxLag = %d, MaxDim = %d)...\n', MaxLag_FNN, MaxDim_FNN);
LP_FNN_results = LP_FNN(folder_input, 'MaxLag', MaxLag_FNN, 'MaxDim', MaxDim_FNN, 'Plot', false);
fprintf('[Step 5/6] Completed in %.2f s.\n\n', toc(step_timer));

%% Step 6: Raw Lyapunov Exponent (lyapunov_exponent.m)
step_timer = tic;
sample_freq = 1;
fprintf('[Step 6/6] Computing Raw Lyapunov Exponent (fs = %d Hz)...\n', sample_freq);
raw_LP_vals = nan(num_files, 1);

for k = 1:num_files
    fname = all_filenames(k);
    fpath = fullfile(folder_input, fname);
    try
        raw_LP_vals(k) = lyapunov_exponent(fpath, sample_freq);
        fprintf('  [%d/%d] %-20s -> raw_LP = %.4f\n', k, num_files, fname, raw_LP_vals(k));
    catch ME
        warning('raw_LP failed for %s: %s', fname, ME.message);
        fprintf('  [%d/%d] %-20s -> FAILED (%s)\n', k, num_files, fname, ME.message);
    end
end
fprintf('[Step 6/6] Completed in %.2f s.\n\n', toc(step_timer));

%% Align All Results by Filename & Build Summary Table
run_H      = nan(num_files, 1);
run_P      = nan(num_files, 1);
run_N      = nan(num_files, 1);
det_val    = nan(num_files, 1);
det_class  = strings(num_files, 1);
cdim_class = strings(num_files, 1);
hxc_H      = nan(num_files, 1);
hxc_C      = nan(num_files, 1);
lle_fnn    = nan(num_files, 1);

rt_names   = string(runtest_results.Filename);
dt_names   = string(detertest_results.FileName);
cd_names   = string(correlation_dimension_results.FileName);
hxc_names  = string(HXC_results.FileName);
fnn_names  = string(LP_FNN_results.FileName);

for k = 1:num_files
    fn = all_filenames(k);

    idx = find(rt_names == fn, 1);
    if ~isempty(idx)
        run_H(k) = runtest_results.H_Decision(idx);
        run_P(k) = runtest_results.P_Value(idx);
        run_N(k) = runtest_results.RunsCount(idx);
    end

    idx = find(dt_names == fn, 1);
    if ~isempty(idx)
        det_val(k)   = detertest_results.DET_Percent(idx);
        det_class(k) = string(detertest_results.Classification{idx});
    end

    idx = find(cd_names == fn, 1);
    if ~isempty(idx)
        cdim_class(k) = string(correlation_dimension_results.Classification{idx});
    end

    idx = find(hxc_names == fn, 1);
    if ~isempty(idx)
        hxc_H(k) = HXC_results.H(idx);
        hxc_C(k) = HXC_results.C(idx);
    end

    idx = find(fnn_names == fn, 1);
    if ~isempty(idx)
        lle_fnn(k) = LP_FNN_results.Lambda(idx);
    end
end

% Format tuple columns matching the requested CSV specification
runstest_tuple = strings(num_files, 1);
detertest_tuple = strings(num_files, 1);
hxc_tuple = strings(num_files, 1);

for k = 1:num_files
    if isnan(run_H(k))
        runstest_tuple(k) = "N/A";
    else
        runstest_tuple(k) = sprintf("(%d, %.4f, %d)", run_H(k), run_P(k), run_N(k));
    end

    if isnan(det_val(k))
        detertest_tuple(k) = sprintf("(NaN, %s)", det_class(k));
    else
        detertest_tuple(k) = sprintf("(%.2f%%, %s)", det_val(k), det_class(k));
    end

    hxc_tuple(k) = sprintf("(%.4f, %.4f)", hxc_H(k), hxc_C(k));
end

origin_col = repmat(string(origin_folder_name), num_files, 1);

% Structured MATLAB table returned by the function
results = table( ...
    origin_col, ...
    all_filenames, ...
    run_H, run_P, run_N, ...
    det_val, det_class, ...
    cdim_class, ...
    hxc_H, hxc_C, ...
    lle_fnn, ...
    raw_LP_vals, ...
    'VariableNames', { ...
    'Origin_Folder', ...
    'Signal', ...
    'Runstest_H', 'Runstest_P', 'Runstest_N_Runs', ...
    'Detertest_DET', 'Detertest_Classification', ...
    'Correlation_Dim_Classification', ...
    'HXC_H', 'HXC_C', ...
    'LLE_FNN', ...
    'Raw_LP'});

%% Export Formatted Summary CSV to folder_output
csv_path = fullfile(folder_output, sprintf('%s_EMD_summary.csv', origin_folder_name));
fid = fopen(csv_path, 'w');
if fid == -1
    error('Unable to open CSV file for writing: %s', csv_path);
end

% Line 1: Origin folder name
fprintf(fid, 'Origin Folder,%s\n', origin_folder_name);

% Line 2: Parameter-annotated headers matching requested layout
fprintf(fid, ['Signal,' ...
    'runstest (H; P; N_runs) [alpha = %.2f],' ...
    'detertest (DET; classification) [m = %d; tau = %d; epsilon = %.4f],' ...
    'cor_dim classification [m_max = %d; tau = %d],' ...
    '(H; C) [m = %d; tau = %d],' ...
    'LLE_FNN [MaxLag = %d; MaxDim = %d],' ...
    'raw_LP\n'], ...
    alpha_runtest, ...
    m_detertest, tau_detertest, epsilon_detertest, ...
    m_max_correlation_dim, tau_correlation_dim, ...
    m_HXC, tau_HXC, ...
    MaxLag_FNN, MaxDim_FNN);

% Data rows
for k = 1:num_files
    fprintf(fid, '%s,"%s","%s","%s","%s",%.6f,%.6f\n', ...
        all_filenames(k), ...
        runstest_tuple(k), ...
        detertest_tuple(k), ...
        cdim_class(k), ...
        hxc_tuple(k), ...
        lle_fnn(k), ...
        raw_LP_vals(k));
end
fclose(fid);

%% Final Summary Terminal Log
total_elapsed = toc(total_timer);
fprintf('====================================================================\n');
fprintf('  COMPUTATION SUMMARY — %s\n', origin_folder_name);
fprintf('====================================================================\n');
fprintf('  Total Signals Processed : %d\n', num_files);
fprintf('  Total Execution Time    : %.2f s\n', total_elapsed);
fprintf('  Summary CSV Saved       : %s\n', csv_path);
fprintf('  HxC Plane Plot Saved    : %s\n', hxc_plot_path);
fprintf('--------------------------------------------------------------------\n');
disp(results);
fprintf('====================================================================\n\n');
end

%% Helper function: reorder the IMFs
function files = sort_files_natural(files)
% Sorts a dir() struct array in natural numerical order (e.g., IMF_1, IMF_2, ..., IMF_10)
names = {files.name};
padded = regexprep(names, '(\d+)', '${sprintf(''%010d'', str2double($1))}');
[~, order] = sort(padded);
files = files(order);
end