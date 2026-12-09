function results = test_rd(folder, varargin)
% TEST_RD Runs the runstest function on time series data in files starting with 'IMF'.

file_pattern = fullfile(folder, 'IMF*.mat');
file_list = dir(file_pattern);
num_files = length(file_list);

if num_files == 0
    error('No .mat files starting with "IMF" were found in: %s', folder);
end

% Separate optional positional v (or 'UD') from Name-Value arguments
has_v = false;
v_arg = [];
nv_start = 1;

if ~isempty(varargin)
    first_arg = varargin{1};
    if isnumeric(first_arg) || (ischar(first_arg) && strcmpi(first_arg, 'UD')) || ...
            (isstring(first_arg) && isscalar(first_arg) && strcmpi(first_arg, "UD"))
        has_v = true;
        v_arg = first_arg;
        nv_start = 2;
    end
end

nv_args = varargin(nv_start:end);
if ~isempty(nv_args)
    [nv_args{:}] = convertStringsToChars(nv_args{:});
end

file_names = cell(num_files, 1);
h_vals     = zeros(num_files, 1);
p_vals     = zeros(num_files, 1);
n_runs     = zeros(num_files, 1);

fprintf('Running randomness test on %d files in "%s"...\n\n', num_files, folder);

for k = 1:num_files
    filename = file_list(k).name;
    file_names{k} = filename;
    file_path = fullfile(folder, filename);

    loaded_struct = load(file_path);
    data_cells = struct2cell(loaded_struct);

    if isempty(data_cells)
        warning('File %s is empty. Skipping.', filename);
        continue;
    end

    time_series = data_cells{1}(:);

    if has_v
        [h, p, stats] = runstest(time_series, v_arg, nv_args{:});
    else
        [h, p, stats] = runstest(time_series, median(time_series), nv_args{:});
    end

    h_vals(k) = h;
    p_vals(k) = p;
    n_runs(k) = stats.nruns;

    if h == 1
        decision = 'REJECT Null (Non-Random)';
    else
        decision = 'FAIL TO REJECT Null (Random)';
    end

    fprintf('File: %-15s | h: %d | p-value: %.4f | Runs: %d | Decision: %s\n', ...
        filename, h, p, stats.nruns, decision);
end

results = table(file_names, h_vals, p_vals, n_runs, ...
    'VariableNames', {'Filename', 'H_Decision', 'P_Value', 'RunsCount'});
end