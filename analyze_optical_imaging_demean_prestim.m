function [response_map, kret_demean, kernel] = analyze_optical_imaging_demean_prestim(kret_array, params)
% ANALYZE_OPTICAL_IMAGING_DEMEAN_PRESTIM 
% Demean each pixel using only pre-stimulus frames
%
% Inputs:
%   kret_array - 4D array (height x width x frames x trials)
%   params     - (optional) struct with fields:
%                .baseline_frames  - frames for baseline (default 1:5)
%                .outlier_thresh   - std threshold (default 1.5)
%                .tau_rise         - kernel rise (default 2)
%                .tau_decay        - kernel decay (default 5)
%                .stim_frame       - stimulus onset frame (default 6)
%
% Outputs:
%   response_map - 2D response map (trial averaged)
%   kret_demean  - 4D demeaned data for subsetting
%   kernel       - stimulus kernel used

if nargin < 2, params = struct(); end
if ~isfield(params, 'baseline_frames'), params.baseline_frames = 1:5; end
if ~isfield(params, 'outlier_thresh'), params.outlier_thresh = 1.5; end
if ~isfield(params, 'tau_rise'), params.tau_rise = 2; end
if ~isfield(params, 'tau_decay'), params.tau_decay = 5; end
if ~isfield(params, 'stim_frame'), params.stim_frame = 6; end

[h, w, nframes, ntrials] = size(kret_array);

%% 1. dF/F
kret_dff = zeros(size(kret_array));
for trial = 1:ntrials
    img = double(kret_array(:,:,:,trial));
    baseline = mean(img(:,:,params.baseline_frames), 3);
    kret_dff(:,:,:,trial) = (img - baseline) ./ (baseline + eps);
end

%% 2. Remove outliers
mu = nanmean(kret_dff(:));
sd = nanstd(kret_dff(:));
kret_dff(kret_dff < mu - params.outlier_thresh*sd | kret_dff > mu + params.outlier_thresh*sd) = NaN;

%% 3. Demean using pre-stim frames only
prestim_mean = nanmean(kret_dff(:,:,params.baseline_frames,:), 3);  % h x w x 1 x trials
kret_demean = kret_dff - prestim_mean;

%% 4. Build kernel
kernel = zeros(nframes, 1);
t = (0:(nframes - params.stim_frame))';
kernel(params.stim_frame:end) = (1 - exp(-t/params.tau_rise)) .* exp(-t/params.tau_decay);
kernel = kernel / norm(kernel);

%% 5. Response map
kret_avg = nanmean(kret_demean, 4);
kret_2d = reshape(kret_avg, h*w, nframes);
response_map = reshape(kret_2d * kernel, h, w);

end