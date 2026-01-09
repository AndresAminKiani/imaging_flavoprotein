function [response_map, kret_demean, kernel] = analyze_optical_imaging_demean(kret_array, params)
% Same as noreg but demean each pixel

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

%% 3. Demean each pixel (instead of global regression)
kret_demean = kret_dff - nanmean(kret_dff, 3);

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