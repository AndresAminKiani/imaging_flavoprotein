%% 1. Load Data
data_path = '/home/range4-raid1/andres/matlab/OpticalImagingProject/VersionControlled/Kret_temp/checkpoint_step19.mat';
load(data_path, 'imgs_Toff2');

%% 2. Inspect Data Structure
kret = imgs_Toff2;
for col = 1:size(imgs_Toff2, 2)
    fprintf('Column %d: ', col);
    disp(size(kret{1, col}));
end

%% 3. Frame Count Distribution
num_trials = size(kret, 1);
num_frames = zeros(num_trials, 1);
for i = 1:num_trials
    sz = size(kret{i, 1});
    num_frames(i) = sz(3);
end

histogram(num_frames);
xlabel('Number of Frames');
ylabel('Count');
title('Distribution of Frame Counts Across Trials');

clearvars -except kret

%% 4. Filter Trials and Build Array
min_frames = 20;
num_trials = size(kret, 1);

% Find valid trials (>= 20 frames)
valid_trials = [];
for i = 1:num_trials
    sz = size(kret{i, 1});
    if sz(3) >= min_frames
        valid_trials = [valid_trials; i];
    end
end

% Build 4D array and extract stim indices
num_valid = length(valid_trials);
kret_array = zeros(316, 316, min_frames, num_valid, 'uint16');
kret_stim_indices = zeros(num_valid, 1);

for i = 1:num_valid
    trial = valid_trials(i);
    kret_array(:,:,:,i) = kret{trial, 1}(:,:,1:min_frames);
    kret_stim_indices(i) = kret{trial, 5};  % adjust column if needed
end

fprintf('Kept %d of %d trials\n', num_valid, num_trials);

clearvars -except kret kret_array kret_stim_indices

% Kept 1078 of 1114 trials when frames >= 20

%% 5. Average Time Course (Original vs Regressed)
%% 1. dF/F
kret_dff = zeros(size(kret_array));
for trial = 1:size(kret_array, 4)
    img = double(kret_array(:,:,:,trial));
    baseline = mean(img(:,:,1:5), 3);
    kret_dff(:,:,:,trial) = (img - baseline) ./ (baseline + eps);
end

%% 2. Remove outliers
mu = nanmean(kret_dff(:));
sd = nanstd(kret_dff(:));
kret_dff(kret_dff < mu - 1.5*sd | kret_dff > mu + 1.5*sd) = NaN;

%% 3. Regress out global signal
x2 = squeeze(nanmean(nanmean(nanmean(kret_dff, 4), 1), 2));
X = [ones(20,1), x2];
kret_reg = zeros(size(kret_dff));
for trial = 1:size(kret_dff, 4)
    img_2d = reshape(kret_dff(:,:,:,trial), 316*316, 20)';
    img_2d(isnan(img_2d)) = 0;
    B = X \ img_2d;
    img_2d = img_2d - X(:,2) * B(2,:);
    kret_reg(:,:,:,trial) = reshape(img_2d', 316, 316, 20);
end

%% 4. Trial average
kret_avg = nanmean(kret_reg, 4);
kret_2d = reshape(kret_avg, 316*316, 20);

%% 5. Kernel
kernel = zeros(20, 1);
tau_rise = 2;
tau_decay = 5;
t = (0:14)';
kernel(6:20) = (1 - exp(-t/tau_rise)) .* exp(-t/tau_decay);
kernel = kernel / norm(kernel);

%% 6. Response map
response_map = reshape(kret_2d * kernel, 316, 316);

%% 7. Plot (crop to ROI, auto scale)
roi = response_map(80:250, 110:250);
figure;
imagesc(roi);
colorbar; axis image;
title('Response Map (ROI)'); 

%%
% Run analysis
[response_map_kretReg, kret_reg, kernel] = analyze_optical_imaging(kret_array);

% Subset by stimulus condition
stim_ids = unique(kret_stim_indices);
for s = 1:length(stim_ids)
    trials = kret_stim_indices == stim_ids(s);
    kret_avg = nanmean(kret_reg(:,:,:,trials), 4);
    kret_2d = reshape(kret_avg, 316*316, 20);
    response_map_stim = reshape(kret_2d * kernel, 316, 316);
    
    subplot(3,3,s);
    imagesc(response_map_stim(80:250, 110:250));
    colorbar; axis image;
    title(['Stim ' num2str(stim_ids(s))]);
end

%%
[response_map_kretnotReg, nokret_reg, kernel] = analyze_optical_imaging_noreg(kret_array);

% Subset by stimulus condition
stim_ids = unique(kret_stim_indices);
for s = 1:length(stim_ids)
    trials = kret_stim_indices == stim_ids(s);
    kret_avg = nanmean(nokret_reg(:,:,:,trials), 4);
    kret_2d = reshape(kret_avg, 316*316, 20);
    response_map_stim = reshape(kret_2d * kernel, 316, 316);
    
    subplot(3,3,s);
    imagesc(response_map_stim(80:250, 110:250));
    colorbar; axis image;
    title(['Stim ' num2str(stim_ids(s))]);
end

%%
run_pca = @(data) pca_on_roi(data, 80:250, 110:250);

%% PCA on regressed data
figure('Name', 'PCA - With Regression');
roi_reg = kret_reg(80:250, 110:250, :, :);
roi_avg_reg = nanmean(roi_reg, 4);
[h, w, nframes] = size(roi_avg_reg);
data_2d = reshape(roi_avg_reg, h*w, nframes);
valid_idx = ~any(isnan(data_2d), 2);
data_clean = data_2d(valid_idx, :);
[coeff_reg, score_reg, ~, ~, explained_reg] = pca(data_clean);

subplot(2,2,1);
plot(coeff_reg(:,1:3), 'LineWidth', 2);
xlabel('Frame'); ylabel('Weight');
legend('PC1', 'PC2', 'PC3');
title('Top 3 PCs (temporal)');
xline(6, '--k', 'Stim On');

subplot(2,2,2);
bar(explained_reg(1:10));
xlabel('PC'); ylabel('% Variance');
title('Variance Explained');

for pc = 1:2
    spatial_map = nan(h*w, 1);
    spatial_map(valid_idx) = score_reg(:, pc);
    subplot(2,2,2+pc);
    imagesc(reshape(spatial_map, h, w));
    colorbar; axis image;
    title(['PC' num2str(pc) ' spatial']);
end
sgtitle('PCA - With Regression');

%% PCA on non-regressed data
figure('Name', 'PCA - No Regression');
roi_noreg = nokret_reg(80:250, 110:250, :, :);
roi_avg_noreg = nanmean(roi_noreg, 4);
[h, w, nframes] = size(roi_avg_noreg);
data_2d = reshape(roi_avg_noreg, h*w, nframes);
valid_idx = ~any(isnan(data_2d), 2);
data_clean = data_2d(valid_idx, :);
[coeff_noreg, score_noreg, ~, ~, explained_noreg] = pca(data_clean);

subplot(2,2,1);
plot(coeff_noreg(:,1:3), 'LineWidth', 2);
xlabel('Frame'); ylabel('Weight');
legend('PC1', 'PC2', 'PC3');
title('Top 3 PCs (temporal)');
xline(6, '--k', 'Stim On');

subplot(2,2,2);
bar(explained_noreg(1:10));
xlabel('PC'); ylabel('% Variance');
title('Variance Explained');

for pc = 1:2
    spatial_map = nan(h*w, 1);
    spatial_map(valid_idx) = score_noreg(:, pc);
    subplot(2,2,2+pc);
    imagesc(reshape(spatial_map, h, w));
    colorbar; axis image;
    title(['PC' num2str(pc) ' spatial']);
end
sgtitle('PCA - No Regression');

%%
[response_map_kretDemean, kret_demean, kernel] = analyze_optical_imaging_demean(kret_array);
% Subset by stimulus condition
stim_ids = unique(kret_stim_indices);
figure;
for s = 1:length(stim_ids)
    trials = kret_stim_indices == stim_ids(s);
    kret_avg = nanmean(kret_demean(:,:,:,trials), 4);
    kret_2d = reshape(kret_avg, 316*316, 20);
    response_map_stim = reshape(kret_2d * kernel, 316, 316);
    subplot(3,3,s);
    imagesc(response_map_stim(80:250, 110:250));
    colorbar; axis image;
    title(['Stim ' num2str(stim_ids(s))]);
end
sgtitle('Response Maps by Stimulus (Demean)');

%% PCA on demeaned data
figure('Name', 'PCA - Demeaned');
roi_demean = kret_demean(80:250, 110:250, :, :);
roi_avg_demean = nanmean(roi_demean, 4);
[h, w, nframes] = size(roi_avg_demean);
data_2d = reshape(roi_avg_demean, h*w, nframes);
valid_idx = ~any(isnan(data_2d), 2);
data_clean = data_2d(valid_idx, :);
[coeff_demean, score_demean, ~, ~, explained_demean] = pca(data_clean);

subplot(2,2,1);
plot(coeff_demean(:,1:3), 'LineWidth', 2);
xlabel('Frame'); ylabel('Weight');
legend('PC1', 'PC2', 'PC3');
title('Top 3 PCs (temporal)');
xline(6, '--k', 'Stim On');

subplot(2,2,2);
bar(explained_demean(1:10));
xlabel('PC'); ylabel('% Variance');
title('Variance Explained');

for pc = 1:2
    spatial_map = nan(h*w, 1);
    spatial_map(valid_idx) = score_demean(:, pc);
    subplot(2,2,2+pc);
    imagesc(reshape(spatial_map, h, w));
    colorbar; axis image;
    title(['PC' num2str(pc) ' spatial']);
end
sgtitle('PCA - Demeaned');


%%
[response_map_prestim, kret_demean_prestim, kernel] = analyze_optical_imaging_demean_prestim(kret_array);

% By stimulus condition
stim_ids = unique(kret_stim_indices);
figure;
for s = 1:length(stim_ids)
    trials = kret_stim_indices == stim_ids(s);
    kret_avg = nanmean(kret_demean_prestim(:,:,:,trials), 4);
    kret_2d = reshape(kret_avg, 316*316, 20);
    response_map_stim = reshape(kret_2d * kernel, 316, 316);
    subplot(3,3,s);
    imagesc(response_map_stim(80:250, 110:250));
    colorbar; axis image;
    title(['Stim ' num2str(stim_ids(s))]);
end
sgtitle('Response Maps (Pre-stim Demean)');

%% PCA on pre-stim demeaned data
figure('Name', 'PCA - Pre-stim Demean');
roi_demean = kret_demean_prestim(80:250, 110:250, :, :);
roi_avg_demean = nanmean(roi_demean, 4);
[h, w, nframes] = size(roi_avg_demean);
data_2d = reshape(roi_avg_demean, h*w, nframes);
valid_idx = ~any(isnan(data_2d), 2);
data_clean = data_2d(valid_idx, :);
[coeff_prestim, score_prestim, ~, ~, explained_prestim] = pca(data_clean);

subplot(2,2,1);
plot(coeff_prestim(:,1:3), 'LineWidth', 2);
xlabel('Frame'); ylabel('Weight');
legend('PC1', 'PC2', 'PC3');
title('Top 3 PCs (temporal)');
xline(6, '--k', 'Stim On');

subplot(2,2,2);
bar(explained_prestim(1:10));
xlabel('PC'); ylabel('% Variance');
title('Variance Explained');

for pc = 1:2
    spatial_map = nan(h*w, 1);
    spatial_map(valid_idx) = score_prestim(:, pc);
    subplot(2,2,2+pc);
    imagesc(reshape(spatial_map, h, w));
    colorbar; axis image;
    title(['PC' num2str(pc) ' spatial']);
end
sgtitle('PCA - Pre-stim Demean');
