%% WHAT TO DO?

%% Compare preprocessing pipelines
figure;

mu_thresh = 2;  % std threshold for outliers

%  Helper function for outlier removal
remove_outliers = @(x) setnan(x, abs(x - nanmean(x(:))) > mu_thresh * nanstd(x(:)));

%% 1. dF/F only (no outlier removal, no regress)
kret_dff = zeros(size(kret_array));
for trial = 1:size(kret_array, 4)
    img = double(kret_array(:,:,:,trial));
    baseline = mean(img(:,:,1:5), 3);
    kret_dff(:,:,:,trial) = (img - baseline) ./ (baseline + eps);
end
avg1 = squeeze(nanmean(nanmean(nanmean(kret_dff, 4), 1), 2));

%% 2. dF/F → remove outliers (no regress)
kret_clean = kret_dff;
mu = nanmean(kret_clean(:));
sd = nanstd(kret_clean(:));
kret_clean(abs(kret_clean - mu) > mu_thresh * sd) = NaN;
avg2 = squeeze(nanmean(nanmean(nanmean(kret_clean, 4), 1), 2));

%% 3. dF/F → regress out (no outlier removal)
x2 = squeeze(nanmean(nanmean(nanmean(kret_dff, 4), 1), 2));
X = [ones(20,1), x2];
kret_reg = zeros(size(kret_dff));
for trial = 1:size(kret_dff, 4)
    img_2d = reshape(kret_dff(:,:,:,trial), 316*316, 20)';
    B = X \ img_2d;
    img_2d = img_2d - X(:,2) * B(2,:);
    kret_reg(:,:,:,trial) = reshape(img_2d', 316, 316, 20);
end
avg3 = squeeze(nanmean(nanmean(nanmean(kret_reg, 4), 1), 2));

%% 4. dF/F → remove outliers → regress out
kret_clean = kret_dff;
mu = nanmean(kret_clean(:));
sd = nanstd(kret_clean(:));
kret_clean(abs(kret_clean - mu) > mu_thresh * sd) = NaN;

x2 = squeeze(nanmean(nanmean(nanmean(kret_clean, 4), 1), 2));
X = [ones(20,1), x2];
kret_reg2 = zeros(size(kret_clean));
for trial = 1:size(kret_clean, 4)
    img_2d = reshape(kret_clean(:,:,:,trial), 316*316, 20)';
    B = X \ img_2d;
    img_2d = img_2d - X(:,2) * B(2,:);
    kret_reg2(:,:,:,trial) = reshape(img_2d', 316, 316, 20);
end
avg4 = squeeze(nanmean(nanmean(nanmean(kret_reg2, 4), 1), 2));

%% 5. dF/F → regress out → remove outliers
mu = nanmean(kret_reg(:));
sd = nanstd(kret_reg(:));
kret_reg_clean = kret_reg;
kret_reg_clean(abs(kret_reg_clean - mu) > mu_thresh * sd) = NaN;
avg5 = squeeze(nanmean(nanmean(nanmean(kret_reg_clean, 4), 1), 2));

%% Plot all
clf
plot(avg1/max(avg1), 'LineWidth', 2); hold on;
plot(avg2/max(avg2), 'LineWidth', 2);
plot(avg3/max(avg3), 'LineWidth', 2);
plot(avg4/max(avg4), 'LineWidth', 2);
plot(avg5/max(avg5), 'LineWidth', 2);
xlabel('Frame');
ylabel('Mean dF/F');
legend('dF/F only', 'dF/F → outliers', 'dF/F → regress', ...
       'dF/F → outliers → regress', 'dF/F → regress → outliers');
title('Preprocessing Pipeline Comparison');
xline(6, '--k', 'Stim On');
hold off;
