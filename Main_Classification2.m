% Main experiment (Sections 4.3 and 4.4): 20 random 70/30 partitions, inner
% five-fold grid search over (k, L), GNCA feature selection and FLN.
clc; clear; close all;

%% Settings (Table 3a)
SPLIT_LEVEL      = 'image';      % 'image' (paper, spinal MRI) or 'subject'
FEATURE_SELECTOR = 'gnca';       % 'gnca' (paper), 'nca' or 'fscnca'
numRepeats = 20;                 % seeds 1..20
testFraction = 0.3;
kGrid  = 50:50:300;              % number of selected features
Lgrid  = 500:250:2000;           % number of hidden neurons
nFolds = 5;

%% Data
load('features.mat', 'features');
load('labels.mat', 'labels');
subjectIDs = {};
if strcmpi(SPLIT_LEVEL, 'subject')
    load('subjectIDs.mat', 'subjectIDs');
end
features   = double(features);
y          = double(labels(:));
numClasses = numel(unique(y));
ids        = partitionIDs(SPLIT_LEVEL, numel(y), subjectIDs);
fprintf('Images: %d | partitioning level: %s | feature selection: %s\n', ...
        numel(y), SPLIT_LEVEL, FEATURE_SELECTOR);

%% Repetitions
names   = {'accuracy', 'precision', 'recall', 'specificity', 'f1'};
results = zeros(numRepeats, numel(names));
CMs     = zeros(numClasses, numClasses, numRepeats);
cvAcc   = zeros(numel(kGrid), numel(Lgrid), numRepeats);
bestKL  = zeros(numRepeats, 2);

for run = 1:numRepeats
    fprintf('\n===== Repetition %d/%d =====\n', run, numRepeats);
    testMask = groupHoldoutPartition(ids, testFraction, run);
    Xtrain = features(~testMask, :);  ytrain = y(~testMask);
    Xtest  = features(testMask, :);   ytest  = y(testMask);

    % --- grid search, training data only ---
    fold    = groupKFoldPartition(ids(~testMask), nFolds, run);
    foldAcc = zeros(numel(kGrid), numel(Lgrid), nFolds);
    for f = 1:nFolds
        tr = (fold ~= f);  va = ~tr;
        [Xtr, Xva] = standardizeFeatures(Xtrain(tr, :), Xtrain(va, :));
        ranking = selectFeatures(Xtr, ytrain(tr), run, FEATURE_SELECTOR);
        for ik = 1:numel(kGrid)
            sel = ranking(1:kGrid(ik));
            for iL = 1:numel(Lgrid)
                [~, pred] = FLN_Function([Xtr(:,sel) ytrain(tr)], ...
                    [Xva(:,sel) ytrain(va)], Lgrid(iL), 'relu', numClasses);
                foldAcc(ik, iL, f) = 100 * mean(pred(:) == ytrain(va));
            end
        end
        fprintf('  Fold %d/%d done.\n', f, nFolds);
    end
    cvAcc(:, :, run) = mean(foldAcc, 3);
    [~, best] = max(reshape(cvAcc(:, :, run), [], 1));
    [ik, iL]  = ind2sub([numel(kGrid) numel(Lgrid)], best);
    k = kGrid(ik);  L = Lgrid(iL);  bestKL(run, :) = [k L];

    % --- refit on the full training set, evaluate once on the test set ---
    [Xtr, Xte] = standardizeFeatures(Xtrain, Xtest);
    ranking = selectFeatures(Xtr, ytrain, run, FEATURE_SELECTOR);
    sel = ranking(1:k);
    [~, pred] = FLN_Function([Xtr(:,sel) ytrain], [Xte(:,sel) ytest], L, 'relu', numClasses);
    M = computeMetrics(ytest, pred, numClasses);
    CMs(:, :, run) = M.confusion;
    results(run, :) = cellfun(@(s) M.(s), names);
    fprintf('  (k, L) = (%d, %d) | Acc %.2f  Prec %.2f  Rec %.2f  Spec %.2f  F1 %.2f\n', ...
            k, L, results(run, :));
end

%% Summary: mean, SD and 95% CI from the t-distribution, Eq. (33)
tcrit = tinv(0.975, numRepeats - 1);
fprintf('\n===== %d repetitions (macro-averaged metrics) =====\n', numRepeats);
for j = 1:numel(names)
    mu = mean(results(:, j));  sd = std(results(:, j));  h = tcrit * sd / sqrt(numRepeats);
    fprintf('%-12s %.2f +/- %.2f  (95%% CI %.2f-%.2f)\n', names{j}, mu, sd, mu - h, mu + h);
end
meanCM = mean(CMs, 3);
disp('Mean confusion matrix (rows: true class, columns: predicted class)');
disp(meanCM);
meanCVAcc = mean(cvAcc, 3);      % data of the heatmap in Figure 5
save('results_main.mat', 'results', 'names', 'CMs', 'meanCM', 'cvAcc', 'meanCVAcc', ...
     'bestKL', 'kGrid', 'Lgrid', 'SPLIT_LEVEL', 'FEATURE_SELECTOR');
