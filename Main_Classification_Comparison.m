% Comparison of FLN with SVM, AdaBoost and a dense network (Table 6). All
% classifiers receive the same standardized, selected features. Training and
% inference are timed separately; feature extraction is not included.
clc; clear; close all;

SPLIT_LEVEL      = 'image';
FEATURE_SELECTOR = 'gnca';
SEEDS = 1:20;                    % averages over the 20 random partitions (Table 6)
K = 100;  L = 1500;              % best mean configuration in Figure 5

load('features.mat', 'features');
load('labels.mat', 'labels');
subjectIDs = {};
if strcmpi(SPLIT_LEVEL, 'subject'), load('subjectIDs.mat', 'subjectIDs'); end
features   = double(features);
y          = double(labels(:));
numClasses = numel(unique(y));
ids        = partitionIDs(SPLIT_LEVEL, numel(y), subjectIDs);

methods = {'SVM', 'AdaBoost', 'Dense network', 'FLN'};
R = zeros(numel(methods), 7, numel(SEEDS));   % train s, test s, 5 metrics

for s = 1:numel(SEEDS)
    seed = SEEDS(s);
    testMask = groupHoldoutPartition(ids, 0.3, seed);
    ytr = y(~testMask);  yte = y(testMask);
    [Xtr, Xte] = standardizeFeatures(features(~testMask, :), features(testMask, :));
    ranking = selectFeatures(Xtr, ytr, seed, FEATURE_SELECTOR);
    Xtr = Xtr(:, ranking(1:K));  Xte = Xte(:, ranking(1:K));

    for j = 1:numel(methods)
        switch methods{j}
            case 'SVM'                         % linear binary learners
                tic; model = fitcecoc(Xtr, ytr);                 tTrain = toc;
                tic; pred  = predict(model, Xte);                tTest  = toc;
            case 'AdaBoost'
                tic; model = fitcensemble(Xtr, ytr, 'Method', 'AdaBoostM2'); tTrain = toc;
                tic; pred  = predict(model, Xte);                tTest  = toc;
            case 'Dense network'               % 64 and 32 hidden neurons
                layers = [featureInputLayer(K)
                          fullyConnectedLayer(64);  reluLayer
                          fullyConnectedLayer(32);  reluLayer
                          fullyConnectedLayer(numClasses)
                          softmaxLayer;  classificationLayer];
                opt = trainingOptions('adam', 'MaxEpochs', 100, ...
                                      'MiniBatchSize', 100, 'Verbose', false);
                tic; net = trainNetwork(Xtr, categorical(ytr), layers, opt); tTrain = toc;
                tic; score = predict(net, Xte); [~, pred] = max(score, [], 2); tTest = toc;
            case 'FLN'
                [~, pred, ~, t] = FLN_Function([Xtr ytr], [Xte yte], L, 'relu', numClasses);
                tTrain = t.train;  tTest = t.test;
        end
        M = computeMetrics(yte, pred, numClasses);
        R(j, :, s) = [tTrain tTest M.accuracy M.precision M.recall M.specificity M.f1];
    end
end

fprintf('\n%-14s %9s %9s %7s %7s %7s %7s %7s\n', 'Method', 'Train(s)', 'Test(s)', ...
        'Acc', 'Prec', 'Rec', 'Spec', 'F1');
for j = 1:numel(methods)
    fprintf('%-14s %9.3f %9.3f %7.2f %7.2f %7.2f %7.2f %7.2f\n', methods{j}, mean(R(j, :, :), 3));
end
