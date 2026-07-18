clc;
clear;
close all;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Load features / labels / subject IDs
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
load('features.mat')
load('labels.mat')
load('subjectIDs.mat')   % <-- produced by the updated Main_Feature_Extraction.m

numClasses = numel(unique(double(labels)));

% ---- Sanity check: is patient-level grouping actually usable? ----
nImages   = numel(subjectIDs);
nSubjects = numel(unique(subjectIDs));
fprintf('Images: %d | Unique subjects: %d\n', nImages, nSubjects);
if nSubjects == nImages
    warning(['No patient grouping detected in subjectIDs (every image is its ' ...
             'own group). Falling back to IMAGE-LEVEL splitting, which does ' ...
             'NOT protect against patient-level leakage. Fix extractSubjectID.m ' ...
             'or obtain patient-ID metadata before trusting these results.']);
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Protocol settings (Sec. 4.3)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
numRepeats = 20;
kGrid = 50:50:300;     % number of selected features (GNCA)
Lgrid = 500:250:2000;  % number of hidden neurons (FLN)
nFoldsCV = 5;

allAcc  = zeros(numRepeats,1);
allPrec = zeros(numRepeats,1);
allRec  = zeros(numRepeats,1);
allF1   = zeros(numRepeats,1);
bestK_perRun = zeros(numRepeats,1);
bestL_perRun = zeros(numRepeats,1);

for run = 1:numRepeats
    fprintf('\n================ Repetition %d/%d ================\n', run, numRepeats);

    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % 70/30 PATIENT-LEVEL split (all images of a patient go
    % together to either train or test -- prevents leakage)
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    testMask = groupHoldoutPartition(subjectIDs, 0.3, run);

    trainFeatures = features(~testMask, :);
    trainLabels   = labels(~testMask);
    trainSubjects = subjectIDs(~testMask);

    testFeatures  = features(testMask, :);
    testLabels    = labels(testMask);

    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % Inner 5-fold PATIENT-LEVEL CV grid search over (k, L)
    % -- computed on TRAIN DATA ONLY --
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    foldOfSample = groupKFoldPartition(trainSubjects, nFoldsCV, run);
    foldAcc = zeros(numel(kGrid), numel(Lgrid), nFoldsCV);

    for f = 1:nFoldsCV
        trIdx = (foldOfSample ~= f);
        vaIdx = (foldOfSample == f);

        Xtr = trainFeatures(trIdx,:); Ytr = trainLabels(trIdx);
        Xva = trainFeatures(vaIdx,:); Yva = trainLabels(vaIdx);

        % NCA is fit ONCE per fold (feature ranking doesn't depend on k or L)
        m = fscnca(Xtr, Ytr);
        [~, ind_sort] = sort(m.FeatureWeights, 'descend');

        for ik = 1:numel(kGrid)
            k = kGrid(ik);
            selIdx = ind_sort(1:k);
            trData = [Xtr(:,selIdx) double(Ytr)];
            vaData = [Xva(:,selIdx) double(Yva)];

            for iL = 1:numel(Lgrid)
                L = Lgrid(iL);
                [~, outFold, ~] = FLN_Function(trData, vaData, L, 'relu', numClasses);
                foldAcc(ik, iL, f) = mean(outFold' == double(Yva));
            end
        end
        fprintf('  Fold %d/%d done.\n', f, nFoldsCV);
    end

    meanCVAcc = mean(foldAcc, 3);
    [bestVal, linIdx] = max(meanCVAcc(:));
    [ikBest, iLBest] = ind2sub(size(meanCVAcc), linIdx);
    bestK = kGrid(ikBest);
    bestL = Lgrid(iLBest);

    fprintf('  --> Selected (k,L) = (%d, %d), mean 5-fold CV accuracy = %.4f\n', bestK, bestL, bestVal);
    bestK_perRun(run) = bestK;
    bestL_perRun(run) = bestL;

    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % Retrain on FULL training set with optimal (k,L);
    % evaluate ONCE on the held-out (patient-disjoint) test set
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    m = fscnca(trainFeatures, trainLabels);
    [~, ind_sort] = sort(m.FeatureWeights, 'descend');
    selIdx = ind_sort(1:bestK);

    trainingData = [trainFeatures(:,selIdx) double(trainLabels)];
    testingData  = [testFeatures(:,selIdx)  double(testLabels)];

    [~, outputs_FLN, ~] = FLN_Function(trainingData, testingData, bestL, 'relu', numClasses);
    predictedLabels = outputs_FLN';

    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % Metrics for this repetition's test set
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    confmat_ts = confusionmat(categorical(double(testLabels)), categorical(double(predictedLabels)));
    nC = size(confmat_ts,1);
    Precision_ts = zeros(1,nC); Recall_ts = zeros(1,nC); F1_ts = zeros(1,nC); w = zeros(1,nC);
    for c = 1:nC
        Precision_ts(c) = confmat_ts(c,c)/sum(confmat_ts(:,c))*100;
        Recall_ts(c)    = confmat_ts(c,c)/sum(confmat_ts(c,:))*100;
        F1_ts(c)        = 2*Precision_ts(c)*Recall_ts(c)/(Precision_ts(c)+Recall_ts(c));
        w(c)            = sum(double(testLabels)==c)/numel(testLabels);
    end

    allAcc(run)  = 100*sum(diag(confmat_ts))/sum(confmat_ts(:));
    allPrec(run) = sum(Precision_ts.*w)/sum(w);
    allRec(run)  = sum(Recall_ts.*w)/sum(w);
    allF1(run)   = sum(F1_ts.*w)/sum(w);

    fprintf('  Test  ->  Acc=%.2f%%  Prec=%.2f%%  Rec=%.2f%%  F1=%.2f%%\n', ...
        allAcc(run), allPrec(run), allRec(run), allF1(run));
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Aggregate statistics over the 20 repetitions (Sec. 4.3)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
n = numRepeats;
tcrit = tinv(0.975, n-1);   % ~2.093 for n=20, matches paper's CI formula

reportStat = @(x) sprintf('%.2f%% +/- %.2f%%   (95%% CI: %.2f%% - %.2f%%)', ...
    mean(x), std(x), mean(x)-tcrit*std(x)/sqrt(n), mean(x)+tcrit*std(x)/sqrt(n));

fprintf('\n================ Final results over %d repetitions ================\n', n);
fprintf('Accuracy : %s\n', reportStat(allAcc));
fprintf('Precision: %s\n', reportStat(allPrec));
fprintf('Recall   : %s\n', reportStat(allRec));
fprintf('F1-Score : %s\n', reportStat(allF1));

fprintf('\nMost frequently selected (k,L): k=%d, L=%d\n', mode(bestK_perRun), mode(bestL_perRun));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Plot summary metrics for the LAST repetition (optional, for a quick look)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
figure()
subplot(1,4,1); bar(mean(allAcc));  title('Accuracy');  grid on; xlabel(['Mean = ' num2str(mean(allAcc))]);
subplot(1,4,2); bar(mean(allPrec)); title('Precision'); grid on; xlabel(['Mean = ' num2str(mean(allPrec))]);
subplot(1,4,3); bar(mean(allRec));  title('Recall');    grid on; xlabel(['Mean = ' num2str(mean(allRec))]);
subplot(1,4,4); bar(mean(allF1));   title('F-Score');   grid on; xlabel(['Mean = ' num2str(mean(allF1))]);
