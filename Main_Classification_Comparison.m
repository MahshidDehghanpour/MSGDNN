clc;
clear;
close all;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%% For Run on GPU
% parallel.gpu.enableCUDAForwardCompatibility(true) % For Install GPu for first Run
% gpuDevice(1)
ExecutionEnvironment = "gpu";

set(0,'DefaultFigureWindowStyle','normal')

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Load features / labels / subject IDs
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
load('features.mat')
load('labels.mat')
load('subjectIDs.mat')   % <-- produced by the updated Main_Feature_Extraction.m

% ---- Sanity check ----
nImages   = numel(subjectIDs);
nSubjects = numel(unique(subjectIDs));
fprintf('Images: %d | Unique subjects: %d\n', nImages, nSubjects);
if nSubjects == nImages
    warning(['No patient grouping detected in subjectIDs. Falling back to ' ...
             'IMAGE-LEVEL splitting, which does NOT protect against patient-level ' ...
             'leakage. Fix extractSubjectID.m or obtain patient-ID metadata.']);
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 70/30 PATIENT-LEVEL split (fixed seed for a single
% reproducible comparison run across all 4 classifiers)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
SPLIT_SEED = 1;
testMask = groupHoldoutPartition(subjectIDs, 0.3, SPLIT_SEED);

trainFeatures = features(~testMask, :);
trainLabels   = labels(~testMask);
testFeatures  = features(testMask, :);
testLabels    = labels(testMask);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Feature Selection With NCA (fit on TRAIN ONLY)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
tic
m = fscnca(trainFeatures, trainLabels);
feature_weights = m.FeatureWeights;
[~, ind_sort] = sort(feature_weights, 'descend');

% Use the (k, L) chosen by the grid search in Main_Classification2.m
% (defaults below match the paper's reported operating point; replace
% with the actual mode(bestK_perRun), mode(bestL_perRun) from that script)
K_SELECTED = 100;
L_SELECTED = 1500;

features_selected     = trainFeatures(:, ind_sort(1:K_SELECTED));
feature_test_Selected = testFeatures(:, ind_sort(1:K_SELECTED));
toc

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Classification with FLN
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
disp('============================================================')
disp('Classification Using FLN ...')
trainingData = [features_selected double(trainLabels)];
testingData  = [feature_test_Selected double(testLabels)];
numberOfHiddenNeurons = L_SELECTED;
activationFunctionType = 'relu';   % Eq.(25): sigma(z) = max(0,z)
numberOfClasses = numel(unique(trainLabels));

[targets_FLN,outputs_FLN,outputs_FLN_score] = FLN_Function(trainingData,testingData,...
                numberOfHiddenNeurons,activationFunctionType,numberOfClasses);
predictedLabels_FLN = outputs_FLN';

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% compute metric for test data
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
confmat_ts = confusionmat(categorical(double(testLabels)),categorical(double(predictedLabels_FLN)));
nC_ts = size(confmat_ts,1);
Precision_ts = zeros(1,nC_ts); Recall_ts = zeros(1,nC_ts); F1_Score_ts = zeros(1,nC_ts); weight_class = zeros(1,nC_ts);
for i = 1:nC_ts
    Precision_ts(i) = confmat_ts(i,i)/sum(confmat_ts(:,i))*100;
    Recall_ts(i) = confmat_ts(i,i)/sum(confmat_ts(i,:))*100;
    F1_Score_ts(i) = 2*Precision_ts(i)*Recall_ts(i)/(Precision_ts(i)+Recall_ts(i));
    weight_class(i) = sum(double(testLabels)==i)/numel(testLabels);
end
TotalAccuracy_ts_FLN = 100*(sum(diag(confmat_ts))/sum(confmat_ts(:)))
disp('============================================================')
TotalPrecision_ts_FLN = sum(Precision_ts.*weight_class)/sum(weight_class);
TotalRecall_ts_FLN = sum(Recall_ts.*weight_class)/sum(weight_class);
TotalF1_Score_ts_FLN = sum(F1_Score_ts.*weight_class)/sum(weight_class);

figure()
subplot(1,4,1); bar(TotalAccuracy_ts_FLN);  title('Accuracy');  grid on; xlabel([' Accuracy = ' num2str(TotalAccuracy_ts_FLN)]);
subplot(1,4,2); bar(TotalPrecision_ts_FLN); title('Precision'); grid on; xlabel([' Precision = ' num2str(TotalPrecision_ts_FLN)]);
subplot(1,4,3); bar(TotalRecall_ts_FLN);    title('Recal');     grid on; xlabel([' Recall = ' num2str(TotalRecall_ts_FLN)]);
subplot(1,4,4); bar(TotalF1_Score_ts_FLN);  title('F-Scores');  grid on; xlabel([' F-Scores = ' num2str(TotalF1_Score_ts_FLN)]);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Classification with SVM
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
tic
disp('============================================================')
disp('Classification Using SVM ...')

model_svm = fitcecoc(features_selected, double(trainLabels));
predictedLabels_SVM = predict(model_svm, feature_test_Selected);
toc

confmat_ts = confusionmat(categorical(double(testLabels)),categorical(double(predictedLabels_SVM)));
nC_ts = size(confmat_ts,1);
Precision_ts = zeros(1,nC_ts); Recall_ts = zeros(1,nC_ts); F1_Score_ts = zeros(1,nC_ts); weight_class = zeros(1,nC_ts);
for i = 1:nC_ts
    Precision_ts(i) = confmat_ts(i,i)/sum(confmat_ts(:,i))*100;
    Recall_ts(i) = confmat_ts(i,i)/sum(confmat_ts(i,:))*100;
    F1_Score_ts(i) = 2*Precision_ts(i)*Recall_ts(i)/(Precision_ts(i)+Recall_ts(i));
    weight_class(i) = sum(double(testLabels)==i)/numel(testLabels);
end
TotalAccuracy_ts_SVM = 100*(sum(diag(confmat_ts))/sum(confmat_ts(:)))
disp('============================================================')
TotalPrecision_ts_SVM = sum(Precision_ts.*weight_class)/sum(weight_class);
TotalRecall_ts_SVM = sum(Recall_ts.*weight_class)/sum(weight_class);
TotalF1_Score_ts_SVM = sum(F1_Score_ts.*weight_class)/sum(weight_class);

figure()
subplot(1,4,1); bar(TotalAccuracy_ts_SVM);  title('Accuracy');  grid on; xlabel([' Accuracy = ' num2str(TotalAccuracy_ts_SVM)]);
subplot(1,4,2); bar(TotalPrecision_ts_SVM); title('Precision'); grid on; xlabel([' Precision = ' num2str(TotalPrecision_ts_SVM)]);
subplot(1,4,3); bar(TotalRecall_ts_SVM);    title('Recal');     grid on; xlabel([' Recall = ' num2str(TotalRecall_ts_SVM)]);
subplot(1,4,4); bar(TotalF1_Score_ts_SVM);  title('F-Scores');  grid on; xlabel([' F-Scores = ' num2str(TotalF1_Score_ts_SVM)]);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Classification with AdaBoost
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
tic
disp('============================================================')
disp('Classification Using AdaBoost ...')

model_AdaBoost = fitcensemble(features_selected, categorical(double(trainLabels)),"Method","AdaBoostM2");
predictedLabels_AdaBoost = predict(model_AdaBoost,feature_test_Selected);
toc

confmat_ts = confusionmat(categorical(double(testLabels)),categorical(double(predictedLabels_AdaBoost)));
nC_ts = size(confmat_ts,1);
Precision_ts = zeros(1,nC_ts); Recall_ts = zeros(1,nC_ts); F1_Score_ts = zeros(1,nC_ts); weight_class = zeros(1,nC_ts);
for i = 1:nC_ts
    Precision_ts(i) = confmat_ts(i,i)/sum(confmat_ts(:,i))*100;
    Recall_ts(i) = confmat_ts(i,i)/sum(confmat_ts(i,:))*100;
    F1_Score_ts(i) = 2*Precision_ts(i)*Recall_ts(i)/(Precision_ts(i)+Recall_ts(i));
    weight_class(i) = sum(double(testLabels)==i)/numel(testLabels);
end
TotalAccuracy_ts_AdaBoost = 100*(sum(diag(confmat_ts))/sum(confmat_ts(:)))
disp('============================================================')
TotalPrecision_ts_AdaBoost = sum(Precision_ts.*weight_class)/sum(weight_class);
TotalRecall_ts_AdaBoost = sum(Recall_ts.*weight_class)/sum(weight_class);
TotalF1_Score_ts_AdaBoost = sum(F1_Score_ts.*weight_class)/sum(weight_class);

figure()
subplot(1,4,1); bar(TotalAccuracy_ts_AdaBoost);  title('Accuracy');  grid on; xlabel([' Accuracy = ' num2str(TotalAccuracy_ts_AdaBoost)]);
subplot(1,4,2); bar(TotalPrecision_ts_AdaBoost); title('Precision'); grid on; xlabel([' Precision = ' num2str(TotalPrecision_ts_AdaBoost)]);
subplot(1,4,3); bar(TotalRecall_ts_AdaBoost);    title('Recal');     grid on; xlabel([' Recall = ' num2str(TotalRecall_ts_AdaBoost)]);
subplot(1,4,4); bar(TotalF1_Score_ts_AdaBoost);  title('F-Scores');  grid on; xlabel([' F-Scores = ' num2str(TotalF1_Score_ts_AdaBoost)]);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Classification with Softmax
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
tic
disp('============================================================')
disp('Classification Using Softmax ...')

numFeatures = size(features_selected,2);
numClasses = numel(unique(categorical(trainLabels)));

layers = [
    featureInputLayer(numFeatures)
    fullyConnectedLayer(64)
    reluLayer
    fullyConnectedLayer(32)
    reluLayer
    fullyConnectedLayer(numClasses)
    softmaxLayer
    classificationLayer];

options = trainingOptions('adam', ...
    'MaxEpochs',100, ...
    'MiniBatchSize',100, ...
    'Plots','training-progress', ...
    'Verbose',false);

net_Classification = trainNetwork(features_selected,categorical(trainLabels),layers,options);

score_ts = predict(net_Classification,feature_test_Selected);
out_ts_Softmax = vec2ind(round(score_ts'))';
predictedLabels_Softmax = out_ts_Softmax;
toc

confmat_ts = confusionmat(categorical(double(testLabels)),categorical(double(predictedLabels_Softmax)));
nC_ts = size(confmat_ts,1);
Precision_ts = zeros(1,nC_ts); Recall_ts = zeros(1,nC_ts); F1_Score_ts = zeros(1,nC_ts); weight_class = zeros(1,nC_ts);
for i = 1:nC_ts
    Precision_ts(i) = confmat_ts(i,i)/sum(confmat_ts(:,i))*100;
    Recall_ts(i) = confmat_ts(i,i)/sum(confmat_ts(i,:))*100;
    F1_Score_ts(i) = 2*Precision_ts(i)*Recall_ts(i)/(Precision_ts(i)+Recall_ts(i));
    weight_class(i) = sum(double(testLabels)==i)/numel(testLabels);
end
TotalAccuracy_ts_Softmax = 100*(sum(diag(confmat_ts))/sum(confmat_ts(:)))
disp('============================================================')
TotalPrecision_ts_Softmax = sum(Precision_ts.*weight_class)/sum(weight_class);
TotalRecall_ts_Softmax = sum(Recall_ts.*weight_class)/sum(weight_class);
TotalF1_Score_ts_Softmax = sum(F1_Score_ts.*weight_class)/sum(weight_class);

figure()
subplot(1,4,1); bar(TotalAccuracy_ts_Softmax);  title('Accuracy');  grid on; xlabel([' Accuracy = ' num2str(TotalAccuracy_ts_Softmax)]);
subplot(1,4,2); bar(TotalPrecision_ts_Softmax); title('Precision'); grid on; xlabel([' Precision = ' num2str(TotalPrecision_ts_Softmax)]);
subplot(1,4,3); bar(TotalRecall_ts_Softmax);    title('Recal');     grid on; xlabel([' Recall = ' num2str(TotalRecall_ts_Softmax)]);
subplot(1,4,4); bar(TotalF1_Score_ts_Softmax);  title('F-Scores');  grid on; xlabel([' F-Scores = ' num2str(TotalF1_Score_ts_Softmax)]);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Summary table
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fprintf('\n================ Comparison Summary (patient-disjoint test set) ================\n');
fprintf('%-12s %10s %10s %10s %10s\n','Method','Accuracy','Precision','Recall','F1-Score');
fprintf('%-12s %10.2f %10.2f %10.2f %10.2f\n','SVM',TotalAccuracy_ts_SVM,TotalPrecision_ts_SVM,TotalRecall_ts_SVM,TotalF1_Score_ts_SVM);
fprintf('%-12s %10.2f %10.2f %10.2f %10.2f\n','AdaBoost',TotalAccuracy_ts_AdaBoost,TotalPrecision_ts_AdaBoost,TotalRecall_ts_AdaBoost,TotalF1_Score_ts_AdaBoost);
fprintf('%-12s %10.2f %10.2f %10.2f %10.2f\n','Softmax',TotalAccuracy_ts_Softmax,TotalPrecision_ts_Softmax,TotalRecall_ts_Softmax,TotalF1_Score_ts_Softmax);
fprintf('%-12s %10.2f %10.2f %10.2f %10.2f\n','FLN',TotalAccuracy_ts_FLN,TotalPrecision_ts_FLN,TotalRecall_ts_FLN,TotalF1_Score_ts_FLN);
