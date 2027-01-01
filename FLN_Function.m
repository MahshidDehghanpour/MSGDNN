function [targets,outputs,outputs_score,times] = FLN_Function(trainingData,testingData,numberOfHiddenNeurons,activationFunctionType,numberOfClasses)
%FLN_FUNCTION  Fast Learning Network, Section 3.3, Eqs. (28)-(31).
%   The last column of trainingData and testingData contains the class label.
%   Hidden weights are drawn from U(-1,1) and hidden biases from U(0,1) and
%   stay fixed. The output layer receives the inputs directly (red lines in
%   Figure 3), the hidden responses and a bias, and is fitted in closed form
%   with the pseudoinverse. Targets are +1 (true class) and -1 (other classes).
%   times.train and times.test are the elapsed times in seconds.

%% Preparing datasets
trainDat.Target = trainingData(:,size(trainingData,2))';
trainDat.Input = trainingData(:,1:size(trainingData,2)-1)';

testDat.Target = testingData(:,size(testingData,2))';
testDat.Input = testingData(:,1:size(testingData,2)-1)';

numberOfTrainingData = size(trainDat.Input,2);
numberOfTestingData = size(testDat.Input,2);
numberOfInputNeurons = size(trainDat.Input,1);

tStart = tic;
%% Processing the targets of training dataset
tempTrain = zeros(numberOfClasses,numberOfTrainingData);
ind = sub2ind(size(tempTrain),trainDat.Target,1:numberOfTrainingData);
tempTrain(ind) = 1;
trainDat.ProcessedTarget = tempTrain*2-1;

%% Calculate the hidden output-weight matrix (G) and matrix (H)
W_in = rand(numberOfHiddenNeurons,numberOfInputNeurons)*2-1;
biasOfHiddenNeurons = rand(numberOfHiddenNeurons,1);

%%%% For training dataset %%%%
biasMatrix = repmat(biasOfHiddenNeurons,1,numberOfTrainingData);
tempG_train = W_in*trainDat.Input+biasMatrix;
G_train = ActivationFunction(tempG_train,activationFunctionType);
H_train = [trainDat.Input ; G_train ; ones(1,numberOfTrainingData)];

%% Calculate the output matrix (B in the paper is W')
W = trainDat.ProcessedTarget*pinv(H_train);
times.train = toc(tStart);

%%%% For testing dataset %%%%
tStart = tic;
biasMatrix = repmat(biasOfHiddenNeurons,1,numberOfTestingData);
tempG_test = W_in*testDat.Input+biasMatrix;
G_test = ActivationFunction(tempG_test,activationFunctionType);
H_test = [testDat.Input ; G_test ; ones(1,numberOfTestingData)];

%% Calculating the actual output of testing data
ActualOutputOfTestData = W*H_test;

%% Outputs and Targets
[~,labelIndexActualTest] = max(ActualOutputOfTestData,[],1);
times.test = toc(tStart);
targets = testDat.Target;
outputs = labelIndexActualTest;
outputs_score = ActualOutputOfTestData;

end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function H = ActivationFunction(H_temp,activationFunctionType)

switch lower(activationFunctionType)
    case {'sig','sigmoid'}
        H = 1./(1 + exp(-H_temp));
    case {'sin','sine'}
        H = sin(H_temp);
    case {'hardlim'}
        H = double(hardlim(H_temp));
    case {'tribas'}
        H = tribas(H_temp);
    case {'radbas'}
        H = radbas(H_temp);
    case {'relu'}                     % Eq. (28)
        H = max(0, H_temp);
end

end
