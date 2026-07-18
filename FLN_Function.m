function [targets,outputs,outputs_score] = FLN_Function(trainingData,testingData,numberOfHiddenNeurons,activationFunctionType,numberOfClasses)

%% Preparing datasets
trainDat.Target = trainingData(:,size(trainingData,2))';
trainDat.Input = trainingData(:,1:size(trainingData,2)-1)';

testDat.Target = testingData(:,size(testingData,2))';
testDat.Input = testingData(:,1:size(testingData,2)-1)';

numberOfTrainingData = size(trainDat.Input,2);
numberOfTestingData = size(testDat.Input,2);
numberOfInputNeurons = size(trainDat.Input,1);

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

%%%% For testing dataset %%%%
biasMatrix = repmat(biasOfHiddenNeurons,1,numberOfTestingData);
tempG_test = W_in*testDat.Input+biasMatrix;
G_test = ActivationFunction(tempG_test,activationFunctionType);
H_test = [testDat.Input ; G_test ; ones(1,numberOfTestingData)];

%% Calculate the connection matrix W
W = trainDat.ProcessedTarget*pinv(H_train);

%% Calculating the actual output of testing data
ActualOutputOfTestData = W*H_test;

%% Outputs and Targets
[~,labelIndexActualTest] = max(ActualOutputOfTestData);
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
    case {'relu'}                     % Eq.(25): sigma(z) = max(0,z)
        H = max(0, H_temp);
end

end
