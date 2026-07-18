clc;
clear;
close all;

tic

% Load the image dataset
imageFolder = fullfile('dataset-MS');
imds = imageDatastore(imageFolder, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');

numImages = numel(imds.Files);

% ==== Granularity settings (paper Sec. 3.1.1, Table 3b) ====
inputSize = [299 299];    % InceptionV3 input resolution
grainSize = [23 23];      % Granule size = 23x23 (Table 3b)
% Note: 299 = 13 x 23 exactly -> the 299x299 image splits into a clean
% 13x13 grid of 169 non-overlapping 23x23 granules (no cropping/padding).

net = inceptionv3;
Layers = net.Layers;
layer_Feature_Extraction = Layers(end-2).Name;   % 'predictions' (1000-d, matches Table 3a)

features = [];
labels = [];
subjectIDs = cell(numImages,1);   % <-- NEW: patient/subject ID per image

for i = 1:numImages
    img = readimage(imds, i);

    if size(img, 3) == 1
        img = cat(3, img, img, img);
    end

    % Resize to 299x299 and normalize to [0,1] (Sec. 3.1.1)
    img = im2double(imresize(img, inputSize));

    % Partition into 23x23 granules (Eq.1: G_i,j = f_gran(X,k))
    [height, width, ~] = size(img);
    grains = [];
    for y = 1:grainSize(1):height-grainSize(1)+1
        for x = 1:grainSize(2):width-grainSize(2)+1
            grain = img(y:y+grainSize(1)-1, x:x+grainSize(2)-1, :);
            resizedGrain = imresize(grain, inputSize);
            grains = cat(4, grains, resizedGrain);
        end
    end

    % Per-granule feature extraction (shared pretrained weights)
    grainFeatures = activations(net, grains, layer_Feature_Extraction, 'OutputAs', 'rows');

    % Cross-granule aggregation via global average pooling (Sec. 3.1, Stage 3 / Fig.1)
    imageFeatures = mean(grainFeatures, 1);

    features = [features; imageFeatures];
    labels = [labels; imds.Labels(i)];

    % ==== NEW: best-effort patient/subject ID extraction ====
    [~, fname, ext] = fileparts(imds.Files{i});
    subjectIDs{i} = extractSubjectID([fname ext]);

    if mod(i,100)==0
        fprintf('Processed %d / %d images\n', i, numImages);
    end
end

toc

save('features.mat','features')
save('labels.mat','labels')
save('subjectIDs.mat','subjectIDs')

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Diagnostic: check whether patient-level grouping was
% actually detected in the filenames. READ THIS OUTPUT.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
nUniqueSubjects = numel(unique(subjectIDs));
fprintf('\n============================================================\n');
fprintf('Total images        : %d\n', numImages);
fprintf('Unique subject IDs  : %d\n', nUniqueSubjects);
if nUniqueSubjects == numImages
    fprintf(['WARNING: No grouping was detected in the filenames ' ...
             '(every image looks like its own subject).\n' ...
             'This means patient-level train/test splitting is NOT possible\n' ...
             'from the filenames alone. Check extractSubjectID.m against\n' ...
             'your actual filenames, or obtain patient-ID metadata from the\n' ...
             'dataset source (e.g., the original Elazig Firat / Kaggle\n' ...
             'publication) before trusting patient-level CV results.\n']);
else
    fprintf('Average images per subject: %.2f\n', numImages / nUniqueSubjects);
    fprintf('Patient-level grouping detected -- OK to use group-aware splitting.\n');
end
fprintf('============================================================\n');
