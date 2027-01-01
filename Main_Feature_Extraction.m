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

% Pixel values are passed to the network in the range [0,255], as described in
% the paper. This is the input range that MATLAB documents for inceptionv3; the
% network rescales it internally.
maxPixelValue = 255;

net = inceptionv3;
Layers = net.Layers;
layer_Feature_Extraction = Layers(end-2).Name;   % 'predictions' (1000-d, matches Table 3a)

features = [];
labels = [];
subjectIDs = cell(numImages,1);   % ID guessed from the file name

for i = 1:numImages
    img = readimage(imds, i);

    if size(img, 3) == 1
        img = cat(3, img, img, img);
    end

    % Resize to 299x299, pixel values in [0,255] (Sec. 3.1.2). im2double only
    % makes the result independent of the integer class of the image file.
    img = maxPixelValue * im2double(imresize(img, inputSize));

    % Partition into 23x23 granules (Eqs. (1) and (5))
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

    % Cross-granule aggregation: mean over the 169 granule vectors (Eq. (14))
    imageFeatures = mean(grainFeatures, 1);

    features = [features; imageFeatures];
    labels = [labels; imds.Labels(i)];

    % ==== best-effort subject ID from the file name ====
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

% The spinal MRI files contain no patient identifiers. The main scripts
% therefore use image-level partitions by default (SPLIT_LEVEL = 'image') and
% do not need subjectIDs.mat. The IDs guessed from the file names are only
% used with SPLIT_LEVEL = 'subject'. Check them before using that option.
fprintf('Images: %d | different IDs guessed from file names: %d\n', ...
        numImages, numel(unique(subjectIDs)));
