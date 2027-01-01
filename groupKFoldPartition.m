function foldOfSample = groupKFoldPartition(groupIDs, K, seed)
%GROUPKFOLDPARTITION  Random K-fold assignment over groups.
%   foldOfSample = groupKFoldPartition(groupIDs, K, seed)
%
%   groupIDs : Nx1 cell array of strings (or categorical) with one
%              ID per sample (see partitionIDs.m)
%   K        : number of folds
%   seed     : random seed for reproducibility
%
%   Returns an Nx1 vector with a fold index (1..K) for every sample.
%   All images sharing the same groupID always receive the SAME fold
%   index. With one ID per image these are ordinary image-level folds.

    [uniqueGroups, ~, groupIndex] = unique(cellstr(groupIDs));
    nGroups = numel(uniqueGroups);

    rng(seed);
    permIdx = randperm(nGroups);
    groupFold = mod(permIdx - 1, K) + 1;   % round-robin assignment after shuffling
    foldOfSample = reshape(groupFold(groupIndex), [], 1);
end
