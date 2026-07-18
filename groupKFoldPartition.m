function foldOfSample = groupKFoldPartition(groupIDs, K, seed)
%GROUPKFOLDPARTITION  Patient-level K-fold assignment.
%   foldOfSample = groupKFoldPartition(groupIDs, K, seed)
%
%   groupIDs : Nx1 cell array of strings (or categorical) with one
%              subject/patient ID per sample
%   K        : number of folds
%   seed     : random seed for reproducibility
%
%   Returns an Nx1 vector with a fold index (1..K) for every sample.
%   All images sharing the same groupID always receive the SAME fold
%   index, preventing patient-level leakage between CV folds.

    groupIDs = categorical(cellstr(string(groupIDs)));
    uniqueGroups = categories(groupIDs);
    nGroups = numel(uniqueGroups);

    rng(seed);
    permIdx = randperm(nGroups);
    groupFold = mod(permIdx - 1, K) + 1;   % round-robin assignment after shuffling

    foldOfGroup = containers.Map(uniqueGroups, num2cell(groupFold));

    foldOfSample = zeros(numel(groupIDs), 1);
    gcell = cellstr(groupIDs);
    for i = 1:numel(gcell)
        foldOfSample(i) = foldOfGroup(gcell{i});
    end
end
