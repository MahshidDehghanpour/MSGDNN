function testMask = groupHoldoutPartition(groupIDs, testFraction, seed)
%GROUPHOLDOUTPARTITION  Random holdout split over groups.
%   testMask = groupHoldoutPartition(groupIDs, testFraction, seed)
%
%   groupIDs     : Nx1 cell array of strings (or categorical) with one
%                  ID per sample (see partitionIDs.m)
%   testFraction : e.g. 0.3 for a 70/30 split
%   seed         : random seed for reproducibility across repetitions
%
%   Returns a logical Nx1 mask that is TRUE for samples assigned to the
%   TEST set. All images sharing the same groupID are guaranteed to be
%   on the same side of the split (either all train or all test), which
%   prevents leakage between subjects if the IDs are subject IDs. With one
%   ID per image this is an ordinary image-level split.

    [uniqueGroups, ~, groupIndex] = unique(cellstr(groupIDs));
    nGroups = numel(uniqueGroups);

    rng(seed);
    permIdx = randperm(nGroups);
    nTestGroups = max(1, round(testFraction * nGroups));
    testMask = ismember(groupIndex(:), permIdx(1:nTestGroups));
end
