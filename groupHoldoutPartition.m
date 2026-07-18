function testMask = groupHoldoutPartition(groupIDs, testFraction, seed)
%GROUPHOLDOUTPARTITION  Patient-level holdout split.
%   testMask = groupHoldoutPartition(groupIDs, testFraction, seed)
%
%   groupIDs     : Nx1 cell array of strings (or categorical) with one
%                  subject/patient ID per sample (see extractSubjectID.m)
%   testFraction : e.g. 0.3 for a 70/30 split
%   seed         : random seed for reproducibility across repetitions
%
%   Returns a logical Nx1 mask that is TRUE for samples assigned to the
%   TEST set. All images sharing the same groupID are guaranteed to be
%   on the same side of the split (either all train or all test), which
%   prevents patient-level data leakage.

    groupIDs = categorical(cellstr(string(groupIDs)));
    uniqueGroups = categories(groupIDs);
    nGroups = numel(uniqueGroups);

    rng(seed);
    permIdx = randperm(nGroups);
    nTestGroups = max(1, round(testFraction * nGroups));
    testGroups = uniqueGroups(permIdx(1:nTestGroups));

    testMask = ismember(groupIDs, testGroups);
end
