function ranking = selectFeatures(Xtr, Ytr, seed, method)
%SELECTFEATURES  Rank standardized training features, most important first.
%   method = 'gnca'   GNCA with the settings of Table 3a (default in the paper)
%          = 'nca'    the same objective without the group term (gamma = 0)
%          = 'fscnca' MATLAB's built-in NCA feature selection
    switch lower(method)
        case 'gnca'
            ranking = GNCA_FeatureSelection(Xtr, Ytr, seed);
        case 'nca'
            ranking = GNCA_FeatureSelection(Xtr, Ytr, seed, struct('gamma', 0));
        case 'fscnca'
            m = fscnca(Xtr, Ytr);
            [~, ranking] = sort(m.FeatureWeights, 'descend');
        otherwise
            error('Unknown feature selection method: %s', method);
    end
end
