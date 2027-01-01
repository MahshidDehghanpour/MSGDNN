function [ranking, importance, A, lossHistory] = GNCA_FeatureSelection(S, y, seed, opts)
%GNCA_FEATURESELECTION  Granular Neighborhood Component Analysis.
%   [ranking, importance, A, lossHistory] = GNCA_FeatureSelection(S, y, seed, opts)
%
%   Implements Section 3.2 / Pseudocode 2 of the paper, Eqs. (17)-(27).
%
%   S     : n x d training features, ALREADY standardized with the training
%           mean and standard deviation (see standardizeFeatures.m)
%   y     : n x 1 class labels
%   seed  : run-specific random seed used to initialize A
%   opts  : optional struct; default values are those of Table 3a
%             lambda    = 0.01    L2 regularization
%             gamma     = 0.01    group-coherence weight (0 = regularized NCA)
%             eta       = 0.99    learning rate
%             maxIter   = 100     gradient-descent iterations
%             groupSize = 50      consecutive features per granule
%             r         = 25      width of the metric space
%             initScale = 1/sqrt(d*r)  standard deviation of the initial A
%
%   ranking     : d x 1 feature indices, most important first
%   importance  : d x 1 scores I_u = ||A(u,:)||_2, Eq. (26)
%   lossHistory : value of J(A) before every update and after the last one

    if nargin < 4, opts = struct(); end
    [n, d] = size(S);
    lambda    = getOpt(opts, 'lambda',    0.01);
    gam       = getOpt(opts, 'gamma',     0.01);
    eta       = getOpt(opts, 'eta',       0.99);
    maxIter   = getOpt(opts, 'maxIter',   100);
    groupSize = getOpt(opts, 'groupSize', 50);
    r         = getOpt(opts, 'r',         25);
    initScale = getOpt(opts, 'initScale', 1/sqrt(d*r));

    y = double(y(:));
    C = double(bsxfun(@eq, y, y'));                 % c_ij = I(y_i = y_j)

    % Eq. (17): fixed, non-overlapping groups of consecutive features
    groupOf = ceil((1:d)' / groupSize);

    if isfield(opts, 'A0')
        A = opts.A0;
    else
        rng(seed);
        A = initScale * randn(d, r);
    end

    lossHistory = zeros(maxIter + 1, 1);
    for t = 1:maxIter
        [lossHistory(t), grad] = gncaObjective(A, S, C, groupOf, lambda, gam, n);
        A = A - eta * grad;                         % Eq. (25)
    end
    lossHistory(maxIter + 1) = gncaObjective(A, S, C, groupOf, lambda, gam, n);

    importance = sqrt(sum(A.^2, 2));                % Eq. (26)
    [~, ranking] = sort(importance, 'descend');     % Eq. (27): keep ranking(1:k)
end

% -------------------------------------------------------------------------
function [J, grad] = gncaObjective(A, S, C, groupOf, lambda, gam, n)
    Z  = S * A;                                     % Eq. (19)
    sq = sum(Z.^2, 2);
    D  = max(bsxfun(@plus, sq, sq') - 2*(Z*Z'), 0);
    D(1:n+1:end) = Inf;                             % p_ii = 0

    E = exp(-bsxfun(@minus, D, min(D, [], 2)));     % Eq. (20), numerically stable
    P = bsxfun(@rdivide, E, sum(E, 2));
    q = sum(P .* C, 2);                             % Eq. (21)

    RG = 0;  dRG = zeros(size(A));                  % Eq. (18)
    for g = 1:max(groupOf)
        idx = (groupOf == g);  m = sum(idx);
        dev = bsxfun(@minus, A(idx,:), mean(A(idx,:), 1));
        RG  = RG + sum(dev(:).^2) / m;
        dRG(idx,:) = (2/m) * dev;                   % Eq. (24), left part
    end

    J = -mean(q) + lambda * sum(A(:).^2) + gam * RG;   % Eq. (22)

    if nargout > 1
        % Eq. (23): sum_ij w_ij*delta_ij*delta_ij'*A, w_ij = p_ij*(c_ij - q_i),
        % evaluated without forming the pairwise differences
        W  = P .* bsxfun(@minus, C, q);
        WZ = bsxfun(@times, sum(W, 2) + sum(W, 1)', Z) - W*Z - W'*Z;
        grad = (2/n) * (S' * WZ) + 2*lambda*A + gam*dRG;   % Eq. (24)
    end
end

% -------------------------------------------------------------------------
function v = getOpt(s, name, default)
    if isfield(s, name), v = s.(name); else, v = default; end
end
