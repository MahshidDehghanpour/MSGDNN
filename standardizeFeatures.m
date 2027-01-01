function [Xtr, varargout] = standardizeFeatures(Xtr, varargin)
%STANDARDIZEFEATURES  Z-score features with the TRAINING statistics only.
%   [XtrS, XteS] = standardizeFeatures(Xtr, Xte)
%   The same mean and standard deviation are applied to every further input
%   (validation or test features), as described in Sections 3.2 and 4.3.
    mu = mean(Xtr, 1);
    sd = std(Xtr, 0, 1);
    sd(sd == 0) = 1;                 % constant features stay at zero
    f = @(X) bsxfun(@rdivide, bsxfun(@minus, X, mu), sd);
    Xtr = f(Xtr);
    varargout = cellfun(f, varargin, 'UniformOutput', false);
end
