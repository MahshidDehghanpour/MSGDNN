function M = computeMetrics(yTrue, yPred, numClasses)
%COMPUTEMETRICS  Accuracy and macro-averaged one-vs-rest metrics (in %).
%   Precision, recall (sensitivity), specificity and F1-score are computed
%   for each class against the others and then averaged with equal weight
%   (Section 4.2). Rows of M.confusion are true classes.
    yTrue = double(yTrue(:));  yPred = double(yPred(:));
    CM = accumarray([yTrue yPred], 1, [numClasses numClasses]);
    TP = diag(CM);  FP = sum(CM, 1)' - TP;  FN = sum(CM, 2) - TP;
    TN = sum(CM(:)) - TP - FP - FN;
    M.confusion        = CM;
    M.classPrecision   = 100 * TP ./ max(TP + FP, 1);
    M.classRecall      = 100 * TP ./ max(TP + FN, 1);
    M.classSpecificity = 100 * TN ./ max(TN + FP, 1);
    M.classF1          = 100 * 2*TP ./ max(2*TP + FP + FN, 1);
    M.accuracy    = 100 * sum(TP) / sum(CM(:));
    M.precision   = mean(M.classPrecision);
    M.recall      = mean(M.classRecall);
    M.specificity = mean(M.classSpecificity);
    M.f1          = mean(M.classF1);
end
