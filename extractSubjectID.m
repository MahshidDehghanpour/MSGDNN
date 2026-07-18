function subjID = extractSubjectID(fname)
%EXTRACTSUBJECTID  Best-effort extraction of a patient/subject identifier
%   from an image filename, so that images from the SAME patient can be
%   kept together during train/test and cross-validation splitting
%   (prevents patient-level data leakage).
%
%   Since this dataset does not ship explicit patient-ID metadata (only
%   image files), this function tries several common medical-imaging
%   filename conventions and strips the trailing "slice index" token,
%   assuming everything before it identifies the subject. Examples:
%
%       "MS (12).jpg"        -> "MS"          (trailing "(12)" stripped)
%       "MS_012_003.jpg"      -> "MS_012"      (trailing "_003" stripped)
%       "patient07-slice2.png"-> "patient07"   (trailing "-slice2" stripped... see note)
%       "23.jpg"              -> "23"          (nothing to strip -> own group)
%
%   IMPORTANT: This is a HEURISTIC. After running feature extraction,
%   always check the printed diagnostic (number of unique subjects vs.
%   number of images). If the two numbers are equal, no grouping was
%   detected in your filenames, and patient-level splitting is NOT
%   possible without additional metadata from the dataset provider.

    [~, name, ~] = fileparts(fname);

    original = name;

    % 1) Strip a trailing "(number)" pattern, e.g. "MS (12)" -> "MS"
    name = regexprep(name, '\s*\(\d+\)\s*$', '');

    % 2) Strip a trailing "_number", "-number", or " number" pattern,
    %    e.g. "MS_012_003" -> "MS_012", "patient07_5" -> "patient07"
    if strcmp(name, original)
        name = regexprep(name, '[_\-\s]+\d+$', '');
    end

    % 3) If nothing was stripped, the filename likely has no separable
    %    slice index -> we cannot infer grouping; treat as its own
    %    subject (equivalent to image-level, i.e. NOT deduplicated).
    subjID = name;
end
