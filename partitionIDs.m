function ids = partitionIDs(splitLevel, numImages, subjectIDs)
%PARTITIONIDS  IDs used to keep images together during partitioning.
%   'image'   : every image is its own unit (spinal MRI dataset; the public
%               files contain no patient identifiers, Section 4.3)
%   'subject' : images with the same subject ID stay on the same side; use
%               this only if reliable patient identifiers are available
    switch lower(splitLevel)
        case 'image'
            ids = cellstr(num2str((1:numImages)', '%06d'));
        case 'subject'
            ids = subjectIDs;
        otherwise
            error('splitLevel must be ''image'' or ''subject''.');
    end
end
