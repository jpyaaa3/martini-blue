function out = imfilter(img,k,mode)
assert(strcmp(mode,'replicate') && isequal(k,rot90(k,2)));
[rows,cols,channels]=size(img);
ry=floor(size(k,1)/2); rx=floor(size(k,2)/2);
iy=min(rows,max(1,(1-ry):(rows+ry))); ix=min(cols,max(1,(1-rx):(cols+rx)));
out=zeros(size(img));
for c=1:channels
    out(:,:,c)=conv2(img(iy,ix,c),k,'valid');
end
end
