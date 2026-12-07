function k=fspecial(kind,dims,sigma)
if strcmp(kind,'average')
    k=ones(dims);
else
    assert(strcmp(kind,'gaussian') && isequal(dims,11) && sigma==5);
    [x,y]=meshgrid(-5:5); k=exp(-(x.^2+y.^2)/(2*sigma^2));
end
k=k/sum(k(:));
end
