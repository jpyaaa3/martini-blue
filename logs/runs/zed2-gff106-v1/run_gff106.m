folders=dir('inputs/*_*'); folders=folders([folders.isdir]);
assert(numel(folders)==106);
lum=@(a) floor((4899*double(a(:,:,1))+9617*double(a(:,:,2))+1868*double(a(:,:,3))+8192)/16384);
for i=1:numel(folders)
   key=folders(i).name; base=fullfile('inputs',key); dest=fullfile('outputs',key);
   if ~isfolder(dest), mkdir(dest); end
   a=imread(fullfile(base,'left.png')); target=lum(imread(fullfile(base,'ref.png')));
   for geo=["wet","clean"]
      b=imread(fullfile(base,geo+".png")); v=imread(fullfile(base,geo+"_valid.png"))>0;
      imgs=cat(4,a,b); invalid=repmat(~v,1,1,3);
      f=GFF(imgs); f(invalid)=a(invalid); imwrite(f,fullfile(dest,geo+".png"));
      if geo=="clean"
         prefer=v & abs(lum(b)-target)<abs(lum(a)-target);
         f=GFF_open(imgs,prefer); f(invalid)=a(invalid); imwrite(f,fullfile(dest,'hint.png'));
      end
   end
   if mod(i,10)==0 || i==106, fprintf('%d/106\n',i); end
end
