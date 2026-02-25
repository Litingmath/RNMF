function [H, W] = constructHW(fea, p,opts)

% Each row of H consists of a hyper edge.
% Each column of H means the sample is used to consist of the corresponding
% hyper edge.

[nSmp, ~] = size(fea);
G = zeros(nSmp*(p+1),3);

% dist = EuDist2(fea); %获取样本之间的欧氏距离； fea行表示样本，列表示特征
dist2=pdist(fea);
dist = squareform(dist2);%
D = dist.^2;
sigma = mean(mean(dist));  %The bandwidth parameter σ^2
%sigma=sqrt(2);
%sigma=2;
A = exp(D/(-sigma.^2));

dump = zeros(nSmp, p+1); %存储p+1最邻近的样本之间的距离
idx = dump;  %存储p+1最邻近的样本的索引

for j = 1:p+1   %找出与每一个样本最邻近的p+1个样本之间的距离及对应的索引，p=p+1的原因是每个样本是自己最邻近的，另外找出p个其余邻近的
    [dump(:,j),idx(:,j)] = min(dist,[],2);  %返回列维上的最小值，即每一行的最小值
    temp = (idx(:,j)-1)*nSmp+[1:nSmp]';
    dist(temp) = 1e100;
end

G(1:nSmp*(p+1),1) = repmat([1:nSmp]',[p+1,1]);
G(1:nSmp*(p+1),2) = idx(:); % idx：前nSmp个位置中存储的是与每个样本最邻近的样本的索引，接着存储第2邻近的......
G(1:nSmp*(p+1),3) = 1;

H = sparse(G(:,1),G(:,2),G(:,3),nSmp,nSmp); %稀疏存储，去掉重复的，如G(:,1)=[1 1],G(:,2)=[2 3],G(:,3)=[1 1]，返回(1,2)       1
if isfield(opts, 'method')  && strcmp(opts.method,'PNLP_SNMF_modify')
    H=full(H);
    d=sort(dist2);
   k=max(round(length(dist2)*0.01),1);
   dtk=d(k);
   H=H+(H==0).*(H.* (dist<dtk));
   H=sparse(H);
end
W = diag(sum(A.*H'));  %H的转置表示超图， W=（sum(A(:,1).*H(:,1)),sum(A(:,2).*H(:,2)),sum(A(:,n).*H(:,n))）表示原文中的（6）式，与定义不符，Wjj=sum（W（:,j）.*H(:,j)）