function [W,D, L] = constructSG_Gaussian(fea, p,opts)
%采用高斯热核创建简单图(simple graph)，并返回
% W...权重矩阵
% D...diag(sum(W))
% L...D-W

[nSmp, ~] = size(fea);
G = zeros(nSmp*(p+1),3);

% dist = EuDist2(fea); %获取样本之间的欧氏距离； fea行表示样本，列表示特征
dist2=pdist(fea);
dist = squareform(dist2);%

D = dist.^2;
if isfield(opts, 'sigma')
    sigma = opts.sigma; %The bandwidth parameter σ^2
    
else
    sigma = mean(mean(dist));  %The bandwidth parameter σ^2
end

%sigma=sqrt(2);
%sigma=2;
A = exp(D/(-sigma.^2));


dump = zeros(nSmp, p+1); %存储p+1最邻近的样本之间的距离
idx = dump;  %存储p+1最邻近的样本的索引
W=zeros(nSmp);
for j = 1:p+1   %找出与每一个样本最邻近的p+1个样本之间的距离及对应的索引，p=p+1的原因是每个样本是自己最邻近的，另外找出p个其余邻近的
    [dump(:,j),idx(:,j)] = min(dist,[],2);  %返回列维上的最小值，即每一行的最小值
    temp = (idx(:,j)-1)*nSmp+[1:nSmp]';
    dist(temp) = 1e100;
    W(temp)=A(temp);
end

if isfield(opts, 'method')  && strcmp(opts.method,'PNLP_SNMF_modify')
    
    %    d=sort(dist2); %20251014
    %    k=max(round(length(dist2)*0.005),1);
    %    dtk=d(k);
    %    W=W+(W==0).*(A.* (dist<dtk));
    
    %% 20251015添加
    W(find(opts.Z==1))=1;
    W(find(opts.Z==-1))=0;
    
    %% 约束传播
    gd = full(sum(W,2)); %W按行求和
    d_mhalf = spdiags(gd.^-.5,0,nSmp,nSmp);
    L = d_mhalf*W*d_mhalf;
    F=opts.mu*opts.Z+(1-opts.mu)*(L*opts.Z+opts.Z*L);
    idx = (F>=0);
    W=(F+W).*idx+(1+F).*W.*(~idx);
    %收缩至0-1区间，且属于同一类相似性设置为1，不同类为0
    diag_W = diag(W);
    diag_W_half = diag(diag_W.^(-0.5));
    W = diag_W_half*W*diag_W_half;
    W = (W + W') / 2;
    %         idx=find(opts.Z==1);
    %         W(idx)=1;
    %         idx=find(opts.Z==-1);
    %         W(idx)=0;
end

W=(W+W')/2;
D = diag(sum(W,1));
L= D- W;