function [revS, Dv, L] = MHPCP(X,Z,opts)
%revS：最终的相似矩阵或者说权重矩阵
%Dv:  Laplacian matrix中的D
%L： Laplacian matrix L=Dv-revS
p = opts.p;
mu = opts.mu;
view = length(X);
nSmp=size(Z,1);
revS = cell(1,view);
Dv = cell(1,view);
L = cell(1,view);
Pv0_flag=0;
if isfield(opts,'Pv0')
    Pv0_flag=opts.Pv0;
end
method='';
if isfield(opts,'method')
    method=opts.method;
end

for i=1:view
    if isfield(opts,'S')
        S=opts.S;
    else
        
        [H, W] = constructHW(X{i},p,opts);
        
        invDe = diag(1./sum(H,2));
        
        S = H'*W*invDe*H;
        S=(S+S')/2;
    end
    if strcmp(method,'PNLP_SNMF_modify')
        %约束传播
        gd = full(sum(S,2)); %W按行求和
        d_mhalf = spdiags(gd.^-.5,0,nSmp,nSmp);
        LL = d_mhalf*S*d_mhalf;
        F=mu*Z+(1-mu)*(LL*Z+Z*LL);
        idx = (F>=0);
        S=(F+S).*idx+(1+F).*S.*(~idx);
        %收缩至0-1区间，
        diag_S = diag(S);
        diag_S_half = diag(diag_S.^(-0.5));
        S = diag_S_half*S*diag_S_half;
        S = (S + S') / 2;
        revS{i}=S;
        
    else
        revS{i} = reviseHyperW(S,Z,mu,Pv0_flag);
        
        diag_revS = diag(revS{i});
        diag_revS_half = diag(diag_revS.^(-0.5));
        tmp_resS = diag_revS_half*revS{i}*diag_revS_half;
        revS{i} = (tmp_resS + tmp_resS') / 2;
    end
    Dv{i} = diag(sum(revS{i},1));
    L{i} = Dv{i} - revS{i};
    
    
end






function reW = reviseHyperW(W, Z, alpha,Pv0_flag)
% W：超图中的初始相似矩阵，权重矩阵
% Z：初始的成对约束矩阵
% alpha：mu
cp_num = 30;

n = size(W,1);  %获取样本数
gd = full(sum(W,2)); %W按行求和
d_mhalf = spdiags(gd.^-.5,0,n,n);
L = d_mhalf*W*d_mhalf;

if(Pv0_flag==1)
    Fv = 2*rand(size(W))-1;
    Fh = 2*rand(size(W))-1;
else
    Fv=Z;
    Fh=Z;
end
for i=1:cp_num
    %     alpha=min(max(length(find(abs(Fv)>0.5))/(n^2),0.01),0.99);
    %     Fv = alpha*L*Fv + (1-alpha)*Z;
    Fv =  (1-alpha)*L*Fv + alpha*Z;
end

for i=1:cp_num
    %     alpha=min(max(length(find(abs(Fh)>0.5))/(n^2),0.01),0.99);
    Fh =  (1-alpha)*Fh*L + alpha*Fv;
end

% F = Fh;


if(Pv0_flag==1)
    F = Fh;
else
    F=Fv;
end

idx = (F>=0);
diagW = diag(W);
W_ii = repmat(diagW,1,n);
reW = ((W_ii-(1-F).*(W_ii-W)) .* idx) +  (((1+F).*W) .* (~idx));








