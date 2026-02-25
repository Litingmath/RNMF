function [F_final, obj_record] = LCP_ANSRNMF(X,Y,indices,opts)
% X：样本数据,行表示特征，列表示样本
% Y:所有样本对应的标签信息，用行向量或者列向量表示



k = length(unique(Y));  % class number
[m,n] = size(X);  % sample number
p=opts.p;
alpha= opts.alpha; % hyperparameter  图正则参数
beta= opts.beta;  % hyperparameter  预测标签与真实标签相等的参数


epsilon=opts.epsilon;

maxIter=opts.maxIter;
obj_record=zeros(maxIter,1);


S=zeros(1,n);
S(indices)=1;
S=diag(S);

%构造真实标签矩阵，没有标签信息的设置为0
Y_matrix=get_Y_2_matrix(indices,Y,n,k);


Z=get_Z(indices,Y,n);
opts.Z=Z;


nr=k;
P=p;
[~, W, evs,F,flag_concomp] = CAN(X, nr,P);

W(find(Z==1))=1;
W(find(Z==-1))=0;

opts.S=W;
X_view{1}=X';
%%%% Pairwise Constraints Propagation  %%%%
[W,Dw, L] = MHPCP(X_view,Z,opts);
W=W{1};
Dw=Dw{1};
L=L{1};





nIter=0;



if isfield(opts,'Ub')
    U=opts.Ub;
    Z=opts.Zb;
    F=opts.Fb;
else
    U=rand(m,k);
    Z=rand(k,k);
    F=rand(n,k);
end


while nIter<maxIter
    
    E=X-U*Z'*F';
    E1=sqrt(sum(E.^2,1));
    %     E2=sqrt(1+sum(U.^2,1));
    E2=sqrt(1+E1.^2);
    WE=max(2.*E1.*E2,epsilon);
    WE=diag(1./WE);
    WE=sparse(WE);   %
    
    
    U_numerator=X*WE*F*Z;
    U_denominator=U*Z'*F'*WE*F*Z;
    U=U_numerator./max(U_denominator,1e-10).*U;
    
    Z_numerator=F'*WE*X'*U;
    Z_denominator=F'*WE*F*Z*U'*U;
    Z=Z_numerator./max(Z_denominator,1e-10).*Z;
    
    
    
    F_numerator=WE*X'*U*Z'+alpha*W*F+beta*S*Y_matrix;
    F_denominator=WE*F*Z*U'*U*Z'+alpha*Dw*F+beta*S*F;
    F=F_numerator./max(F_denominator,1e-10).*F;
    
    
    
    nIter=nIter+1;
    
end

E=X-U*Z'*F';
E1=sqrt(sum(E.^2,1));
FR=sum(log(E1+sqrt(1+E1.^2)))+ alpha*trace(F'*L*F)+beta*trace((F-Y_matrix)'*S*(F-Y_matrix));


F_final = NormalizeK(F);
obj=FR;



end


function [K] = NormalizeK(K) %按列标准化
n = size(K,2);
norms = max(1e-15,sqrt(sum(K.^2,1)))';
K = K*spdiags(norms.^-1,0,n,n);
end

