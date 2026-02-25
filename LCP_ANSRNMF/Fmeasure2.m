function [Entropy,Purity,FMeasure,Accuracy] = Fmeasure2(P,C)
% P为人工标记簇
% C为聚类算法计算结果
N = length(C);% 样本总数
p = unique(P);
% c = unique(C);
% tabulate(C)
P_size = length(p);% 人工标记的簇的个数
% C_size = length(c);% 算法计算的簇的个数
C_size=P_size;
% Pid,Rid：非零数据：第i行非零数据代表的样本属于第i个簇
Pid = double(ones(P_size,1)*P == p'*ones(1,N) );
% Cid = double(ones(C_size,1)*C == c'*ones(1,N) );
Cid = double(ones(P_size,1)*C == p'*ones(1,N));
CP = Cid*Pid';%P的第i类和C的第j类的交集个数,C*P
% [assignment] = munkres(-CP);
[assignment_max] = munkres_max(CP);
%%munkres等同munkres_max
%%
% set1=find(Pid(2,:)==1);
% set2=find(Cid(1,:)==1);
% intersect(set1,set2)
%%
Pj = sum(CP,1);% 行向量，P在C各个簇中的个数;P的第i类在C各类中的个数的总和
Ci = sum(CP,2);% 列向量，C在P各个簇中的个数;C的第i类在P各类中的个数的总和

precision = CP./( Ci*ones(1,P_size) );
recall = CP./( ones(C_size,1)*Pj );
% recall = CP./( ones(P_size,1)*Pj );
F = 2*precision.*recall./(precision+recall);
F(isnan(F))=0;
% 得到一个总的F值
FMeasure = sum( (Pj./sum(Pj)).*max(F) );
% Accuracy = sum(max(CP,[],2))/N;
Accuracy= sum(CP(assignment_max))/N;
%得到聚类效果 Entropy和Purity
C_i=Ci';
[e1,p1]=EnAndPur(CP ,C_i);
Entropy=e1;
Purity=p1;
end
