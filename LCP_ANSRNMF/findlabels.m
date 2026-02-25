function indices=findlabels(per,labels,Class)
%input:
%    per:the number of every class
%    labels:the label of the data
%    Class: the number of the Class
%output: the index of the data we select
indices=[];
label_cnt=0;%每一类标签数据数
for i=1:Class
    ind=find(labels==i);%改过，去掉-1
    L=length(ind);
    p=randperm(L);   %随机选取标签数据
    %     p=[1:L];       %按顺序选标签数据
    %     indices=[indices;ind(p(1:per))];
    label_cnt=floor(per*length(ind)); %   由 ceil改成floor，郭洁修改;
    if label_cnt~=0
        indices=[indices;ind(p(1:label_cnt))];
    end
end


