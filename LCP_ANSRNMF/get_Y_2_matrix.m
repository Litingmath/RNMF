function Y_matrix = get_Y_2_matrix(indices,Y,n,k)
%构造真实标签矩阵，没有标签信息的设置为0
count=length(indices);
Y_matrix = zeros(n,k);
for i = 1:count
    a = indices(i);    %%% location of labeled data point
    Y_matrix(a,Y(a))=1;
    
end

end

