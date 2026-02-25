function Z = get_Z(indices,Y,n)
%indices:标签数据索引
%Y:所有实验数据的真实标签信息

count=length(indices);
Z = zeros(length(Y));
for i = 1:count
    a = indices(i);    %%% location of labeled data point
    for j = i+1:count
        b = indices(j);
        if Y(a)==Y(b)
           Z(a,b)=1;
        elseif(n~=0)
           Z(a,b)=-1;
        end
    end
end
Z = (Z+Z');
Z = Z + eye(length(Y));
end

