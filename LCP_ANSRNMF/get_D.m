function [D,S] = get_D(indices,Y,n)
%construct the  D and S 
D = zeros(n);
S = zeros(n);
count=length(indices);
for i = 1:count
    a = indices(i);    %%% location of labeled data point
    for j = i+1:count
        b = indices(j);
        if Y(a)~=Y(b)
           D(a,b)=1;
        else
           S(a,b)=0; 
        end
    end
end
D = (D+D');
S = (S+S');
end

