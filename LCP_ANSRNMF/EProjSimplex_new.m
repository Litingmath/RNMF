function [x,ft] = EProjSimplex_new(v, k)

%对应论文A New Simplex Sparse Learning Model to Measure Data Similarity for
%Clustering Jin Huang, Feiping Nie, Heng Huang ∗
%% Problem
%
%  min  1/2 || x - v||^2
%  s.t. x>=0, 1'x=1
%

if nargin < 2
    k = 1;
end;

ft=1;
n = length(v);

v0 = v-mean(v) + k/n;%对应论文中u
%vmax = max(v0);
vmin = min(v0);%vmin= min(v)- mean(v)+k/n
if vmin < 0%
    f = 1;
    lambda_m = 0;
    while abs(f) > 10^-10
        v1 = v0 - lambda_m;%对应论文公式(23)
        posidx = v1>0;
        npos = sum(posidx);
        g = -npos;
        f = sum(v1(posidx)) - k;
        lambda_m = lambda_m - f/g;
        ft=ft+1;
        if ft > 100
            x = max(v1,0);
            break;
        end;
    end;
    x = max(v1,0);

else
    x = v0;
end;