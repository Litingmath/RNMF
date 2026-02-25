function [assignment] = munkres_max(costMat)
% MUNKRES   Munkres Assign Algorithm
%
% [ASSIGN,COST] = munkres(COSTMAT) returns the optimal assignment in ASSIGN
% with the minimum COST based on the assignment problem represented by the
% COSTMAT, where the (i,j)th element represents the cost to assign the jth
% job to the ith worker.
%
 
% This is vectorized implementation of the algorithm. It is the fastest
% among all Matlab implementations of the algorithm.
 
% Examples
% Example 1: a 5 x 5 example
%{
[assignment,cost] = munkres(magic(5));
[assignedrows,dum]=find(assignment);
disp(assignedrows'); % 3 2 1 5 4
disp(cost); %15
%}
% Example 2: 400 x 400 random data
%{
n=5;
A=rand(n);
tic
[a,b]=munkres(A);
toc                
%}
 
% Reference:
% "Munkres' Assignment Algorithm, Modified for Rectangular Matrices",
% http://csclab.murraystate.edu/bob.pilgrim/445/munkres.html
 
% version 1.0 by Yi Cao at Cranfield University on 17th June 2008
 
assignment = false(size(costMat));
 
costMat(costMat~=costMat)=Inf;
validMat = costMat<Inf;
validCol = any(validMat);
validRow = any(validMat,2);
 
nRows = sum(validRow);
nCols = sum(validCol);
n = max(nRows,nCols);
if ~n
    return
end
     
dMat = zeros(n);
dMat(1:nRows,1:nCols) = costMat(validRow,validCol);
 
%*************************************************
% Munkres' Assignment Algorithm starts here
%*************************************************
 
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%   STEP 1: Subtract the row minimum from each row.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
 dMat = bsxfun(@minus, dMat, max(dMat,[],2));%%dMat的每一行减去dMat对应行最大的元素（按行考虑）
 
%************************************************************************** 
%   STEP 2: Find a zero of dMat. If there are no starred zeros in its
%           column or row start the zero. Repeat for each zero
%**************************************************************************
zP = ~dMat;
starZ = false(n);
while any(zP(:))
    [r,c]=find(zP,1);%% returns the first 1 indices corresponding to the nonzero elements in zP.
    starZ(r,c)=true;
    zP(r,:)=false;
    zP(:,c)=false;
end

while 1%%每循环一次进行一次新旧点替换
%**************************************************************************
%   STEP 3: Cover each column with a starred zero. If all the columns are
%           covered then the matching is maximum
%**************************************************************************
    primeZ = false(n);%%用于记录一次的新旧点替换
    coverColumn = any(starZ);%%提取已被选择的列
    if ~any(~coverColumn)%%判断是否全部列被覆盖
        break
    end
    coverRow = false(n,1);%%假设所有行未被选择
    while 1
        %**************************************************************************
        %   STEP 4: Find a noncovered zero and prime it.  If there is no starred
        %           zero in the row containing this primed zero, Go to Step 5. 
        %           Otherwise, cover this row and uncover the column containing
        %           the starred zero. Continue in this manner until there are no
        %           uncovered zeros left. Save the smallest uncovered value and
        %           Go to Step 6.
        %**************************************************************************
        zP(:) = false;%%用于更换选择
        zP(~coverRow,~coverColumn) = ~dMat(~coverRow,~coverColumn);%%提取没有被选择的列（剔除已被选择的行）
        Step = 6;
        while any(any(zP(~coverRow,~coverColumn)))%如果存在新的可选择点
            [uZr,uZc] = find(zP,1);%%找到第一个可选择点（按列搜索）
            primeZ(uZr,uZc) = true;%%记录新点的位置
            stz = starZ(uZr,:);%%提取新点原先所在的行
            if ~any(stz)%%用于判断新选择的行是否已被选择
                Step = 5;
                break;
            end
            coverRow(uZr) = true;%%标记改行为已选择
            coverColumn(stz) = false;%%取消该行原先选择点的列
            zP(uZr,:) = false;%%取消该行全部的选择
            zP(~coverRow,stz) = ~dMat(~coverRow,stz);%%提取原先选择点所在列（除选择点本身），可以是否存在可替代点
        end
        if Step == 6
            % *************************************************************************
            % STEP 6: Add the minimum uncovered value to every element of each covered
            %         row, and subtract it from every element of each uncovered column.
            %         Return to Step 4 without altering any stars, primes, or covered lines.
            %**************************************************************************
            M=dMat(~coverRow,~coverColumn);%%提取未被选择的列（剔除已选择的行）
            maxval=max(max(M));%%选择M中最大效应点
            if maxval==inf
                return
            end
            dMat(coverRow,coverColumn)=dMat(coverRow,coverColumn)+maxval;%%剔除旧的可行点
            dMat(~coverRow,~coverColumn)=M-maxval;%%产生新的可选择点
        else
            break
        end
    end
    %**************************************************************************
    % STEP 5:
    %  Construct a series of alternating primed and starred zeros as
    %  follows:
    %  Let Z0 represent the uncovered primed zero found in Step 4.
    %  Let Z1 denote the starred zero in the column of Z0 (if any).
    %  Let Z2 denote the primed zero in the row of Z1 (there will always
    %  be one).  Continue until the series terminates at a primed zero
    %  that has no starred zero in its column.  Unstar each starred
    %  zero of the series, star each primed zero of the series, erase
    %  all primes and uncover every line in the matrix.  Return to Step 3.
    %**************************************************************************
    rowZ1 = starZ(:,uZc);%%提取新选择点所在的列
    starZ(uZr,uZc)=true;%%标记新的选择
    while any(rowZ1)%%如果新选择点所在列存在已选择
        starZ(rowZ1,uZc)=false;%%剔除该列旧选择点
        uZc = primeZ(rowZ1,:);%%提取旧点在更新中的行信息
        uZr = rowZ1;%%记录被剔除所在的行
        rowZ1 = starZ(:,uZc);%%提取新选择点（该点的替代点）在旧选择中的列信息
        starZ(uZr,uZc)=true;%%用新点替代旧点
    end
end
%生成标签矩阵
assignment(validRow,validCol) = starZ(1:nRows,1:nCols);
end

%解决标签映射问题不需要计算权重cost，故将其注释
%cost = 0;
%cost = sum(costMat(assignment));