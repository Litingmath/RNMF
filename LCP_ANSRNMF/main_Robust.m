clear
clc


load COIL20
k_i=20;
dataset_name='COIL20';

fea = NormalizeFea(fea);  %fea行表示样本，列表示特征

fulldata = fea';%fulldata=D*N :行表示特征，列表示样本
Trans_fulldata=fea;

per = 0.2;  %每个类中标签数据比率

repeated_number=10;




num=1;
for k=k_i
    
    disp(sprintf('%s# of classes: %g',dataset_name,k))
    for nter=1:repeated_number
        %% generate data and label's subset
        
        %..datasub:子集，行为特征，列为样本
        %..subN:子集中样本的个数
        %..labelsub 子集样本的标签
        %..Trans_datasub: datasub的转置
        [datasub,subN,labelsub,Trans_datasub,clist]=loadsub(fulldata,gnd,k); %保留该函数，备用
        %         labeled_num=per*k;
        
        
        
        %% each datasub repeats 10 trails
        
        % separate into train and test datasets
        indices=findlabels(per,labelsub,k); %获取标签数据的索引
        traindata = Trans_datasub(indices,:); %获取标签数据
        trainlabel = labelsub(indices); %获取标签数据的标签
        ind=[1:1:subN];
        ind(indices)=[]; %获取测试数据的索引
        testdata= Trans_datasub(ind,:);   %获取测试数据
        testlabel=labelsub(ind); %获取测试数据的标签
        testnum=size(testdata,1);
        
        %将有标签的数据排前，无标签的数据排后面，以防有算法需要如此排列
        datasub=[traindata; testdata]';
        labelsub=[trainlabel;testlabel];
        indices=[1:length(trainlabel)];
        
        

        [m,n] = size(datasub);  %m 特征个数 n 样本个数
        Ub=rand(m,k);
        Zb=rand(k,k);
        Fb=rand(n,k);
        
        %% our_robust
        options = [];
        options.Ub=Ub;
        options.Zb=Zb;
        options.Fb=Fb;
        options.maxIter = 200;
        options.alpha = 100; %图正则 100
        options.beta = 100;  %预测标签与真实标签之差 100
        options.gamma=100;  % hyperparameter  更新邻接矩阵
        options.epsilon =10^-10;
        if isequal(dataset_name,'Reuters21578')
            options.p = 9;
        elseif isequal(dataset_name,'MSRA25')
            options.p = 9;
        elseif isequal(dataset_name,'Mpeg7_uni')
            options.p = 9;
        elseif isequal(dataset_name,'YaleB')
            options.p = 2;
        else
            options.p = 4;
        end
        options.mu=min(0.55+per,0.9); %options.mu=0.2;
        options.method='PNLP_SNMF_modify';
        [V_final, obj_record] = LCP_ANSRNMF(datasub,labelsub,indices,options);
        
        [V_max,label16] = max(V_final,[],2); %获取最终的分类结果
        label16(indices)=[];
        [EntropyO2,PurityO2,FMeasureO2,AccuracyO2] = Fmeasure2(testlabel',label16');
        NMI = nmi2(testlabel',label16');
        disp(sprintf('ACC: %g',AccuracyO2))
        
    end
    
    num=num+1;
end



