%% input:
%     data_e:  existing data
%     ori_new_data: initialization of latent representation,
%     los_mark: index of missing data
%     options: the struct of parameters
%%
%% output:
%      new_data: latent representation,clustering resuts can be directly obtained from new_data      
%      J: value of the CRGIMC objective
%%

%% 目标函数：min _{Uv,U}sum_{v=1}^V||Xv-Xv((Mv'U'UMv)\odot Av)||_F^2+\alpha tr(UvLvUv')+\beta ||Mv'U'UMv-Uv'Uv||_F^2, s.t. UvUv'=Iv, U>=0.   new_data = U
%%  通过余弦计算样本的相似度, 样本的模（二范数）被归一化为1
%% 自表示时只使用自身而外的样本
%% 使用规则化的Laplacian矩阵 也可不规则化Laplacian矩阵
%% 加入约束 min||Mv'U'UMv-Uv'Uv||_F^2
%% 使用各个视图NMF结果的平均值作为初始的聚类结果，即new_data  与CRGIMC16的差别仅在于指定了new_data的初始化值
%% 优化时使用乘法准则基础上开四次方

%% 与CRGIMC19相对应，与CRGIMC19相比，计算Laplacian矩阵有变化，使用了K近邻

function [new_data,J,spa] = CRGIMC23(data_e,los_mark,options)
% [~,data_num] = size(data{1});

bef = whos;

alpha = options.alpha;
beta = options.beta;
maxiter = options.maxiter;
stoperr = options.stoperr;
new_dim = options.new_dim;
data_num = options.data_num;
 k = options.k;  %%近邻数

% view_num = length(data_e);
view_num = length(data_e);
% [new_dim,data_num] = size(ori_new_data);
dim = zeros(1,view_num); %记录每个视角维数的向量
ext_num = zeros(1,view_num); %记录每个视角存在样本数量
tq_l = cell(1,view_num);  %缺失提取矩阵 
tq_e = cell(1,view_num);  %存在提取矩阵
tq_r = cell(1,view_num);  %自表示提取矩阵，选择自表示样本，只将除自身而外的存在样本作为表示基
% kz_l = cell(1,view_num); %缺失扩展矩阵
% kz_e = cell(1,view_num); %存在扩展矩阵

U = cell(1,view_num); %每个视图的嵌入矩阵
W_e = cell(1,view_num); %每个视角的存在样本的相似矩阵
D = cell(1,view_num);
L = cell(1,view_num);
D_e = cell(1,view_num);
L_e = cell(1,view_num);
W = cell(1,view_num); %每个视角的所有样本的相似矩阵
temp5 = cell(1,view_num);
temp6 = cell(1,view_num);
alphav = zeros(1,view_num);
betav = zeros(1,view_num);
tot_mark = 1:data_num;   %总数据标签
% clu_re = cell(1,view_num);
% data_e = cell(1,view_num); %每个视角的存在样本矩阵
% data_l = cell(1,view_num);  %每个视角的缺失样本矩阵
nmf_re = cell(1,view_num);
ori_new_data = zeros(new_dim,data_num);

for view_mark = 1:view_num    
    [dim(view_mark),ext_num(view_mark)] = size(data_e{view_mark});
%     sum_dim = sum_dim+dim(view_mark);
    los_mark{view_mark} = sort(los_mark{view_mark});  %将缺失样本的标签按顺序排列
     tq_e{view_mark} = eye(data_num);
     tq_e{view_mark}(:,los_mark{view_mark}) = [];
     ext_mark = setdiff(tot_mark,los_mark{view_mark});
     tq_l{view_mark} = eye(data_num);
     tq_l{view_mark}(:,ext_mark) = [];
     tq_r{view_mark} = ones(ext_num(view_mark),ext_num(view_mark))-eye(ext_num(view_mark));
%      l_num = length(los_mark{view_mark}); %每个视角缺失样本的个数
%      e_num = data_num - l_num;  %每个视角存在样本的个数
     data_e{view_mark} = data_e{view_mark}*diag(diag(data_e{view_mark}'*data_e{view_mark}).^(-0.5)); %%%将存在样本归一化，使得每一样本的模为1
   %  W_e{view_mark} = data_e{view_mark}'*data_e{view_mark};%%由存在样本的内积计算每个视角的相似矩阵,W为对称阵 
   
   
      W_e{view_mark} = zeros(ext_num(view_mark),ext_num(view_mark));   
    tempD3 = data_e{view_mark}'*data_e{view_mark};%%为计算DIS设置的临时矩阵3
    tempD1 = repmat(diag(tempD3),1,ext_num(view_mark)); %%为计算DIS设置的临时矩阵1
    tempD2 = repmat(diag(tempD3)',ext_num(view_mark),1);%%为计算DIS设置的临时矩阵2
    DIS = tempD1+tempD2-2*tempD3;  %%由嵌入矩阵new_data计算距离矩阵  
       [~,index] = sort(DIS);   %  arrange the distance 
      W_e{view_mark}(sub2ind(size(W_e{view_mark}),index(2:(k+1),:),repmat((1:ext_num(view_mark)),k,1)))=1;
      W_e{view_mark} = max(W_e{view_mark},W_e{view_mark}');
      
      
     temp5{view_mark} = W_e{view_mark};
     D_e{view_mark} = diag(sum(W_e{view_mark},1));     
%      L_e{view_mark} =  D_e{view_mark} - W_e{view_mark};

     W_e{view_mark} = D_e{view_mark}^(-0.5)*W_e{view_mark}*D_e{view_mark}^(-0.5);
%      L_e{view_mark} = D_e{view_mark}^(-0.5)*L_e{view_mark}*D_e{view_mark}^(-0.5);
     D_e{view_mark} = eye(ext_num(view_mark));
     L_e{view_mark} = D_e{view_mark} - W_e{view_mark};  %% 规则化的Laplacian矩阵
      
     
%      W{view_mark} = tq_e{view_mark}*W_e{view_mark}*tq_e{view_mark}'; %%所有样本的相似度矩阵，对应缺失样本的行和列均设为0
%      D{view_mark} = tq_e{view_mark}*D_e{view_mark}*tq_e{view_mark}';
%      L{view_mark} =  tq_e{view_mark}*L_e{view_mark}*tq_e{view_mark}';
     

%      D1= diag(sum(W{view_mark},1));
%      D2= diag(sum(W{view_mark},2));
%      DD{view_mark} = D1 + D2;
%      WW{view_mark} = W{view_mark} + W{view_mark}';
     alphav(view_mark) = alpha*dim(view_mark)/data_num;    
     betav(view_mark) = beta*dim(view_mark)/data_num; 
     
     
     [~,nmf_re{view_mark}] = nnmf(data_e{view_mark},new_dim);
     ori_new_data = ori_new_data+nmf_re{view_mark}*tq_e{view_mark}';
end
% lambda = lambda*data_num/new_dim;

% beta = beta/data_num;
 ori_new_data =  ori_new_data/view_num+0.1*ones(new_dim,data_num);

%%%%将嵌入矩阵设为初始值
new_data = ori_new_data;  
% data = data_t;
%%%%

% temp3 = ones(new_dim,1);
% temp4 = ones(data_num,1);

J = zeros(maxiter,1);
for it_mark = 1:maxiter   %%迭代求解
    temp1 = zeros(new_dim,data_num); %为计算new_data设置的临时变量1
    temp2 = zeros(new_dim,data_num); %为计算new_data设置的临时变量2
    temp_tao = 0;
     for view_mark = 1:view_num
         temp6{view_mark} = tq_e{view_mark}'*new_data'*new_data*tq_e{view_mark};
         %%%%% 通过特征值分解，求解Uv
         [temp_vec,temp_val] = eig(alphav(view_mark)*L_e{view_mark}-2*betav(view_mark)*temp6{view_mark});
          value = diag(temp_val);
%             value = real(value);
          [~,index] = sort(value);
          sort_vec = temp_vec(:,index);
          U{view_mark} = sort_vec(:,1:new_dim)';
         %%%%%
        
%         temp7 = new_data'*new_data*tq_e{view_mark};
        temp8 = (abs(U{view_mark}'*U{view_mark})+U{view_mark}'*U{view_mark})/2;
        temp9 = (abs(U{view_mark}'*U{view_mark})-U{view_mark}'*U{view_mark})/2;
%         temp_tao = temp_tao + 4*temp4'*temp5-2*temp4'*temp6'*new_data*temp5-2*temp4'*temp5*new_data'*temp6-2*alphav(view_mark)*temp4'*L{view_mark};
%         temp1 = temp1+4*new_data*tq_e{view_mark}*temp8*tq_e{view_mark}'+2*temp6*temp7*temp9*tq_e{view_mark}'+2*new_data*tq_e{view_mark}*temp9*tq_e{view_mark}'*new_data'*temp6+2*alphav(view_mark)*new_data*W{view_mark};
%         temp2 = temp2+4*new_data*tq_e{view_mark}*temp9*tq_e{view_mark}'+2*temp6*temp7*temp8*tq_e{view_mark}'+2*new_data*tq_e{view_mark}*temp8*tq_e{view_mark}'*new_data'*temp6+2*alphav(view_mark)*new_data*D{view_mark};
        temp1 = temp1+4*new_data*tq_e{view_mark}*(temp5{view_mark}.*tq_r{view_mark})*tq_e{view_mark}'+4*betav(view_mark)*new_data*tq_e{view_mark}*temp8*tq_e{view_mark}';
        temp2 = temp2+2*new_data*tq_e{view_mark}*((temp6{view_mark}.*tq_r{view_mark})*temp5{view_mark}.*tq_r{view_mark})*tq_e{view_mark}'...
            +2*new_data*tq_e{view_mark}*(temp5{view_mark}*(temp6{view_mark}.*tq_r{view_mark}).*tq_r{view_mark})*tq_e{view_mark}'...
            +4*betav(view_mark)*new_data*tq_e{view_mark}*temp6{view_mark}*tq_e{view_mark}'+4*betav(view_mark)*new_data*tq_e{view_mark}*temp9*tq_e{view_mark}';
     end
     

        %%%%乘法算法更新嵌入矩阵(即聚类结果矩阵)
%         tao = temp_tao/new_dim;
%         tao2 = (abs(tao)+tao)/2;
%         tao1 = (abs(tao)-tao)/2;
        temp2(abs(temp2)<1e-10) = 1e-10;
    %    temp2(temp2==0) = 1;
%        new_data = new_data.*sqrt(temp1./temp2);  %%乘法准则基础上开根号
       new_data = new_data.*((temp1./temp2).^(1/4));  %%乘法准则基础上开四次方
%         new_data = new_data.*temp1./temp2;
        %%%%
    
    
    for view_mark = 1:view_num
        J(it_mark) = J(it_mark)+trace((data_e{view_mark}-data_e{view_mark}*((tq_e{view_mark}'*new_data'*new_data*tq_e{view_mark}).*tq_r{view_mark}))...
            *(data_e{view_mark}-data_e{view_mark}*((tq_e{view_mark}'*new_data'*new_data*tq_e{view_mark}).*tq_r{view_mark}))')...
            +alphav(view_mark)*trace(U{view_mark}*L_e{view_mark}*U{view_mark}')...
            +betav(view_mark)*trace((temp6{view_mark}-U{view_mark}'*U{view_mark})'*(temp6{view_mark}-U{view_mark}'*U{view_mark}));
    end
% %     J(it_mark) = J(it_mark) + alpha*trace(new_data*LL*new_data')+gama*trace(W'*W);
    if it_mark>=2 && abs((J(it_mark)-J(it_mark-1))/J(it_mark-1))< stoperr        %% 收敛则结束本次迭代
          break;
    end
end
%  for data_mark = 1:data_num
%      new_data(:,data_mark) = new_data(:,data_mark)/max(norm(new_data(:,data_mark)),1e-10); %%把每一样本潜在表示的2范数化为1
%  end

%  %%%%把每一样本潜在表示的2范数化为1
%     norm_new_data = repmat(sqrt(sum(new_data.*new_data)),size(new_data,1),1);
%     %%avoid divide by zero
%    norm_new_data = max(norm_new_data,1e-10);
% %   norm_new_data(norm_new_data==0) = 1;
%    new_data = new_data./norm_new_data;
%  %%%%
% 
%  %%%%%嵌入矩阵每一行的2范数化为1   BBC  BBC_Sport使用
%     norm_new_data = repmat(sqrt(sum(new_data.*new_data,2)),1,size(new_data,2));
%     %%avoid divide by zero
%    norm_new_data = max(norm_new_data,1e-10);
%    new_data = new_data./norm_new_data;
%  %%%%%
 
 aft = whos;

aaa = aft.bytes;
bbb = bef.bytes;

spa = aaa - bbb;