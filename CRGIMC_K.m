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


function [new_data,J] = CRGIMC_K(data_e,los_mark,options)

alpha = options.alpha;
beta = options.beta;
maxiter = options.maxiter;
stoperr = options.stoperr;
new_dim = options.new_dim;
data_num = options.data_num;
 k = options.k;  %%近邻数


view_num = length(data_e);

dim = zeros(1,view_num); %记录每个视角维数的向量
ext_num = zeros(1,view_num); %记录每个视角存在样本数量
tq_l = cell(1,view_num);  %缺失提取矩阵 
tq_e = cell(1,view_num);  %存在提取矩阵
tq_r = cell(1,view_num);  %自表示提取矩阵，选择自表示样本，只将除自身而外的存在样本作为表示基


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
     data_e{view_mark} = data_e{view_mark}*diag(diag(data_e{view_mark}'*data_e{view_mark}).^(-0.5)); %%%将存在样本归一化，使得每一样本的模为1

   
   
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


     W_e{view_mark} = D_e{view_mark}^(-0.5)*W_e{view_mark}*D_e{view_mark}^(-0.5);
     D_e{view_mark} = eye(ext_num(view_mark));
     L_e{view_mark} = D_e{view_mark} - W_e{view_mark};  %% 规则化的Laplacian矩阵
      
  
     alphav(view_mark) = alpha*dim(view_mark)/data_num;    
     betav(view_mark) = beta*dim(view_mark)/data_num; 
     
     
     [~,nmf_re{view_mark}] = nnmf(data_e{view_mark},new_dim);
     ori_new_data = ori_new_data+nmf_re{view_mark}*tq_e{view_mark}';
end

 ori_new_data =  ori_new_data/view_num+0.1*ones(new_dim,data_num);

%%%%将嵌入矩阵设为初始值
new_data = ori_new_data;  
%%%%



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
          [~,index] = sort(value);
          sort_vec = temp_vec(:,index);
          U{view_mark} = sort_vec(:,1:new_dim)';
         %%%%%
        
%         temp7 = new_data'*new_data*tq_e{view_mark};
        temp8 = (abs(U{view_mark}'*U{view_mark})+U{view_mark}'*U{view_mark})/2;
        temp9 = (abs(U{view_mark}'*U{view_mark})-U{view_mark}'*U{view_mark})/2;
        temp1 = temp1+4*new_data*tq_e{view_mark}*(temp5{view_mark}.*tq_r{view_mark})*tq_e{view_mark}'+4*betav(view_mark)*new_data*tq_e{view_mark}*temp8*tq_e{view_mark}';
        temp2 = temp2+2*new_data*tq_e{view_mark}*((temp6{view_mark}.*tq_r{view_mark})*temp5{view_mark}.*tq_r{view_mark})*tq_e{view_mark}'...
            +2*new_data*tq_e{view_mark}*(temp5{view_mark}*(temp6{view_mark}.*tq_r{view_mark}).*tq_r{view_mark})*tq_e{view_mark}'...
            +4*betav(view_mark)*new_data*tq_e{view_mark}*temp6{view_mark}*tq_e{view_mark}'+4*betav(view_mark)*new_data*tq_e{view_mark}*temp9*tq_e{view_mark}';
     end
     

        %%%%乘法算法更新嵌入矩阵(即聚类结果矩阵)
        temp2(abs(temp2)<1e-10) = 1e-10;
       new_data = new_data.*((temp1./temp2).^(1/4));  %%乘法准则基础上开四次方
        %%%%
    
    
    for view_mark = 1:view_num
        J(it_mark) = J(it_mark)+trace((data_e{view_mark}-data_e{view_mark}*((tq_e{view_mark}'*new_data'*new_data*tq_e{view_mark}).*tq_r{view_mark}))...
            *(data_e{view_mark}-data_e{view_mark}*((tq_e{view_mark}'*new_data'*new_data*tq_e{view_mark}).*tq_r{view_mark}))')...
            +alphav(view_mark)*trace(U{view_mark}*L_e{view_mark}*U{view_mark}')...
            +betav(view_mark)*trace((temp6{view_mark}-U{view_mark}'*U{view_mark})'*(temp6{view_mark}-U{view_mark}'*U{view_mark}));
    end
    if it_mark>=2 && abs((J(it_mark)-J(it_mark-1))/J(it_mark-1))< stoperr        %% 收敛则结束本次迭代
          break;
    end
end


%  %%%%把每一样本潜在表示的2范数化为1
%     norm_new_data = repmat(sqrt(sum(new_data.*new_data)),size(new_data,1),1);
%     %%avoid divide by zero
%    norm_new_data = max(norm_new_data,1e-10);
% %   norm_new_data(norm_new_data==0) = 1;
%    new_data = new_data./norm_new_data;
%  %%%%
