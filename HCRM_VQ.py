import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
import random
import math


# from vector_quantize_pytorch import ResidualVQ

#Borrow from vector_quantize_pytorch

class Soft_GroupWise(nn.Module):
    """
    核心：多分支卷积 + 全局池化 + 自适应权重分配
    """
    def __init__(self, in_channels, out_channels=None, G=2, reduction=4):
        """
        参数说明：
        - in_channels: 输入特征图的通道数
        - out_channels: 输出通道数（默认等于输入通道数）
        - reduction: 通道压缩系数（用于降低计算量）
        -G: 分组数量
        """
        super(Soft_GroupWise, self).__init__()
        self.in_channels = in_channels
        self.sub_dim=in_channels//G
        self.out_channels = out_channels if out_channels is not None else in_channels

        self.num_branches =G  # 分支数量
        
        # 1. 多分支卷积（每个分支用不同核尺寸，padding保证输出尺寸不变）

        self.fc = nn.ModuleList()
        for k in range(G):
                self.fc.append(
                nn.Sequential(nn.Linear( self.sub_dim, self.sub_dim//reduction),nn.Linear( self.sub_dim//reduction,2* self.sub_dim))
            )


    def forward(self, x,x1):
        """
        前向传播流程：
        1. 多分支卷积提取不同感受野特征
        2. 特征融合 + 全局池化
        3. 通道压缩/恢复，生成分支权重
        4. 权重加权融合多分支特征
        """
        B,N,C= x.size()
        

        branch_outs1 = torch.split(x, self.sub_dim, dim=2)
        branch_outs2 =  torch.split(x1, self.sub_dim, dim=2)
        # 步骤2：融合所有分支特征（逐元素相加）
        branch_outs = [o1 + o2 for o1, o2 in zip(branch_outs1, branch_outs2)]

        # 步骤3：全局平均池化 -> [B, C, 1, 1]
        branch_outs_mean = [o.mean(dim=1) for o in branch_outs]
        
        # 步骤4：通道压缩 -> [B, C/reduction, 1, 1]
        # 步骤5：通道恢复，生成每个分支的权重 -> [B, C*num_branches, 1, 1]
        branch_outs_proj = [fc(o) for fc, o in zip(self.fc, branch_outs_mean)]
                
        # 步骤6：调整维度，拆分权重 -> [B, num_branches, C, 1, 1]
        Z = [   z.view(B, 2, self.sub_dim)
            for z in branch_outs_proj]
        # 步骤7：Softmax归一化权重
        attn_list = [
            torch.softmax(z, dim=1)
            for z in Z
        ]
        out1=[]
        out2=[]
        for w, b1, b2 in zip(attn_list, branch_outs1, branch_outs2):
            # w: (B, 2, C)
            w1 = w[:, 0, :].unsqueeze(1)   # (B, 1, C)
            w2 = w[:, 1, :].unsqueeze(1)   # (B, 1, C)

            out1.append(b1 * w1)           # (B, N, C)
            out2.append(b2 * w2)           # (B, N, C)
        
        return out1,out2
   

class HCRM(nn.Module):
    """
    Group-wise + Global Context Refinement
    Designed for multi-scale residual quantization (HCRM-VQ style)
    """

    def __init__(
        self,
        channels,          # C
        groups,            # G
        n_layers,          # number of scales (for raw_alpha)
    ):
        super().__init__()

        assert channels % groups == 0
        self.channels = channels
        self.groups = groups
        self.group_dim = channels // groups



        self.group_assign=Soft_GroupWise( channels,G=self.groups)

        # self.up_res_g = nn.ModuleList([
        #     nn.Linear(self.group_dim, channels) for _ in range(groups)
        # ])
        # self.up_prev_g = nn.ModuleList([
        #     nn.Linear(self.group_dim, channels) for _ in range(groups)
        # ])

        self.norm_res_g = nn.ModuleList([
           nn.LayerNorm(self.group_dim) for _ in range(groups)
        ])
        self.norm_prev_g = nn.ModuleList([
        nn.LayerNorm(self.group_dim) for _ in range(groups)
        ])

        # self.res_g_c_norm=nn.ModuleList([
        # nn.LayerNorm(self.group_dim) for _ in range(1)
        # ])
        self.res_g_c_norm=nn.ModuleList([
           nn.LayerNorm(self.group_dim) for _ in range(1)
        ])
        self.rest_norm=nn.ModuleList([
        nn.LayerNorm(channels) for _ in range(1)
        ])
        self.ctx_norm=nn.ModuleList([
        nn.LayerNorm(channels) for _ in range(1)
        ])
        self.down_ctx=nn.ModuleList([
            nn.Linear(channels *2, channels) for _ in range(n_layers - 1)
        ])


        # -------- group-wise projections --------
        self.Q_proj = nn.ModuleList([
            nn.Linear(self.group_dim, self.group_dim) for _ in range(self.groups)
        ])
        self.K_proj = nn.ModuleList([
            nn.Linear(self.group_dim, self.group_dim) for _ in range(self.groups)
        ])
        self.V_proj = nn.ModuleList([
            nn.Linear(self.group_dim, self.group_dim) for _ in range(self.groups)
        ])
        # -------- cross-group (horizontal) --------
        in1=self.group_dim
        out1=self.group_dim
        self.Q_c = nn.ModuleList([
            nn.Linear(in1,out1) for _ in range(1)
        ])
        self.K_c = nn.ModuleList([
            nn.Linear(in1,out1) for _ in range(1)
        ])
        self.V_c = nn.ModuleList([
            nn.Linear(in1,out1) for _ in range(1)
        ])
        # -------- fusion & filtering --------
        # self.fuser = nn.ModuleList([
        #     nn.Linear(channels *2, channels) for _ in range(1)
        # ])

        inf1=channels
        outf1=channels
        self.qf = nn.ModuleList([
            nn.Linear(inf1,outf1) for _ in range(1)
        ])
        self.kf = nn.ModuleList([
            nn.Linear(inf1,outf1) for _ in range(1)
        ])
        self.vf = nn.ModuleList([
            nn.Linear(inf1,outf1) for _ in range(1)
        ])

        # -------- gating --------
        self.gamma_fc =nn.ModuleList([ nn.Linear(channels, channels) for _ in range( n_layers - 1)
        ])

        # learnable scale-wise alpha
        self.raw_alpha = nn.ParameterList([
            nn.Parameter(torch.tensor(0.0)) for _ in range(n_layers - 1)
        ])

    def forward(
        self,
        rest,          # (B, C, T)
        prev,       # (B, C, T)  usually up_x_d_down
        idx,          # i > 0
        mask=None           # (B, 1, T) or None
    ):
        """
        Output:
            refined_rest_down: (B, C, T)
        """

        B, C, T = rest.shape
        assert C == self.channels

        if mask is not None:
            rest = rest * mask
            prev = prev * mask

        # ---------- group assignment ----------
        # out1 / out2: list[G], each (B, T, group_dim)
        out1, out2 = self.group_assign(
            rest.permute(0, 2, 1),
            prev.permute(0, 2, 1)
        )

        grouped_contexts = []

        # ---------- group-wise attention ----------
        for g in range(self.groups):
            res_g = self.norm_res_g[g](out1[g]).permute(0,2,1)
            prev_g = self.norm_prev_g[g](out2[g]).permute(0,2,1)

            Q = self.Q_proj[g](res_g.permute(0, 2, 1))
            K = self.K_proj[g](prev_g.permute(0, 2, 1))
            V = self.V_proj[g](prev_g.permute(0, 2, 1))

            attn = torch.softmax(
                torch.bmm(Q, K.transpose(1, 2)) / math.sqrt(Q.shape[2]),
                dim=-1
            )

            ctx = torch.bmm(attn, V).permute(0, 2, 1)
            grouped_contexts.append(ctx)

        # ---------- horizontal + vertical context ----------
        context_h = torch.cat(grouped_contexts, dim=1)
        # context_h = context_h.mean(dim=0)                  # (B, C, T)
        group_token = [out1[g].mean(dim=1) for g in range(self.groups)]  # 每个 (B, D)
        res_g_c = torch.stack(group_token, dim=1).permute(0,2,1)         # (B, D,G)
        res_g_c=self.res_g_c_norm[0](res_g_c.permute(0,2,1)).permute(0,2,1)
        q = self.Q_c[0](res_g_c.permute(0, 2, 1))#b,g,d
        k = self.K_c[0](res_g_c.permute(0, 2, 1))
        v = self.V_c[0](res_g_c.permute(0, 2, 1))

        attn = torch.softmax(
            torch.bmm(q, k.transpose(1, 2)) / math.sqrt(q.shape[2]),
            dim=-1
        )#b,g,g
        context_v = torch.bmm(attn, v).permute(0,2,1)#b,d,g
        # ---------- fuse ----------
        context_v = context_v.permute(0, 2, 1).unsqueeze(-1)
        grouped_ctx = torch.stack(grouped_contexts, dim=1)
        grouped_ctx = grouped_ctx + context_v# 32 8 64 49
        ctx=grouped_ctx.reshape(grouped_ctx.shape[0],-1,grouped_ctx.shape[3])

        ctx=self.down_ctx[idx-1](torch.cat((ctx,rest),dim=1).permute(0,2,1))
        ctx=self.ctx_norm[0](ctx).permute(0,2,1)
        rest_n=self.rest_norm[0](rest.permute(0,2,1)).permute(0,2,1)
        k = self.kf[0](ctx.permute(0, 2, 1))
        v = self.vf[0](ctx.permute(0, 2, 1))
        q = self.qf[0](rest_n.permute(0, 2, 1))

        attn = torch.softmax(
            torch.bmm(q, k.transpose(1, 2)) / math.sqrt(q.shape[2]),
            dim=-1
        )
        filter_ctx = torch.bmm(attn, v).permute(0, 2, 1)

        # ---------- gated residual update ----------
        gamma = torch.sigmoid(
            self.gamma_fc[idx-1]((filter_ctx+rest).mean(dim=2))
        ).unsqueeze(-1)

        w = 0.1 * torch.sigmoid(self.raw_alpha[idx - 1]) + 0.05
        # w1=0.1 * torch.sigmoid(self.raw_gamma[idx - 1]) + 0.05
        refined_rest = rest * (1 - w * gamma) + filter_ctx*w

        return refined_rest



