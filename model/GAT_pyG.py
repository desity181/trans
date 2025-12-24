# copyright: https://github.com/rusty1s/pytorch_geometric/blob/master/examples/gat.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.utils import dense_to_sparse, to_dense_adj, softmax
from torch_scatter import scatter_add


class GAT(nn.Module):
    def __init__(self, nfeat, nhid, nout, nhead, nlayer = 1):
        super(GAT, self).__init__()
        assert nlayer >= 1

        self.nlayer = nlayer
        self.layers = nn.ModuleList()
        self.layers.append(GATConv(nfeat, nhid, heads = nhead, 
                                    dropout = 0.2, negative_slope = 0.2))
        for _ in range(nlayer - 1):
            self.layers.append(GATConv(nhid * nhead, nhid, heads = nhead, 
                                    dropout = 0.2, negative_slope = 0.2))
        self.layer_out = GATConv(nhead * nhid, nout, heads = 1, concat=False,
                            dropout = 0.2, negative_slope = 0.2)

    # x = [2708, 1433]
    # edge_index = [2, 10556], pair-wise adj edges
    def forward(self, x, edge_index):

        for l in range(self.nlayer):
            x = F.dropout(x, p = 0.2, training = self.training)
            x = self.layers[l](x, edge_index)
            x = F.elu(x)
        # output projection
        x = F.dropout(x, p = 0.2, training = self.training)
        x = self.layer_out(x, edge_index)

        return x


# adj = [N, N] : tensor/sparse tensor
# idx = [B] [nodeidx1, nodeidx2, ....] : tensor, 
#       idx can have duplicated items and unordered!
def create_sub_adj(adj_mat, idx, on_device, out_device):

    sorted_idx = torch.unique(idx, sorted = True)
    
    # we omit prefix 'sorted_' for simplicity
    N = adj_mat.shape[0]

    idx_mask = torch.zeros(N, dtype = torch.long, device = on_device)
    idx_mask.index_fill_(0, sorted_idx, 1) # [N], idx, masked ,0/1

    if adj_mat.is_sparse:
        idx1_mask = torch.sparse.sum(torch.index_select(adj_mat, 1, sorted_idx), dim = 1).to_dense() # [N]
    else:
        idx1_mask = adj_mat[: , sorted_idx].sum(dim = 1) # [N], idxs' in-neighbors, masked, weighted
    idx1_mask = idx_mask + idx1_mask # add selfloop
    idx1_mask[idx1_mask > 0] = 1 # [N], idx + their neighbors, masked ,0/1, float
    
    idx1 = torch.nonzero(idx1_mask).squeeze(1).to(on_device) # [?], remove 0s, idx + their neighbors, nodeidx
    idx1_to_adjsub_i = dict([(idx_, i) for i, idx_ in enumerate(idx1.tolist())])
    idx_in_adjsub = torch.tensor([idx1_to_adjsub_i[idx_] for idx_ in idx.tolist()], dtype = torch.long, device = on_device)

    adj_sub = torch.index_select(adj_mat, 0, idx1)
    adj_sub = torch.index_select(adj_sub, 1, idx1)
    if adj_mat.is_sparse:
        adj_sub = adj_sub.to_dense()

    if on_device != out_device:
        adj_sub = adj_sub.to(out_device)
        idx1 = idx1.to(out_device)
        idx_in_adjsub = idx_in_adjsub.to(out_device)

    return adj_sub, idx1, idx_in_adjsub 


class EdgeAwareMultiHeadAttention(nn.Module):
    def __init__(self, in_dim, head_dim, nhead, dropout):
        super().__init__()
        self.nhead = nhead
        self.head_dim = head_dim
        self.scale = head_dim ** 0.5
        self.dropout = dropout

        out_dim = head_dim * nhead
        self.lin_q = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_k = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_v = nn.Linear(in_dim, out_dim, bias=False)
        self.out_proj = nn.Linear(out_dim, out_dim)

    def forward(self, x, edge_index, edge_bias):
        if edge_index.numel() == 0:
            return self.out_proj(torch.zeros(x.size(0), self.nhead * self.head_dim, device=x.device, dtype=x.dtype))

        src, dst = edge_index
        q = self.lin_q(x).view(-1, self.nhead, self.head_dim)
        k = self.lin_k(x).view(-1, self.nhead, self.head_dim)
        v = self.lin_v(x).view(-1, self.nhead, self.head_dim)

        q_src = q[src]
        k_dst = k[dst]
        scores = (q_src * k_dst).sum(-1) / self.scale
        if edge_bias is not None:
            scores = scores + edge_bias

        alpha = softmax(scores, dst)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        msg = alpha.unsqueeze(-1) * v[src]
        out = scatter_add(msg, dst, dim=0, dim_size=x.size(0))
        out = out.reshape(x.size(0), self.nhead * self.head_dim)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, in_dim, nhead, head_dim, dropout):
        super().__init__()
        out_dim = head_dim * nhead
        self.attn = EdgeAwareMultiHeadAttention(in_dim, head_dim, nhead, dropout)
        self.res_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.norm1 = nn.LayerNorm(in_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

        ffn_hidden = out_dim * 2
        self.ffn = nn.Sequential(
            nn.Linear(out_dim, ffn_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_hidden, out_dim)
        )

    def forward(self, x, edge_index, edge_bias):
        h = self.norm1(x)
        attn_out = self.attn(h, edge_index, edge_bias)
        x = self.res_proj(x) + self.dropout(attn_out)
        h2 = self.norm2(x)
        x = x + self.dropout(self.ffn(h2))
        return x


class GraphTransformer(nn.Module):
    def __init__(self, nfeat, nhid, nout, nhead: int = 4, nlayer: int = 2,
                 edge_dim: int = 4, dropout: float = 0.2,
                 use_as_bias: bool = False, as_bias_scale: float = 1.0):
        super(GraphTransformer, self).__init__()
        assert nlayer >= 1
        self.nlayer = nlayer
        self.dropout = dropout
        self.nhead = nhead
        self.use_as_bias = use_as_bias
        self.as_bias_scale = as_bias_scale

        self.edge_dim = edge_dim
        self.edge_hidden_dim = nhid * nhead
        self.edge_ln = nn.LayerNorm(edge_dim)
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, self.edge_hidden_dim),
            nn.GELU(),
            nn.Linear(self.edge_hidden_dim, self.edge_hidden_dim)
        )
        self.edge_gate = nn.Linear(self.edge_hidden_dim, self.edge_hidden_dim)
        self.edge_bias = nn.Linear(self.edge_hidden_dim, nhead)

        self.layers = nn.ModuleList()
        in_dim = nfeat
        for _ in range(nlayer):
            self.layers.append(TransformerBlock(in_dim, nhead, nhid, dropout))
            in_dim = nhid * nhead

        self.final_norm = nn.LayerNorm(in_dim)
        self.out_proj = nn.Linear(in_dim, nout)

    def forward(self, x, edge_index, edge_attr, edge_as_bias=None, time_bin=None):
        if edge_attr is None:
            edge_attr = torch.zeros(edge_index.shape[1], self.edge_dim, device=x.device, dtype=x.dtype)

        edge_attr = self.edge_ln(edge_attr)
        edge_emb = self.edge_mlp(edge_attr)
        gate = torch.sigmoid(self.edge_gate(edge_emb))
        edge_emb = edge_emb * gate
        edge_bias = self.edge_bias(edge_emb)
        if self.use_as_bias and edge_as_bias is not None:
            if edge_as_bias.dim() == 1:
                edge_as_bias = edge_as_bias.unsqueeze(-1)
            if edge_as_bias.size(-1) == 1:
                edge_as_bias = edge_as_bias.expand(-1, self.nhead)
            edge_bias = edge_bias + self.as_bias_scale * edge_as_bias

        h = x
        for layer in self.layers:
            h = layer(h, edge_index, edge_bias)

        h = self.final_norm(h)
        h = self.out_proj(h)
        return h
