# models.py
"""
文档 2 多智能体信息瓶颈通信算法实现
包括：FeatureEncoder, IBEncoder, Attention, DecisionBias, Critic, Actor
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config

class FeatureEncoder(nn.Module):
    """特征编码层 (文档 2.1 前置处理)"""
    def __init__(self, obs_dim, feature_dim):
        super(FeatureEncoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU()
        )
    def forward(self, x):
        return self.net(x)

class IBEncoder(nn.Module):
    """文档 2.1 信息瓶颈压缩"""
    def __init__(self, feature_dim, z_dim):
        super(IBEncoder, self).__init__()
        self.fc1 = nn.Linear(feature_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc_mu = nn.Linear(64, z_dim)
        self.fc_logvar = nn.Linear(64, z_dim)
    def forward(self, h):
        h = F.relu(self.fc1(h))
        h = F.relu(self.fc2(h))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    def sample(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    def get_kl_loss(self, mu, logvar):
        return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

class SingleHeadAttention(nn.Module):
    """文档 2.2 基于注意力的通信融合 (单头版本)"""
    def __init__(self, feature_dim, z_dim):
        super(SingleHeadAttention, self).__init__()
        self.feature_dim = feature_dim
        self.z_dim = z_dim
        self.scale = z_dim ** -0.5
        self.query_lin = nn.Linear(feature_dim, z_dim)
        self.key_lin = nn.Linear(z_dim, z_dim)
        self.value_lin = nn.Linear(z_dim, z_dim)
        self.out_lin = nn.Linear(z_dim, z_dim)
    def forward(self, query_input, neighbor_zs):
        N = query_input.shape[0]
        Q = self.query_lin(query_input)
        K = self.key_lin(neighbor_zs)
        V = self.value_lin(neighbor_zs)
        Q_exp = Q.unsqueeze(1)
        attn_scores = torch.sum(Q_exp * K, dim=-1) * self.scale
        attn_weights = F.softmax(attn_scores, dim=1)
        context = torch.sum(attn_weights.unsqueeze(-1) * V, dim=1)
        output = self.out_lin(context)
        return output

class MultiHeadAttention(nn.Module):
    """文档 2.2 基于注意力的通信融合 (多头版本)"""
    def __init__(self, feature_dim, z_dim, n_heads):
        super(MultiHeadAttention, self).__init__()
        assert z_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = z_dim // n_heads
        self.scale = self.head_dim ** -0.5
        self.query_lin = nn.Linear(feature_dim, z_dim)
        self.key_lin = nn.Linear(z_dim, z_dim)
        self.value_lin = nn.Linear(z_dim, z_dim)
        self.out_lin = nn.Linear(z_dim, z_dim)
    def forward(self, query_input, neighbor_zs):
        N = query_input.shape[0]
        Q = self.query_lin(query_input).view(N, self.n_heads, self.head_dim)
        K = self.key_lin(neighbor_zs).view(N, N, self.n_heads, self.head_dim)
        V = self.value_lin(neighbor_zs).view(N, N, self.n_heads, self.head_dim)
        Q_exp = Q.unsqueeze(1)
        attn_scores = torch.sum(Q_exp * K, dim=-1) * self.scale
        attn_weights = F.softmax(attn_scores, dim=1)
        context = torch.sum(attn_weights.unsqueeze(-1) * V, dim=1)
        context = context.reshape(N, -1)
        output = self.out_lin(context)
        return output

class DecisionBiasModule(nn.Module):
    """文档 2.3 决策协同偏置模块"""
    def __init__(self, feature_dim, z_dim, action_dim, bias_scale=0.3, use_tanh=False):
        super(DecisionBiasModule, self).__init__()
        self.use_tanh = use_tanh
        self.base_net = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )
        bias_layers = [
            nn.Linear(z_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.LayerNorm(action_dim)
        ]
        if use_tanh:
            bias_layers.append(nn.Tanh())
        self.bias_net = nn.Sequential(*bias_layers)
        self.alpha = nn.Parameter(torch.tensor(bias_scale))
    def forward(self, h, z_agg):
        base_logits = self.base_net(h)
        bias_logits = self.bias_net(z_agg)
        final_logits = base_logits + self.alpha * bias_logits
        return final_logits, base_logits, bias_logits

class Critic(nn.Module):
    """文档 2.4 MAPPO 集中式 Critic"""
    def __init__(self, state_dim):
        super(Critic, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, state):
        return self.net(state)

class Actor(nn.Module):
    """整合所有模块的 Actor (文档 2.1-2.3)"""
    def __init__(self, obs_dim, feature_dim, z_dim, action_dim,
                 bias_scale=0.3, use_tanh=False, use_multi_head=False, n_heads=4):
        super(Actor, self).__init__()
        self.feature_encoder = FeatureEncoder(obs_dim, feature_dim)
        self.ib_encoder = IBEncoder(feature_dim, z_dim)
        if use_multi_head:
            self.attention = MultiHeadAttention(feature_dim, z_dim, n_heads)
        else:
            self.attention = SingleHeadAttention(feature_dim, z_dim)
        self.policy = DecisionBiasModule(feature_dim, z_dim, action_dim, bias_scale, use_tanh)
    def forward(self, obs, neighbor_zs=None):
        h = self.feature_encoder(obs)
        mu, logvar = self.ib_encoder(h)
        z = self.ib_encoder.sample(mu, logvar)
        if neighbor_zs is None:
            z_agg = z
        else:
            z_agg = self.attention(h, neighbor_zs)
        logits, base, bias = self.policy(h, z_agg)
        return logits, mu, logvar, z, h
    def get_dist(self, logits):
        return torch.distributions.Categorical(logits=logits)
    def get_probs(self, logits):
        return F.softmax(logits, dim=-1)
    def get_alpha(self):
        return self.policy.alpha.item()