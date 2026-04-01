# agent.py
"""
IB_MAPPO_Agent 智能体模块
封装完整的训练、评估、保存、加载功能
"""
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import os
import json
from config import Config
from models import Actor, Critic


class IB_MAPPO_Agent:
    """基于信息瓶颈的多智能体 PPO 智能体 (文档 2.4)"""

    def __init__(self, actor=None, critic=None):
        if actor is not None:
            self.actor = actor
        else:
            self.actor = Actor(
                obs_dim=Config.obs_dim,
                feature_dim=Config.FEATURE_DIM,
                z_dim=Config.Z_DIM,
                action_dim=Config.ACTION_DIM,
                bias_scale=Config.BIAS_SCALE,
                use_tanh=Config.USE_TANH,
                use_multi_head=Config.USE_MULTI_HEAD,
                n_heads=Config.N_HEADS
            ).to(Config.DEVICE)

        self.global_state_dim = Config.global_state_dim
        print(f"  [Agent] 全局状态维度：{self.global_state_dim}")

        if critic is not None:
            self.critic = critic
        else:
            self.critic = Critic(state_dim=self.global_state_dim).to(Config.DEVICE)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=Config.LR_ACTOR)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=Config.LR_CRITIC)

        self.buffer = {
            'obs': [], 'actions': [], 'rewards': [], 'next_obs': [],
            'dones': [], 'global_states': [], 'log_probs': [],
            'mu': [], 'logvar': [], 'probs': []
        }

        self.training_stats = {
            'episode_rewards': [],
            'episode_drops': [],
            'alpha_values': []
        }

        Config.init_dirs()

    def select_action(self, obs, deterministic=False):
        obs_tensor = torch.FloatTensor(obs).to(Config.DEVICE)
        h = self.actor.feature_encoder(obs_tensor)
        mu, logvar = self.actor.ib_encoder(h)
        if deterministic:
            z_all = mu
        else:
            z_all = self.actor.ib_encoder.sample(mu, logvar)
        neighbor_zs = z_all.unsqueeze(0).expand(Config.N_USERS, Config.N_USERS, Config.Z_DIM)
        logits, mu, logvar, z, h = self.actor(obs_tensor, neighbor_zs)
        dist = self.actor.get_dist(logits)
        if deterministic:
            action = logits.argmax(dim=-1)
            log_prob = dist.log_prob(action)
        else:
            action = dist.sample()
            log_prob = dist.log_prob(action)
        probs = self.actor.get_probs(logits)
        return (action.cpu().numpy(), log_prob.cpu().detach().numpy(), probs.cpu().detach().numpy())

    def store_transition(self, obs, action, reward, next_obs, done,
                         global_state, log_prob, mu, logvar, probs, task_drops=0):
        self.buffer['obs'].append(obs)
        self.buffer['actions'].append(action)
        self.buffer['rewards'].append(reward)
        self.buffer['next_obs'].append(next_obs)
        self.buffer['dones'].append(done)
        self.buffer['global_states'].append(global_state)
        self.buffer['log_probs'].append(log_prob)
        self.buffer['mu'].append(mu)
        self.buffer['logvar'].append(logvar)
        self.buffer['probs'].append(probs)
        if 'task_drops' not in self.buffer:
            self.buffer['task_drops'] = []
        self.buffer['task_drops'].append(task_drops)

    def compute_gae(self, rewards, values, dones, gamma=0.99, lam=0.95):
        T, N = rewards.shape
        advantages = np.zeros((T, N), dtype=np.float32)
        gae = np.zeros(N, dtype=np.float32)
        for t in reversed(range(T)):
            if t == T - 1:
                next_value = np.zeros(N, dtype=np.float32)
            else:
                next_value = values[t + 1]
            delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
            gae = delta + gamma * lam * (1 - dones[t]) * gae
            advantages[t] = gae
        return advantages

    def verify_probabilities(self, probs):
        prob_sums = probs.sum(axis=-1)
        prob_max = probs.max(axis=-1)
        prob_min = probs.min(axis=-1)
        info = {
            'sum_close_to_1': np.allclose(prob_sums, 1.0, atol=1e-5),
            'max_le_1': np.all(prob_max <= 1.0 + 1e-5),
            'min_ge_0': np.all(prob_min >= 0.0 - 1e-5),
            'avg_sum': prob_sums.mean(),
            'avg_max': prob_max.mean(),
            'avg_min': prob_min.mean()
        }
        valid = info['sum_close_to_1'] and info['max_le_1'] and info['min_ge_0']
        return valid, info

    def update(self):
        obs = torch.FloatTensor(np.array(self.buffer['obs'])).to(Config.DEVICE)
        actions = torch.LongTensor(np.array(self.buffer['actions'])).to(Config.DEVICE)
        rewards = torch.FloatTensor(np.array(self.buffer['rewards'])).to(Config.DEVICE)
        dones = torch.FloatTensor(np.array(self.buffer['dones'])).to(Config.DEVICE)
        global_states = torch.FloatTensor(np.array(self.buffer['global_states'])).to(Config.DEVICE)
        old_log_probs = torch.FloatTensor(np.array(self.buffer['log_probs'])).to(Config.DEVICE)

        T, N = rewards.shape[0], rewards.shape[1]

        with torch.no_grad():
            values = self.critic(global_states).squeeze(-1)

        advantages = self.compute_gae(
            rewards.cpu().numpy(), values.cpu().numpy(), dones.cpu().numpy(),
            gamma=Config.GAMMA, lam=Config.LAMBDA
        )
        advantages = torch.FloatTensor(advantages).to(Config.DEVICE)
        returns = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-5)

        obs_flat = obs.view(-1, Config.obs_dim)
        gs_flat = global_states.view(-1, self.global_state_dim)
        actions_flat = actions.view(-1)
        adv_flat = advantages.view(-1)
        ret_flat = returns.view(-1)
        old_lp_flat = old_log_probs.view(-1)

        stats = {
            'actor_loss': 0, 'critic_loss': 0, 'ib_loss': 0,
            'alpha': self.actor.get_alpha(), 'prob_valid': True
        }

        probs = np.array(self.buffer['probs'])
        prob_valid, prob_info = self.verify_probabilities(probs)
        stats['prob_valid'] = prob_valid
        stats['prob_info'] = prob_info

        for _ in range(Config.EPOCHS):
            h_flat = self.actor.feature_encoder(obs_flat)
            mu_curr, logvar_curr = self.actor.ib_encoder(h_flat)
            z_curr = self.actor.ib_encoder.sample(mu_curr, logvar_curr)
            logits, _, _ = self.actor.policy(h_flat, z_curr)
            dist = self.actor.get_dist(logits)
            new_log_probs = dist.log_prob(actions_flat)
            ratio = torch.exp(new_log_probs - old_lp_flat)
            surr1 = ratio * adv_flat
            surr2 = torch.clamp(ratio, 1 - Config.CLIP_RATIO, 1 + Config.CLIP_RATIO) * adv_flat
            actor_loss = -torch.min(surr1, surr2).mean()
            ib_loss = self.actor.ib_encoder.get_kl_loss(mu_curr, logvar_curr).mean()
            total_actor_loss = actor_loss + Config.IB_BETA * ib_loss
            self.actor_optimizer.zero_grad()
            total_actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=Config.GRAD_CLIP_NORM)
            self.actor_optimizer.step()
            values_pred = self.critic(gs_flat).squeeze(-1)
            critic_loss = F.mse_loss(values_pred, ret_flat)
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()
            stats['actor_loss'] += actor_loss.item()
            stats['critic_loss'] += critic_loss.item()
            stats['ib_loss'] += ib_loss.item()

        stats['actor_loss'] /= Config.EPOCHS
        stats['critic_loss'] /= Config.EPOCHS
        stats['ib_loss'] /= Config.EPOCHS
        self.buffer = {k: [] for k in self.buffer.keys()}
        return stats

    def save_model(self, episode, suffix=''):
        actor_path = f"{Config.MODEL_DIR}/actor_ep{episode}{suffix}.pth"
        critic_path = f"{Config.MODEL_DIR}/critic_ep{episode}{suffix}.pth"
        torch.save(self.actor.state_dict(), actor_path)
        torch.save(self.critic.state_dict(), critic_path)
        stats_path = f"{Config.RESULT_DIR}/training_stats{suffix}.json"
        with open(stats_path, 'w') as f:
            json.dump(self.training_stats, f, indent=2)
        return actor_path, critic_path

    def load_model(self, episode, suffix=''):
        actor_path = f"{Config.MODEL_DIR}/actor_ep{episode}{suffix}.pth"
        critic_path = f"{Config.MODEL_DIR}/critic_ep{episode}{suffix}.pth"
        if not os.path.exists(actor_path) or not os.path.exists(critic_path):
            print(f"模型文件不存在：{actor_path}")
            return False
        self.actor.load_state_dict(torch.load(actor_path, map_location=Config.DEVICE))
        self.critic.load_state_dict(torch.load(critic_path, map_location=Config.DEVICE))
        stats_path = f"{Config.RESULT_DIR}/training_stats{suffix}.json"
        if os.path.exists(stats_path):
            with open(stats_path, 'r') as f:
                self.training_stats = json.load(f)
        print(f"模型已加载：{actor_path}")
        return True

    def record_episode(self, reward, task_drops):
        self.training_stats['episode_rewards'].append(reward)
        self.training_stats['episode_drops'].append(task_drops)
        self.training_stats['alpha_values'].append(self.actor.get_alpha())

    def get_training_stats(self):
        return self.training_stats

    def clear_buffer(self):
        self.buffer = {k: [] for k in self.buffer.keys()}