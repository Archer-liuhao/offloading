# train.py (修复部分)
"""
训练脚本
【修复】全局状态存储时复制 N 份，确保维度为 [T, N, state_dim]
"""
import numpy as np
from config import Config
from environment import MECEnvironment
from agent import IB_MAPPO_Agent


def train():
    Config.init_dirs()
    print("=" * 70)
    print("基于信息瓶颈的多智能体协作计算卸载训练")
    print("=" * 70)
    Config.print_dims()

    env = MECEnvironment()
    agent = IB_MAPPO_Agent()

    test_state = env.get_global_state()
    print(f"  [Env] 全局状态实际维度：{test_state.shape[0]}")
    assert test_state.shape[0] == Config.global_state_dim

    print(f"设备数量：{Config.N_USERS}, 基站数量：{Config.M_BS}")
    print(f"观测维度：{Config.obs_dim} → 特征维度：{Config.FEATURE_DIM} → 语义维度：{Config.Z_DIM}")
    print(f"注意力机制：{'多头' if Config.USE_MULTI_HEAD else '单头'}")
    print(f"决策偏置：Tanh={Config.USE_TANH}, 初始 Alpha={Config.BIAS_SCALE}")
    print(f"设备：{Config.DEVICE}")
    print("=" * 70)

    for episode in range(Config.TOTAL_EPISODES):
        obs = env.reset()
        ep_reward = 0
        ep_drops = 0

        for t in range(Config.TRAIN_STEPS_PER_EPISODE):
            actions, log_probs, probs = agent.select_action(obs)
            next_obs, rewards, done, info = env.step(actions)

            # 【关键修复】全局状态复制 N 份，确保形状为 [N, state_dim]
            global_state = info['global_state']  # [state_dim]
            global_states_for_all_users = np.tile(global_state, (Config.N_USERS, 1))  # [N, state_dim]

            agent.store_transition(
                obs,  # [N, obs_dim]
                actions,  # [N]
                rewards,  # [N]
                next_obs,  # [N, obs_dim]
                np.array([done] * Config.N_USERS),  # [N]
                global_states_for_all_users,  # 【修复】[N, state_dim]
                log_probs,  # [N]
                np.zeros((Config.N_USERS, Config.Z_DIM), dtype=np.float32),  # mu [N, Z]
                np.zeros((Config.N_USERS, Config.Z_DIM), dtype=np.float32),  # logvar [N, Z]
                probs,  # [N, action_dim]
                info['task_drops']
            )

            obs = next_obs
            ep_reward += np.sum(rewards)
            ep_drops += info['task_drops']

            if t == Config.TRAIN_STEPS_PER_EPISODE - 1:
                stats = agent.update()
                agent.record_episode(ep_reward, ep_drops)

                if episode % Config.LOG_INTERVAL == 0:
                    print(f"\rEpisode {episode:4d} | Reward: {ep_reward:8.2f} | "
                          f"Drops: {ep_drops:2d} | "
                          f"A_Loss: {stats['actor_loss']:.4f} | "
                          f"IB_Loss: {stats['ib_loss']:.4f} | "
                          f"Alpha: {stats['alpha']:.3f} | "
                          f"Prob✓: {stats['prob_valid']}", end="")

                if episode % Config.SAVE_INTERVAL == 0:
                    agent.save_model(episode)

                break

    agent.save_model(Config.TOTAL_EPISODES, suffix='_final')

    print("\n" + "=" * 70)
    print("训练完成！")
    print(f"模型保存路径：{Config.MODEL_DIR}/")
    print(f"结果保存路径：{Config.RESULT_DIR}/")
    print("=" * 70)

    return agent


if __name__ == "__main__":
    train()