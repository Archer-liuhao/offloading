# evaluate.py
"""
评估脚本
"""
import numpy as np
from config import Config
from environment import MECEnvironment
from agent import IB_MAPPO_Agent


def evaluate(agent, n_episodes=50):
    env = MECEnvironment()
    all_rewards = []
    all_drops = []

    print(f"开始评估，共 {n_episodes} 回合...")

    for ep in range(n_episodes):
        obs = env.reset()
        ep_reward = 0
        ep_drops = 0

        for t in range(Config.TRAIN_STEPS_PER_EPISODE):
            actions, _, _ = agent.select_action(obs, deterministic=True)
            next_obs, rewards, done, info = env.step(actions)
            obs = next_obs
            ep_reward += np.sum(rewards)
            ep_drops += info['task_drops']

        all_rewards.append(ep_reward)
        all_drops.append(ep_drops)

    results = {
        'avg_reward': np.mean(all_rewards),
        'std_reward': np.std(all_rewards),
        'avg_drops': np.mean(all_drops),
        'min_reward': np.min(all_rewards),
        'max_reward': np.max(all_rewards)
    }

    print("=" * 70)
    print("评估结果")
    print("=" * 70)
    print(f"平均奖励：{results['avg_reward']:.2f} ± {results['std_reward']:.2f}")
    print(f"平均任务丢弃：{results['avg_drops']:.2f}")
    print(f"最小奖励：{results['min_reward']:.2f}")
    print(f"最大奖励：{results['max_reward']:.2f}")
    print("=" * 70)

    return results


if __name__ == "__main__":
    agent = IB_MAPPO_Agent()
    agent.load_model(500, suffix='_final')
    results = evaluate(agent, n_episodes=Config.EVAL_EPISODES)