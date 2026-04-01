# utils.py
"""
工具函数
"""
import numpy as np
import matplotlib.pyplot as plt
import json
import os
from config import Config

def plot_training_curve(rewards, save_path=None):
    plt.figure(figsize=(10, 6))
    plt.plot(rewards, label='Episode Reward', alpha=0.7)
    window = 20
    if len(rewards) > window:
        smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
        plt.plot(smoothed, label=f'Smoothed (window={window})', linewidth=2)
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('Training Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"训练曲线已保存：{save_path}")
    plt.show()

def load_training_stats(result_dir=None):
    if result_dir is None:
        result_dir = Config.RESULT_DIR
    stats_path = os.path.join(result_dir, 'training_stats.json')
    if os.path.exists(stats_path):
        with open(stats_path, 'r') as f:
            return json.load(f)
    return None

if __name__ == "__main__":
    stats = load_training_stats()
    if stats:
        plot_training_curve(stats['episode_rewards'],
                          save_path=f"{Config.RESULT_DIR}/training_curve.png")