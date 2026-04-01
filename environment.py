# environment.py
"""
文档 1 系统模型实现
包括 MEC 网络、任务模型、队列模型、通信模型、延迟能耗模型
基于《基于信息瓶颈的多智能体通信用于协作计算卸载》
"""
import numpy as np
from dataclasses import dataclass
from typing import List, Optional
from config import Config


@dataclass
class Task:
    """
    任务数据结构 (文档 1.b)
    """
    data_size: float  # 数据量 (MB)
    density: float  # 计算密度 (cycles/bit)
    ttl: float  # 生存时间 (秒)
    ttl_remaining: float  # 剩余截止时间 (秒)
    cycles: float  # 总计算量 (cycles)
    cycles_remaining: float = 0.0  # 剩余计算量 (cycles)
    bits_remaining: float = 0.0  # 剩余传输量 (bits)
    is_completed: bool = False
    is_dropped: bool = False

    def __post_init__(self):
        """初始化剩余量"""
        self.ttl_remaining = self.ttl
        self.cycles_remaining = self.cycles
        self.bits_remaining = self.data_size * 1e6 * 8  # MB -> bits

    def update_ttl(self, delta_t: float):
        """更新 TTL (文档 1.d)"""
        self.ttl_remaining -= delta_t
        if self.ttl_remaining <= 0:
            self.is_dropped = True

    def reduce_cycles(self, amount: float):
        """减少剩余计算量"""
        self.cycles_remaining = max(0, self.cycles_remaining - amount)
        if self.cycles_remaining <= 1e-6:
            self.is_completed = True

    def reduce_bits(self, amount: float):
        """减少剩余传输量"""
        self.bits_remaining = max(0, self.bits_remaining - amount)
        if self.bits_remaining <= 1e-6:
            self.is_completed = True

    def get_feature_vector(self, queue_type: str = 'local') -> np.ndarray:
        """
        获取任务特征向量 (用于固定长度表示)
        Returns: [剩余量归一化，TTL 归一化]
        """
        if queue_type == 'trans':
            remaining = self.bits_remaining / Config.NORM_BITS
        else:
            remaining = self.cycles_remaining / Config.NORM_CYCLES
        ttl_norm = self.ttl_remaining / Config.NORM_TTL
        return np.array([remaining, ttl_norm], dtype=np.float32)

    def get_current_task_vector(self) -> np.ndarray:
        """获取当前任务特征向量 (文档 3.1 φ_i)"""
        return np.array([
            self.data_size / Config.NORM_DATA,
            self.density / Config.NORM_DENSITY,
            self.ttl / Config.NORM_TTL
        ], dtype=np.float32)


class FixedLengthQueue:
    """
    固定长度任务队列 (文档 1.d)
    确保队列表示维度固定，便于神经网络处理
    """

    def __init__(self, max_size: int, queue_type: str = 'local'):
        """
        Args:
            max_size: 队列最大长度 (固定)
            queue_type: 'local' | 'trans' | 'edge'
        """
        self.max_size = max_size
        self.queue_type = queue_type
        self.tasks: List[Optional[Task]] = [None] * max_size
        self.actual_size = 0  # 实际任务数量

    def add_task(self, task: Task) -> bool:
        """添加任务到队列"""
        for i in range(self.max_size):
            if self.tasks[i] is None:
                self.tasks[i] = task
                self.actual_size += 1
                return True
        # 队列已满，丢弃最旧任务 (FIFO)
        self.tasks.pop(0)
        self.tasks.append(task)
        return True

    def update_all_ttl(self, delta_t: float):
        """更新所有任务的 TTL (文档 1.d)"""
        for i in range(self.max_size):
            if self.tasks[i] is not None:
                self.tasks[i].update_ttl(delta_t)

    def remove_expired_tasks(self) -> int:
        """
        移除超期任务
        Returns: 丢弃的任务数量
        """
        dropped_count = 0
        for i in range(self.max_size):
            if self.tasks[i] is not None and self.tasks[i].is_dropped:
                self.tasks[i] = None
                dropped_count += 1
                self.actual_size -= 1
        return dropped_count

    def reduce_workload(self, capacity: float):
        """
        按处理能力消减队列积压
        Args:
            capacity: 当前时隙可处理的工作量 (cycles 或 bits)
        """
        remaining_capacity = capacity
        for i in range(self.max_size):
            if remaining_capacity <= 0:
                break
            if self.tasks[i] is None:
                continue

            if self.queue_type == 'trans':
                reduce_amount = min(remaining_capacity, self.tasks[i].bits_remaining)
                self.tasks[i].reduce_bits(reduce_amount)
                remaining_capacity -= reduce_amount
            else:  # local 或 edge
                reduce_amount = min(remaining_capacity, self.tasks[i].cycles_remaining)
                self.tasks[i].reduce_cycles(reduce_amount)
                remaining_capacity -= reduce_amount

    def get_total_workload(self) -> float:
        """获取队列总积压量"""
        total = 0.0
        for task in self.tasks:
            if task is not None:
                if self.queue_type == 'trans':
                    total += task.bits_remaining
                else:
                    total += task.cycles_remaining
        return total

    def get_min_ttl(self) -> float:
        """获取队列中最紧急任务的 TTL"""
        min_ttl = float('inf')
        for task in self.tasks:
            if task is not None:
                min_ttl = min(min_ttl, task.ttl_remaining)
        return min_ttl if min_ttl != float('inf') else 0.0

    def get_avg_ttl(self) -> float:
        """获取队列平均 TTL"""
        ttls = [task.ttl_remaining for task in self.tasks if task is not None]
        return np.mean(ttls) if ttls else 0.0

    def get_max_single_workload(self) -> float:
        """获取最大单任务积压量"""
        max_workload = 0.0
        for task in self.tasks:
            if task is not None:
                if self.queue_type == 'trans':
                    max_workload = max(max_workload, task.bits_remaining)
                else:
                    max_workload = max(max_workload, task.cycles_remaining)
        return max_workload

    def get_feature_matrix(self) -> np.ndarray:
        """
        获取固定长度特征矩阵 (用于局部观测)
        Returns: [max_size, 2] 特征矩阵
        """
        features = np.zeros((self.max_size, 2), dtype=np.float32)
        for i in range(self.max_size):
            if self.tasks[i] is not None:
                features[i] = self.tasks[i].get_feature_vector(self.queue_type)
        return features

    def get_stats_vector(self) -> np.ndarray:
        """
        获取队列统计特征向量 (用于全局状态)
        Returns: [任务数量，总积压，最小 TTL, 平均 TTL, 最大单任务积压]
        """
        task_count = self.actual_size / self.max_size

        if self.queue_type == 'trans':
            total_workload = self.get_total_workload() / Config.NORM_BITS
            max_single = self.get_max_single_workload() / Config.NORM_BITS
        else:
            total_workload = self.get_total_workload() / Config.NORM_CYCLES
            max_single = self.get_max_single_workload() / Config.NORM_CYCLES

        min_ttl = self.get_min_ttl() / Config.NORM_TTL
        avg_ttl = self.get_avg_ttl() / Config.NORM_TTL

        return np.array([
            task_count,
            total_workload,
            min_ttl,
            avg_ttl,
            max_single
        ], dtype=np.float32)

    def remove_completed_tasks(self):
        """移除已完成的任务"""
        for i in range(self.max_size):
            if self.tasks[i] is not None and self.tasks[i].is_completed:
                self.tasks[i] = None
                self.actual_size -= 1

    def clear(self):
        """清空队列"""
        self.tasks = [None] * self.max_size
        self.actual_size = 0

    def get_actual_size(self) -> int:
        """获取实际任务数量"""
        return self.actual_size


class MECEnvironment:
    """
    多用户协同计算卸载环境
    基于文档 1 系统模型实现
    """

    def __init__(self):
        self.n_users = Config.N_USERS
        self.m_bs = Config.M_BS
        self.action_dim = Config.ACTION_DIM
        self.slot_length = Config.SLOT_LENGTH
        self.obs_dim = Config.obs_dim
        self.global_state_dim = Config.global_state_dim

        # 初始化固定长度队列
        self.local_queues: List[FixedLengthQueue] = [
            FixedLengthQueue(Config.LOCAL_QUEUE_SIZE, 'local')
            for _ in range(self.n_users)
        ]
        self.trans_queues: List[FixedLengthQueue] = [
            FixedLengthQueue(Config.TRANS_QUEUE_SIZE, 'trans')
            for _ in range(self.n_users)
        ]
        self.edge_queues: List[FixedLengthQueue] = [
            FixedLengthQueue(Config.EDGE_QUEUE_SIZE, 'edge')
            for _ in range(self.m_bs)
        ]

        # 当前时隙新到达的任务
        self.new_tasks: List[Optional[Task]] = [None] * self.n_users

        # 统计信息
        self.total_drops = 0
        self.history_drops = []
        self.history_completed = []

        # 缓存每个用户的传输速率和时延（用于调试）
        self.user_rates = np.zeros(self.n_users)
        self.user_trans_delays = np.zeros(self.n_users)

        self.reset()

    def reset(self):
        """重置环境"""
        for q in self.local_queues + self.trans_queues + self.edge_queues:
            q.clear()

        self.new_tasks = [None] * self.n_users
        self.total_drops = 0
        self.history_drops = []
        self.history_completed = []
        self.user_rates = np.zeros(self.n_users)
        self.user_trans_delays = np.zeros(self.n_users)

        return self._get_obs()

    def _get_user_profile(self, user_id: int) -> List[float]:
        """获取用户画像 (文档 4.2 表 2)"""
        if user_id < 3:
            return Config.USER_PROFILES[0]
        elif user_id < 6:
            return Config.USER_PROFILES[1]
        else:
            return Config.USER_PROFILES[2]

    def generate_tasks(self):
        """生成新任务 (文档 1.b, 4.2)"""
        for i in range(self.n_users):
            probs = self._get_user_profile(i)
            task_type = np.random.choice(len(Config.TASK_TYPES), p=probs)
            t_info = Config.TASK_TYPES[task_type]

            # 添加随机波动 (文档 4.2)
            data_size = t_info[0] * np.random.uniform(0.8, 1.2)
            density = t_info[1]
            ttl = t_info[2]

            # 计算总计算量
            cycles = data_size * 1e6 * 8 * density

            task = Task(
                data_size=data_size,
                density=density,
                ttl=ttl,
                ttl_remaining=ttl,
                cycles=cycles
            )

            self.new_tasks[i] = task

    def _get_obs(self):
        """
        构建局部观测 (文档 3.1)
        o_i = {Q_i^loc (10×2), Q_i^trans (10×2), φ_i (3)} = 43 维
        """
        obs = []
        for i in range(self.n_users):
            # 本地队列特征矩阵 (10, 2) -> 展平为 20 维
            local_features = self.local_queues[i].get_feature_matrix().flatten()

            # 传输队列特征矩阵 (10, 2) -> 展平为 20 维
            trans_features = self.trans_queues[i].get_feature_matrix().flatten()

            # 当前任务特征 (3 维)
            if self.new_tasks[i] is not None:
                task_features = self.new_tasks[i].get_current_task_vector()
            else:
                task_features = np.zeros(3, dtype=np.float32)

            # 拼接观测
            o_i = np.concatenate([local_features, trans_features, task_features])

            # 验证维度
            assert o_i.shape[0] == self.obs_dim, \
                f"观测维度错误：{o_i.shape[0]} != {self.obs_dim}"

            obs.append(o_i)

        return np.array(obs, dtype=np.float32)

    def _get_global_state(self):
        """
        构建分层聚合的全局状态 (文档 3.1)
        从 524 维 压缩到 124 维

        组成：
        - 用户级：8 用户 × (本地 5 + 传输 5 + 当前任务 3) = 104 维
        - 边缘级：3 基站 × 5 = 15 维
        - 系统级：5 维
        """
        state_parts = []

        # Level 1: 用户级状态 (每用户 13 维)
        for i in range(self.n_users):
            user_state = np.concatenate([
                self.local_queues[i].get_stats_vector(),  # 5 维
                self.trans_queues[i].get_stats_vector(),  # 5 维
                self.new_tasks[i].get_current_task_vector() if self.new_tasks[i] else np.zeros(3, dtype=np.float32)
                # 3 维
            ])
            state_parts.append(user_state)

        # Level 2: 边缘级状态 (每基站 5 维)
        for k in range(self.m_bs):
            edge_state = self.edge_queues[k].get_stats_vector()  # 5 维
            state_parts.append(edge_state)

        # Level 3: 系统级统计 (5 维)
        total_tasks = sum(q.get_actual_size() for q in self.local_queues) + \
                      sum(q.get_actual_size() for q in self.trans_queues) + \
                      sum(q.get_actual_size() for q in self.edge_queues)

        total_workload = sum(q.get_total_workload() for q in self.local_queues) + \
                         sum(q.get_total_workload() for q in self.trans_queues) + \
                         sum(q.get_total_workload() for q in self.edge_queues)

        all_ttls = []
        for q in self.local_queues + self.trans_queues + self.edge_queues:
            for task in q.tasks:
                if task is not None:
                    all_ttls.append(task.ttl_remaining)
        avg_ttl = np.mean(all_ttls) if all_ttls else 0.0

        total_history = len(self.history_drops) + len(self.history_completed)
        drop_rate = len(self.history_drops) / max(1, total_history)
        complete_rate = len(self.history_completed) / max(1, total_history)

        system_stats = np.array([
            total_tasks / 100.0,  # 总任务数归一化
            total_workload / 1e11,  # 总积压归一化
            avg_ttl / Config.NORM_TTL,  # 平均 TTL
            drop_rate,  # 丢弃率
            complete_rate  # 完成率
        ], dtype=np.float32)
        state_parts.append(system_stats)

        # 拼接所有部分
        global_state = np.concatenate(state_parts)

        # 验证维度
        assert global_state.shape[0] == self.global_state_dim, \
            f"全局状态维度错误：{global_state.shape[0]} != {self.global_state_dim}"

        return global_state

    def step(self, actions: np.ndarray):
        """
        环境步进 (文档 1.c, 1.d, 1.f, 1.g)

        Args:
            actions: [n_users], 0=本地，1~M=边缘基站

        Returns:
            next_obs, rewards, done, info
        """
        # 1. 生成新任务
        self.generate_tasks()

        # ==================== 步骤 1: 统计基站负载 (文档 1.e OFDMA) ====================
        # 统计每个基站被多少个用户选择
        bs_user_count = np.zeros(self.m_bs, dtype=int)
        for action in actions:
            if action > 0:  # 如果选择边缘卸载
                bs_id = action - 1
                bs_user_count[bs_id] += 1

        # ==================== 步骤 2: 计算每个用户的传输速率 ====================
        rewards = []
        total_drops_this_step = 0

        for i in range(self.n_users):
            action = actions[i]
            task = self.new_tasks[i]

            reward = 0.0
            delay = 0.0
            energy = 0.0
            drop_penalty = 0.0

            if task is None:
                rewards.append(0.0)
                self.user_rates[i] = 0.0
                self.user_trans_delays[i] = 0.0
                continue

            # ==================== 本地处理 (文档 1.f) ====================
            if action == 0:
                # 计算队列等待时延
                queue_workload = self.local_queues[i].get_total_workload()
                queue_delay = queue_workload / Config.CPU_FREQ_LOCAL

                # 计算处理时延
                comp_delay = task.cycles / Config.CPU_FREQ_LOCAL

                # 总时延 (文档 1.f)
                delay = queue_delay + comp_delay

                # 能耗 (文档 1.f)
                energy = Config.KAPPA * task.cycles * (Config.CPU_FREQ_LOCAL ** 2)

                # 加入本地队列
                self.local_queues[i].add_task(task)

                self.user_rates[i] = 0.0
                self.user_trans_delays[i] = 0.0

            # ==================== 边缘卸载 (文档 1.e, 1.f) ====================
            else:
                bs_id = action - 1

                # 【核心】OFDMA 带宽共享 (文档 1.e)
                # 如果 N 个用户选择同一个基站，每个用户分得 B/N 的带宽
                users_on_bs = bs_user_count[bs_id]
                shared_bandwidth = Config.BANDWIDTH / users_on_bs

                # 计算传输速率 (文档 1.e)
                # R = B_shared * log2(1 + SNR)
                snr = (Config.TX_POWER * Config.CHANNEL_GAIN) / Config.NOISE_POWER
                rate = shared_bandwidth * np.log2(1 + snr)  # bps

                self.user_rates[i] = rate  # 记录用于调试

                # 传输队列等待时延
                queue_workload = self.trans_queues[i].get_total_workload()
                queue_delay = queue_workload / rate

                # 实际传输时延
                trans_delay = task.bits_remaining / rate
                self.user_trans_delays[i] = trans_delay  # 记录用于调试

                # 总时延 (文档 1.f)
                delay = queue_delay + trans_delay

                # 能耗 (文档 1.f)
                energy = Config.TX_POWER * trans_delay

                # 加入传输队列和边缘队列
                self.trans_queues[i].add_task(task)
                self.edge_queues[bs_id].add_task(task)

            # ==================== 检查 TTL (文档 1.b, 1.g) ====================
            if delay > task.ttl:
                drop_penalty = 10.0  # 文档 1.g 丢弃惩罚
                task.is_dropped = True
                total_drops_this_step += 1
                delay = task.ttl

            # ==================== 计算奖励 (文档 1.g) ====================
            # 归一化代价
            delay_norm = delay / 1.0
            energy_norm = energy / 10000.0
            drop_norm = drop_penalty / 10.0

            # 综合代价
            cost = Config.W_DELAY * delay_norm + \
                   Config.W_ENERGY * energy_norm + \
                   Config.W_DROP * drop_norm

            reward = -cost * Config.REWARD_SCALE
            rewards.append(reward)

        # ==================== 步骤 3: 队列演进 (文档 1.d) ====================
        # 3.1 所有任务 TTL 递减
        for q in self.local_queues + self.trans_queues + self.edge_queues:
            q.update_all_ttl(self.slot_length)

        # 3.2 移除超期任务
        for q in self.local_queues + self.trans_queues + self.edge_queues:
            total_drops_this_step += q.remove_expired_tasks()

        # 3.3 队列消减 (按处理能力)
        # 本地队列消减
        for i in range(self.n_users):
            capacity = Config.CPU_FREQ_LOCAL * self.slot_length  # cycles
            self.local_queues[i].reduce_workload(capacity)
            self.local_queues[i].remove_completed_tasks()

        # 传输队列消减
        for i in range(self.n_users):
            rate = Config.BANDWIDTH * np.log2(
                1 + (Config.TX_POWER * Config.CHANNEL_GAIN) / Config.NOISE_POWER
            )
            capacity = rate * self.slot_length  # bits
            self.trans_queues[i].reduce_workload(capacity)
            self.trans_queues[i].remove_completed_tasks()

        # 边缘队列消减
        for k in range(self.m_bs):
            capacity = Config.CPU_FREQ_BS * self.slot_length  # cycles
            self.edge_queues[k].reduce_workload(capacity)
            self.edge_queues[k].remove_completed_tasks()

        # 4. 更新统计
        self.total_drops += total_drops_this_step
        self.history_drops.append(total_drops_this_step)
        self.history_completed.append(total_drops_this_step)  # 简化统计

        # 5. 构建全局状态 (文档 3.1)
        global_state = self._get_global_state()

        next_obs = self._get_obs()
        info = {
            'global_state': global_state,
            'task_drops': total_drops_this_step,
            'total_drops': self.total_drops,
            'bs_load': bs_user_count,  # 记录基站负载
            'user_rates': self.user_rates.copy()  # 记录用户速率
        }

        return next_obs, np.array(rewards), False, info

    def get_global_state(self):
        """获取全局状态 (用于评估)"""
        return self._get_global_state()

    def get_queue_stats(self):
        """获取队列统计信息 (用于分析)"""
        stats = {
            'local_queue_sizes': [q.get_actual_size() for q in self.local_queues],
            'trans_queue_sizes': [q.get_actual_size() for q in self.trans_queues],
            'edge_queue_sizes': [q.get_actual_size() for q in self.edge_queues],
            'local_workloads': [q.get_total_workload() for q in self.local_queues],
            'trans_workloads': [q.get_total_workload() for q in self.trans_queues],
            'edge_workloads': [q.get_total_workload() for q in self.edge_queues],
        }
        return stats