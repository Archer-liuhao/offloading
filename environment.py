# environment.py
"""
文档 1 系统模型实现
包括 MEC 网络、任务模型、队列模型、通信模型、延迟能耗模型
"""
import numpy as np
from dataclasses import dataclass
from typing import List, Optional
from config import Config


@dataclass
class Task:
    """任务数据结构 (文档 1.b)"""
    data_size: float
    density: float
    ttl: float
    ttl_remaining: float
    cycles: float
    cycles_remaining: float = 0.0
    bits_remaining: float = 0.0
    is_completed: bool = False
    is_dropped: bool = False

    def __post_init__(self):
        self.ttl_remaining = self.ttl
        self.cycles_remaining = self.cycles
        self.bits_remaining = self.data_size * 1e6 * 8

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
        """获取任务特征向量 (用于固定长度表示)"""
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
    """固定长度任务队列 (文档 1.d)"""

    def __init__(self, max_size: int, queue_type: str = 'local'):
        self.max_size = max_size
        self.queue_type = queue_type
        self.tasks: List[Optional[Task]] = [None] * max_size
        self.actual_size = 0

    def add_task(self, task: Task) -> bool:
        for i in range(self.max_size):
            if self.tasks[i] is None:
                self.tasks[i] = task
                self.actual_size += 1
                return True
        self.tasks.pop(0)
        self.tasks.append(task)
        return True

    def update_all_ttl(self, delta_t: float):
        for i in range(self.max_size):
            if self.tasks[i] is not None:
                self.tasks[i].update_ttl(delta_t)

    def remove_expired_tasks(self) -> int:
        dropped_count = 0
        for i in range(self.max_size):
            if self.tasks[i] is not None and self.tasks[i].is_dropped:
                self.tasks[i] = None
                dropped_count += 1
                self.actual_size -= 1
        return dropped_count

    def reduce_workload(self, capacity: float):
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
            else:
                reduce_amount = min(remaining_capacity, self.tasks[i].cycles_remaining)
                self.tasks[i].reduce_cycles(reduce_amount)
                remaining_capacity -= reduce_amount

    def get_total_workload(self) -> float:
        total = 0.0
        for task in self.tasks:
            if task is not None:
                if self.queue_type == 'trans':
                    total += task.bits_remaining
                else:
                    total += task.cycles_remaining
        return total

    def get_min_ttl(self) -> float:
        min_ttl = float('inf')
        for task in self.tasks:
            if task is not None:
                min_ttl = min(min_ttl, task.ttl_remaining)
        return min_ttl if min_ttl != float('inf') else 0.0

    def get_avg_ttl(self) -> float:
        ttls = [task.ttl_remaining for task in self.tasks if task is not None]
        return np.mean(ttls) if ttls else 0.0

    def get_max_single_workload(self) -> float:
        max_workload = 0.0
        for task in self.tasks:
            if task is not None:
                if self.queue_type == 'trans':
                    max_workload = max(max_workload, task.bits_remaining)
                else:
                    max_workload = max(max_workload, task.cycles_remaining)
        return max_workload

    def get_feature_matrix(self) -> np.ndarray:
        """获取固定长度特征矩阵 (用于局部观测)"""
        features = np.zeros((self.max_size, 2), dtype=np.float32)
        for i in range(self.max_size):
            if self.tasks[i] is not None:
                features[i] = self.tasks[i].get_feature_vector(self.queue_type)
        return features

    def get_stats_vector(self) -> np.ndarray:
        """获取队列统计特征向量 (用于全局状态)"""
        task_count = self.actual_size / self.max_size
        if self.queue_type == 'trans':
            total_workload = self.get_total_workload() / Config.NORM_BITS
            max_single = self.get_max_single_workload() / Config.NORM_BITS
        else:
            total_workload = self.get_total_workload() / Config.NORM_CYCLES
            max_single = self.get_max_single_workload() / Config.NORM_CYCLES
        min_ttl = self.get_min_ttl() / Config.NORM_TTL
        avg_ttl = self.get_avg_ttl() / Config.NORM_TTL
        return np.array([task_count, total_workload, min_ttl, avg_ttl, max_single], dtype=np.float32)

    def remove_completed_tasks(self):
        for i in range(self.max_size):
            if self.tasks[i] is not None and self.tasks[i].is_completed:
                self.tasks[i] = None
                self.actual_size -= 1

    def clear(self):
        self.tasks = [None] * self.max_size
        self.actual_size = 0

    def get_actual_size(self) -> int:
        return self.actual_size


class MECEnvironment:
    """多用户协同计算卸载环境 (文档 1)"""

    def __init__(self):
        self.n_users = Config.N_USERS
        self.m_bs = Config.M_BS
        self.action_dim = Config.ACTION_DIM
        self.slot_length = Config.SLOT_LENGTH
        self.obs_dim = Config.obs_dim
        self.global_state_dim = Config.global_state_dim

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

        self.new_tasks: List[Optional[Task]] = [None] * self.n_users
        self.total_drops = 0
        self.total_completed = 0
        self.history_drops = []
        self.history_completed = []

        self.reset()

    def reset(self):
        for q in self.local_queues:
            q.clear()
        for q in self.trans_queues:
            q.clear()
        for q in self.edge_queues:
            q.clear()
        self.new_tasks = [None] * self.n_users
        self.total_drops = 0
        self.total_completed = 0
        self.history_drops = []
        self.history_completed = []
        return self._get_obs()

    def _get_user_profile(self, user_id: int) -> List[float]:
        if user_id < 3:
            return Config.USER_PROFILES[0]
        elif user_id < 6:
            return Config.USER_PROFILES[1]
        else:
            return Config.USER_PROFILES[2]

    def generate_tasks(self):
        for i in range(self.n_users):
            probs = self._get_user_profile(i)
            task_type = np.random.choice(len(Config.TASK_TYPES), p=probs)
            t_info = Config.TASK_TYPES[task_type]
            data_size = t_info[0] * np.random.uniform(0.8, 1.2)
            density = t_info[1]
            ttl = t_info[2]
            cycles = data_size * 1e6 * 8 * density
            task = Task(data_size=data_size, density=density, ttl=ttl,
                        ttl_remaining=ttl, cycles=cycles)
            self.new_tasks[i] = task

    def _get_obs(self):
        """构建局部观测 (文档 3.1)"""
        obs = []
        for i in range(self.n_users):
            local_features = self.local_queues[i].get_feature_matrix().flatten()
            trans_features = self.trans_queues[i].get_feature_matrix().flatten()
            if self.new_tasks[i] is not None:
                task_features = self.new_tasks[i].get_current_task_vector()
            else:
                task_features = np.zeros(3, dtype=np.float32)
            o_i = np.concatenate([local_features, trans_features, task_features])
            assert o_i.shape[0] == self.obs_dim
            obs.append(o_i)
        return np.array(obs, dtype=np.float32)

    def _get_global_state(self):
        """构建分层聚合的全局状态 (文档 3.1)"""
        state_parts = []
        for i in range(self.n_users):
            user_state = np.concatenate([
                self.local_queues[i].get_stats_vector(),
                self.trans_queues[i].get_stats_vector(),
                self.new_tasks[i].get_current_task_vector() if self.new_tasks[i] else np.zeros(3, dtype=np.float32)
            ])
            state_parts.append(user_state)
        for k in range(self.m_bs):
            edge_state = self.edge_queues[k].get_stats_vector()
            state_parts.append(edge_state)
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
            total_tasks / 100.0, total_workload / 1e11,
            avg_ttl / Config.NORM_TTL, drop_rate, complete_rate
        ], dtype=np.float32)
        state_parts.append(system_stats)
        global_state = np.concatenate(state_parts)
        assert global_state.shape[0] == self.global_state_dim
        return global_state

    def step(self, actions: np.ndarray):
        """环境步进 (文档 1.c, 1.d, 1.f, 1.g)"""
        self.generate_tasks()
        rewards = []
        total_drops_this_step = 0
        total_completed_this_step = 0

        for i in range(self.n_users):
            action = actions[i]
            task = self.new_tasks[i]
            reward = 0.0
            delay = 0.0
            energy = 0.0
            drop_penalty = 0.0

            if task is None:
                rewards.append(0.0)
                continue

            if action == 0:
                queue_workload = self.local_queues[i].get_total_workload()
                queue_delay = queue_workload / Config.CPU_FREQ_LOCAL
                comp_delay = task.cycles / Config.CPU_FREQ_LOCAL
                delay = queue_delay + comp_delay
                energy = Config.KAPPA * task.cycles * (Config.CPU_FREQ_LOCAL ** 2)
                self.local_queues[i].add_task(task)
            else:
                bs_id = action - 1
                rate = Config.BANDWIDTH * np.log2(
                    1 + (Config.TX_POWER * Config.CHANNEL_GAIN) / Config.NOISE_POWER
                )
                queue_workload = self.trans_queues[i].get_total_workload()
                queue_delay = queue_workload / rate
                trans_delay = task.bits_remaining / rate
                delay = queue_delay + trans_delay
                energy = Config.TX_POWER * trans_delay
                self.trans_queues[i].add_task(task)
                self.edge_queues[bs_id].add_task(task)

            if delay > task.ttl:
                drop_penalty = 10.0
                task.is_dropped = True
                total_drops_this_step += 1
                delay = task.ttl

            cost = delay + 0.001 * energy + drop_penalty
            reward = -cost
            rewards.append(reward)

        for q in self.local_queues + self.trans_queues + self.edge_queues:
            q.update_all_ttl(self.slot_length)
        for q in self.local_queues + self.trans_queues + self.edge_queues:
            total_drops_this_step += q.remove_expired_tasks()
        for i in range(self.n_users):
            capacity = Config.CPU_FREQ_LOCAL * self.slot_length
            self.local_queues[i].reduce_workload(capacity)
            self.local_queues[i].remove_completed_tasks()
        for i in range(self.n_users):
            rate = Config.BANDWIDTH * np.log2(
                1 + (Config.TX_POWER * Config.CHANNEL_GAIN) / Config.NOISE_POWER
            )
            capacity = rate * self.slot_length
            self.trans_queues[i].reduce_workload(capacity)
            self.trans_queues[i].remove_completed_tasks()
        for k in range(self.m_bs):
            capacity = Config.CPU_FREQ_BS * self.slot_length
            self.edge_queues[k].reduce_workload(capacity)
            self.edge_queues[k].remove_completed_tasks()

        self.total_drops += total_drops_this_step
        self.history_drops.append(total_drops_this_step)
        self.history_completed.append(total_completed_this_step)

        global_state = self._get_global_state()
        next_obs = self._get_obs()
        info = {
            'global_state': global_state,
            'task_drops': total_drops_this_step,
            'total_drops': self.total_drops,
            'queue_stats': self.get_queue_stats()
        }
        return next_obs, np.array(rewards), False, info

    def get_global_state(self):
        return self._get_global_state()

    def get_queue_stats(self):
        return {
            'local_queue_sizes': [q.get_actual_size() for q in self.local_queues],
            'trans_queue_sizes': [q.get_actual_size() for q in self.trans_queues],
            'edge_queue_sizes': [q.get_actual_size() for q in self.edge_queues],
            'local_workloads': [q.get_total_workload() for q in self.local_queues],
            'trans_workloads': [q.get_total_workload() for q in self.trans_queues],
            'edge_workloads': [q.get_total_workload() for q in self.edge_queues],
        }