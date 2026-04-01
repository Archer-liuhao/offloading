# config.py
"""
文档 4.1 参数设置
所有超参数和系统配置集中管理
"""
import torch
import os


class Config:
    # ==================== 空间规模 ====================
    N_USERS = 8  # 移动设备数量 (文档 4.1)
    M_BS = 3  # 边缘基站数量
    ACTION_DIM = M_BS + 1  # 动作空间 (0:本地，1~M:基站)

    # ==================== 队列配置 (固定长度) ====================
    LOCAL_QUEUE_SIZE = 10  # 本地队列固定长度 (文档 1.d)
    TRANS_QUEUE_SIZE = 10  # 传输队列固定长度
    EDGE_QUEUE_SIZE = 30  # 边缘队列固定长度
    TASK_FEATURE_DIM = 2  # 每任务特征：(剩余量，TTL)
    CURRENT_TASK_DIM = 3  # 当前任务特征：(数据量，密度，TTL)
    QUEUE_STATS_DIM = 5  # 每队列统计特征维度

    # ==================== 观测与状态维度 ====================
    # 局部观测：本地队列 (10×2) + 传输队列 (10×2) + 当前任务 (3) = 43 维 (文档 3.1)
    obs_dim = LOCAL_QUEUE_SIZE * TASK_FEATURE_DIM + \
              TRANS_QUEUE_SIZE * TASK_FEATURE_DIM + \
              CURRENT_TASK_DIM

    # 全局状态：用户级 (8×13) + 边缘级 (3×5) + 系统级 (5) = 124 维 (文档 3.1)
    global_state_dim = N_USERS * (QUEUE_STATS_DIM * 2 + CURRENT_TASK_DIM) + \
                       M_BS * QUEUE_STATS_DIM + 5

    # ==================== 时间尺度 ====================
    SLOT_LENGTH = 0.05  # 50ms (文档 4.1)
    TOTAL_EPISODES = 30000  # 总训练回合数
    TRAIN_STEPS_PER_EPISODE = 300  # 每个回合的时隙数
    EVAL_EPISODES = 50  # 评估回合数

    # ==================== 计算资源 ====================
    CPU_FREQ_LOCAL = 2.5e9  # 2.5 GHz (文档 4.1)
    CPU_FREQ_BS = 10e9  # 10 GHz

    # ==================== 通信资源 ====================
    BANDWIDTH = 50e6  # 50 MHz
    TX_POWER = 10 ** (23 / 10)  # 23 dbm -> mW
    NOISE_POWER = 10 ** (-100 / 10)  # -100 dbm -> mW
    CHANNEL_GAIN = 1e-8

    # ==================== 能耗模型 ====================
    KAPPA = 1e-28  # 本地计算能效系数 (文档 4.1)

    # ==================== 任务模型 (文档 4.2) ====================
    # [数据量 (MB), 计算密度 cycles/bit, 生存时间 (秒)]
    TASK_TYPES = [
        [1.2, 50, 0.8],  # Type 1: 数据密集型
        [0.1, 1500, 1.2],  # Type 2: 计算密集型
        [0.6, 400, 0.8],  # Type 3: 均衡型
        [0.3, 250, 0.25]  # Type 4: 短时效
    ]

    # 用户画像任务分布概率 (文档 4.2 表 2)
    USER_PROFILES = [
        [0.6, 0.2, 0.1, 0.1],  # User 1-3: IoT-heavy
        [0.2, 0.3, 0.3, 0.2],  # User 4-6: Balanced
        [0.2, 0.5, 0.2, 0.1]  # User 7-8: Compute-heavy
    ]

    # ==================== 算法超参数 ====================
    GAMMA = 0.99  # 折扣因子 (文档 2.4)
    LAMBDA = 0.95  # GAE 参数
    LR_ACTOR = 3e-4  # Actor 学习率
    LR_CRITIC = 3e-4  # Critic 学习率
    EPOCHS = 10  # PPO 更新轮数
    CLIP_RATIO = 0.2  # PPO 截断比

    # 信息瓶颈参数 (文档 2.1)
    IB_BETA = 0.01  # KL 散度惩罚系数
    Z_DIM = 32  # 语义向量维度
    FEATURE_DIM = 64  # 特征编码维度

    # 决策偏置配置 (文档 2.3)
    BIAS_SCALE = 0.3  # 初始缩放系数
    USE_TANH = False  # 不使用 tanh 约束

    # 注意力配置 (文档 2.2)
    USE_MULTI_HEAD = False  # 使用单头注意力
    N_HEADS = 4  # 多头注意力头数

    # ==================== 训练配置 ====================
    GRAD_CLIP_NORM = 0.5  # 梯度裁剪范数
    SAVE_INTERVAL = 50  # 模型保存间隔
    LOG_INTERVAL = 10  # 日志输出间隔

    # ==================== 归一化系数 ====================
    NORM_CYCLES = 1e10  # 计算量归一化系数
    NORM_BITS = 1e10  # 传输量归一化系数
    NORM_DATA = 2.0  # 数据量归一化系数
    NORM_TTL = 1.2  # TTL 归一化系数 (秒)
    NORM_DENSITY = 2000  # 计算密度归一化系数

    # ==================== 路径配置 ====================
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    RESULT_DIR = "./results"
    MODEL_DIR = "./models"

    @classmethod
    def init_dirs(cls):
        """初始化保存目录"""
        os.makedirs(cls.RESULT_DIR, exist_ok=True)
        os.makedirs(cls.MODEL_DIR, exist_ok=True)

    @classmethod
    def print_dims(cls):
        """打印维度信息用于验证"""
        print(f"  [Config] 局部观测维度：{cls.obs_dim}")
        print(f"  [Config] 全局状态维度：{cls.global_state_dim}")
        expected = cls.N_USERS * (cls.QUEUE_STATS_DIM * 2 + cls.CURRENT_TASK_DIM) + \
                   cls.M_BS * cls.QUEUE_STATS_DIM + 5
        print(f"  [Config] 全局状态维度验证：{expected}")
        assert cls.global_state_dim == expected, "全局状态维度计算错误！"