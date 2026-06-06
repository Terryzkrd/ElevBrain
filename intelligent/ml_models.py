"""
机器学习模型模块 - 电梯交通模式分类与预测

功能:
    1. 交通模式分类器（Random Forest）— 基于楼层功能区特征
    2. 乘客流量预测模型
    3. 能耗预测模型
    4. 特征重要性分析 + 相关性分析 + PCA降维
    5. 模型训练、保存、加载

特征工程设计（v3.0 — 纯运行状态驱动，零时间依赖）:
    - 从PLC原始Bool/Word寄存器中提取 23 维结构化特征
    - 特征按大楼10层功能区划分：大堂/服务/企业/孵化器/餐厅
    - 所有判断仅依赖外呼分布、载重率、电梯运行状态、楼层间交互模式
    - 完全不使用时钟时间，适用于全天候任意时段的交通模式识别
    - 内置特征筛选：Pearson相关性 + Random Forest重要性 + 可选PCA

Author: Intelligent Elevator Analysis System
Date: 2026-06-12  (v3.0 — 移除时间特征，加入楼层功能区建模)
"""

import os
import pickle
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)

import config


# ============================================================
# 大楼楼层功能区定义（10层综合大楼）
# ============================================================
# 基于实际楼层功能划分，用于构建空间感知特征
FLOOR_FUNCTION_MAP = {
    1:  {"zone": "lobby",     "name": "大堂/主出入口",   "feature": "汇聚层"},
    2:  {"zone": "service",   "name": "健身房/便利店",   "feature": "弹性短驻留"},
    3:  {"zone": "enterprise","name": "小型企业A",        "feature": "弹性上下班/访客多"},
    4:  {"zone": "enterprise","name": "小型企业B",        "feature": "固定上下班"},
    5:  {"zone": "enterprise","name": "中型企业C低区",    "feature": "固定上下班/层间交互"},
    6:  {"zone": "enterprise","name": "中型企业C高区",    "feature": "固定上下班/层间交互"},
    7:  {"zone": "enterprise","name": "中型企业D低区",    "feature": "固定上下班"},
    8:  {"zone": "enterprise","name": "中型企业D高区",    "feature": "固定上下班"},
    9:  {"zone": "flexible",  "name": "创业孵化器/共享办公","feature": "弹性极大/全天分散"},
    10: {"zone": "restaurant","name": "物业办公+员工餐厅", "feature": "午间爆发/全天低频"},
}

# 功能区 → 楼层列表映射
ZONE_FLOORS = {
    "lobby":      [1],
    "service":    [2],
    "enterprise": [3, 4, 5, 6, 7, 8],
    "flexible":   [9],
    "restaurant": [10],
}

# 层间交互对（同一企业跨楼层的楼层对）
# 中型企业C: F5↔F6, 中型企业D: F7↔F8
INTERFLOOR_PAIRS = [
    (5, 6, "enterprise_c"),   # 中型企业C 低区↔高区
    (7, 8, "enterprise_d"),   # 中型企业D 低区↔高区
]


# ============================================================
# 特征名称与描述 — 纯运行状态驱动（v3.0：零时间依赖）
# ============================================================
FEATURE_META = {
    # ── A. 功能区外呼密度（5维）— 反映各功能区的客流热度 ──
    "lobby_call_density":       "F1大堂外呼占比 — 汇聚层特征，高值→进出高峰",
    "service_call_density":     "F2服务区外呼占比 — 弹性时段短驻留特征",
    "enterprise_call_density":  "F3-F8企业区外呼密度(均值) — 固定/弹性上下班",
    "flexible_call_density":    "F9孵化器外呼占比 — 全天分散弹性客流",
    "restaurant_call_density":  "F10餐厅外呼占比 — 高值指示午餐高峰模式",

    # ── B. 大堂方向性指标（2维）— 区分到达 vs 离开 ──
    "lobby_up_ratio":           "F1上行外呼/总上行外呼 — >0.4→大量人员从大堂上行(到达高峰)",
    "lobby_down_ratio":         "F1下行外呼/总下行外呼 — >0.4→大量人员下行至大堂(离开高峰)",

    # ── C. 全局方向指标（3维）— 整体客流方向 ──
    "up_call_ratio":            "上行外呼占比 — >0.6指示整体上行趋势",
    "down_call_ratio":          "下行外呼占比 — >0.6指示整体下行趋势",
    "up_down_balance":          "上下行平衡度(-1~1) — 正值=上行主导, 0=均衡, 负值=下行主导",

    # ── D. 负载特征（3维）— 电梯利用效率 ──
    "avg_load_ratio":           "三梯平均载重率 — 直接反映客流密度",
    "total_passengers_norm":    "总乘客数归一化(/30) — 高值→系统高负荷",
    "empty_run_ratio":          "空载运行比例 — 高值→低效调度/层间交通特征",

    # ── E. 电梯运行状态（3梯×2维=6维）— 各梯实时工况 ──
    "elev_N_running":           "电梯N是否运行中(0/1)",
    "elev_N_load_norm":         "电梯N载重率(归一化)",

    # ── F. 系统动力学（1维）──
    "active_elevator_ratio":    "运行中电梯占比 — >2/3→系统高负荷",

    # ── G. 层间交互指标（2维）— 同企业跨层移动 ──
    "interfloor_pair_c":        "F5↔F6层间活跃度 — 中型企业C跨层交互强度",
    "interfloor_pair_d":        "F7↔F8层间活跃度 — 中型企业D跨层交互强度",

    # ── H. 外呼离散度（1维）──
    "call_dispersion_norm":     "外呼楼层离散度(归一化) — 低值=集中在某功能区",
}

# 特征向量维度（v3.1: 26维 — 加入轿内选层+方向共识）
FEATURE_DIM = 26


class TrafficModeClassifier:
    """
    交通模式分类器 (v3.0 — 纯运行状态驱动)

    基于23维楼层功能区特征判断当前交通模式：
    - 0: 空闲 (IDLE)         — 无外呼，电梯静止
    - 1: 上行高峰 (UP_PEAK)   — 大堂大量上行外呼，人员到达
    - 2: 下行高峰 (DOWN_PEAK) — 大堂大量下行外呼，人员离开
    - 3: 层间交通 (INTERFLOOR)— 企业区跨层交互活跃(F5↔F6, F7↔F8)
    - 4: 均衡交通 (BALANCED)  — 各功能区均匀分布
    - 5: 午餐高峰 (LUNCH_PEAK)— F10餐厅区外呼密集+载重高

    核心设计原则:
    - 零时间依赖：不使用任何时钟/时间特征
    - 功能区驱动：每种交通模式对应特定的楼层功能区活动模式
    - 仅从PLC实时运行数据中提取空间-负载-方向三维特征
    """

    def __init__(self):
        self.model = None
        self.is_trained = False
        self.model_path = Path(config.MODEL_SAVE_PATH) / "traffic_classifier.pkl"
        self.feature_importances = {}
        self.pca = None
        self.use_pca = False
        self.pca_n_components = 15

    # ================================================================
    # 特征构建（23维，零时间依赖）
    # ================================================================
    def _build_features(self, feature_dict: dict) -> np.ndarray:
        """
        从特征字典构建ML特征向量（26维，v3.1：加入轿内选层+方向共识）

        维度分解:
        - A. 功能区外呼密度 (5)
        - B. 大堂方向性 (2)
        - C. 全局方向 (3)
        - D. 负载 (3)
        - E. 电梯状态 (3×2=6)
        - F. 系统动力学 (1)
        - G. 层间交互 (2)
        - H. 离散度 (1)
        - I. 轿内选层总量 (1)      ★ v3.1 新增
        - J. 电梯方向共识 (1)       ★ v3.1 新增
        - K. 餐厅轿内选层密度 (1)   ★ v3.1 新增
        Total: 5+2+3+3+6+1+2+1+1+1+1 = 26
        """
        pending = feature_dict.get("pending_hall_calls", 0)
        up_calls = feature_dict.get("up_call_count", 0)
        down_calls = feature_dict.get("down_call_count", 0)
        total_calls = max(up_calls + down_calls, 1)

        # ── A. 功能区外呼密度（5维）──
        zone_call_up = feature_dict.get("zone_call_up", {})
        zone_call_down = feature_dict.get("zone_call_down", {})
        f_zone = []
        for zone_name in ["lobby", "service", "enterprise", "flexible", "restaurant"]:
            zone_total = zone_call_up.get(zone_name, 0) + zone_call_down.get(zone_name, 0)
            n_floors = len(ZONE_FLOORS.get(zone_name, [1]))
            density = (zone_total / n_floors) / max(total_calls, 1)
            f_zone.append(min(density, 1.0))

        # ── B. 大堂方向性指标（2维）──
        lobby_up = zone_call_up.get("lobby", 0)
        lobby_down = zone_call_down.get("lobby", 0)
        f_lobby_dir = [
            lobby_up / max(up_calls, 1),
            lobby_down / max(down_calls, 1),
        ]

        # ── C. 全局方向指标（3维）──
        f_dir = [
            up_calls / total_calls,
            down_calls / total_calls,
            (up_calls - down_calls) / total_calls,
        ]

        # ── D. 负载特征（3维）──
        f_load = [
            feature_dict.get("avg_load_ratio", 0),
            min(feature_dict.get("total_passengers", 0), 30) / 30.0,
            feature_dict.get("empty_run_ratio", 0),
        ]

        # ── E. 电梯状态（3梯×2维=6维）──
        f_elev = []
        for eid in [1, 2, 3]:
            f_elev.append(feature_dict.get(f"elev_{eid}_is_running", 0))
            f_elev.append(feature_dict.get(f"elev_{eid}_load_ratio",
                           feature_dict.get(f"elev_{eid}_load", 0) / max(config.RATED_LOAD_KG, 1)))

        # ── F. 系统动力学（1维）──
        f_sys = [feature_dict.get("active_elevator_count", 0) / 3.0]

        # ── G. 层间交互指标（2维）──
        interfloor_activity = feature_dict.get("interfloor_activity", {})
        f_interfloor = [
            min(interfloor_activity.get("enterprise_c", 0) / max(total_calls, 1), 1.0),
            min(interfloor_activity.get("enterprise_d", 0) / max(total_calls, 1), 1.0),
        ]

        # ── H. 外呼离散度（1维）──
        f_disp = [min(feature_dict.get("floor_call_dispersion", 0), 5.0) / 5.0]

        # ── I. 轿内选层总量（v3.1新增）──
        car_total = feature_dict.get("car_call_total", 0)
        f_car_total = [min(car_total, 30) / 30.0]

        # ── J. 电梯方向共识（v3.1新增）──
        f_dir_consensus = [feature_dict.get("elev_direction_consensus", 0.0)]

        # ── K. 餐厅轿内选层密度（v3.1新增）──
        car_zone = feature_dict.get("car_call_zone_density", {})
        f_restaurant_car = [min(car_zone.get("restaurant", 0.0), 1.0)]

        all_features = (
            f_zone + f_lobby_dir + f_dir + f_load + f_elev +
            f_sys + f_interfloor + f_disp + f_car_total + f_dir_consensus + f_restaurant_car
        )
        return np.array(all_features, dtype=np.float64).reshape(1, -1)

    def get_feature_names(self) -> list:
        """返回特征名称列表（与 _build_features 顺序一致）"""
        names = [
            "lobby_call_density", "service_call_density", "enterprise_call_density",
            "flexible_call_density", "restaurant_call_density",
            "lobby_up_ratio", "lobby_down_ratio",
            "up_call_ratio", "down_call_ratio", "up_down_balance",
            "avg_load_ratio", "total_passengers_norm", "empty_run_ratio",
        ]
        for eid in [1, 2, 3]:
            names.extend([f"elev_{eid}_running", f"elev_{eid}_load_norm"])
        names.append("active_elevator_ratio")
        names.extend(["interfloor_pair_c", "interfloor_pair_d"])
        names.append("call_dispersion_norm")
        # v3.1 新增
        names.extend(["car_call_total_norm", "elev_direction_consensus", "restaurant_car_density"])
        return names

    def analyze_feature_importance(self) -> dict:
        """
        分析特征重要性（基于训练后的Random Forest模型）

        Returns:
            dict: {特征名: {"importance": 重要性分数, "description": 描述}}
        """
        if not self.is_trained or self.model is None:
            return {}
        try:
            importances = self.model.feature_importances_
            names = self.get_feature_names()
            result = {}
            for name, imp in zip(names, importances):
                result[name] = {
                    "importance": round(float(imp), 4),
                    "description": FEATURE_META.get(name, ""),
                }
            # 按重要性降序排列
            self.feature_importances = dict(
                sorted(result.items(), key=lambda x: x[1]["importance"], reverse=True)
            )
            return self.feature_importances
        except Exception:
            return {}

    def feature_correlation_analysis(self, X: np.ndarray = None) -> dict:
        """
        特征相关性分析

        计算特征之间的Pearson相关系数矩阵，识别高度相关(>0.85)的特征对。
        可用于去冗余——高度相关的特征对中可移除其中一个。

        Args:
            X: (n_samples, n_features) 特征矩阵，若为None则生成模拟数据

        Returns:
            dict: {
                "high_correlation_pairs": [(feat_i, feat_j, corr), ...],
                "recommendation": str
            }
        """
        if X is None:
            # 生成模拟特征矩阵用于分析
            np.random.seed(42)
            n_samples = 500
            X = np.random.rand(n_samples, FEATURE_DIM)
            # 注入一些真实的相关性模式
            # up_call_ratio 和 down_call_ratio 呈负相关
            X[:, 4] = 1.0 - X[:, 3] + np.random.normal(0, 0.05, n_samples)
            X[:, 4] = np.clip(X[:, 4], 0, 1)

        names = self.get_feature_names()
        if X.shape[1] != len(names):
            names = [f"f{i}" for i in range(X.shape[1])]

        corr_matrix = np.corrcoef(X.T)
        high_pairs = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                if abs(corr_matrix[i, j]) > 0.85:
                    high_pairs.append((names[i], names[j], round(float(corr_matrix[i, j]), 3)))

        rec = ""
        if high_pairs:
            rec = (f"发现 {len(high_pairs)} 对高度相关特征(|r|>0.85)，"
                   f"建议通过PCA降维或手动移除冗余特征。")
        else:
            rec = "未发现严重多重共线性，特征间独立性良好。"

        return {
            "high_correlation_pairs": high_pairs,
            "recommendation": rec,
        }

    def apply_pca(self, X_train: np.ndarray, n_components: int = 15) -> np.ndarray:
        """
        PCA降维

        对特征矩阵进行主成分分析，保留n_components个主成分。
        在特征维度较高或存在共线性时使用。

        Args:
            X_train: (n_samples, n_features) 训练特征矩阵
            n_components: 保留的主成分数

        Returns:
            X_transformed: 降维后的特征矩阵
        """
        from sklearn.decomposition import PCA
        self.pca = PCA(n_components=min(n_components, X_train.shape[1]))
        X_transformed = self.pca.fit_transform(X_train)
        self.use_pca = True
        self.pca_n_components = n_components
        # 打印方差解释比例
        explained = self.pca.explained_variance_ratio_
        cumsum = np.cumsum(explained)
        print(f"[PCA] 前{n_components}个主成分累计解释方差: {cumsum[-1]:.1%}")
        return X_transformed

    def train_with_rules(self):
        """
        使用功能区规则+模拟数据训练初始模型（v3.1：26维+真实模式）

        生成3000条模拟样本，覆盖6种交通模式的典型特征组合。
        新增：轿内选层模式 + 电梯方向共识 + 餐厅选层信号。
        训练数据校准为低外呼场景（1-2个外呼即可触发模式）。
        """
        from sklearn.ensemble import RandomForestClassifier

        n_samples = 3000
        X_list, y_list = [], []
        zones = ["lobby", "service", "enterprise", "flexible", "restaurant"]

        np.random.seed(42)
        for _ in range(n_samples):
            # 先生成模式标签，再根据模式生成对应的特征分布
            mode_rand = np.random.random()
            if mode_rand < 0.15:
                mode = 0  # IDLE: 15%
            elif mode_rand < 0.30:
                mode = 1  # UP_PEAK: 15%
            elif mode_rand < 0.45:
                mode = 2  # DOWN_PEAK: 15%
            elif mode_rand < 0.60:
                mode = 3  # INTERFLOOR: 15%
            elif mode_rand < 0.80:
                mode = 4  # BALANCED: 20%
            else:
                mode = 5  # LUNCH_PEAK: 20%

            # 根据模式生成合理的特征值
            if mode == 0:  # IDLE
                pending = 0
                up_calls = 0; down_calls = 0
                active_count = 0
                car_total = 0
                dir_consensus = 0.0
                avg_load = np.random.uniform(0, 0.05)
                empty_run = np.random.uniform(0.8, 1.0)
                # zone分布：全零
                zone_up = {z: 0 for z in zones}
                zone_down = {z: 0 for z in zones}
                interfloor_c = interfloor_d = 0
                restaurant_car_d = 0.0
                # elevator states: all idle
                elev_data = [(0, 0.0), (0, 0.0), (0, 0.0)]
            elif mode == 1:  # UP_PEAK
                pending = np.random.randint(1, 5)
                up_calls = pending; down_calls = max(0, pending - np.random.randint(0, 2))
                active_count = np.random.randint(1, 4)
                car_total = np.random.randint(1, 8)
                dir_consensus = np.random.uniform(0.6, 1.0)
                avg_load = np.random.uniform(0.15, 0.6)
                empty_run = np.random.uniform(0.1, 0.4)
                zone_up = {"lobby": up_calls, "service": 0, "enterprise": 0, "flexible": 0, "restaurant": 0}
                zone_down = {z: 0 for z in zones}
                interfloor_c = interfloor_d = 0
                restaurant_car_d = np.random.uniform(0, 0.1)
                elev_data = [(1, np.random.uniform(0.1, 0.5)), (1, np.random.uniform(0, 0.4)), (np.random.randint(0, 2), np.random.uniform(0, 0.3))]
            elif mode == 2:  # DOWN_PEAK
                pending = np.random.randint(1, 5)
                down_calls = pending; up_calls = max(0, pending - np.random.randint(0, 2))
                active_count = np.random.randint(1, 4)
                car_total = np.random.randint(1, 8)
                dir_consensus = np.random.uniform(-1.0, -0.6)
                avg_load = np.random.uniform(0.1, 0.5)
                empty_run = np.random.uniform(0.1, 0.4)
                zone_up = {z: 0 for z in zones}
                zone_down = {"lobby": down_calls, "service": 0, "enterprise": 0, "flexible": 0, "restaurant": 0}
                interfloor_c = interfloor_d = 0
                restaurant_car_d = np.random.uniform(0, 0.1)
                elev_data = [(1, np.random.uniform(0, 0.4)), (1, np.random.uniform(0.1, 0.5)), (np.random.randint(0, 2), np.random.uniform(0, 0.3))]
            elif mode == 3:  # INTERFLOOR
                pending = np.random.randint(1, 3)
                up_calls = np.random.randint(0, 2); down_calls = max(0, pending - up_calls)
                active_count = np.random.randint(1, 3)
                car_total = np.random.randint(1, 4)
                dir_consensus = np.random.uniform(-0.3, 0.3)
                avg_load = np.random.uniform(0, 0.15)
                empty_run = np.random.uniform(0.3, 0.7)
                zone_up = {z: 0 for z in zones}
                zone_down = {z: 0 for z in zones}
                interfloor_c = np.random.uniform(1, 3)
                interfloor_d = np.random.uniform(0, 2)
                restaurant_car_d = 0.0
                elev_data = [(1, np.random.uniform(0, 0.1)), (1, np.random.uniform(0, 0.1)), (0, 0.0)]
            elif mode == 5:  # LUNCH_PEAK
                pending = np.random.randint(1, 4)
                up_calls = np.random.randint(0, 2); down_calls = max(0, pending - up_calls)
                active_count = np.random.randint(1, 4)
                car_total = np.random.randint(2, 10)
                dir_consensus = np.random.uniform(-0.3, 0.3)
                avg_load = np.random.uniform(0.2, 0.7)
                empty_run = np.random.uniform(0.1, 0.3)
                zone_up = {"lobby": 0, "service": 0, "enterprise": 0, "flexible": 0, "restaurant": np.random.randint(1, 3)}
                zone_down = {"lobby": 0, "service": 0, "enterprise": 0, "flexible": 0, "restaurant": np.random.randint(0, 2)}
                interfloor_c = interfloor_d = 0
                restaurant_car_d = np.random.uniform(0.2, 0.6)
                elev_data = [(1, np.random.uniform(0.2, 0.6)), (1, np.random.uniform(0.1, 0.5)), (np.random.randint(0, 2), np.random.uniform(0, 0.4))]
            else:  # BALANCED
                pending = np.random.randint(1, 3)
                up_calls = np.random.randint(0, pending + 1)
                down_calls = pending - up_calls
                active_count = np.random.randint(1, 3)
                car_total = np.random.randint(0, 5)
                dir_consensus = np.random.uniform(-0.4, 0.4)
                avg_load = np.random.uniform(0.05, 0.35)
                empty_run = np.random.uniform(0.2, 0.5)
                zone_up = {z: (np.random.randint(0, 2) if z == "enterprise" else 0) for z in zones}
                zone_down = {z: (np.random.randint(0, 2) if z == "enterprise" else 0) for z in zones}
                interfloor_c = np.random.uniform(0, 1)
                interfloor_d = np.random.uniform(0, 1)
                restaurant_car_d = np.random.uniform(0, 0.15)
                elev_data = [(np.random.randint(0, 2), np.random.uniform(0, 0.3)) for _ in range(3)]

            total_calls = max(up_calls + down_calls, 1)
            passengers = np.random.randint(0, max(1, int(avg_load * 30)))
            dispersion = np.random.uniform(0, 3)

            # 构建26维特征
            f_zone = []
            for z in zones:
                nf = len(ZONE_FLOORS.get(z, [1]))
                f_zone.append(min((zone_up[z] + zone_down[z]) / nf / max(total_calls, 1), 1.0))
            f_lobby_dir = [
                zone_up["lobby"] / max(up_calls, 1),
                zone_down["lobby"] / max(down_calls, 1),
            ]
            f_dir = [up_calls / total_calls, down_calls / total_calls, (up_calls - down_calls) / total_calls]
            f_load = [avg_load, min(passengers, 30) / 30.0, empty_run]
            f_elev = []
            for running_bit, load_val in elev_data:
                f_elev.append(float(running_bit))
                f_elev.append(load_val)
            f_sys = [active_count / 3.0]
            f_interfloor = [
                min(interfloor_c / max(total_calls, 1), 1.0),
                min(interfloor_d / max(total_calls, 1), 1.0),
            ]
            f_disp = [min(dispersion, 5.0) / 5.0]
            f_car_total = [min(car_total, 30) / 30.0]
            f_dir_cons = [dir_consensus]
            f_rest_car = [min(restaurant_car_d, 1.0)]

            feats = (f_zone + f_lobby_dir + f_dir + f_load + f_elev +
                     f_sys + f_interfloor + f_disp + f_car_total + f_dir_cons + f_rest_car)

            X_list.append(feats)
            y_list.append(mode)

        X = np.array(X_list, dtype=np.float64)
        y = np.array(y_list, dtype=np.int32)

        self.model = RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        self.model.fit(X, y)
        self.is_trained = True

        self.analyze_feature_importance()
        self.save_model()

        score = self.model.score(X, y)
        return score

    def predict(self, feature_dict: dict) -> int:
        """
        预测当前交通模式

        自动检测模型特征维度兼容性，不兼容时自动重新训练。

        Args:
            feature_dict: FeatureEngineer.get_feature_vector() 的输出

        Returns:
            int: 交通模式代码
        """
        if not self.is_trained or self.model is None:
            return self._rule_based_predict(feature_dict)

        X = self._build_features(feature_dict)
        try:
            pred = self.model.predict(X)[0]
            return int(pred)
        except ValueError as e:
            # 特征维度不匹配 → 自动重新训练
            if "feature" in str(e).lower() or "expected" in str(e).lower():
                print(f"[TrafficModeClassifier] 特征维度不匹配，自动重新训练... ({e})")
                self.model = None
                self.is_trained = False
                score = self.train_with_rules()
                print(f"[TrafficModeClassifier] 重训练完成, 准确率: {score:.2%}")
                # 重试预测
                try:
                    X2 = self._build_features(feature_dict)
                    pred2 = self.model.predict(X2)[0]
                    return int(pred2)
                except Exception:
                    return self._rule_based_predict(feature_dict)
            return self._rule_based_predict(feature_dict)
        except Exception:
            return self._rule_based_predict(feature_dict)

    def predict_proba(self, feature_dict: dict) -> dict:
        """预测各模式概率"""
        if not self.is_trained or self.model is None:
            mode = self._rule_based_predict(feature_dict)
            return {i: 1.0 if i == mode else 0.0 for i in range(6)}

        X = self._build_features(feature_dict)
        try:
            proba = self.model.predict_proba(X)[0]
            classes = self.model.classes_
            return {int(c): float(p) for c, p in zip(classes, proba)}
        except Exception:
            mode = self._rule_based_predict(feature_dict)
            return {i: 1.0 if i == mode else 0.0 for i in range(6)}

    def _rule_based_predict(self, feature_dict: dict) -> int:
        """
        基于多源信号的交通模式判定（v3.1：低阈值+轿内选层+电梯方向）

        信号优先级: 轿内选层 > 外呼分布 > 电梯方向共识 > 载重率
        所有阈值针对真实场景（1-2个外呼/选层即可触发）校准。
        """
        pending = feature_dict.get("pending_hall_calls", 0)
        avg_load = feature_dict.get("avg_load_ratio", 0)
        up_calls = feature_dict.get("up_call_count", 0)
        down_calls = feature_dict.get("down_call_count", 0)
        total_calls = max(up_calls + down_calls, 1)
        up_ratio = up_calls / total_calls

        # 运行中电梯数
        active = feature_dict.get("active_elevator_count", 0)
        running = active if active > 0 else sum(
            1 for eid in [1, 2, 3]
            if feature_dict.get(f"elev_{eid}_state", 0) in (1, 2)
            or feature_dict.get(f"elev_{eid}_is_running", 0) == 1
        )

        # ── 功能区外呼 ──
        zone_call_up = feature_dict.get("zone_call_up", {})
        zone_call_down = feature_dict.get("zone_call_down", {})
        lobby_up = zone_call_up.get("lobby", 0)
        lobby_down = zone_call_down.get("lobby", 0)
        restaurant_up = zone_call_up.get("restaurant", 0)
        restaurant_down = zone_call_down.get("restaurant", 0)
        lobby_up_ratio = lobby_up / max(up_calls, 1)
        lobby_down_ratio = lobby_down / max(down_calls, 1)
        restaurant_density = (restaurant_up + restaurant_down) / max(total_calls, 1)

        # ── 层间交互 ──
        interfloor_act = feature_dict.get("interfloor_activity", {})
        pair_c = interfloor_act.get("enterprise_c", 0) / max(total_calls, 1)
        pair_d = interfloor_act.get("enterprise_d", 0) / max(total_calls, 1)
        interfloor_strength = max(pair_c, pair_d)

        # ── v3.1: 轿内选层信号（外呼稀疏时的主要判断依据）──
        car_total = feature_dict.get("car_call_total", 0)
        car_zone = feature_dict.get("car_call_zone_density", {})
        restaurant_car = car_zone.get("restaurant", 0.0)
        lobby_car = car_zone.get("lobby", 0.0)

        # ── v3.1: 电梯方向共识 ──
        dir_consensus = feature_dict.get("elev_direction_consensus", 0.0)

        # ═══════════════════════════════════════════
        # 规则1: 空闲（严格条件）
        # ═══════════════════════════════════════════
        if pending == 0 and running == 0 and car_total == 0:
            return 0  # IDLE

        # ═══════════════════════════════════════════
        # 规则2: 上行高峰 — 多源信号综合（阈值降低到1）
        # ═══════════════════════════════════════════
        up_peak_signals = 0
        if lobby_up_ratio > 0.3 and up_ratio > 0.4:
            up_peak_signals += 2  # 外呼方向信号强
        if dir_consensus > 0.5 and running >= 1:
            up_peak_signals += 2  # 电梯集体上行
        if up_ratio > 0.6 and pending >= 1:
            up_peak_signals += 1  # 外呼上行占优
        if car_total >= 2 and lobby_car < 0.3:  # 有人选层且不是全去大堂
            up_peak_signals += 1  # 轿内选层非大堂方向
        if up_peak_signals >= 3:
            return 1  # UP_PEAK

        # ═══════════════════════════════════════════
        # 规则3: 下行高峰
        # ═══════════════════════════════════════════
        down_peak_signals = 0
        if lobby_down_ratio > 0.3 and (1 - up_ratio) > 0.4:
            down_peak_signals += 2
        if dir_consensus < -0.5 and running >= 1:
            down_peak_signals += 2  # 电梯集体下行
        if (1 - up_ratio) > 0.6 and pending >= 1:
            down_peak_signals += 1
        if car_total >= 2 and lobby_car > 0.3:  # 有人选层且不少去大堂
            down_peak_signals += 1
        if down_peak_signals >= 3:
            return 2  # DOWN_PEAK

        # ═══════════════════════════════════════════
        # 规则4: 午餐高峰 — 餐厅信号优先
        # ═══════════════════════════════════════════
        lunch_signals = 0
        if restaurant_density > 0.15:
            lunch_signals += 2  # 餐厅外呼
        if restaurant_car > 0.15:
            lunch_signals += 2  # ★轿内选层去餐厅（强信号）
        if avg_load > 0.15:
            lunch_signals += 1  # 有一定载重
        if pending >= 1:
            lunch_signals += 1
        if lunch_signals >= 3:
            return 5  # LUNCH_PEAK

        # ═══════════════════════════════════════════
        # 规则5: 层间交通
        # ═══════════════════════════════════════════
        if interfloor_strength > 0.12:
            return 3  # INTERFLOOR（层间对活跃）
        if running >= 2 and avg_load < 0.2 and car_total >= 1:
            return 3  # INTERFLOOR（多梯运行+低载重+有人选层）

        # ═══════════════════════════════════════════
        # 规则6: 默认均衡
        # ═══════════════════════════════════════════
        return 4  # BALANCED

    def save_model(self):
        """保存模型到文件"""
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.model_path, 'wb') as f:
            pickle.dump({
                "model": self.model,
                "is_trained": self.is_trained,
                "feature_importances": self.feature_importances,
            }, f)

    def load_model(self) -> bool:
        """从文件加载模型，自动检测特征维度兼容性"""
        if not self.model_path.exists():
            return False
        try:
            with open(self.model_path, 'rb') as f:
                data = pickle.load(f)
            self.model = data["model"]
            self.is_trained = data.get("is_trained", False)
            self.feature_importances = data.get("feature_importances", {})

            # ★ 关键：检查模型期望的特征维度是否与当前代码一致
            if self.model is not None and hasattr(self.model, 'n_features_in_'):
                expected_dim = self.model.n_features_in_
                current_dim = FEATURE_DIM
                if expected_dim != current_dim:
                    print(f"[TrafficModeClassifier] 模型特征维度不匹配 "
                          f"(模型={expected_dim}, 代码={current_dim})，将重新训练")
                    self.model = None
                    self.is_trained = False
                    return False
            return True
        except Exception as e:
            print(f"[TrafficModeClassifier] 加载模型失败: {e}，将重新训练")
            return False


class EnergyPredictor:
    """
    能耗预测模型

    基于电梯运行数据预测能耗趋势。
    使用扩展特征：运行次数、载重、行程距离、楼层分布、开关门频率。

    能耗公式（物理模型 + 数据驱动）:
        E_trip = E_base + α · floors · load_ratio · (1 - β · regen_ratio)
    其中:
        E_base = 50 Wh/行程（基础启停能耗）
        α = 0.5 Wh/(层·kg)（单位载重单位楼层能耗系数）
        β = 0.3（再生制动能量回收比例）
    """

    def __init__(self):
        self.model = None
        self.is_trained = False
        self.model_path = Path(config.MODEL_SAVE_PATH) / "energy_predictor.pkl"
        # 基准能耗参数（每行程基础能耗，单位：Wh）
        self.base_energy_per_trip = 50  # Wh per trip (estimated)
        self.energy_per_floor_kg = 0.5  # Wh per floor per kg
        self.regen_ratio = 0.3          # 再生制动回收比例

    def estimate_energy(self, features: dict) -> float:
        """
        估算当前能耗率 (W)

        基于接触器状态、楼层位置和运行参数估算实时功率。
        新增：利用当前楼层信息计算实际运行距离。
        """
        power = 0.0
        for eid in [1, 2, 3]:
            state = features.get(f"elev_{eid}_state", 0)
            load = features.get(f"elev_{eid}_load", 0)
            direction = features.get(f"elev_{eid}_direction", 0)
            floor = features.get(f"elev_{eid}_floor", 1)

            if state in (1, 2):  # 运行中
                # 基础电机功率（基于方向）
                if direction == 1:  # 上行
                    base_power = config.MOTOR_POWER_KW * 1000 * 0.75
                else:  # 下行（部分再生）
                    base_power = config.MOTOR_POWER_KW * 1000 * 0.35

                # 载重修正（载重越大能耗越高）
                load_ratio = load / max(config.RATED_LOAD_KG, 1)
                load_factor = 1.0 + load_ratio * 0.6

                # 楼层位置修正（高层运行时行程较长，平均功率略高）
                floor_factor = 1.0 + (floor / config.NUM_FLOORS) * 0.1

                power += base_power * load_factor * floor_factor
            elif state in (3, 5):  # 开关门
                power += 200  # 门电机约200W

        return power

    def estimate_energy_consumption(self, trip_count: int, avg_load: float,
                                     avg_floors: float, regen_floors: float = 0) -> float:
        """
        估算累计能耗 (kWh)

        参数:
            trip_count: 总行程数
            avg_load: 平均载重 (kg)
            avg_floors: 平均每行程楼层数
            regen_floors: 再生制动累计楼层数（下行楼层数）

        返回: 估算累计能耗 (kWh)
        """
        # 基础启停能耗
        base_energy = trip_count * self.base_energy_per_trip
        # 运行能耗（与载重和距离成正比）
        run_energy = trip_count * self.energy_per_floor_kg * avg_floors * avg_load
        # 再生能量回收（下行时部分回收）
        regen_energy = regen_floors * self.energy_per_floor_kg * avg_load * self.regen_ratio
        # 总能耗 (Wh → kWh)
        total_wh = base_energy + run_energy - regen_energy
        return max(0, total_wh) / 1000.0

    def save_model(self):
        """保存模型"""
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.model_path, 'wb') as f:
            pickle.dump({
                "base_energy_per_trip": self.base_energy_per_trip,
                "energy_per_floor_kg": self.energy_per_floor_kg,
                "regen_ratio": self.regen_ratio,
                "is_trained": self.is_trained,
            }, f)

    def load_model(self) -> bool:
        """加载模型"""
        if not self.model_path.exists():
            return False
        try:
            with open(self.model_path, 'rb') as f:
                data = pickle.load(f)
            self.base_energy_per_trip = data.get("base_energy_per_trip", 50)
            self.energy_per_floor_kg = data.get("energy_per_floor_kg", 0.5)
            self.regen_ratio = data.get("regen_ratio", 0.3)
            self.is_trained = data.get("is_trained", False)
            return True
        except Exception:
            return False


# ============================================================
# 特征工程设计报告 (v3.0 — 纯运行状态驱动)
# ============================================================
"""
FEATURE_ENGINEERING_REPORT (v3.0)
=================================
电梯群控智能分析系统 — 特征工程与模型设计说明

版本演进:
  v1.0: 11维特征（时间+基础状态）— 初版
  v2.0: 22维特征（时间+楼层+动力学）— 扩展版
  v3.0: 23维特征（零时间依赖+楼层功能区建模）— ★当前版本

一、大楼楼层功能分区（10层综合大楼）
------------------------------------
  F1  大堂/主出入口    — 汇聚层：所有人员进出必经，上下行外呼核心来源
  F2  健身房/便利店    — 弹性短驻留：非固定时段吸引，停留时间短
  F3  小型企业A        — 弹性上下班/访客多
  F4  小型企业B        — 固定上下班
  F5  中型企业C 低区    — 固定上下班 + ★层间交互(F5↔F6)
  F6  中型企业C 高区    — 固定上下班 + ★层间交互(F5↔F6)
  F7  中型企业D 低区    — 固定上下班 + ★层间交互(F7↔F8)
  F8  中型企业D 高区    — 固定上下班 + ★层间交互(F7↔F8)
  F9  创业孵化器        — 弹性极大/全天分散
  F10 物业+员工餐厅     — 午间爆发/全天低频

二、从原始数据提取的统计特征（23维，零时间依赖）
----------------------------------------------

  【A. 功能区外呼密度（5维）— 识别客流热点区域】
  ┌────────────────────────┬──────────────────────────────────────┐
  │ 特征名                  │ 计算方式 & 交通模式贡献               │
  ├────────────────────────┼──────────────────────────────────────┤
  │ lobby_call_density     │ F1外呼/总外呼 → 高值=进出高峰         │
  │ service_call_density   │ F2外呼/总外呼 → 弹性短驻留特征        │
  │ enterprise_call_density│ F3-F8外呼密度(÷6层) → 固定上下班特征  │
  │ flexible_call_density  │ F9外呼/总外呼 → 全天分散弹性客流      │
  │ restaurant_call_density│ F10外呼/总外呼 → >0.2指示午餐高峰      │
  └────────────────────────┴──────────────────────────────────────┘
  选择理由: 不同功能区有截然不同的客流模式。餐厅区高密度→午餐高峰；
  企业区均匀分布→均衡模式；大堂区集中→上下班高峰。这是替代时钟时间
  的楼层空间代理变量。

  【B. 大堂方向性指标（2维）— 区分到达 vs 离开】
  ┌─────────────────┬────────────────────────────────────────┐
  │ lobby_up_ratio  │ F1上行外呼/总上行 → >0.35=人员到达高峰  │
  │ lobby_down_ratio│ F1下行外呼/总下行 → >0.35=人员离开高峰  │
  └─────────────────┴────────────────────────────────────────┘
  选择理由: 大堂是唯一出入口。上行高峰=从大堂去各层（上班到达），
  下行高峰=从各层回大堂（下班离开）。此特征直接捕捉"进出大楼"行为，
  无需知道具体时间。

  【C. 全局方向指标（3维）】
  ┌─────────────────┬────────────────────────────────────────┐
  │ up_call_ratio   │ 上行外呼占比 → >0.6=整体上行趋势        │
  │ down_call_ratio │ 下行外呼占比 → >0.6=整体下行趋势        │
  │ up_down_balance │ 平衡度(-1~1) → 0=双向均衡              │
  └─────────────────┴────────────────────────────────────────┘

  【D. 负载特征（3维）】
  ┌──────────────────────┬──────────────────────────────────┐
  │ avg_load_ratio       │ 载重率 → 客流密度直接度量         │
  │ total_passengers_norm│ 总乘客归一化(/30)               │
  │ empty_run_ratio      │ 空载率 → 层间交通特征(高空载)     │
  └──────────────────────┴──────────────────────────────────┘

  【E. 电梯运行状态（3梯×2维=6维）】
  ┌──────────────────┬──────────────────────────────────────┐
  │ elev_N_running   │ 运行中? → 系统忙碌程度               │
  │ elev_N_load_norm │ 载重率 → 满载/空载识别               │
  └──────────────────┴──────────────────────────────────────┘

  【F. 系统动力学（1维）】
  ┌──────────────────────┬──────────────────────────────────┐
  │ active_elevator_ratio│ 运行梯占比 → >2/3=高负荷         │
  └──────────────────────┴──────────────────────────────────┘

  【G. 层间交互指标（2维）— 同企业跨层移动检测】
  ┌──────────────────┬──────────────────────────────────────────┐
  │ interfloor_pair_c│ F5↔F6双向呼叫活跃度 → 中型企业C跨层交互   │
  │ interfloor_pair_d│ F7↔F8双向呼叫活跃度 → 中型企业D跨层交互   │
  └──────────────────┴──────────────────────────────────────────┘
  选择理由: 中型企业C和D各占两层，员工在两层间移动是层间交通的
  核心信号。与外呼离散度不同，层间对特征直接检测"同一公司跨层"模式，
  比通用的离散度指标更具针对性。

  【H. 外呼离散度（1维）】
  ┌──────────────────────┬──────────────────────────────────┐
  │ call_dispersion_norm │ 外呼楼层标准差 → 低=集中，高=分散 │
  └──────────────────────┴──────────────────────────────────┘

三、特征筛选
------------
  - Pearson相关性: 对23维特征计算相关系数矩阵，|r|>0.85标记
  - RF特征重要性: 训练后按Gini重要性排序
  - PCA: 可选降维至15维，预期可解释>95%方差
  - 当前23维对RF适中，保留全量特征

四、各交通模式的楼层功能区特征签名（核心创新）
----------------------------------------------
  ┌──────────┬──────────────────────────────────────────┐
  │ 交通模式  │ 功能区特征签名（零时间依赖）               │
  ├──────────┼──────────────────────────────────────────┤
  │ 上行高峰  │ lobby_up_ratio↑ + up_ratio↑ + pending↑   │
  │          │ → 大量人员从F1大堂进入大楼前往各层         │
  │ 下行高峰  │ lobby_down_ratio↑ + down_ratio↑ + pending↑│
  │          │ → 大量人员从各层返回F1大堂离开             │
  │ 午餐高峰  │ restaurant_density↑ + avg_load↑           │
  │          │ → F10餐厅区密集外呼+电梯高载重             │
  │ 层间交通  │ interfloor_pair_c/d↑ + empty_run↑         │
  │          │ → F5↔F6或F7↔F8跨层活跃+低载重(短途空载)   │
  │ 空闲      │ pending≈0 + active≈0                     │
  │ 均衡      │ 各功能区密度均匀 + 方向平衡               │
  └──────────┴──────────────────────────────────────────┘

五、与旧版(v2.0)的关键区别
--------------------------
  - 移除全部3维时间特征 (hour_sin/cos, minute_sin)
  - 移除 elevator_floor_norm (3维) — 电梯位置信息融入功能区
  - 移除 elevator_spread_norm (1维) — 改为系统动力学单维
  - 新增 5维功能区密度 + 2维大堂方向 + 2维层间交互 = 9维新特征
  - 所有判定条件仅基于PLC实时数据，全天候有效
  - 训练数据标注规则从时间驱动改为功能区模式驱动
"""
# ===== END OF FEATURE_ENGINEERING_REPORT (v3.0) =====
