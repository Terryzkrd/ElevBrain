"""
智能交通模式识别模块

功能:
    1. 实时交通模式检测（上行高峰/下行高峰/层间/空闲/均衡/午餐高峰）
    2. 楼层热力分析（各楼层进出频率统计）
    3. 乘客流量趋势预测
    4. 候梯时间估算

算法:
    - 主分类器: Random Forest + 规则引擎后备
    - 时域分析: 滑动窗口统计
    - 趋势预测: EMA指数平滑 + 周期性差分

Author: Intelligent Elevator Analysis System
Date: 2026-06-05
"""

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
import time

import config
from intelligent.io_variables import TrafficMode
from intelligent.ml_models import TrafficModeClassifier


@dataclass
class TrafficReport:
    """交通分析报告"""
    timestamp: str = ""
    traffic_mode: int = TrafficMode.IDLE
    traffic_mode_name: str = "空闲"
    mode_confidence: float = 0.0
    mode_probabilities: dict = field(default_factory=dict)

    # 外呼统计
    total_hall_calls: int = 0
    up_calls: int = 0
    down_calls: int = 0

    # 楼层热力
    floor_heat_up: list = field(default_factory=lambda: [0] * 11)
    floor_heat_down: list = field(default_factory=lambda: [0] * 11)

    # 流量指标
    trips_per_minute: float = 0.0
    passengers_per_minute: float = 0.0
    avg_wait_time_s: float = 0.0

    # 预测
    predicted_next_mode: int = TrafficMode.IDLE
    traffic_trend: str = "稳定"  # 上升/下降/稳定

    # 调度建议
    dispatch_suggestion: str = ""


class TrafficAnalyzer:
    """
    交通模式分析器

    实时分析电梯群控系统的交通模式，为调度优化提供依据
    """

    # 模式名称映射
    MODE_NAMES = {
        TrafficMode.IDLE: "空闲",
        TrafficMode.UP_PEAK: "上行高峰",
        TrafficMode.DOWN_PEAK: "下行高峰",
        TrafficMode.INTERFLOOR: "层间交通",
        TrafficMode.BALANCED: "均衡交通",
        TrafficMode.LUNCH_PEAK: "午餐高峰",
    }

    def __init__(self):
        self.classifier = TrafficModeClassifier()
        self._init_or_load_model()

        # 历史统计
        self.mode_history = deque(maxlen=100)  # 模式历史
        self.call_history = deque(maxlen=600)  # 外呼历史（时间戳+楼层+方向）

        # 楼层统计
        self.floor_up_count = defaultdict(int)
        self.floor_down_count = defaultdict(int)

        # 流量统计
        self.trip_times = deque(maxlen=100)
        self.passenger_counts = deque(maxlen=100)

        # 上次更新时间
        self.last_update_time = time.time()
        self.last_mode = TrafficMode.IDLE
        self.mode_stable_count = 0  # 模式连续不变计数

        # v3.1: 模式迟滞 —— 防止运行间隙被误判为空闲
        self._idle_frame_streak = 0         # 连续空闲帧计数
        self._current_stable_mode = TrafficMode.IDLE  # 经过迟滞后的稳定模式
        self._mode_lock_until = 0.0         # 模式锁定到期时间（epoch秒）
        self.IDLE_HYSTERESIS_FRAMES = 15    # 切换到空闲需连续15帧确认（~1.5s@100ms）
        self.MODE_MIN_DURATION_S = 3.0      # 检测到新模式后至少保持3秒

    def _init_or_load_model(self):
        """初始化或加载ML模型（自动检测版本兼容性）"""
        if self.classifier.load_model():
            print("[TrafficAnalyzer] 已加载交通模式分类模型")
        else:
            print("[TrafficAnalyzer] 模型未训练或版本不兼容，训练初始交通模式分类模型...")
            score = self.classifier.train_with_rules()
            print(f"[TrafficAnalyzer] 模型训练完成, 准确率: {score:.2%}")

    def analyze(self, system_features) -> TrafficReport:
        """
        分析当前交通模式

        Args:
            system_features: SystemFeatures 来自 FeatureEngineer

        Returns:
            TrafficReport: 交通分析报告
        """
        report = TrafficReport(timestamp=system_features.timestamp)

        # 特征向量
        from intelligent.feature_engineer import FeatureEngineer
        # 这里直接使用system_features构建特征字典
        feature_dict = self._build_feature_dict(system_features)

        # ML预测交通模式
        raw_mode = self.classifier.predict(feature_dict)
        proba = self.classifier.predict_proba(feature_dict)
        confidence = proba.get(raw_mode, 0.5)

        # 防止电梯在楼层间运行的短暂间隙被误判为空闲
        mode = self._apply_hysteresis(raw_mode, system_features)

        report.traffic_mode = mode
        report.traffic_mode_name = self.MODE_NAMES.get(mode, "未知")
        report.mode_confidence = confidence
        report.mode_probabilities = proba

        # 外呼统计
        report.up_calls = sum(
            1 for f in range(1, config.NUM_FLOORS + 1)
            if system_features.hall_calls_up[f]
        )
        report.down_calls = sum(
            1 for f in range(1, config.NUM_FLOORS + 1)
            if system_features.hall_calls_down[f]
        )
        report.total_hall_calls = report.up_calls + report.down_calls

        # 楼层热力
        for f in range(1, config.NUM_FLOORS + 1):
            if system_features.hall_calls_up[f]:
                self.floor_up_count[f] += 1
            if system_features.hall_calls_down[f]:
                self.floor_down_count[f] += 1

        report.floor_heat_up = [self.floor_up_count.get(f, 0) for f in range(11)]
        report.floor_heat_down = [self.floor_down_count.get(f, 0) for f in range(11)]

        # 流量指标
        total_trips = system_features.total_trips
        total_passengers = system_features.total_passengers
        report.trips_per_minute = self._calc_rate(
            total_trips, self.trip_times, 60.0
        )
        report.passengers_per_minute = self._calc_rate(
            total_passengers, self.passenger_counts, 60.0
        )

        # 记录历史
        self.trip_times.append((time.time(), total_trips))
        self.passenger_counts.append((time.time(), total_passengers))

        # 候梯时间估算（基于外呼持续时间）
        report.avg_wait_time_s = self._estimate_wait_time(system_features)

        # 趋势预测
        report.traffic_trend = self._predict_trend(mode)
        report.predicted_next_mode = self._predict_next_mode()

        # 调度建议
        report.dispatch_suggestion = self._generate_dispatch_suggestion(
            report, system_features
        )

        self.mode_history.append((time.time(), mode))
        self.last_mode = mode
        self.last_update_time = time.time()

        return report

    def _apply_hysteresis(self, raw_mode: int, system_features) -> int:
        """
        模式迟滞过滤（v3.1）

        核心原则:
        - 非空闲→空闲: 需连续 N 帧原始预测均为空闲才切换（防止运行间隙误判）
        - 空闲→非空闲: 立即切换（快速响应新出现的活动）
        - 新模式: 锁定至少 MODE_MIN_DURATION_S 秒（避免模式抖动）

        同时检查电梯运行状态作为硬约束:
        - 只要有电梯在运行 → 至少是均衡，不能是空闲
        - 只要有轿内选层 → 至少是均衡
        """
        now = time.time()
        active = system_features.active_elevator_count
        car_total = system_features.car_call_total
        pending = system_features.pending_hall_calls

        # ── 硬约束：有活动就不能是空闲 ──
        if raw_mode == TrafficMode.IDLE:
            if active > 0 or car_total > 0 or pending > 0:
                raw_mode = TrafficMode.BALANCED  # 强制至少均衡

        # ── 模式锁定：刚切换到新模式，保持最短时间 ──
        if now < self._mode_lock_until and raw_mode != self._current_stable_mode:
            # 还在锁定期内，且新预测与锁定模式不同
            # 如果新预测置信度更高且持续多帧，允许切换
            if raw_mode != TrafficMode.IDLE and self.mode_stable_count < 3:
                return self._current_stable_mode  # 维持锁定

        # ── 空闲迟滞：非空闲→空闲需连续确认 ──
        if raw_mode == TrafficMode.IDLE:
            self._idle_frame_streak += 1
            if self._current_stable_mode != TrafficMode.IDLE:
                # 当前不是空闲，需要足够连续帧才切换
                if self._idle_frame_streak < self.IDLE_HYSTERESIS_FRAMES:
                    return self._current_stable_mode  # 拒绝切换
                # 连续空闲帧达标，允许切换
        else:
            self._idle_frame_streak = 0  # 出现非空闲，重置计数

        # ── 模式变化检测 ──
        if raw_mode != self._current_stable_mode:
            self._current_stable_mode = raw_mode
            self._mode_lock_until = now + self.MODE_MIN_DURATION_S
            self.mode_stable_count = 0
        else:
            self.mode_stable_count += 1

        return raw_mode

    def _build_feature_dict(self, system_features) -> dict:
        """
        从SystemFeatures构建ML特征字典（v3.0：含功能区特征）

        传递给 TrafficModeClassifier 的完整特征字典，包含:
        - 基础指标: 外呼数、载重率、电梯状态
        - 功能区聚合: 各功能区上下行外呼分布
        - 层间交互: 同企业跨层活跃度
        """
        feats = {
            "timestamp": system_features.timestamp,
            "pending_hall_calls": system_features.pending_hall_calls,
            "total_passengers": system_features.total_passengers,
            "avg_load_ratio": system_features.avg_load_ratio,
            "total_trips": system_features.total_trips,
            "empty_run_ratio": system_features.empty_run_ratio,
            "up_call_count": system_features.up_call_count,
            "down_call_count": system_features.down_call_count,
            "up_down_call_ratio": system_features.up_down_call_ratio,
            "floor_call_dispersion": system_features.floor_call_dispersion,
            "avg_floor_of_calls": system_features.avg_floor_of_calls,
            "active_elevator_count": system_features.active_elevator_count,
            "elevator_floor_spread": system_features.elevator_floor_spread,
            # v3.0: 功能区特征
            "zone_call_up": system_features.zone_call_up,
            "zone_call_down": system_features.zone_call_down,
            "interfloor_activity": system_features.interfloor_activity,
            # v3.1: 轿内选层 + 电梯方向
            "car_call_total": system_features.car_call_total,
            "car_call_zone_density": system_features.car_call_zone_density,
            "elev_direction_consensus": system_features.elev_direction_consensus,
        }
        for eid, elev in system_features.elevators.items():
            feats[f"elev_{eid}_state"] = elev.run_state
            feats[f"elev_{eid}_load"] = elev.load_weight
            feats[f"elev_{eid}_load_ratio"] = elev.load_ratio
            feats[f"elev_{eid}_direction"] = elev.direction
            feats[f"elev_{eid}_floor"] = elev.current_floor
            feats[f"elev_{eid}_is_running"] = 1 if elev.run_state in (1, 2) else 0
        return feats

    def _calc_rate(self, current_value, history: deque, window_s: float) -> float:
        """计算变化率（每分钟）"""
        if len(history) < 2:
            return 0.0
        oldest_time, oldest_value = history[0]
        dt = time.time() - oldest_time
        if dt <= 0:
            return 0.0
        # 使用线性回归更好，这里简化处理
        rate = (current_value - oldest_value) / dt * 60.0
        return max(0, rate)

    def _estimate_wait_time(self, system_features) -> float:
        """
        估算平均候梯时间

        基于: 外呼数量、运行中电梯数、平均楼层间距
        """
        running_elevators = sum(
            1 for e in system_features.elevators.values()
            if e.run_state in (1, 2)  # 上行或下行
        )
        if running_elevators == 0:
            running_elevators = 1  # 避免除零

        pending = system_features.pending_hall_calls
        if pending == 0:
            return 5.0  # 无外呼时默认5秒

        # 简化的排队模型估算
        base_wait = 15.0  # 基础候梯时间
        load_factor = system_features.avg_load_ratio
        wait_time = base_wait * (1 + pending / running_elevators) * (1 + load_factor)
        return min(round(wait_time, 1), 120.0)

    def _predict_trend(self, current_mode: int) -> str:
        """预测交通趋势"""
        if len(self.mode_history) < 5:
            return "稳定"

        recent_modes = [m for _, m in list(self.mode_history)[-5:]]
        if current_mode in (1, 2, 5) and self.mode_stable_count >= 3:
            return "上升"  # 高峰持续
        if current_mode == 0 and self.mode_stable_count >= 3:
            return "下降"  # 正在回落

        # 检查模式转变趋势
        if self.last_mode in (1, 2) and current_mode == 4:
            return "下降"
        if self.last_mode == 4 and current_mode in (1, 2):
            return "上升"

        return "稳定"

    def _predict_next_mode(self) -> int:
        """
        预测下一个交通模式（v3.0：基于模式稳定性，零时间依赖）

        基于最近模式历史和稳定度推断趋势，不使用时钟时间。
        """
        if len(self.mode_history) < 5:
            return TrafficMode.BALANCED

        recent_modes = [m for _, m in list(self.mode_history)[-5:]]
        # 如果连续3次以上同一模式，预测其持续
        if self.mode_stable_count >= 3:
            return self.last_mode

        # 如果最近一次是非空闲且趋势上升，预测均衡
        if self.last_mode in (1, 2, 5) and recent_modes.count(self.last_mode) >= 2:
            return self.last_mode

        return TrafficMode.BALANCED

    def _generate_dispatch_suggestion(self, report: TrafficReport,
                                       system_features) -> str:
        """生成调度建议"""
        suggestions = []

        if report.traffic_mode == TrafficMode.UP_PEAK:
            suggestions.append("上行高峰模式：优先将空闲电梯调度至低层待命")
        elif report.traffic_mode == TrafficMode.DOWN_PEAK:
            suggestions.append("下行高峰模式：优先将空闲电梯调度至高层待命")
        elif report.traffic_mode == TrafficMode.LUNCH_PEAK:
            suggestions.append("午餐高峰模式：均衡分配电梯，重点服务餐厅楼层")
        elif report.traffic_mode == TrafficMode.IDLE:
            idle_elevators = sum(
                1 for e in system_features.elevators.values()
                if e.run_state == 0
            )
            if idle_elevators >= 2:
                suggestions.append(f"低流量时段：{idle_elevators}台电梯空闲，可考虑节能待机")

        # 满载建议
        for eid, elev in system_features.elevators.items():
            if elev.full_load:
                suggestions.append(f"{eid}号梯满载，外呼优先分配给其他电梯")

        return "；".join(suggestions) if suggestions else "正常运行，无需特殊调度"

    def get_strategy_trigger(self) -> dict:
        """
        获取群控策略切换触发信号 [竞赛新增]

        交通模式识别结果作为群控调度策略自动切换的触发依据。
        此方法返回应写入PLC的控制字，供PLC侧群控逻辑读取并切换策略。

        Returns:
            dict: {
                "mode": int,           # 当前交通模式代码
                "mode_changed": bool,  # 模式是否刚发生变化
                "strategy_code": int,  # 推荐调度策略代码
                "elevators_to_run": int, # 建议运行电梯数量
                "zone_config": int,     # 分区配置编号
                "trigger_timestamp": str # 触发时间戳
            }
        """
        from datetime import datetime

        if not self.mode_history:
            return {
                "mode": 0, "mode_changed": False, "strategy_code": 0,
                "elevators_to_run": 3, "zone_config": 0,
                "trigger_timestamp": datetime.now().isoformat()
            }

        current_mode = self.last_mode
        mode_changed = self.mode_stable_count == 0  # 刚切换

        # 根据交通模式推荐策略和运行电梯数量
        mode_strategy_map = {
            TrafficMode.IDLE:       {"strategy": 0, "elevators": 1},  # 仅1台运行
            TrafficMode.UP_PEAK:    {"strategy": 1, "elevators": 3},  # 全部运行，最短距离
            TrafficMode.DOWN_PEAK:  {"strategy": 1, "elevators": 3},  # 全部运行，最短距离
            TrafficMode.INTERFLOOR: {"strategy": 2, "elevators": 3},  # 固定分区
            TrafficMode.BALANCED:   {"strategy": 0, "elevators": 2},  # 2台运行
            TrafficMode.LUNCH_PEAK: {"strategy": 1, "elevators": 3},  # 全部运行
        }

        config_map = mode_strategy_map.get(current_mode,
                                            {"strategy": 0, "elevators": 3})
        strategy_code = config_map["strategy"]
        elevators_to_run = config_map["elevators"]

        # 分区配置（仅在分区策略下生效）
        zone_config = 0
        if strategy_code == 2:  # 固定分区
            zone_config = 1  # 1号:1-3层, 2号:4-7层, 3号:8-10层

        # 长时间空闲 → 建议减少运行电梯（基于模式稳定性，非时钟时间）
        if current_mode == TrafficMode.IDLE and self.mode_stable_count >= 10:
            elevators_to_run = 1
            strategy_code = 3  # 节能优先

        return {
            "mode": current_mode,
            "mode_changed": mode_changed,
            "strategy_code": strategy_code,
            "elevators_to_run": elevators_to_run,
            "zone_config": zone_config,
            "trigger_timestamp": datetime.now().isoformat(),
        }

    def get_floor_heatmap(self) -> dict:
        """获取楼层热力图数据"""
        total_up = sum(self.floor_up_count.values()) or 1
        total_down = sum(self.floor_down_count.values()) or 1

        heatmap = {}
        for f in range(1, config.NUM_FLOORS + 1):
            heatmap[f] = {
                "up_ratio": self.floor_up_count.get(f, 0) / total_up,
                "down_ratio": self.floor_down_count.get(f, 0) / total_down,
                "up_count": self.floor_up_count.get(f, 0),
                "down_count": self.floor_down_count.get(f, 0),
            }
        return heatmap

    def reset_statistics(self):
        """重置统计数据"""
        self.floor_up_count.clear()
        self.floor_down_count.clear()
        self.mode_history.clear()
        self.trip_times.clear()
        self.passenger_counts.clear()
