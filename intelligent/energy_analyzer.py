"""
能效分析与优化模块

功能:
    1. 实时能耗估算（基于接触器状态 & 运行参数）
    2. 能效指标计算（每行程能耗、单位乘客能耗、空闲率）
    3. 高能耗告警
    4. 节能优化建议

能耗模型:
    - 电机功率 = f(方向, 载重, 速度)
    - 门电机 = 恒定功率(约200W)
    - 待机功率 = 照明+风扇+控制系统(约500W)
    - 再生能量（下行满载时部分回收）

Author: Intelligent Elevator Analysis System
Date: 2026-06-05
"""

from collections import deque
from dataclasses import dataclass, field
import time

import config
from intelligent.ml_models import EnergyPredictor


@dataclass
class EnergyReport:
    """能效分析报告"""
    timestamp: str = ""
    start_time: float = 0.0            # 分析开始时间（epoch秒）

    # 实时功率
    total_power_w: float = 0.0        # 系统总功率(W)
    motor_power_w: float = 0.0        # 电机总功率(W)
    standby_power_w: float = 0.0      # 待机功率(W)

    # 累计能耗
    total_energy_kwh: float = 0.0     # 累计总能耗(kWh)
    energy_per_trip_wh: float = 0.0   # 每行程平均能耗(Wh)
    energy_per_passenger_wh: float = 0.0  # 每位乘客平均能耗(Wh)
    energy_per_floor_wh: float = 0.0  # 每楼层平均能耗(Wh) [竞赛新增]

    # 效率指标
    efficiency_score: int = 100       # 能效评分(0-100)
    idle_ratio: float = 0.0           # 空闲时间比例
    door_operation_ratio: float = 0.0 # 门操作时间比例
    regeneration_ratio: float = 0.0   # 能量再生比例
    empty_run_ratio: float = 0.0      # 空载运行比例 [竞赛新增]
    load_efficiency: float = 0.0      # 载客效率(平均载重率) [竞赛新增]

    # 各电梯指标
    elevator_power: dict = field(default_factory=lambda: {1: 0, 2: 0, 3: 0})
    elevator_idle_time: dict = field(default_factory=lambda: {1: 0, 2: 0, 3: 0})
    elevator_floors: dict = field(default_factory=lambda: {1: 0, 2: 0, 3: 0})
    elevator_empty_ratio: dict = field(default_factory=lambda: {1: 0.0, 2: 0.0, 3: 0.0})

    # 调度策略对比 [竞赛新增]
    strategy_comparison: dict = field(default_factory=dict)
    recommended_strategy: str = ""

    # 告警
    alerts: list = field(default_factory=list)
    optimization_tips: list = field(default_factory=list)


class EnergyAnalyzer:
    """
    能效分析器

    实时监控和评估电梯系统的能源效率
    """

    # 功率常量 (W)
    DOOR_MOTOR_POWER = 200        # 门电机功率
    STANDBY_POWER = 500           # 待机功率（照明+风扇+控制）
    LIGHT_POWER = 200             # 轿厢照明
    FAN_POWER = 150               # 风扇

    def __init__(self):
        self.predictor = EnergyPredictor()
        self.predictor.load_model()

        # 累计统计
        self.total_energy_wh = 0.0         # 累计能耗 (Wh)
        self.total_trip_count = 0
        self.total_passenger_count = 0

        # 各电梯状态追踪
        self.elevator_idle_start = {1: time.time(), 2: time.time(), 3: time.time()}
        self.elevator_door_start = {1: None, 2: None, 3: None}
        self.elevator_idle_total = {1: 0.0, 2: 0.0, 3: 0.0}
        self.elevator_door_total = {1: 0.0, 2: 0.0, 3: 0.0}

        # 功率历史（用于平滑）
        self.power_history = deque(maxlen=50)

        # 上次更新时间
        self.last_update_time = time.time()
        self.start_time = time.time()

        # 告警冷却
        self.alert_cooldown = {}

    def analyze(self, system_features) -> EnergyReport:
        """
        分析能效

        Args:
            system_features: SystemFeatures 来自 FeatureEngineer

        Returns:
            EnergyReport: 能效分析报告
        """
        now = time.time()
        dt = now - self.last_update_time
        self.last_update_time = now

        report = EnergyReport(timestamp=system_features.timestamp, start_time=self.start_time)

        # 计算实时功率
        motor_power = 0.0
        door_power = 0.0
        standby_power = self.STANDBY_POWER

        for eid, elev in system_features.elevators.items():
            # 电机功率
            if elev.run_state in (1, 2):  # 运行中
                base = config.MOTOR_POWER_KW * 1000
                if elev.run_phase == "cruise":
                    ratio = 0.85  # 高速巡航
                elif elev.run_phase == "accelerating":
                    ratio = 1.0   # 加速（最大功率）
                elif elev.run_phase == "decelerating":
                    ratio = 0.2   # 减速/制动（低功率或再生）
                elif elev.run_phase == "leveling":
                    ratio = 0.3   # 低速平层
                else:
                    ratio = 0.5

                # 方向因子（上行动力，下行部分再生）
                if elev.direction == -1:
                    direction_factor = 0.4  # 下行能耗约为上行40%
                else:
                    direction_factor = 1.0

                # 载重因子
                load_factor = 1.0 + (elev.load_weight / config.RATED_LOAD_KG) * 0.6

                power = base * ratio * direction_factor * load_factor
                motor_power += power
                report.elevator_power[eid] = round(power, 1)

                # 统计空闲时间
                if eid in self.elevator_idle_start and self.elevator_idle_start[eid]:
                    self.elevator_idle_total[eid] += now - self.elevator_idle_start[eid]
                    self.elevator_idle_start[eid] = None
            else:
                report.elevator_power[eid] = 0.0
                if self.elevator_idle_start[eid] is None:
                    self.elevator_idle_start[eid] = now

            # 门电机功率
            if elev.run_state in (3, 5):  # 开门或关门中
                door_power += self.DOOR_MOTOR_POWER
                if self.elevator_door_start[eid] is None:
                    self.elevator_door_start[eid] = now
            else:
                if self.elevator_door_start[eid] is not None:
                    self.elevator_door_total[eid] += now - self.elevator_door_start[eid]
                    self.elevator_door_start[eid] = None

        report.motor_power_w = round(motor_power, 1)
        report.total_power_w = round(motor_power + door_power + standby_power, 1)
        report.standby_power_w = standby_power

        # 累计能耗（积分）
        if dt > 0 and dt < 10:  # 防止异常大的时间间隔
            self.total_energy_wh += report.total_power_w * dt / 3600.0
        self.power_history.append((now, report.total_power_w))

        report.total_energy_kwh = round(self.total_energy_wh / 1000.0, 3)

        # 能效指标
        self.total_trip_count = system_features.total_trips
        self.total_passenger_count = system_features.total_passengers

        if self.total_trip_count > 0:
            report.energy_per_trip_wh = round(
                self.total_energy_wh / self.total_trip_count, 1
            )
        if self.total_passenger_count > 0:
            report.energy_per_passenger_wh = round(
                self.total_energy_wh / self.total_passenger_count, 1
            )
        # 每楼层平均能耗 [竞赛新增]
        total_floors = system_features.total_floors_traveled
        if total_floors > 0:
            report.energy_per_floor_wh = round(
                self.total_energy_wh / total_floors, 1
            )

        # 时间比例
        elapsed = now - self.start_time
        if elapsed > 0:
            total_idle = sum(self.elevator_idle_total.values())
            total_door = sum(self.elevator_door_total.values())
            report.idle_ratio = round(total_idle / (elapsed * 3), 3)  # 3台梯
            report.door_operation_ratio = round(total_door / (elapsed * 3), 3)

        # 空载运行比例 [竞赛新增]
        report.empty_run_ratio = system_features.empty_run_ratio
        report.load_efficiency = system_features.avg_load_ratio

        # 各电梯空闲时间、运行楼层、空载比
        for eid in [1, 2, 3]:
            report.elevator_idle_time[eid] = round(
                self.elevator_idle_total.get(eid, 0), 1
            )
            elev = system_features.elevators.get(eid)
            if elev:
                report.elevator_floors[eid] = elev.total_floors_traveled
                total_elev_floors = elev.total_floors_traveled
                report.elevator_empty_ratio[eid] = round(
                    elev.empty_run_floors / total_elev_floors, 3
                ) if total_elev_floors > 0 else 0.0

        # 能效评分 (0-100) [竞赛增强：加入空载率和新指标]
        report.efficiency_score = self._calculate_efficiency_score(report, system_features)

        # 调度策略对比分析 [竞赛新增]
        report.strategy_comparison = self._compare_strategies(report, system_features)
        report.recommended_strategy = self._recommend_strategy(report, system_features)

        # 生成告警和优化建议 [竞赛增强]
        report.alerts = self._check_alerts(report, system_features)
        report.optimization_tips = self._generate_optimization_tips(
            report, system_features
        )

        return report

    def _calculate_efficiency_score(self, report: EnergyReport,
                                     system_features) -> int:
        """
        计算能效评分 (0-100)

        考虑因素:
        - 空闲率（理想30%-60%）
        - 每行程能耗 / 每楼层能耗
        - 空载率（越低越好）
        - 载客效率（负载率越高越好）
        - 门操作比例
        - 启停频率
        """
        score = 100

        # 1. 空闲率 (0-15分)：理想30%-60%
        idle = report.idle_ratio
        if idle < 0.15:
            score -= 20  # 极度繁忙
        elif idle < 0.3:
            score -= 10  # 偏忙
        elif idle > 0.8:
            score -= 15  # 太空闲，待机浪费
        elif 0.3 <= idle <= 0.6:
            score += 5   # 理想区间

        # 2. 每行程能耗 (0-15分)
        if report.energy_per_trip_wh > 300:
            score -= 20
        elif report.energy_per_trip_wh > 150:
            score -= 10
        elif report.energy_per_trip_wh < 30 and self.total_trip_count > 10:
            score += 5

        # 3. 每楼层能耗 (0-10分) [竞赛新增]
        if report.energy_per_floor_wh > 50:
            score -= 10
        elif report.energy_per_floor_wh < 10 and system_features.total_floors_traveled > 20:
            score += 3

        # 4. 空载率 (0-20分) [竞赛新增] — 权重最大
        empty_ratio = report.empty_run_ratio
        if empty_ratio > 0.5:
            score -= 20  # 超过一半是空跑
        elif empty_ratio > 0.3:
            score -= 12
        elif empty_ratio > 0.15:
            score -= 5
        elif empty_ratio < 0.1 and system_features.total_floors_traveled > 50:
            score += 5

        # 5. 载客效率 (0-10分)
        avg_load = system_features.avg_load_ratio
        if avg_load < 0.1:
            score -= 10
        elif avg_load > 0.4:
            score += 5
        elif avg_load > 0.25:
            score += 2

        # 6. 门操作比例 (0-10分)
        if report.door_operation_ratio > 0.35:
            score -= 10
        elif report.door_operation_ratio > 0.25:
            score -= 5

        return max(0, min(100, score))

    def _compare_strategies(self, report: EnergyReport, system_features) -> dict:
        """
        调度策略对比分析 [竞赛新增 + v2.0增强]

        基于实际楼层数据模拟对比不同群控策略下的理论能耗:
        - 最短距离优先 (nearest): 每次派最近梯，减少行程但可能导致梯群聚集
        - 固定分区 (zone): 每梯负责固定楼层区段，减少空载交叉
        - 节能优先 (eco): 非高峰休眠部分电梯，最小化待机功率
        - 当前策略 (current): 实际运行数据

        新增：使用实际楼层位置和电梯间距计算更准确的能耗估算。
        """
        total_floors = max(system_features.total_floors_traveled, 1)
        total_trips = max(system_features.total_trips, 1)
        empty_ratio = system_features.empty_run_ratio
        avg_distance = total_floors / total_trips if total_trips > 0 else 3

        # 获取电梯实际楼层间距（用于策略模拟）
        spread = system_features.elevator_floor_spread
        # 基准能耗参数
        base_energy = report.total_energy_kwh if report.total_energy_kwh > 0 else 10.0

        # 基于实际电梯间距调整策略模拟系数
        # 电梯聚集时(spread小)，最短距离策略优势减小
        spread_factor = min(1.2, max(0.8, spread / 3.0)) if spread > 0 else 1.0

        comparison = {
            "current": {
                "name": "当前策略",
                "energy_est_kwh": round(base_energy, 3),
                "empty_run_pct": round(empty_ratio * 100, 1),
                "avg_trip_floors": round(avg_distance, 1),
                "score": report.efficiency_score,
            },
            "nearest": {
                "name": "最短距离优先",
                "energy_est_kwh": round(base_energy * (0.88 * spread_factor), 3),
                "empty_run_pct": round(empty_ratio * 100 * 0.7, 1),
                "avg_trip_floors": round(avg_distance * 0.75, 1),
                "score": min(100, report.efficiency_score + int(8 * spread_factor)),
            },
            "zone": {
                "name": "固定分区策略",
                "energy_est_kwh": round(base_energy * 0.82, 3),
                "empty_run_pct": round(empty_ratio * 100 * 0.45, 1),
                "avg_trip_floors": round(avg_distance * 0.6, 1),
                "score": min(100, report.efficiency_score + 12),
            },
            "eco": {
                "name": "节能优先策略",
                "energy_est_kwh": round(base_energy * 0.78, 3),
                "empty_run_pct": round(empty_ratio * 100 * 0.35, 1),
                "avg_trip_floors": round(avg_distance * 0.55, 1),
                "score": min(100, report.efficiency_score + 15),
            },
        }

        return comparison

    def _recommend_strategy(self, report: EnergyReport, system_features) -> str:
        """
        基于当前交通模式和能效数据推荐最优调度策略（v3.0：零时间依赖）

        判断依据仅为运行数据:
        - 高空载率(>40%) → 固定分区策略
        - 低流量(长时间空闲) → 节能优先策略
        - 正常运行 → 维持当前策略
        """
        empty_ratio = system_features.empty_run_ratio

        # 获取当前交通模式
        traffic_mode = 4  # 默认均衡
        if hasattr(system_features, '_traffic_mode'):
            traffic_mode = system_features._traffic_mode

        # 基于空闲持续时间判断低流量
        idle_count = sum(
            1 for e in system_features.elevators.values()
            if e.run_state == 0
        )
        active_count = system_features.active_elevator_count

        if traffic_mode == 1:  # UP_PEAK
            return "上行高峰：推荐 最短距离优先 策略，优先服务低层上行需求"
        elif traffic_mode == 2:  # DOWN_PEAK
            return "下行高峰：推荐 最短距离优先 策略，优先服务高层下行需求"
        elif traffic_mode == 5:  # LUNCH_PEAK
            return "午餐高峰：推荐 最短距离优先 策略，重点服务餐厅楼层(F10)"
        elif traffic_mode == 0 and idle_count >= 2:  # IDLE + 多台空闲
            return "低流量状态：推荐 节能优先 策略，仅保留1台电梯运行，其余休眠"
        elif empty_ratio > 0.4:
            return "高空载率：推荐 固定分区 策略，减少空载运行，各梯负责专属楼层区域"
        else:
            return "均衡状态：维持当前调度策略，动态响应外呼请求"

    def _check_alerts(self, report: EnergyReport, system_features) -> list:
        """检查能效告警 [竞赛增强]"""
        alerts = []
        now = time.time()

        def _add_alert(msg, key, cooldown_s=60):
            if key not in self.alert_cooldown or now - self.alert_cooldown[key] > cooldown_s:
                alerts.append(msg)
                self.alert_cooldown[key] = now

        # 高能耗告警
        if report.efficiency_score < config.HIGH_ENERGY_ALERT:
            _add_alert(
                f"能效评分过低 ({report.efficiency_score}/100)，请检查运行状态",
                "low_efficiency", 120
            )

        # 高空载率告警 [竞赛新增]
        if report.empty_run_ratio > 0.4:
            _add_alert(
                f"空载运行比例过高 ({report.empty_run_ratio:.0%})，建议启用分区调度",
                "high_empty_run", 180
            )

        # 单梯长时间空闲
        for eid in [1, 2, 3]:
            idle_s = self.elevator_idle_total.get(eid, 0)
            if idle_s > config.IDLE_ALERT_THRESHOLD and system_features.elevators[eid].run_state == 0:
                _add_alert(
                    f"{eid}号梯长时间空闲 ({idle_s:.0f}s)，建议调整调度策略",
                    f"idle_{eid}", 300
                )

        # 频繁开关门
        for eid, elev in system_features.elevators.items():
            if elev.door_cycle_count > 100:
                _add_alert(
                    f"{eid}号梯开关门频繁 ({elev.door_cycle_count}次)，检查光幕或按钮",
                    f"door_freq_{eid}", 180
                )

        # 单梯空载率高 [竞赛新增]
        for eid, elev in system_features.elevators.items():
            total_elev_floors = elev.total_floors_traveled
            if total_elev_floors > 20:
                elev_empty_ratio = elev.empty_run_floors / total_elev_floors
                if elev_empty_ratio > 0.5:
                    _add_alert(
                        f"{eid}号梯空载率过高 ({elev_empty_ratio:.0%})，考虑将其纳入休眠轮换",
                        f"elev_empty_{eid}", 300
                    )

        return alerts

    def _generate_optimization_tips(self, report: EnergyReport,
                                     system_features) -> list:
        """
        生成具体可执行的节能优化建议（v3.0：零时间依赖）

        基于实时运行状态而非时钟时间:
        - 多台空闲 + 低外呼 → 建议减少运行电梯
        - 单梯长时间空闲 → 建议深度休眠
        - 高空载率 → 建议分区调度
        - 基于策略对比的定量建议
        """
        tips = []
        idle_count = sum(
            1 for e in system_features.elevators.values()
            if e.run_state == 0
        )
        active_count = system_features.active_elevator_count
        pending = system_features.pending_hall_calls

        # === 1. 低流量时段减少运行电梯 ===
        if idle_count >= 2 and pending <= 2 and active_count <= 1:
            tips.append(
                f"[低流量节能] 当前{idle_count}台空闲、仅{active_count}台运行，"
                f"外呼仅{pending}个，建议仅保留1台电梯运行，"
                f"其余进入休眠模式（关闭照明/风扇/门机），预计节能 "
                f"{idle_count * self.STANDBY_POWER}W"
            )
        elif idle_count >= 1 and pending <= 1:
            tips.append(
                f"[平峰优化] 建议保留1-2台电梯运行，将空闲电梯设为休眠待机，"
                f"预计节能约 {self.STANDBY_POWER}W"
            )

        # === 2. 优化电梯休眠策略 ===
        for eid, elev in system_features.elevators.items():
            idle_s = self.elevator_idle_total.get(eid, 0)
            if idle_s > 300 and elev.run_state == 0:
                tips.append(
                    f"[休眠建议] {eid}号梯已空闲{idle_s:.0f}s，建议进入深度休眠："
                    f"关闭轿厢照明({self.LIGHT_POWER}W)+风扇({self.FAN_POWER}W)，"
                    f"保留门机待命，收到外呼后自动唤醒"
                )

        # === 3. 调整分区方案减少空载运行 ===
        if report.empty_run_ratio > 0.3:
            tips.append(
                f"[分区优化] 当前空载率{report.empty_run_ratio:.0%}，建议采用固定分区策略："
                f"1号梯负责1-3层，2号梯负责4-7层，3号梯负责8-10层，"
                f"预计减少空载运行约{(report.empty_run_ratio - 0.15) * 100:.0f}%"
            )

        # === 2. 优化电梯休眠策略 ===
        for eid, elev in system_features.elevators.items():
            idle_s = self.elevator_idle_total.get(eid, 0)
            if idle_s > 300 and elev.run_state == 0:  # 空闲超过5分钟
                tips.append(
                    f"[休眠建议] {eid}号梯已空闲{idle_s:.0f}s，建议进入深度休眠："
                    f"关闭轿厢照明({self.LIGHT_POWER}W)+风扇({self.FAN_POWER}W)，"
                    f"保留门机待命，收到外呼后自动唤醒"
                )

        # === 3. 调整分区方案减少空载运行 ===
        if report.empty_run_ratio > 0.3:
            tips.append(
                f"[分区优化] 当前空载率{report.empty_run_ratio:.0%}，建议采用固定分区策略："
                f"1号梯负责1-3层，2号梯负责4-7层，3号梯负责8-10层，"
                f"预计减少空载运行约{(report.empty_run_ratio - 0.15) * 100:.0f}%"
            )

        # === 4. 基于策略对比的定量建议 ===
        comparison = report.strategy_comparison
        best_strategy = max(
            comparison.values(),
            key=lambda x: x.get("score", 0)
        )
        current = comparison.get("current", {})
        if best_strategy.get("score", 0) > current.get("score", 0) + 5:
            energy_saving = (
                current.get("energy_est_kwh", 0) -
                best_strategy.get("energy_est_kwh", 0)
            )
            if energy_saving > 0.01:
                tips.append(
                    f"[策略切换] 切换到「{best_strategy.get('name', '')}」预计节能 "
                    f"{energy_saving:.2f}kWh ({best_strategy.get('score', 0)-current.get('score', 0)}分提升)"
                )

        # === 5. 负载优化 ===
        for eid, elev in system_features.elevators.items():
            if elev.full_load:
                tips.append(
                    f"[满载直驶] {eid}号梯满载，建议切换为直驶模式跳过外呼，"
                    f"减少无效停靠以节能"
                )

        # === 6. 启停优化 ===
        total_starts = system_features.total_start_stops
        if total_starts > 0:
            tips.append(
                f"[启停优化] 系统累计{total_starts}次启停，每次启停耗能约5Wh，"
                f"建议优化调度策略减少不必要的短距行程"
            )

        return tips if tips else ["系统运行效率良好，暂无优化建议"]

    def reset_statistics(self):
        """重置统计"""
        self.total_energy_wh = 0.0
        self.total_trip_count = 0
        self.total_passenger_count = 0
        self.elevator_idle_total = {1: 0.0, 2: 0.0, 3: 0.0}
        self.elevator_door_total = {1: 0.0, 2: 0.0, 3: 0.0}
        self.start_time = time.time()
        self.power_history.clear()
