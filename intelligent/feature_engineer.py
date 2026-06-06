"""
特征工程模块 - 数据采集与特征提取

功能:
    1. 将PLC原始寄存器值解析为结构化信号
    2. 实时提取电梯状态特征（楼层、方向、门状态、运行阶段）
    3. 计算衍生特征（载客估算、候梯时间、行程时间）
    4. 维护滑动窗口缓冲区供模式识别使用

设计原理:
    - Modbus寄存器按16位Word读取，Bool信号按位提取
    - 电梯状态通过状态机跟踪（基于平层/接触器/门限位信号变化）
    - 楼层检测基于平层信号+上下行方向推断
    - 载重量通过指数平滑滤波

Author: Intelligent Elevator Analysis System
Date: 2026-06-05
"""

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
import math

import config
from intelligent.io_variables import (
    ElevatorState, DoorState, TrafficMode,
    ELEVATOR_1, ELEVATOR_2, ELEVATOR_3,
    ELEVATOR_INPUT_SIGNALS, ELEVATOR_OUTPUT_SIGNALS,
    HALL_CALL_BUTTONS, SYSTEM_INPUT_SIGNALS,
)


@dataclass
class ElevatorFeatures:
    """单台电梯的实时特征向量"""
    elevator_id: int
    timestamp: str = ""

    # 基本状态
    current_floor: int = 1             # 当前楼层 (1-10, 0=未知) — 优先使用PLC直接读取
    floor_from_plc: int = 0            # PLC寄存器直接读取的楼层值 (int16, 0=无效)
    run_state: int = ElevatorState.IDLE
    door_state: int = DoorState.CLOSED
    direction: int = 0                 # 1=上行, -1=下行, 0=停止

    # 传感器信号
    load_weight: float = 0.0           # 当前载重量(kg)
    load_ratio: float = 0.0            # 载重率 (0.0~1.0)
    estimated_passengers: int = 0      # 估算乘客数

    # 按钮状态
    car_buttons: list = field(default_factory=lambda: [False] * 10)  # 轿内选层按钮
    door_open_pressed: bool = False
    door_close_pressed: bool = False

    # 安全信号
    light_curtain: bool = False        # 光幕
    maintenance: bool = False          # 检修
    car_door_locked: bool = False      # 轿厢门锁
    floor_locks: list = field(default_factory=lambda: [False] * 10)
    door_open_limit: bool = False      # 开门到位
    door_close_limit: bool = False     # 关门到位
    upper_leveling: bool = False       # 上平层
    lower_leveling: bool = False       # 下平层

    # 接触器/继电器状态
    motor_running: bool = False
    up_contactor: bool = False
    down_contactor: bool = False
    high_speed: bool = False
    low_speed: bool = False
    door_open_relay: bool = False
    door_close_relay: bool = False
    brake_1: bool = False
    brake_2: bool = False
    brake_3: bool = False

    # 运行指标
    run_phase: str = "idle"            # idle/accelerating/cruise/decelerating/stopping
    trip_count: int = 0                # 行程计数
    total_run_time_s: float = 0.0      # 累计运行时间
    door_cycle_count: int = 0          # 开关门次数

    # 能耗相关（竞赛要求：运行距离、空载率）
    total_floors_traveled: int = 0     # 累计运行楼层数
    empty_trip_count: int = 0          # 空载行程次数（载重<阈值）
    empty_run_floors: int = 0          # 空载运行楼层数
    start_stop_count: int = 0          # 启停次数
    last_run_distance: int = 0         # 最近一次行程楼层数

    # 新增：利用率与响应指标
    utilization_rate: float = 0.0      # 电梯利用率 (运行时间/总时间)
    avg_response_distance: float = 0.0 # 平均响应距离（楼层）

    # 故障/告警
    fault: bool = False
    full_load: bool = False


@dataclass
class SystemFeatures:
    """系统级聚合特征"""
    timestamp: str = ""

    # 外呼状态
    hall_calls_up: list = field(default_factory=lambda: [False] * 10)    # 各层上行外呼
    hall_calls_down: list = field(default_factory=lambda: [False] * 10)  # 各层下行外呼
    pending_hall_calls: int = 0        # 待响应外呼总数

    # 系统状态
    auto_mode: bool = True             # 自动运行模式
    ready: bool = True                 # 准备就绪

    # 各电梯特征
    elevators: dict = field(default_factory=dict)  # {elevator_id: ElevatorFeatures}

    # 聚合指标
    total_passengers: int = 0
    total_trips: int = 0
    avg_load_ratio: float = 0.0
    total_floors_traveled: int = 0       # 系统总运行楼层数
    total_empty_trips: int = 0           # 系统总空载行程数
    empty_run_ratio: float = 0.0         # 空载运行比例
    total_start_stops: int = 0           # 系统总启停次数

    # 新增：ML特征增强字段
    up_call_count: int = 0               # 上行外呼数
    down_call_count: int = 0             # 下行外呼数
    up_down_call_ratio: float = 0.0      # 上行/下行外呼比 (>1上行主导, <1下行主导)
    active_elevator_count: int = 0       # 运行中电梯数
    elevator_floor_spread: float = 0.0   # 电梯间平均楼层间距（标准差）
    avg_floor_of_calls: float = 0.0      # 外呼平均楼层
    floor_call_dispersion: float = 0.0   # 外呼楼层离散度

    # v3.0 新增：楼层功能区聚合特征
    zone_call_up: dict = field(default_factory=dict)     # {zone_name: up_call_count}
    zone_call_down: dict = field(default_factory=dict)   # {zone_name: down_call_count}
    interfloor_activity: dict = field(default_factory=dict)  # {pair_name: activity_score}

    # v3.1 新增：轿内选层 + 电梯方向信号（解决外呼稀疏时模式不可识别问题）
    car_call_total: int = 0              # 所有电梯轿内选层按钮总数
    car_call_zone_density: dict = field(default_factory=dict)  # {zone: density} 轿内选层功能区密度
    elev_direction_consensus: float = 0.0  # 运行中电梯方向共识 (-1~1, 正值=集体上行)


class FeatureEngineer:
    """
    特征工程引擎

    从PLC原始寄存器数据中提取结构化特征：
    - 位级Bool信号解析
    - 电梯状态机跟踪
    - 楼层推断
    - 衍生特征计算
    """

    def __init__(self):
        self.num_elevators = config.NUM_ELEVATORS
        self.num_floors = config.NUM_FLOORS

        # 每台电梯的状态记忆（用于状态机跟踪）
        self._elevator_memory = {
            eid: {
                "prev_floor": 1,
                "prev_run_state": ElevatorState.IDLE,
                "prev_door_state": DoorState.CLOSED,
                "prev_leveling": False,
                "leveling_edge_count": 0,
                "direction": 0,
                "load_smoothed": 0.0,
                "trip_count": 0,
                "door_cycle_count": 0,
                "run_start_time": None,
                "total_run_time": 0.0,
                # 竞赛新增：距离与空载追踪
                "total_floors_traveled": 0,
                "empty_trip_count": 0,
                "empty_run_floors": 0,
                "start_stop_count": 0,
                "trip_start_floor": 1,        # 本次行程起始楼层
                "trip_floors": 0,             # 本次行程已运行楼层
                "in_trip": False,             # 是否在行程中
                "last_run_distance": 0,
                # 空载判定：载重 < 50kg（约1人以下）
                "is_empty": True,
            }
            for eid in [ELEVATOR_1, ELEVATOR_2, ELEVATOR_3]
        }

        # 空载判定阈值（kg），低于此值视为空载
        self.empty_load_threshold = 50.0

        # 滑动窗口缓冲区（存储最近N个特征帧）
        self.feature_buffer = deque(maxlen=config.FEATURE_BUFFER_SIZE)
        self.trip_history = deque(maxlen=500)  # 行程历史

        # 载重量平滑系数
        self.load_alpha = config.LOAD_WEIGHT_SMOOTHING

    def extract_features(self, register_data: dict, timestamp: str) -> SystemFeatures:
        """
        从原始寄存器数据中提取系统特征

        Args:
            register_data: {reg_address: uint16_value}
            timestamp: 时间戳字符串

        Returns:
            SystemFeatures: 完整的系统特征
        """
        system = SystemFeatures(timestamp=timestamp)

        # 解析外呼按钮状态
        system.hall_calls_up = [False] * (self.num_floors + 1)
        system.hall_calls_down = [False] * (self.num_floors + 1)
        self._parse_hall_calls(register_data, system)

        # 解析每台电梯的特征
        for eid in [ELEVATOR_1, ELEVATOR_2, ELEVATOR_3]:
            elev_feat = self._extract_elevator_features(register_data, eid, timestamp)
            system.elevators[eid] = elev_feat

        # 聚合指标
        system.total_passengers = sum(
            e.estimated_passengers for e in system.elevators.values()
        )
        system.total_trips = sum(
            e.trip_count for e in system.elevators.values()
        )
        system.total_floors_traveled = sum(
            e.total_floors_traveled for e in system.elevators.values()
        )
        system.total_empty_trips = sum(
            e.empty_trip_count for e in system.elevators.values()
        )
        system.total_start_stops = sum(
            e.start_stop_count for e in system.elevators.values()
        )
        loads = [e.load_ratio for e in system.elevators.values()]
        system.avg_load_ratio = sum(loads) / len(loads) if loads else 0.0
        # 空载运行比例
        total_floors = system.total_floors_traveled
        empty_floors = sum(e.empty_run_floors for e in system.elevators.values())
        system.empty_run_ratio = empty_floors / total_floors if total_floors > 0 else 0.0

        # ── 新增：ML增强特征计算 ──
        system.up_call_count = sum(
            1 for f in range(1, self.num_floors + 1)
            if system.hall_calls_up[f]
        )
        system.down_call_count = sum(
            1 for f in range(1, self.num_floors + 1)
            if system.hall_calls_down[f]
        )
        # 上下行外呼比（防除零，>1上行主导）
        system.up_down_call_ratio = (
            system.up_call_count / max(system.down_call_count, 1)
        )
        # 运行中电梯数
        system.active_elevator_count = sum(
            1 for e in system.elevators.values()
            if e.run_state in (ElevatorState.RUNNING_UP, ElevatorState.RUNNING_DOWN)
        )
        # 电梯间楼层间距（标准差）
        floors = [e.current_floor for e in system.elevators.values() if e.current_floor > 0]
        if len(floors) >= 2:
            mean_f = sum(floors) / len(floors)
            system.elevator_floor_spread = (
                sum((f - mean_f) ** 2 for f in floors) / len(floors)
            ) ** 0.5
        # 外呼平均楼层
        call_floors = []
        for f in range(1, self.num_floors + 1):
            if system.hall_calls_up[f]:
                call_floors.append(f)
            if system.hall_calls_down[f]:
                call_floors.append(f)
        if call_floors:
            system.avg_floor_of_calls = sum(call_floors) / len(call_floors)
            mean_cf = system.avg_floor_of_calls
            system.floor_call_dispersion = (
                sum((f - mean_cf) ** 2 for f in call_floors) / len(call_floors)
            ) ** 0.5

        # ── v3.0 新增：楼层功能区聚合 ──
        system.zone_call_up, system.zone_call_down = self._compute_zone_calls(system)
        system.interfloor_activity = self._compute_interfloor_activity(system)

        # ── v3.1 新增：轿内选层聚合 + 电梯方向共识 ──
        system.car_call_total, system.car_call_zone_density = \
            self._compute_car_call_zones(system)
        system.elev_direction_consensus = self._compute_direction_consensus(system)

        # 系统状态
        system.auto_mode = self._get_bit(register_data, "自动运行信号")
        system.ready = self._get_bit(register_data, "准备就绪信号")

        # 存入缓冲区
        self.feature_buffer.append(system)

        return system

    def _parse_hall_calls(self, register_data: dict, system: SystemFeatures):
        """解析外呼按钮状态"""
        for (floor, direction), name in HALL_CALL_BUTTONS.items():
            active = self._get_bit(register_data, name)
            if direction == 1:
                system.hall_calls_up[floor] = active
            else:
                system.hall_calls_down[floor] = active

        system.pending_hall_calls = sum(
            1 for f in range(1, self.num_floors + 1)
            if system.hall_calls_up[f] or system.hall_calls_down[f]
        )

    def _extract_elevator_features(self, register_data: dict, eid: int,
                                    timestamp: str) -> ElevatorFeatures:
        """提取单台电梯的特征"""
        feat = ElevatorFeatures(elevator_id=eid, timestamp=timestamp)
        sigs = ELEVATOR_INPUT_SIGNALS[eid]
        mem = self._elevator_memory[eid]

        # --- 按钮状态 ---
        feat.car_buttons = [
            self._get_bit(register_data, name) for name in sigs["car_buttons"]
        ]
        feat.door_open_pressed = self._get_bit(register_data, sigs["door_open_btn"])
        feat.door_close_pressed = self._get_bit(register_data, sigs["door_close_btn"])

        # --- 安全信号 ---
        feat.light_curtain = self._get_bit(register_data, sigs["light_curtain"])
        feat.maintenance = self._get_bit(register_data, sigs["maintenance"])
        feat.car_door_locked = self._get_bit(register_data, sigs["car_door_lock"])
        feat.floor_locks = [
            self._get_bit(register_data, name) for name in sigs["floor_locks"]
        ]
        feat.door_open_limit = self._get_bit(register_data, sigs["door_open_limit"])
        feat.door_close_limit = self._get_bit(register_data, sigs["door_close_limit"])
        feat.upper_leveling = self._get_bit(register_data, sigs["upper_leveling"])
        feat.lower_leveling = self._get_bit(register_data, sigs["lower_leveling"])

        # --- 载重量 ---
        feat.load_weight = self._get_word(register_data, sigs["load_weight"])
        mem["load_smoothed"] = (
            self.load_alpha * feat.load_weight +
            (1 - self.load_alpha) * mem["load_smoothed"]
        )
        feat.load_weight = round(mem["load_smoothed"], 1)
        feat.load_ratio = min(feat.load_weight / config.RATED_LOAD_KG, 1.0)
        # 估算乘客数（按75kg/人）
        feat.estimated_passengers = max(0, round(feat.load_weight / 75))

        # --- 接触器/继电器状态 (来自DB11输出) ---
        out_sigs = ELEVATOR_OUTPUT_SIGNALS[eid]
        feat.motor_running = self._get_bit(register_data, out_sigs["motor_start"])
        feat.up_contactor = self._get_bit(register_data, out_sigs["up_contactor"])
        feat.down_contactor = self._get_bit(register_data, out_sigs["down_contactor"])
        feat.high_speed = self._get_bit(register_data, out_sigs["high_speed_cont"])
        feat.low_speed = self._get_bit(register_data, out_sigs["low_speed_cont"])
        feat.door_open_relay = self._get_bit(register_data, out_sigs["door_open_relay"])
        feat.door_close_relay = self._get_bit(register_data, out_sigs["door_close_relay"])
        feat.brake_1 = self._get_bit(register_data, out_sigs["brake_level_1"])
        feat.brake_2 = self._get_bit(register_data, out_sigs["brake_level_2"])
        feat.brake_3 = self._get_bit(register_data, out_sigs["brake_level_3"])
        feat.fault = self._get_bit(register_data, out_sigs["fault_indicator"])
        feat.full_load = self._get_bit(register_data, out_sigs["full_load_ind"])

        # --- 楼层获取（优先PLC直接读取，fallback到推断）---
        plc_floor = self._get_word(register_data, sigs.get("current_floor", ""))
        if plc_floor is not None and 1 <= plc_floor <= self.num_floors:
            feat.floor_from_plc = plc_floor
            feat.current_floor = plc_floor
        else:
            feat.floor_from_plc = 0
            feat.current_floor = self._infer_floor(feat, mem)

        # --- 运行阶段推断 ---
        feat.run_phase = self._infer_run_phase(feat)

        # --- 方向推断 ---
        feat.direction = self._infer_direction(feat, mem)

        # --- 运行状态推断 ---
        feat.run_state = self._infer_run_state(feat)

        # --- 门状态推断 ---
        feat.door_state = self._infer_door_state(feat)

        # --- 行程统计 ---
        self._update_trip_stats(feat, mem)

        # --- 更新记忆 ---
        mem["prev_floor"] = feat.current_floor
        mem["prev_run_state"] = feat.run_state
        mem["prev_door_state"] = feat.door_state
        mem["prev_leveling"] = feat.upper_leveling or feat.lower_leveling
        mem["direction"] = feat.direction

        return feat

    def _infer_floor(self, feat: ElevatorFeatures, mem: dict) -> int:
        """
        楼层推断：基于平层信号和楼层门锁信号

        策略:
        1. 优先使用平层信号变化推断（上下平层同时ON=到达某层）
        2. 辅助使用楼层门锁信号验证
        3. 结合运行方向累加/递减楼层
        """
        leveling = feat.upper_leveling and feat.lower_leveling

        # 方法1：楼层门锁信号（最可靠）
        for i, lock in enumerate(feat.floor_locks):
            if lock:
                return i + 1

        # 方法2：平层信号边沿检测 + 方向推断
        if leveling and not mem["prev_leveling"]:
            # 上升沿：到达新楼层
            if mem["direction"] == 1:
                new_floor = min(mem["prev_floor"] + 1, self.num_floors)
            elif mem["direction"] == -1:
                new_floor = max(mem["prev_floor"] - 1, 1)
            else:
                new_floor = mem["prev_floor"]
            return new_floor

        # 默认保持上一楼层
        return mem["prev_floor"]

    def _infer_direction(self, feat: ElevatorFeatures, mem: dict) -> int:
        """推断运行方向"""
        if feat.up_contactor and not feat.down_contactor:
            return 1
        elif feat.down_contactor and not feat.up_contactor:
            return -1
        elif feat.motor_running:
            # 电机运行中但方向未知，保持上一方向
            return mem.get("direction", 0)
        return 0

    def _infer_run_phase(self, feat: ElevatorFeatures) -> str:
        """
        推断运行阶段: idle / accelerating / cruise / decelerating / stopping
        """
        if feat.maintenance:
            return "maintenance"
        if feat.fault:
            return "fault"
        if not feat.motor_running:
            if feat.door_open_relay or feat.door_open_limit:
                return "door_operation"
            return "idle"
        # 电机运行中
        if feat.high_speed and not feat.low_speed:
            if feat.brake_1 or feat.brake_2 or feat.brake_3:
                return "decelerating"
            return "cruise"
        if feat.low_speed and not feat.high_speed:
            return "leveling"  # 低速平层
        if feat.up_contactor or feat.down_contactor:
            if not feat.high_speed and not feat.low_speed:
                return "accelerating"
        return "idle"

    def _infer_run_state(self, feat: ElevatorFeatures) -> int:
        """推断运行状态（枚举）"""
        if feat.maintenance:
            return ElevatorState.MAINTENANCE
        if feat.fault:
            return ElevatorState.FAULT
        phase = feat.run_phase
        if phase in ("idle",):
            if feat.door_open_limit:
                return ElevatorState.DOOR_OPEN
            if feat.door_open_relay:
                return ElevatorState.DOOR_OPENING
            if feat.door_close_relay:
                return ElevatorState.DOOR_CLOSING
            return ElevatorState.IDLE
        if phase in ("door_operation",):
            if feat.door_open_limit:
                return ElevatorState.DOOR_OPEN
            if feat.door_open_relay:
                return ElevatorState.DOOR_OPENING
            if feat.door_close_relay:
                return ElevatorState.DOOR_CLOSING
            return ElevatorState.IDLE
        if feat.direction == 1:
            return ElevatorState.RUNNING_UP
        if feat.direction == -1:
            return ElevatorState.RUNNING_DOWN
        return ElevatorState.IDLE

    def _infer_door_state(self, feat: ElevatorFeatures) -> int:
        """推断门状态"""
        if feat.door_open_limit and not feat.door_open_relay:
            return DoorState.OPEN
        if feat.door_open_relay and not feat.door_open_limit:
            return DoorState.OPENING
        if feat.door_close_relay and not feat.door_close_limit:
            return DoorState.CLOSING
        if feat.door_close_limit:
            return DoorState.CLOSED
        return DoorState.CLOSED

    def _update_trip_stats(self, feat: ElevatorFeatures, mem: dict):
        """更新行程统计（含运行距离和空载率追踪）"""
        prev_state = mem["prev_run_state"]
        curr_state = feat.run_state
        curr_floor = feat.current_floor
        prev_floor = mem["prev_floor"]
        load = feat.load_weight

        # 检测是否空载
        is_empty = load < self.empty_load_threshold
        mem["is_empty"] = is_empty

        # 检测新行程开始（从空闲/开门 → 运行）
        is_running = curr_state in (ElevatorState.RUNNING_UP, ElevatorState.RUNNING_DOWN)
        was_idle = prev_state in (ElevatorState.IDLE, ElevatorState.DOOR_OPEN,
                                   ElevatorState.DOOR_OPENING, ElevatorState.DOOR_CLOSING)

        if is_running and was_idle:
            mem["trip_count"] += 1
            mem["start_stop_count"] += 1
            mem["trip_start_floor"] = curr_floor
            mem["trip_floors"] = 0
            mem["in_trip"] = True

        # 追踪行程中楼层变化
        if mem["in_trip"] and is_running:
            if curr_floor != prev_floor and curr_floor > 0 and prev_floor > 0:
                floors_moved = abs(curr_floor - prev_floor)
                mem["trip_floors"] += floors_moved
                mem["total_floors_traveled"] += floors_moved
                if mem["is_empty"]:
                    mem["empty_run_floors"] += floors_moved

        # 检测行程结束（运行 → 开门/空闲）
        trip_ending_states = (ElevatorState.DOOR_OPEN, ElevatorState.DOOR_OPENING,
                               ElevatorState.IDLE)
        if curr_state in trip_ending_states and mem["in_trip"]:
            mem["in_trip"] = False
            mem["last_run_distance"] = mem["trip_floors"]
            # 记录空载行程
            if mem["is_empty"] and mem["trip_floors"] > 0:
                mem["empty_trip_count"] += 1
            feat.last_run_distance = mem["last_run_distance"]

        # 门循环计数
        if (curr_state == ElevatorState.DOOR_OPEN and
                prev_state == ElevatorState.DOOR_OPENING):
            mem["door_cycle_count"] += 1

        # 回写累计值
        feat.trip_count = mem["trip_count"]
        feat.total_run_time_s = mem["total_run_time"]
        feat.door_cycle_count = mem["door_cycle_count"]
        feat.total_floors_traveled = mem["total_floors_traveled"]
        feat.empty_trip_count = mem["empty_trip_count"]
        feat.empty_run_floors = mem["empty_run_floors"]
        feat.start_stop_count = mem["start_stop_count"]
        feat.last_run_distance = mem["last_run_distance"]

    def _get_bit(self, register_data: dict, signal_name: str) -> bool:
        """
        从寄存器数据中提取单个Bool信号

        通过 VARIABLE_BIT_INDEX 查找信号对应的寄存器和位位置
        """
        from intelligent.io_variables import VARIABLE_BIT_INDEX
        if signal_name not in VARIABLE_BIT_INDEX:
            return False
        reg_addr, bit_pos = VARIABLE_BIT_INDEX[signal_name]
        if reg_addr not in register_data:
            return False
        value = register_data[reg_addr]
        return bool((value >> bit_pos) & 1)

    def _get_word(self, register_data: dict, signal_name: str):
        """
        从寄存器数据中读取Word型变量（载重量、楼层数等）

        通过 config.DB10_WORD_MAP 查找寄存器地址，自动处理 int16/uint16 类型转换。
        对于 int16 类型（如楼层数），返回有符号整数值；对于 uint16（如载重量），返回原始值。

        Returns:
            int or None: 转换后的值，信号名不存在或寄存器不在数据中返回 None
        """
        if not signal_name:
            return None
        for addr, name in config.DB10_WORD_MAP.items():
            if name == signal_name and addr in register_data:
                raw = register_data[addr]
                # 查找寄存器类型
                reg_type = config.REGISTER_TYPE_MAP.get(addr, ("uint16", ""))[0]
                if reg_type == "int16":
                    # 有符号16位转换
                    if raw >= 0x8000:
                        return raw - 0x10000
                    return raw
                return raw
        return None

    # ================================================================
    # v3.0: 楼层功能区聚合特征
    # ================================================================
    # 楼层功能区映射（与 ml_models.py 保持一致）
    _ZONE_FLOORS = {
        "lobby":      [1],
        "service":    [2],
        "enterprise": [3, 4, 5, 6, 7, 8],
        "flexible":   [9],
        "restaurant": [10],
    }
    # 层间交互对: (floor_a, floor_b, pair_name)
    _INTERFLOOR_PAIRS = [
        (5, 6, "enterprise_c"),
        (7, 8, "enterprise_d"),
    ]

    def _compute_zone_calls(self, system: SystemFeatures) -> tuple:
        """
        按功能区聚合外呼数量

        Returns:
            (zone_call_up: dict, zone_call_down: dict)
        """
        zone_up = {z: 0 for z in self._ZONE_FLOORS}
        zone_down = {z: 0 for z in self._ZONE_FLOORS}
        for zone_name, floors in self._ZONE_FLOORS.items():
            for f in floors:
                if system.hall_calls_up[f]:
                    zone_up[zone_name] += 1
                if system.hall_calls_down[f]:
                    zone_down[zone_name] += 1
        return zone_up, zone_down

    def _compute_interfloor_activity(self, system: SystemFeatures) -> dict:
        """
        计算层间交互对活跃度

        检测同企业跨楼层的双向呼叫模式:
        - enterprise_c: F5↔F6 (中型企业C)
        - enterprise_d: F7↔F8 (中型企业D)

        活跃度 = 双向呼叫数之和（上下行均计入）

        Returns:
            dict: {pair_name: activity_score}
        """
        activity = {}
        for fa, fb, name in self._INTERFLOOR_PAIRS:
            score = 0
            # F_a 有上行外呼 + F_b 有下行外呼 = 从a到b的移动
            if system.hall_calls_up[fa]:
                score += 1
            if system.hall_calls_down[fb]:
                score += 1
            # 反向：F_b 上行 + F_a 下行 = 从b到a
            if system.hall_calls_up[fb]:
                score += 1
            if system.hall_calls_down[fa]:
                score += 1
            activity[name] = score
        return activity

    def _compute_car_call_zones(self, system: SystemFeatures) -> tuple:
        """
        按功能区聚合轿内选层按钮（v3.1 新增）

        当外呼稀疏时，轿内选层是判断交通模式的更可靠信号。
        例如：多台电梯内有人按F10 → 午餐模式；按F1 → 离开模式。

        Returns:
            (car_call_total: int, zone_density: dict)
        """
        total = 0
        zone_counts = {z: 0 for z in self._ZONE_FLOORS}
        total_floors_in_zones = sum(len(fs) for fs in self._ZONE_FLOORS.values())

        for eid, elev in system.elevators.items():
            for floor_idx, pressed in enumerate(elev.car_buttons):
                if pressed:
                    floor = floor_idx + 1  # 0-indexed → 1-indexed
                    total += 1
                    for zone_name, floors in self._ZONE_FLOORS.items():
                        if floor in floors:
                            zone_counts[zone_name] += 1
                            break

        zone_density = {}
        for zone_name, count in zone_counts.items():
            n_floors = len(self._ZONE_FLOORS.get(zone_name, [1]))
            zone_density[zone_name] = count / max(n_floors, 1) if total > 0 else 0.0

        return total, zone_density

    def _compute_direction_consensus(self, system: SystemFeatures) -> float:
        """
        计算运行中电梯的方向共识（v3.1 新增）

        Returns:
            float: -1.0(全下行) ~ +1.0(全上行), 0=无运行梯或方向抵消
        """
        directions = []
        for elev in system.elevators.values():
            if elev.run_state in (ElevatorState.RUNNING_UP, ElevatorState.RUNNING_DOWN):
                directions.append(elev.direction)  # 1 or -1
        if not directions:
            return 0.0
        return sum(directions) / len(directions)

    def get_feature_vector(self) -> dict:
        """
        获取当前特征向量（供ML模型使用）

        从最新缓冲帧中提取所有数值化特征，包括：
        - 系统级聚合指标（外呼分布、负载率、电梯间距等）
        - 各电梯详细特征（楼层、状态、载重、运行指标等）

        Returns:
            dict: 包含数值化特征的完整特征字典
        """
        if not self.feature_buffer:
            return {}

        latest = self.feature_buffer[-1]
        features = {
            "timestamp": latest.timestamp,
            "pending_hall_calls": latest.pending_hall_calls,
            "total_passengers": latest.total_passengers,
            "avg_load_ratio": latest.avg_load_ratio,
            "total_trips": latest.total_trips,
            "total_floors_traveled": latest.total_floors_traveled,
            "total_empty_trips": latest.total_empty_trips,
            "empty_run_ratio": latest.empty_run_ratio,
            "total_start_stops": latest.total_start_stops,
            # 系统级增强特征
            "up_call_count": latest.up_call_count,
            "down_call_count": latest.down_call_count,
            "up_down_call_ratio": latest.up_down_call_ratio,
            "active_elevator_count": latest.active_elevator_count,
            "elevator_floor_spread": latest.elevator_floor_spread,
            "avg_floor_of_calls": latest.avg_floor_of_calls,
            "floor_call_dispersion": latest.floor_call_dispersion,
            # v3.0: 楼层功能区特征
            "zone_call_up": latest.zone_call_up,
            "zone_call_down": latest.zone_call_down,
            "interfloor_activity": latest.interfloor_activity,
            # v3.1: 轿内选层 + 电梯方向信号
            "car_call_total": latest.car_call_total,
            "car_call_zone_density": latest.car_call_zone_density,
            "elev_direction_consensus": latest.elev_direction_consensus,
        }

        for eid, elev in latest.elevators.items():
            prefix = f"elev_{eid}"
            features.update({
                f"{prefix}_floor": elev.current_floor,
                f"{prefix}_state": elev.run_state,
                f"{prefix}_direction": elev.direction,
                f"{prefix}_load": elev.load_weight,
                f"{prefix}_load_ratio": elev.load_ratio,
                f"{prefix}_passengers": elev.estimated_passengers,
                f"{prefix}_trips": elev.trip_count,
                f"{prefix}_floors_traveled": elev.total_floors_traveled,
                f"{prefix}_empty_trips": elev.empty_trip_count,
                f"{prefix}_empty_floors": elev.empty_run_floors,
                f"{prefix}_start_stops": elev.start_stop_count,
                f"{prefix}_run_phase": 0 if elev.run_phase == "idle" else
                                       1 if elev.run_phase == "accelerating" else
                                       2 if elev.run_phase == "cruise" else
                                       3 if elev.run_phase == "decelerating" else 4,
                f"{prefix}_door_cycles": elev.door_cycle_count,
                f"{prefix}_fault": 1 if elev.fault else 0,
                f"{prefix}_full_load": 1 if elev.full_load else 0,
                f"{prefix}_is_running": 1 if elev.run_state in (
                    ElevatorState.RUNNING_UP, ElevatorState.RUNNING_DOWN
                ) else 0,
            })

        return features

    def get_buffer_data(self, window_size: int = None) -> list:
        """获取滑动窗口内的特征数据"""
        if window_size is None:
            window_size = config.TRAFFIC_WINDOW_SIZE
        # 返回最近window_size秒内的数据
        return list(self.feature_buffer)
