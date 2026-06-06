"""
EET电梯系统 IO变量完整定义

基于 EET_IO_LIST_PLC输入变量.xls 和 EET_IO_LIST_PLC输出变量.xls
3台电梯 × 10层楼 群控系统

本文件提供结构化的变量访问接口，供特征工程和智能分析模块使用
"""

import config


# ============================================================
# 电梯编号常量
# ============================================================
ELEVATOR_1, ELEVATOR_2, ELEVATOR_3 = 1, 2, 3

# ============================================================
# DB10 输入变量 - 按电梯组织的结构化定义
# ============================================================

# 外呼按钮：{(楼层, 方向): "变量名"}
# 方向: 1=上行, -1=下行
HALL_CALL_BUTTONS = {
    (1, 1):   "1层上行呼梯按钮",
    (2, 1):   "2层上行呼梯按钮",
    (3, 1):   "3层上行呼梯按钮",
    (4, 1):   "4层上行呼梯按钮",
    (5, 1):   "5层上行呼梯按钮",
    (6, 1):   "6层上行呼梯按钮",
    (7, 1):   "7层上行呼梯按钮",
    (8, 1):   "8层上行呼梯按钮",
    (9, 1):   "9层上行呼梯按钮",
    (2, -1):  "2层下行呼梯按钮",
    (3, -1):  "3层下行呼梯按钮",
    (4, -1):  "4层下行呼梯按钮",
    (5, -1):  "5层下行呼梯按钮",
    (6, -1):  "6层下行呼梯按钮",
    (7, -1):  "7层下行呼梯按钮",
    (8, -1):  "8层下行呼梯按钮",
    (9, -1):  "9层下行呼梯按钮",
    (10, -1): "10层下行呼梯按钮",
}

# 每台电梯的输入信号定义
# 格式: (信号类别, 信号名称, 备注)
# 注: current_floor 为 Word 型变量（int16），读取自 DB10_WORD_MAP 寄存器18-20
ELEVATOR_INPUT_SIGNALS = {
    ELEVATOR_1: {
        "car_buttons":    [f"1号梯轿内选层按钮{i}" for i in range(1, 11)],
        "door_open_btn":  "1号梯轿内开门按钮",
        "door_close_btn": "1号梯轿内关门按钮",
        "light_curtain":  "1号梯光幕信号",
        "maintenance":    "1号梯检修信号",
        "car_door_lock":  "1号梯轿厢门锁信号",
        "floor_locks":    [f"1号梯{i}楼层门锁信号" for i in range(1, 11)],
        "door_open_limit":  "1号梯开门到位",
        "door_close_limit": "1号梯关门到位",
        "upper_leveling": "1号梯上平层信号",
        "lower_leveling": "1号梯下平层信号",
        "upper_limit_1":  "1号梯上端站第1限位",
        "upper_limit_2":  "1号梯上端站第2限位",
        "lower_limit_1":  "1号梯下端站第1限位",
        "lower_limit_2":  "1号梯下端站第2限位",
        "load_weight":    "1号梯当前载重量",       # Word型(DB10)
        "current_floor":  "1号梯当前楼层数",       # Word型(DB10) int16 — 替代原LED段码
    },
    ELEVATOR_2: {
        "car_buttons":    [f"2号梯轿内选层按钮{i}" for i in range(1, 11)],
        "door_open_btn":  "2号梯轿内开门按钮",
        "door_close_btn": "2号梯轿内关门按钮",
        "light_curtain":  "2号梯光幕信号",
        "maintenance":    "2号梯检修信号",
        "car_door_lock":  "2号梯轿厢门锁信号",
        "floor_locks":    [f"2号梯{i}楼层门锁信号" for i in range(1, 11)],
        "door_open_limit":  "2号梯开门到位",
        "door_close_limit": "2号梯关门到位",
        "upper_leveling": "2号梯上平层信号",
        "lower_leveling": "2号梯下平层信号",
        "upper_limit_1":  "2号梯上端站第1限位",
        "upper_limit_2":  "2号梯上端站第2限位",
        "lower_limit_1":  "2号梯下端站第1限位",
        "lower_limit_2":  "2号梯下端站第2限位",
        "load_weight":    "2号梯当前载重量",
        "current_floor":  "2号梯当前楼层数",       # Word型(DB10) int16 — 替代原LED段码
    },
    ELEVATOR_3: {
        "car_buttons":    [f"3号梯轿内选层按钮{i}" for i in range(1, 11)],
        "door_open_btn":  "3号梯轿内开门按钮",
        "door_close_btn": "3号梯轿内关门按钮",
        "light_curtain":  "3号梯光幕信号",
        "maintenance":    "3号梯检修信号",
        "car_door_lock":  "3号梯轿厢门锁信号",
        "floor_locks":    [f"3号梯{i}楼层门锁信号" for i in range(1, 11)],
        "door_open_limit":  "3号梯开门到位",
        "door_close_limit": "3号梯关门到位",
        "upper_leveling": "3号梯上平层信号",
        "lower_leveling": "3号梯下平层信号",
        "upper_limit_1":  "3号梯上端站第1限位",
        "upper_limit_2":  "3号梯上端站第2限位",
        "lower_limit_1":  "3号梯下端站第1限位",
        "lower_limit_2":  "3号梯下端站第2限位",
        "load_weight":    "3号梯当前载重量",
        "current_floor":  "3号梯当前楼层数",       # Word型(DB10) int16 — 替代原LED段码
    },
}

# 系统级输入
SYSTEM_INPUT_SIGNALS = {
    "auto_run": "自动运行信号",
}

# ============================================================
# DB11 输出变量 - 按电梯组织
# ============================================================
ELEVATOR_OUTPUT_SIGNALS = {
    ELEVATOR_1: {
        "floor_indicators": [f"1号梯{i}层按钮指示灯" for i in range(1, 11)],
        "up_arrow":         "1号梯上行指示",
        "down_arrow":       "1号梯下行指示",
        "fault_indicator":  "1号梯故障指示",
        "light_indicator":  "1号梯照明指示",
        "fan_indicator":    "1号梯风扇指示",
        "full_load_ind":    "1号梯满载指示",
        "motor_start":      "1号梯电机启动信号",
        "up_contactor":     "1号梯上行接触器",
        "down_contactor":   "1号梯下行接触器",
        "high_speed_cont":  "1号梯高速接触器",
        "low_speed_cont":   "1号梯低速接触器",
        "door_open_relay":  "1号梯开门继电器",
        "door_close_relay": "1号梯关门继电器",
        "brake_level_1":    "1号梯1级减速制动",
        "brake_level_2":    "1号梯2级减速制动",
        "brake_level_3":    "1号梯3级减速制动",
    },
    ELEVATOR_2: {
        "floor_indicators": [f"2号梯{i}层按钮指示灯" for i in range(1, 11)],
        "up_arrow":         "2号梯上行指示",
        "down_arrow":       "2号梯下行指示",
        "fault_indicator":  "2号梯故障指示",
        "light_indicator":  "2号梯照明指示",
        "fan_indicator":    "2号梯风扇指示",
        "full_load_ind":    "2号梯满载指示",
        "motor_start":      "2号梯电机启动信号",
        "up_contactor":     "2号梯上行接触器",
        "down_contactor":   "2号梯下行接触器",
        "high_speed_cont":  "2号梯高速接触器",
        "low_speed_cont":   "2号梯低速接触器",
        "door_open_relay":  "2号梯开门继电器",
        "door_close_relay": "2号梯关门继电器",
        "brake_level_1":    "2号梯1级减速制动",
        "brake_level_2":    "2号梯2级减速制动",
        "brake_level_3":    "2号梯3级减速制动",
    },
    ELEVATOR_3: {
        "floor_indicators": [f"3号梯{i}层按钮指示灯" for i in range(1, 11)],
        "up_arrow":         "3号梯上行指示",
        "down_arrow":       "3号梯下行指示",
        "fault_indicator":  "3号梯故障指示",
        "light_indicator":  "3号梯照明指示",
        "fan_indicator":    "3号梯风扇指示",
        "full_load_ind":    "3号梯满载指示",
        "motor_start":      "3号梯电机启动信号",
        "up_contactor":     "3号梯上行接触器",
        "down_contactor":   "3号梯下行接触器",
        "high_speed_cont":  "3号梯高速接触器",
        "low_speed_cont":   "3号梯低速接触器",
        "door_open_relay":  "3号梯开门继电器",
        "door_close_relay": "3号梯关门继电器",
        "brake_level_1":    "3号梯1级减速制动",
        "brake_level_2":    "3号梯2级减速制动",
        "brake_level_3":    "3号梯3级减速制动",
    },
}

# 系统级输出
SYSTEM_OUTPUT_SIGNALS = {
    "ready": "准备就绪信号",
}

# ============================================================
# 电梯运行状态枚举
# ============================================================
class ElevatorState:
    """电梯运行状态"""
    IDLE = 0            # 空闲待命
    RUNNING_UP = 1      # 上行中
    RUNNING_DOWN = 2    # 下行中
    DOOR_OPENING = 3    # 开门中
    DOOR_OPEN = 4       # 开门保持
    DOOR_CLOSING = 5    # 关门中
    MAINTENANCE = 6     # 检修模式
    FAULT = 7           # 故障


class TrafficMode:
    """交通模式"""
    IDLE = 0            # 空闲
    UP_PEAK = 1         # 上行高峰
    DOWN_PEAK = 2       # 下行高峰
    INTERFLOOR = 3      # 层间交通
    BALANCED = 4        # 均衡交通
    LUNCH_PEAK = 5      # 午餐高峰（双向）


class DoorState:
    """门状态"""
    CLOSED = 0
    OPENING = 1
    OPEN = 2
    CLOSING = 3


# ============================================================
# 变量名 → 快速索引（用于特征工程快速查找）
# ============================================================
# 构建变量名到(寄存器地址, 位偏移)的映射 — Bool位变量
def _build_bit_index():
    """构建位变量名到地址的快速索引"""
    index = {}
    for reg_addr, bits in config.DB10_INPUT_MAP.items():
        for bit_pos, name in bits:
            index[name] = (reg_addr, bit_pos)
    for reg_addr, bits in config.DB11_OUTPUT_MAP.items():
        for bit_pos, name in bits:
            index[name] = (reg_addr, bit_pos)
    return index

# 构建变量名到寄存器地址的映射 — Word型变量（载重量、楼层数等）
def _build_word_index():
    """构建Word变量名到寄存器地址的快速索引"""
    index = {}
    for reg_addr, name in config.DB10_WORD_MAP.items():
        index[name] = reg_addr
    return index

VARIABLE_BIT_INDEX = _build_bit_index()
VARIABLE_WORD_INDEX = _build_word_index()
