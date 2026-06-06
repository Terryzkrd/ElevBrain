"""
PLC写回模块 - 将智能分析结果写回PLC寄存器

功能:
    1. 将分析指标编码为Modbus寄存器值
    2. 批量写入PLC保持寄存器
    3. 供WinCC/HMI画面读取展示

写回数据映射（参见 config.ANALYSIS_OUTPUT_MAP）:
    - 交通模式 (0-5)
    - 系统能效评分 (0-1000)
    - 平均候梯时间 (秒×10)
    - 各电梯状态、楼层、能耗指数等

Author: Intelligent Elevator Analysis System
Date: 2026-06-05
"""

import time
from typing import Optional

import config


class PLCWriter:
    """
    分析结果PLC写回器

    将智能分析结果通过Modbus TCP写回PLC的保持寄存器
    WinCC/HMI通过读取这些寄存器展示分析结果
    """

    def __init__(self, modbus_client=None):
        """
        Args:
            modbus_client: ModbusTCPClient 实例（共享连接）
        """
        self.client = modbus_client
        self.last_write_time = time.time()
        self.write_interval_s = 1.0  # 写入间隔（秒）
        self.write_enabled = True

        # 寄存器缓存（避免重复写入相同值）
        self._register_cache = {}

    def set_client(self, client):
        """设置/更新Modbus客户端"""
        self.client = client

    def write_analysis_results(self, traffic_report, energy_report,
                                 system_features) -> dict:
        """
        将分析结果写入PLC

        Args:
            traffic_report: TrafficReport 来自 TrafficAnalyzer
            energy_report: EnergyReport 来自 EnergyAnalyzer
            system_features: SystemFeatures 来自 FeatureEngineer

        Returns:
            dict: {register_address: (success, value)}
        """
        if not self.client:
            return {}

        results = {}

        # 准备写入值
        write_values = self._prepare_write_values(
            traffic_report, energy_report, system_features
        )

        # 批量写入（按寄存器地址分组，连续地址合并写入）
        self._batch_write(write_values, results)

        self.last_write_time = time.time()
        return results

    def _prepare_write_values(self, traffic_report, energy_report,
                               system_features) -> dict:
        """准备待写入的寄存器值（所有值钳位到 uint16 范围 0~65535）"""
        def _u16(v):
            """安全转换为 uint16"""
            return max(0, min(65535, int(v)))

        base = config.ANALYSIS_RESULT_BASE
        values = {}

        # 系统级指标 (base+0 ~ base+9)
        values[base + 0] = _u16(traffic_report.traffic_mode)
        values[base + 1] = _u16(energy_report.efficiency_score * 10)
        values[base + 2] = _u16(int(traffic_report.avg_wait_time_s * 10))
        values[base + 3] = _u16(system_features.pending_hall_calls)
        values[base + 4] = _u16(system_features.total_trips)
        values[base + 5] = _u16(int(energy_report.empty_run_ratio * 1000))
        values[base + 6] = _u16(system_features.total_floors_traveled)
        # 推荐策略编码: 0=当前,1=最短距离,2=固定分区,3=节能优先
        strategy_map = {"最短距离优先": 1, "固定分区策略": 2, "节能优先策略": 3}
        rec = energy_report.recommended_strategy
        strategy_code = 0
        for key, code in strategy_map.items():
            if key in rec:
                strategy_code = code
                break
        values[base + 7] = _u16(strategy_code)
        values[base + 8] = _u16(int(energy_report.total_energy_kwh * 10))

        # 各电梯计算指标（仅写回智能计算的指标，PLC直接读的不重复）
        # E1: base+9~12, E2: base+13~16, E3: base+17~20
        elevator_offsets = {1: 9, 2: 13, 3: 17}
        for eid, elev in system_features.elevators.items():
            offset = elevator_offsets.get(eid, 0)
            # 能耗指数
            idle_ratio = energy_report.elevator_idle_time.get(eid, 0)
            total_time = max(time.time() - energy_report.start_time, 1)
            eid_efficiency = int((1 - min(idle_ratio / total_time, 1.0)) * 1000)
            values[base + offset + 0] = _u16(eid_efficiency)
            values[base + offset + 1] = _u16(elev.trip_count)
            values[base + offset + 2] = _u16(elev.total_floors_traveled)
            values[base + offset + 3] = _u16(int(
                energy_report.elevator_empty_ratio.get(eid, 0) * 1000
            ))

        # 策略对比数据 (base+21 ~ base+24)
        comparison = energy_report.strategy_comparison
        for i, key in enumerate(["current", "nearest", "zone", "eco"]):
            if key in comparison:
                energy_est = comparison[key].get("energy_est_kwh", 0)
                values[base + 21 + i] = _u16(int(energy_est * 10))

        return values

    def _batch_write(self, write_values: dict, results: dict):
        """
        批量写入PLC寄存器

        策略: 将连续地址合并为一次多寄存器写入(FC 16)
        """
        if not write_values:
            return

        # 按地址排序
        sorted_addrs = sorted(write_values.keys())

        # 检测连续地址段并合并写入
        i = 0
        while i < len(sorted_addrs):
            start_addr = sorted_addrs[i]
            segment = [start_addr]

            # 收集连续地址
            j = i + 1
            while j < len(sorted_addrs) and sorted_addrs[j] == sorted_addrs[j - 1] + 1:
                segment.append(sorted_addrs[j])
                j += 1

            # 准备写入值
            reg_values = [write_values[addr] for addr in segment]

            # 检查是否需要更新（与缓存比较）
            need_update = False
            for addr in segment:
                new_val = write_values[addr]
                cached_val = self._register_cache.get(addr)
                if cached_val != new_val:
                    need_update = True
                    break

            if need_update:
                # 执行写入
                success = self.client.write_multiple_registers(
                    start_addr, reg_values
                )
                for addr in segment:
                    results[addr] = (success, write_values[addr])
                    if success:
                        self._register_cache[addr] = write_values[addr]
            else:
                for addr in segment:
                    results[addr] = (True, write_values[addr])  # 跳过（值未变）

            i = j

    def write_single_metric(self, register_offset: int, value: int) -> bool:
        """写入单个分析指标"""
        if not self.client:
            return False

        addr = config.ANALYSIS_RESULT_BASE + register_offset
        return self.client.write_single_register(addr, value)

    def get_last_written_values(self) -> dict:
        """获取最后一次写入的值"""
        return dict(self._register_cache)

    def reset_cache(self):
        """重置写缓存"""
        self._register_cache.clear()
