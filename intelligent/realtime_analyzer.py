"""
实时分析引擎 - 智能化模块主控制器

功能:
    1. 协调各子模块：特征工程 → 交通分析 → 能效分析 → PLC写回
    2. 管理数据采集循环
    3. 提供统一的分析API
    4. 生成分析报告

运行模式:
    - 实时在线模式：边采集边分析，结果写回PLC
    - 离线分析模式：读取历史CSV数据进行批量分析

Author: Intelligent Elevator Analysis System
Date: 2026-06-05
"""

import csv
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import config
from intelligent.feature_engineer import FeatureEngineer, SystemFeatures
from intelligent.traffic_analyzer import TrafficAnalyzer, TrafficReport
from intelligent.energy_analyzer import EnergyAnalyzer, EnergyReport
from intelligent.plc_writer import PLCWriter
from intelligent.io_variables import TrafficMode


class RealtimeAnalyzer:
    """
    实时分析引擎

    核心流程:
    1. 从PLC读取原始寄存器数据
    2. 特征工程提取结构化特征
    3. 交通模式识别分析
    4. 能效分析
    5. 结果写回PLC
    6. 记录分析日志
    """

    def __init__(self, modbus_client=None):
        """
        Args:
            modbus_client: ModbusTCPClient 实例
        """
        # 子模块
        self.feature_engineer = FeatureEngineer()
        self.traffic_analyzer = TrafficAnalyzer()
        self.energy_analyzer = EnergyAnalyzer()
        self.plc_writer = PLCWriter(modbus_client)

        # Modbus客户端引用
        self.modbus_client = modbus_client

        # 分析状态
        self.running = False
        self.analysis_count = 0
        self.start_time = None
        self.last_report_time = time.time()

        # 报告历史
        self.traffic_history = []
        self.energy_history = []

        # CSV日志
        self.analysis_csv = None
        self.analysis_writer = None

    def set_modbus_client(self, client):
        """设置Modbus客户端"""
        self.modbus_client = client
        self.plc_writer.set_client(client)

    def start(self):
        """启动分析引擎"""
        self.running = True
        self.start_time = time.time()
        self._init_analysis_log()
        print("=" * 60)
        print("  电梯群控智能分析引擎 启动")
        print("  - 特征工程: 就绪")
        print("  - 交通模式识别: 就绪")
        print("  - 能效分析: 就绪")
        print("  - PLC写回: 就绪" if self.modbus_client else "  - PLC写回: 待连接")
        print("=" * 60)

    def stop(self):
        """停止分析引擎"""
        self.running = False
        if self.analysis_csv:
            self.analysis_csv.close()
        self._save_final_report()
        print("\n智能分析引擎已停止")

    def analyze_frame(self, register_data: dict, timestamp: str = None) -> dict:
        """
        分析单帧数据（核心方法）

        Args:
            register_data: {reg_address: uint16_value}
            timestamp: 时间戳字符串

        Returns:
            dict: 包含完整分析结果
        """
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

        # Step 1: 特征工程
        system_features = self.feature_engineer.extract_features(
            register_data, timestamp
        )

        # Step 2: 交通模式识别
        traffic_report = self.traffic_analyzer.analyze(system_features)

        # Step 3: 能效分析
        energy_report = self.energy_analyzer.analyze(system_features)

        # Step 4: 结果写回PLC
        write_results = {}
        if self.modbus_client:
            write_results = self.plc_writer.write_analysis_results(
                traffic_report, energy_report, system_features
            )
            # 写回策略触发信号（供PLC侧群控逻辑切换策略）[竞赛新增]
            trigger = self.traffic_analyzer.get_strategy_trigger()
            if trigger.get("mode_changed"):
                trigger_reg = config.ANALYSIS_RESULT_BASE + 7  # 推荐调度策略寄存器
                self.plc_writer.write_single_metric(7, trigger["strategy_code"])

        # Step 5: 日志记录
        self._log_analysis(timestamp, traffic_report, energy_report, system_features)

        # 记录历史
        self.traffic_history.append(traffic_report)
        self.energy_history.append(energy_report)
        self.analysis_count += 1

        # 构建返回结果
        return {
            "timestamp": timestamp,
            "system_features": system_features,
            "traffic_report": traffic_report,
            "energy_report": energy_report,
            "write_results": write_results,
        }

    def read_and_analyze(self) -> Optional[dict]:
        """
        读取PLC数据并分析（一次完整循环）

        寄存器0-20: DB10输入Bool(0-7) + Word载重(8-10) + DB11输出Bool(11-17) + 楼层Word(18-20)
        一次性批量读取所有21个寄存器

        Returns:
            dict: 分析结果，读取失败返回None
        """
        if not self.modbus_client:
            return None

        # 批量读取所有寄存器 (0~20, 共21个)
        all_registers = self.modbus_client.read_holding_registers(
            config.HOLDING_REG_START, config.HOLDING_REG_COUNT
        )

        if not all_registers:
            if self.analysis_count == 0:
                print("[警告] PLC寄存器读取失败！请检查:")
                print(f"       起始地址={config.HOLDING_REG_START}, 数量={config.HOLDING_REG_COUNT}")
                print(f"       确认PLC中MB_SERVER已配置足够的保持寄存器")
            return None

        # 实际读取的寄存器数量可能少于请求
        actual_count = len(all_registers)
        register_data = {}
        for i, val in enumerate(all_registers):
            register_data[config.HOLDING_REG_START + i] = val

        return self.analyze_frame(register_data)

    def analyze_csv(self, csv_path: str) -> list:
        """
        离线分析CSV文件

        Args:
            csv_path: CSV文件路径

        Returns:
            list: 分析结果列表
        """
        results = []
        print(f"离线分析: {csv_path}")

        # 尝试打开CSV（兼容原data_logger格式）
        with open(csv_path, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            for row in reader:
                timestamp = row.get("时间戳", "")
                # 从CSV列名解析寄存器值（需要列名格式: "描述(AddrN)"）
                register_data = {}
                for col_name, val_str in row.items():
                    if "(Addr" in col_name:
                        try:
                            addr_str = col_name.split("(Addr")[1].rstrip(")")
                            addr = int(addr_str)
                            val = int(val_str) if val_str else 0
                            register_data[addr] = val
                        except (ValueError, IndexError):
                            pass

                if register_data:
                    result = self.analyze_frame(register_data, timestamp)
                    results.append(result)

        print(f"离线分析完成: {len(results)} 帧数据")
        return results

    def get_summary(self) -> dict:
        """获取运行摘要"""
        if not self.traffic_history:
            return {"status": "等待首次分析完成..."}

        latest_traffic = self.traffic_history[-1]
        latest_energy = self.energy_history[-1] if self.energy_history else None

        # 统计各交通模式占比
        mode_counts = {}
        for r in self.traffic_history:
            mode = r.traffic_mode
            mode_counts[mode] = mode_counts.get(mode, 0) + 1

        total = len(self.traffic_history)
        mode_distribution = {
            self.traffic_analyzer.MODE_NAMES.get(m, f"Mode{m}"):
                f"{c / total * 100:.1f}%"
            for m, c in sorted(mode_counts.items())
        }

        return {
            "status": "运行中" if self.running else "已停止",
            "analysis_count": self.analysis_count,
            "runtime_s": round(time.time() - self.start_time, 1) if self.start_time else 0,
            "current_traffic_mode": latest_traffic.traffic_mode_name,
            "mode_confidence": f"{latest_traffic.mode_confidence:.1%}",
            "efficiency_score": f"{latest_energy.efficiency_score}/100",
            "total_energy_kwh": latest_energy.total_energy_kwh,
            "avg_wait_time_s": latest_traffic.avg_wait_time_s,
            "mode_distribution": mode_distribution,
            "alerts": latest_energy.alerts,
            "optimization_tips": latest_energy.optimization_tips,
        }

    def print_status(self):
        """打印当前状态"""
        summary = self.get_summary()
        if summary.get("status") == "等待首次分析完成...":
            print(f"\n  [{self.analysis_count}] 等待首次分析结果...")
            return

        print("\n" + "=" * 50)
        print("  智能分析引擎 - 实时状态")
        print("=" * 50)
        print(f"  分析次数: {summary['analysis_count']}")
        print(f"  运行时长: {summary['runtime_s']}s")
        print(f"  交通模式: {summary.get('current_traffic_mode', 'N/A')} "
              f"(置信度: {summary.get('mode_confidence', 'N/A')})")
        print(f"  能效评分: {summary.get('efficiency_score', 'N/A')}")
        print(f"  累计能耗: {summary.get('total_energy_kwh', 'N/A')} kWh")
        print(f"  平均候梯: {summary.get('avg_wait_time_s', 'N/A')}s")
        if summary.get("alerts"):
            print(f"  告警: {'; '.join(summary['alerts'])}")
        print("-" * 50)
        print(f"  模式分布: {summary.get('mode_distribution', 'N/A')}")
        print("=" * 50)

    def _init_analysis_log(self):
        """初始化分析日志CSV"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = f"analysis_log_{timestamp}.csv"
        self.analysis_csv = open(log_path, 'w', newline='', encoding='utf-8-sig')
        self.analysis_writer = csv.writer(self.analysis_csv)

        headers = [
            "时间戳", "交通模式", "模式置信度", "能效评分",
            "实时功率W", "累计能耗kWh", "外呼等待数",
            "空载率", "总运行楼层", "总启停次数",  # [竞赛新增]
            "1号梯楼层", "1号梯状态", "1号梯载重kg", "1号梯空载率",
            "2号梯楼层", "2号梯状态", "2号梯载重kg", "2号梯空载率",
            "3号梯楼层", "3号梯状态", "3号梯载重kg", "3号梯空载率",
            "推荐策略", "告警", "优化建议"
        ]
        self.analysis_writer.writerow(headers)
        self.analysis_csv.flush()

    def _log_analysis(self, timestamp: str, traffic: TrafficReport,
                      energy: EnergyReport, sf):
        """记录分析结果到CSV"""
        if not self.analysis_writer:
            return

        # 直接从传入的 system_features 获取电梯数据
        e1 = sf.elevators.get(1) if sf else None
        e2 = sf.elevators.get(2) if sf else None
        e3 = sf.elevators.get(3) if sf else None

        row = [
            timestamp,
            traffic.traffic_mode_name,
            f"{traffic.mode_confidence:.2f}",
            energy.efficiency_score,
            energy.total_power_w,
            f"{energy.total_energy_kwh:.4f}",
            traffic.total_hall_calls,
            f"{energy.empty_run_ratio:.3f}",
            sf.total_floors_traveled if sf else 0,
            sf.total_start_stops if sf else 0,
            e1.current_floor if e1 else "",
            e1.run_state if e1 else "",
            e1.load_weight if e1 else "",
            f"{e1.empty_run_floors / max(e1.total_floors_traveled, 1):.3f}" if e1 else "",  # [竞赛新增]
            e2.current_floor if e2 else "",
            e2.run_state if e2 else "",
            e2.load_weight if e2 else "",
            f"{e2.empty_run_floors / max(e2.total_floors_traveled, 1):.3f}" if e2 else "",  # [竞赛新增]
            e3.current_floor if e3 else "",
            e3.run_state if e3 else "",
            e3.load_weight if e3 else "",
            f"{e3.empty_run_floors / max(e3.total_floors_traveled, 1):.3f}" if e3 else "",  # [竞赛新增]
            energy.recommended_strategy,                    # [竞赛新增]
            " | ".join(energy.alerts) if energy.alerts else "",
            " | ".join(energy.optimization_tips) if energy.optimization_tips else "",
        ]
        self.analysis_writer.writerow(row)
        # 每10次flush一次
        if self.analysis_count % 10 == 0:
            self.analysis_csv.flush()

    def _save_final_report(self):
        """保存最终分析报告"""
        if not self.traffic_history:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = Path("reports") / f"final_report_{timestamp}.json"

        summary = self.get_summary()
        report_path.parent.mkdir(parents=True, exist_ok=True)

        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print(f"\n最终报告已保存: {report_path}")
