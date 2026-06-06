"""
电梯群控智能分析系统 - 主程序入口

功能:
    1. 实时在线模式：连接PLC，边采集边分析，结果写回PLC
    2. 离线分析模式：读取已有CSV数据进行批量分析
    3. 定期打印运行状态和关键指标

用法:
    # 实时在线分析
    python main_intelligent.py

    # 离线分析历史数据
    python main_intelligent.py --csv data_log_20260603_002658.csv

    # 仅训练模型（无需PLC连接）
    python main_intelligent.py --train-only

Author: Intelligent Elevator Analysis System
Date: 2026-06-05
"""

import argparse
import csv
import signal
import sys
import time
from datetime import datetime

import config
from modbus_client import ModbusTCPClient
from intelligent.realtime_analyzer import RealtimeAnalyzer


# 全局引用（用于信号处理）
_analyzer = None
_logger = None


def run_online_mode(args):
    """
    实时在线分析模式

    流程:
    1. 连接PLC
    2. 启动分析引擎
    3. 循环：读取PLC → 分析 → 写回PLC
    4. Ctrl+C 停止
    """
    global _analyzer

    print("\n" + "█" * 60)
    print("█  电梯群控智能分析系统 - 实时在线模式")
    print("█" * 60)
    print(f"█  PLC地址: {config.PLC_IP}:{config.PLC_PORT}")
    print(f"█  采集间隔: {config.SAMPLE_INTERVAL_MS}ms")
    print(f"█  电梯数量: {config.NUM_ELEVATORS}")
    print(f"█  楼层数: {config.NUM_FLOORS}")
    print("█" * 60 + "\n")

    # 创建Modbus客户端
    client = ModbusTCPClient()

    # 连接PLC
    print(f"[连接] 正在连接 PLC {config.PLC_IP}:{config.PLC_PORT} ...")
    if not client.connect():
        print("[错误] 无法连接PLC！请检查:")
        print("  1. PLC IP地址和端口是否正确")
        print("  2. PLC是否运行中")
        print("  3. Modbus TCP Server是否已配置")
        print("\n提示：可使用 'python main_intelligent.py --csv <文件>' 进行离线分析")
        return 1

    print(f"[连接] PLC连接成功！")

    # 创建分析引擎
    _analyzer = RealtimeAnalyzer(modbus_client=client)
    _analyzer.start()

    # 注册信号处理
    signal.signal(signal.SIGINT, lambda sig, frame: graceful_shutdown())

    # 主循环
    interval_s = config.SAMPLE_INTERVAL_MS / 1000.0
    next_time = time.perf_counter()

    # 定期打印状态计数器
    status_interval = max(1, int(2000 / config.SAMPLE_INTERVAL_MS))  # 约每2秒打印
    read_fail_count = 0  # 连续读取失败计数

    try:
        while _analyzer.running:
            try:
                # 读取PLC并分析
                result = _analyzer.read_and_analyze()

                if result:
                    read_fail_count = 0
                    # 打印分析摘要
                    traffic = result["traffic_report"]
                    energy = result["energy_report"]

                    if _analyzer.analysis_count % status_interval == 0:
                        _analyzer.print_status()

                    # 打印告警
                    if energy.alerts and _analyzer.analysis_count % 10 == 0:
                        for alert in energy.alerts:
                            print(f"  {alert}")

                else:
                    # 读取失败
                    read_fail_count += 1
                    if read_fail_count == 1:
                        print(f"[警告] PLC读取失败，正在重试... (起始地址={config.HOLDING_REG_START}, 数量={config.HOLDING_REG_COUNT})")
                    elif read_fail_count % 50 == 0:
                        print(f"[警告] 已连续{read_fail_count}次读取失败，请检查PLC连接和配置")

            except Exception as e:
                print(f"[错误] 分析循环异常: {e}")
                import traceback
                traceback.print_exc()

            # 精确等待
            next_time += interval_s
            sleep_time = next_time - time.perf_counter()
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                next_time = time.perf_counter() + interval_s

    except KeyboardInterrupt:
        pass
    finally:
        graceful_shutdown()

    return 0


def run_offline_mode(csv_path: str):
    """
    离线分析模式

    读取已采集的CSV数据文件，批量执行智能分析
    """
    global _analyzer

    print("\n" + "█" * 60)
    print("█  电梯群控智能分析系统 - 离线分析模式")
    print("█" * 60)
    print(f"█  数据文件: {csv_path}")
    print("█" * 60 + "\n")

    _analyzer = RealtimeAnalyzer()
    _analyzer.start()

    results = _analyzer.analyze_csv(csv_path)

    if results:
        print(f"\n分析完成！共处理 {len(results)} 帧数据")
        _analyzer.print_status()
    else:
        print("[警告] 未能从CSV中解析出有效数据")
        print("请确认CSV格式与data_logger输出格式一致")

    _analyzer.stop()
    return 0


def run_train_only():
    """
    仅训练模型（无需PLC连接）

    基于模拟数据训练初始ML模型
    """
    print("\n" + "█" * 60)
    print("█  电梯群控智能分析系统 - 模型训练模式")
    print("█" * 60 + "\n")

    from intelligent.ml_models import TrafficModeClassifier, EnergyPredictor

    print("[1/2] 训练交通模式分类器...")
    classifier = TrafficModeClassifier()
    score = classifier.train_with_rules()
    print(f"      交通模式分类器训练完成, 准确率: {score:.2%}")

    print("[2/2] 初始化能耗预测模型...")
    predictor = EnergyPredictor()
    predictor.save_model()
    print("      能耗预测模型已初始化并保存")

    print(f"\n模型已保存至: {config.MODEL_SAVE_PATH}")
    print("现在可以运行实时在线分析模式了！")
    return 0


def graceful_shutdown():
    """优雅关闭"""
    global _analyzer
    print("\n\n正在停止分析引擎...")
    if _analyzer:
        _analyzer.stop()
    sys.exit(0)


def main():
    parser = argparse.ArgumentParser(
        description="电梯群控智能分析系统 - Intelligent Elevator Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main_intelligent.py                    # 实时在线分析（需PLC连接）
  python main_intelligent.py --csv data.csv     # 离线分析历史数据
  python main_intelligent.py --train-only       # 仅训练ML模型
  python main_intelligent.py --interval 200     # 设置采集间隔200ms
        """
    )
    parser.add_argument(
        "--csv", type=str, default=None,
        help="离线分析模式: 指定CSV数据文件路径"
    )
    parser.add_argument(
        "--train-only", action="store_true",
        help="仅训练ML模型，无需PLC连接"
    )
    parser.add_argument(
        "--interval", type=int, default=None,
        help="采集间隔（毫秒），覆盖config.py中的设置"
    )
    parser.add_argument(
        "--no-write", action="store_true",
        help="不将分析结果写回PLC（仅终端显示）"
    )

    args = parser.parse_args()

    # 覆盖配置
    if args.interval:
        config.SAMPLE_INTERVAL_MS = args.interval
        print(f"[配置] 采集间隔已设置为 {args.interval}ms")

    # 模式选择
    if args.train_only:
        return run_train_only()

    if args.csv:
        return run_offline_mode(args.csv)

    # 默认：实时在线模式
    return run_online_mode(args)


if __name__ == "__main__":
    sys.exit(main())
