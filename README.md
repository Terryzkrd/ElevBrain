# 电梯群控智能分析系统 — EET PLC Modbus TCP 数据采集与智能分析

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-GPL%20v3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Modbus](https://img.shields.io/badge/Protocol-Modbus%20TCP-green.svg)](https://www.modbus.org/)
[![SIEMENS](https://img.shields.io/badge/SIEMENS-S7_1200-blue)]()
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-orange.svg)](https://scikit-learn.org/)
[![Version](https://img.shields.io/badge/Version-3.0-brightgreen.svg)]()

基于 Lingyu Meng 的 read Modbus Data From PLC（S7-1200）开发，面向 CIMC 西门子杯逻辑算法赛题，**3台电梯 × 10层综合大楼** 群控系统的数据采集与智能化分析平台。

---

## 特性

### 数据采集 (main.py)
- **Modbus TCP 通信** — 与 EET 平台 S7-1200/1500 PLC 稳定通信
- **完整变量覆盖** — 237 列 CSV：21 个 Word 变量 + 215 个 Bool 位信号
- **高精度采集** — 可配置采集间隔（≥100ms），批量读取优化
- **自动 CSV 记录** — 带时间戳的数据文件，UTF-8 BOM 编码

### 智能分析 (main_intelligent.py)
- **特征工程** — 位信号解析、状态机推断（楼层/方向/门状态/运行阶段）、载客估算、空载检测、★楼层功能区聚合
- **交通模式识别** — Random Forest 分类器（23维功能区特征）+ 规则引擎，识别6种模式 ★纯运行状态驱动，零时间依赖
- **能效分析与优化** — 实时功率估算、累计能耗、空载率、策略对比、休眠/分区/减梯建议 ★基于实时状态而非时钟
- **PLC 写回** — 25 个计算指标写回保持寄存器，供 WinCC 画面展示
- **策略触发** — 交通模式变化自动触发群控调度策略切换信号
- **特征分析** — RF 特征重要性 + Pearson 相关性 + 可选 PCA 降维

---

## 📁 项目结构

```
/
├── config.py                  # [核心] 完整PLC寄存器映射 + 智能分析参数
├── main.py                    # 数据采集脚本（读PLC → CSV）
├── main_intelligent.py        # 智能分析主程序（读PLC → 分析 → 写回PLC）
│
├── modbus_client.py           # Modbus TCP 客户端封装
├── data_converter.py          # 数据类型转换（int16/32, float32, 位提取）
├── data_logger_exe.py         # 独立EXE打包版本
│
├── intelligent/               # 智能化模块包
│   ├── io_variables.py        #   IO变量结构化定义（Bool位 + Word变量快速索引）
│   ├── feature_engineer.py    #   特征工程引擎（状态机 + 楼层功能区聚合 + 层间交互检测）
│   ├── traffic_analyzer.py    #   交通模式识别（ML + 功能区规则 + 策略触发）
│   ├── energy_analyzer.py     #   能效分析（功率模型 + 策略对比 + 状态驱动优化建议）
│   ├── ml_models.py           #   ML模型（23维RF分类器 + 特征分析 + PCA + 设计报告）
│   ├── plc_writer.py          #   分析结果写回PLC
│   └── realtime_analyzer.py   #   实时分析引擎（主控制器）
│
├── models/                    # 训练好的ML模型存储
├── reports/                   # JSON分析报告输出
├── requirements.txt           # Python依赖
└── README.md
```

---

## 🚀 快速开始

### 环境要求

- Python 3.10+
- pymodbus >= 3.0.0
- scikit-learn >= 1.0
- EETpro与博图平台（含 S7-1200/1500 PLC + Modbus TCP Server）

### 安装

```bash
cd readMBDataFromPLC-main
pip install -r requirements.txt
```

### 运行

```bash
# 1. 首次使用：训练ML模型（无需PLC连接，自动生成23维功能区特征模型）
python main_intelligent.py --train-only

# 2. 原始数据采集（用于测试连接状态，读PLC → CSV，237列完整变量）
python main.py

# 3. 智能分析（读PLC → 分析 → 写回PLC → WinCC展示）
python main_intelligent.py

# 4. 离线分析历史数据
python main_intelligent.py --csv data_log_20260606_182112.csv
```

---

## ⚙️ 配置说明 (config.py)

### PLC 连接
按自己实际情况设定，比如：

```python
PLC_IP = "192.168.0.10"    # PLC IP地址
PLC_PORT = 502              # Modbus端口
SAMPLE_INTERVAL_MS = 100    # 采集间隔（毫秒）
```

### EET 平台 Modbus 寄存器映射（实测）

```
寄存器    内容                        示例
─────────────────────────────────────────────────
0~7      DB10 输入 Bool 信号          外呼按钮、轿内按钮、门锁、平层、限位
8~10     DB10 输入 Word 变量          各梯载重量 (kg)
11~17    DB11 输出 Bool 信号          指示灯、接触器、继电器、制动
18~20    楼层 Word 变量               各梯当前楼层 (int16) 
21~45    智能分析结果写回             交通模式、能效评分、策略建议等
```

**位排列**：寄存器 bit 8~15 → DBX_N.0~.7（高字节），bit 0~7 → DBX_N+1.0~.7（低字节）

---

## 🏢 楼层功能区设计 (v3.0)

系统基于2026 年CIMC“西门子杯”中国智能制造挑战赛智能制造工程设计与应用类赛项：离散行业自动化方向（逻辑算法）初赛说明的10层综合大楼的实际功能划分，从外呼分布中提取楼层空间特征：

| 楼层 | 功能区 | 功能定位 | 客流特征 |
|------|--------|---------|---------|
| F1 | 🚪 大堂 | 主出入口 | **汇聚层**：所有人员进出必经 |
| F2 | 🏋️ 服务区 | 健身房/便利店 | 弹性短驻留、非固定时段 |
| F3-F4 | 🏢 小型企业 | A/B公司 | 弹性/固定上下班，访客多 |
| F5-F6 | 🏭 中型企业C | 低区+高区 | 固定上下班 + ★**层间交互**（同公司跨层） |
| F7-F8 | 🏭 中型企业D | 低区+高区 | 固定上下班 + ★**层间交互**（同公司跨层） |
| F9 | 🚀 孵化器 | 创业/共享办公 | 弹性极大、全天分散 |
| F10 | 🍽️ 餐厅 | 物业+员工餐厅 | 午间爆发、全天低频 |

### 特征向量设计（23维，零时间依赖）

```
功能区外呼密度(5维) → 大堂/服务/企业/孵化器/餐厅各区外呼占比
大堂方向性(2维)     → F1上行占比(到达) + F1下行占比(离开)
全局方向(3维)       → 上下行比例 + 平衡度
负载特征(3维)       → 载重率 + 乘客数 + 空载率
电梯状态(6维)       → 3梯 × (运行状态 + 载重率)
系统动力学(1维)     → 运行梯占比
层间交互(2维)       → F5↔F6 + F7↔F8 跨层活跃度
离散度(1维)         → 外呼楼层分布标准差
```

---

### 交通模式识别 (6种)

| 模式 | 代码 | 功能区特征签名 | 调度建议 |
|------|------|--------------|---------|
| 🟢 空闲 | 0 | 外呼≤1 且无电梯运行 | 仅1台运行，其余休眠 |
| 🔴 上行高峰 | 1 | F1大堂上行外呼>35% + 全局上行>50% | 全部运行，最短距离优先 |
| 🔵 下行高峰 | 2 | F1大堂下行外呼>35% + 全局下行>50% | 全部运行，最短距离优先 |
| 🟡 层间交通 | 3 | F5↔F6或F7↔F8跨层活跃 + 载重低 | 固定分区策略 |
| ⚪ 均衡交通 | 4 | 各功能区均匀分布 | 2台运行，动态调度 |
| 🟠 午餐高峰 | 5 | F10餐厅外呼>20% + 载重>25% | 全部运行，重点服务F10 |

### 能效优化建议（竞赛要点覆盖）

- ✅ 低流量时减少运行电梯数量（基于实时空闲状态+外呼数）
- ✅ 优化电梯休眠策略（空闲>5分钟 → 关照明/风扇）
- ✅ 调整分区方案减少空载运行（1号:1-3层, 2号:4-7层, 3号:8-10层）
- ✅ 4种策略理论能耗对比（当前/最短距离/固定分区/节能优先，含电梯间距因子修正）

---

## 许可

本项目采用 [GNU General Public License v3.0](https://www.gnu.org/licenses/gpl-3.0) 许可证分发。

```
MBTest - Modbus TCP Data Acquisition Tool
Copyright (C) 2026 Lenn Meng

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.
```
