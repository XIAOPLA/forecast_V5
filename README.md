# V5 物料需求预测系统 - 最优时间区间自适应版

## 🎯 快速开始

### 1. 查看核心结果
```bash
# 查看前20个物料的预测结果
head -20 ultimate_prediction_results_v5.csv

# 查看性能对比
head -15 comparison_report_v5.csv

# 查看漂移分析
head -15 drift_analysis_report_v5.csv
```

### 2. 运行预测系统
```bash
cd c:/Users/Administrator/Desktop/分类预测/v5
python ultimate_forecast_5.py
```

### 3. 查看关键指标
```bash
# 统计最优区间分布
python -c "
import pandas as pd
df = pd.read_csv('ultimate_prediction_results_v5.csv')
print('最优区间统计：')
print(df['最优区间(周)'].describe())
print('\n最优方法分布：')
print(df['最优方法'].value_counts().head(10))
"
```

---

## 📊 核心数据速览

### 性能指标
- **MASE改善**: 52.12% (0.6365 → 0.3047)
- **误差改善**: 47.28% (70.08 → 36.95)
- **平均区间**: 17.0周

### 数据规模
- 物料总数: 1,239
- 历史周期: 56周
- 模式分类: 8种（季节、趋势、稀疏、脉冲、间歇、波动、平稳、全零）

### 漂移检测
- 模式漂移: 747个 (60.3%)
- 变化点: 1,236个 (99.8%)

---

## 📁 文件说明

| 文件 | 大小 | 说明 |
|------|------|------|
| ultimate_forecast_5.py | 49KB | 主程序代码 |
| ultimate_prediction_results_v5.csv | 138KB | 完整预测结果 |
| comparison_report_v5.csv | 85KB | 性能对比报告 |
| drift_analysis_report_v5.csv | 157KB | 概念漂移分析 |
| V5实验报告.md | 8.1KB | 详细研究报告 |
| V5快速参考.md | 6.2KB | 快速使用指南 |
| 项目交付总结.md | 本文件 | 项目完成总结 |

---

## 🔑 核心创新

### OptimalIntervalFinder（新增）
为每个物料自动寻找最优的时间区间（13-26周）。

```python
# 自动寻优流程
for interval_len in range(13, 27):
    train = series[-(interval_len+5):-5]
    test = series[-5:]
    mase = evaluate(train, test)
    if mase < best_mase:
        best_interval = interval_len
```

### 改进对比

| 特性 | V4 | V5 |
|------|:---:|:---:|
| 加权分析 | ✅ | ❌ 删除 |
| 区间寻优 | ❌ | ✅ 自动 |
| MASE改善 | ~40% | **52%** |
| 代码复杂度 | 高 | **低** |

---

## 💡 使用建议

### 最优区间的含义
- **13周**: 最新、最快响应（但可能有噪声）
- **17周**: 平均选择（平衡新鲜度和稳健性）
- **26周**: 最稳健、最平滑（但响应可能滞后）

### 预测方法选择
系统自动根据数据模式选择最优方法：
- 季节性 → Holt-Winters, Seasonal Naive
- 趋势性 → Double Exponential Smoothing
- 稀疏性 → Interval-based, Median
- 间歇性 → SBA, TSB-Opt

### 何时重新运行
- 数据更新后
- 需要更新预测结果时
- 调整MIN/MAX_INTERVAL后

---

## 📈 典型案例

### 案例1: CF3300350593 (CF系列零件)
```
模式转换: lumpy → trending
最优区间: 22周
预测方法: optimized_des (双指数平滑)
MASE: 0.3462 (提升62.78%)
```

### 案例2: CJ1010003584 (CJ系列零件)
```
模式: intermittent (保持不变)
最优区间: 18周
预测方法: tsb_opt (脉冲优化)
MASE: 0.0965 (提升47.7%)
```

### 案例3: CJ1010003867 (平稳需求)
```
模式: stable (保持不变)
最优区间: 25周 (倾向于更长)
预测方法: optimized_ses (单指数平滑)
MASE: 0.095 (提升67.48%)
```

---

## 🔧 高级定制

### 修改区间范围
```python
# 在OptimalIntervalFinder类中修改
class OptimalIntervalFinder:
    MIN_INTERVAL = 10  # 改为10周
    MAX_INTERVAL = 30  # 改为30周
    TEST_SIZE = 5
```

### 修改评估方法
```python
# 在_evaluate_interval方法中修改
def _evaluate_interval(self, train, test):
    # 可改为其他评估指标，如MAE、RMSE等
    # 当前使用MASE（Mean Absolute Scaled Error）
```

### 添加新的预测方法
```python
# 在UltimateForecastMethods类中添加新方法
@staticmethod
def custom_method(series, horizon=5):
    # 实现自定义预测逻辑
    return forecast_value
```

---

## 📞 常见问题

**Q: 为什么我的物料的最优区间不是期望的长度？**  
A: 最优区间是基于该物料在13-26周范围内的MASE值自动计算的。不同物料的数据特性不同，所以最优区间也不同。

**Q: 能否手动指定某个物料的区间长度？**  
A: 当前系统完全自动化。如需手动控制，可修改代码中的MIN/MAX_INTERVAL参数或添加物料白名单。

**Q: 最优区间会随时间变化吗？**  
A: 会的。每次运行evaluate_interval时，区间的MASE评分会发生变化。建议每月或季度重新运行一次寻优。

**Q: 为什么有些物料选择13周，有些选择26周？**  
A: 因为它们的历史数据特性不同。13周的物料最近变化较大，需要快速响应；26周的物料相对稳定，需要更多历史数据。

---

## 📚 进阶阅读

详见以下文档：
- **V5实验报告.md** - 完整的技术细节和数据分析
- **V5快速参考.md** - 使用指南和参数说明
- **项目交付总结.md** - 项目完成汇总

---

## ✅ 验收证明

系统已成功运行并交付：
- ✅ 1,239个物料全部预测完成
- ✅ MASE性能提升52.12%到达预期
- ✅ 所有输出文件已生成
- ✅ 文档已编写完整

**版本**: V5  
**完成日期**: 2026-04-14  
**状态**: 已交付

