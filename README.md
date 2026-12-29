# 搜索广告高意向流量识别与预算决策

基于 IJCAI-18 阿里妈妈搜索广告转化预测 Round 1 公开数据完成的数据分析与投放策略项目。项目从约 47.8 万条点击日志中构造用户、商品、店铺、品牌和城市的历史特征，用 LightGBM 对成交意向排序，并通过 SQL 指标、时间外验证、概率校准、预算情景模拟和 A/B 实验设计支持投放决策。

## 业务问题

搜索广告的成交样本较少，预算无法平均覆盖所有流量。本项目关注两个问题：

1. 能否用历史点击与成交行为识别更可能成交的流量？
2. 在相同触达预算下，优先给模型高分流量投放资源，是否比随机分配更有效？

## 方法与验证

- **数据清洗与特征**：使用 pandas 解析搜索词、商品和店铺属性，构造多粒度历史点击次数与平滑成交率特征。
- **排序模型**：LightGBM 输出成交意向分数，按十分位和 Top-K 区间评估分层效果。
- **时间外验证**：按 2018 年 9 月 22、23、24 日滚动验证，避免随机切分造成未来信息泄漏。
- **概率校准**：使用时间外预测拟合等渗回归，对比 LogLoss、Brier Score、PR-AUC 与排序指标，再决定最终使用何种分数。
- **业务模拟**：以校准成交率估算触达成本、增量毛利、净收益和 ROI，并做参数敏感性分析。
- **指标与实验**：用 SQLite 保存分析指标，用 SQL 复算核心结果；提供用户级随机分组方案、样本量估算、主次指标和护栏指标。

## 主要结果

24 日时间外验证集中，原始分数的 ROC-AUC 约为 **0.676**，PR-AUC 约为 **0.0422**。模型分数最高的 10% 流量，其实际成交率约为 **4.82%**，是整体成交率（约 1.69%）的 **2.85 倍**，覆盖当天约 **28.5%** 的成交。

等渗回归略微降低 LogLoss，但校准后 PR-AUC 下降约 8.5%。因此最终保留原始 LightGBM 分数用于排序，校准成交率用于预算情景估算。

在总预算 1,000 元、单次触达成本 0.20 元、单次成交毛利 50 元、相对增量 10%、触达 5,000 条流量的明确假设下：

| 策略 | 平均校准成交率 | 预期增量成交 | 预期净收益 | ROI |
|---|---:|---:|---:|---:|
| 随机定向 | 1.73% | 8.67 | -566.60 元 | -56.66% |
| 模型定向 | 4.79% | 23.95 | +197.60 元 | +19.76% |

**结果边界**：公开数据不含真实营销成本、利润和线上实验标签。以上收益是特定业务假设下的情景模拟，不能解释为实际因果增量或真实投放收益。模型主要价值在于离线排序和分层，真实增量需要随机 A/B 实验验证。

## 图表与报告

![高意向流量分层](outputs/business_project/high_intent_tiers.png)

![预算策略对比](outputs/business_project/budget_policy_comparison.png)

![分数十分位成交率](outputs/business_project/score_deciles.png)

报告文件：

- [业务分析报告](outputs/business_project/business_report.md)
- [A/B 实验方案](business_project/ab_test_plan.md)
- [SQL 指标报告](outputs/business_project/sql_report.md)

## 项目结构

    business_project/
    ├─ pipeline.py          # 清洗、特征、滚动验证、校准、预算模拟、SHAP 和测试集评分
    ├─ app.py               # Streamlit 交互看板
    ├─ action_plan.py       # 将评分转换为运营分层与建议动作
    ├─ sql_report.py        # 执行 SQLite 指标查询
    ├─ ab_test_sizing.py    # 两组比例检验的样本量估算
    ├─ metrics.sql          # 核心业务指标 SQL
    └─ ab_test_plan.md      # 上线前的 A/B 实验设计
    outputs/business_project/
    ├─ *.csv                # 验证指标、预算情景、敏感性分析与特征重要性
    ├─ *.png                # 图表快照
    ├─ ad_project.db        # 可查询的 SQLite 指标库
    └─ business_report.md   # 完整分析报告

## 本地运行

建议使用 Python 3.10+。先安装依赖：

    pip install -r requirements.txt

原始数据因体积较大未纳入仓库。将 IJCAI-18 阿里妈妈搜索广告转化预测 Round 1 的公开训练数据与 Test B 数据放到以下位置：

    data/round1_ijcai_18_train_20180301.txt
    data/round1_ijcai_18_test_b_20180418.txt

随后从仓库根目录运行：

    python business_project/pipeline.py
    python business_project/sql_report.py
    python business_project/ab_test_sizing.py
    streamlit run business_project/app.py

action_plan.py 还需要训练数据与 Test B 原始明细，用于把评分与运营属性合并；请先运行 pipeline.py。

## 说明

本项目仅用于数据分析与投放策略研究。公开数据的下载、使用和再分发应遵守赛事与数据来源方的条款。仓库未上传原始训练数据、虚拟环境、临时缓存及大体量中间文件。
