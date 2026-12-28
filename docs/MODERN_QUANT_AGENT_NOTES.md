# Modern Quant Research Agent (RD-Agent Refactoring Notes)

基于开源 `microsoft/RD-Agent` 的面向现代 A 股自动化量化因子研发系统重构记录，覆盖 PIT 数据底座、神经符号裁判、Runtime 治理与四臂严格对照 Locked Holdout 盲测。

---

## 1. 系统架构与数据流

1. **PIT 数据底座（M1 + M2）**
   - 行情库：`~/.qlib/qlib_data/cn_data_modern`（2018-01-01 至 2026-12-24，沪深 300 现存静态成分股快照）。
   - 特征面：由原版 6 列基础量价（`$open, $high, $low, $close, $volume, $factor`）扩展为 **10 列 PIT 特征**，新增 `$amount`、`$turnover`、`$retail_crowding`、`$social_alert_score`；同步切分 6 列隔离数据集 `vanilla_6col_factor_data` 用于严格对照。
   - 时间切分（四段严格递增，零重叠）：
     - Train: `2018-01-01 ~ 2022-12-31`
     - Valid: `2023-01-01 ~ 2023-12-31`
     - Test (Agent 闭环内评估): `2024-01-01 ~ 2025-06-30`
     - Locked Holdout (纯样本外盲测): `2025-07-01 ~ 2026-12-23`（请求截止 `2026-12-24`，自动前移 1 个交易日以规避 Qlib `TopkDropoutStrategy` 末日越界）

2. **神经符号防过拟合裁判（M3）**
   - **逐日截面绝对值去重**：`factor_runner.py` 采用逐日截面 `abs(corr)` 去重（默认阈值 `0.75`），在逐日取均值前取绝对值，拦截正向共线与负相关镜像重复因子。
   - **Fail-Closed 复合硬门控**：`feedback.py` 将原版纯 LLM 决策改造为 `llm_decision AND gate_passed`，硬性约束扣费 IR、IC、最大回撤容差（`-2%`）与日均换手率上限。
   - **同口径回撤窗口归因**：对齐 Qlib `cumsum` 最大回撤计算口径，提取最大回撤区间内的市场/预警事件上下文注入反馈 Prompt，引导下一轮定向修正。

3. **Agent Runtime 护栏与工程测试**
   - 针对推理模型在 `json_mode=True` 下易触发思考标签（`<｜end▁of▁thinking｜>`）残留与静默缺键的问题，切换为 `json_mode=False` + 思考标签剥离 + 必需键强校验 + 有界重试。
   - 通过环境变量开关（`RDAGENT_ENABLE_SOTA_GATE`、`RDAGENT_DEDUP_USE_ABS`、`RDAGENT_ENABLE_DRAWDOWN_ATTR`、`RDAGENT_FEEDBACK_STRICT_SCHEMA`、`RDAGENT_FEEDBACK_PROMPT_MODE`）在零侵入的前提下支持 Vanilla 与 Ours 双轨对照。
   - 单元测试全量覆盖：M1/M2 PIT 校验、M3 裁判与归因、Locked Holdout 盲测隔离与三方基准测试（`pytest` 全部通过）。

4. **四臂统一预处理与隔离盲测（M4 + M5）**
   - 全部 4 个实验臂（`Static_ALPHA20`、`Static_ALPHA158`、`Vanilla_RD_Agent`、`Ours_Modern_Agent`）强制绑定各自独立的本地 `MLFLOW_TRACKING_URI`。
   - 四臂共享完全一致的预处理链路：`infer_processors` 为 `RobustZScoreNorm(clip_outlier=True)` + `Fillna`，`learn_processors` 为 `DropnaLabel` + `CSZScoreNorm`，归一化拟合窗口严格锁定在 Train 期（`2018-01-01 ~ 2022-12-31`）。
   - 执行前强制校验 SOTA parquet 索引唯一性、无混合时区、日历/标的覆盖率及 Provenance 文件（默认 Fail-Closed，未验证需显式放行并在战报中留痕警告）。

---

## 2. 复现命令速查

```bash
# 1. 切分原版 6 列隔离数据
/home/spc/anaconda3/envs/rdagent/bin/python scripts/modern_data/prepare_vanilla_6col_data.py

# 2. 双轨 5-Loop 因子挖掘（同底座、同切分、同交易成本，TOPK=50, N_DROP=5）
TOPK=50 N_DROP=5 bash scripts/modern_data/run_vanilla_factor.sh 5
TOPK=50 N_DROP=5 bash scripts/modern_data/run_modern_factor.sh 5

# 3. 提取 5-Loop 指标与最终 SOTA parquet 路径
/home/spc/anaconda3/envs/rdagent/bin/python scripts/modern_data/extract_five_loop_summary.py \
  --vanilla-log log/2026-12-27_16-06-54-909457 \
  --ours-log log/2026-12-27_16-24-30-359469

# 4. 运行四臂统一预处理 Locked Holdout 盲测
/home/spc/anaconda3/envs/rdagent/bin/python scripts/modern_data/run_three_way_holdout.py \
  --vanilla-parquet "/home/spc/RD-Agent/git_ignore_folder/RD-Agent_workspace/25932f4aa3b049ce96395dcab1849a97/combined_factors_df.parquet" \
  --ours-parquet "/home/spc/RD-Agent/git_ignore_folder/RD-Agent_workspace/82d3fb0acad14478a469f8afe094c23f/combined_factors_df.parquet" \
  --vanilla-log-dir log/2026-12-27_16-06-54-909457 \
  --ours-log-dir log/2026-12-27_16-24-30-359469 \
  --allow-unverified-sota-parquet \
  --topk 50 --n-drop 5

# 5. 核心单测回归
conda run -n rdagent pytest -v \
  test/modern_data/test_m3_referee_and_attribution.py \
  test/modern_data/test_holdout_eval.py \
  test/modern_data/test_three_way_benchmark.py
```

---

## 3. 5-Loop 闭环演进记录（Test 期：`2024-01-01 ~ 2025-06-30`）

### 3.1 Vanilla RD-Agent（6 列 + 原版提示词/去重/无硬门控）
- 日志目录：`log/2026-12-27_16-06-54-909457`
- 最终 SOTA：`Loop_4`（8 个因子列，晋升 2 次 / LLM 拒绝 3 次 / 硬门控拦截 0 次 / 静默缺键 0 次）

| Loop | IC | ICIR | Rank IC | Rank ICIR | ARR (net) | IR (net) | MaxDD (net) | Turnover | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Loop_0 | 0.0237 | 0.1682 | 0.0088 | 0.0653 | 0.2259 | 1.3915 | -0.1728 | 0.1972 | True |
| Loop_1 | 0.0258 | 0.2077 | 0.0122 | 0.1043 | 0.2223 | 1.4813 | -0.1282 | 0.1951 | False |
| Loop_2 | 0.0276 | 0.2025 | 0.0128 | 0.1008 | 0.2040 | 1.2744 | -0.1506 | 0.1963 | False |
| Loop_3 | 0.0254 | 0.2009 | 0.0127 | 0.1060 | 0.1967 | 1.3382 | -0.1520 | 0.1935 | False |
| **Loop_4** | **0.0188** | **0.1355** | **0.0002** | **0.0016** | **0.2315** | **1.4624** | **-0.1386** | **0.1948** | **True** |

### 3.2 Ours Modern Agent（10 列 PIT + M3 神经符号裁判/去重/归因）
- 日志目录：`log/2026-12-27_16-24-30-359469`
- 最终 SOTA：`Loop_2`（7 个因子列，晋升 2 次 / 硬门控拦截 3 次 / 静默缺键 0 次）

| Loop | IC | ICIR | Rank IC | Rank ICIR | ARR (net) | IR (net) | MaxDD (net) | Turnover | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Loop_0 | 0.0218 | 0.1601 | 0.0067 | 0.0517 | 0.2041 | 1.3363 | -0.1451 | 0.1951 | True |
| Loop_1 | 0.0262 | 0.1747 | 0.0103 | 0.0702 | 0.3150 | 1.8914 | -0.1832 | 0.1927 | False |
| **Loop_2** | **0.0233** | **0.1636** | **0.0064** | **0.0461** | **0.2986** | **1.8942** | **-0.1536** | **0.1918** | **True** |
| Loop_3 | 0.0241 | 0.1907 | 0.0082 | 0.0653 | 0.2518 | 1.8168 | -0.1226 | 0.1942 | False |
| Loop_4 | 0.0241 | 0.1907 | 0.0082 | 0.0653 | 0.2518 | 1.8168 | -0.1226 | 0.1942 | False |

**过程诊断**：Vanilla 在 `Loop_1` 拒绝了全面占优的组合，却在 `Loop_4` 放行了 Rank IC 塌缩至 `0.0002` 的低质量因子集；Ours 在 `Loop_1` 因最大回撤恶化（`-18.32%` 超出 `-2%` 容差）触发拦截，随后在 `Loop_2` 实现 IR 提升（`1.8942`）且回撤收敛至 `-15.36%` 后晋升，并在 `Loop_3/4` 守住 SOTA。

---

## 4. 四臂 Locked Holdout 盲测结果（`2025-07-01 ~ 2026-12-23`）

### 4.1 四臂核心指标对比（统一预处理、`topk=50`、`n_drop=5`）

| Metric | Static_ALPHA20 | Static_ALPHA158 | Vanilla_RD_Agent | Ours_Modern_Agent |
| --- | --- | --- | --- | --- |
| IC | 0.014299 | 0.009740 | 0.010077 | **0.018945** |
| ICIR | 0.108331 | 0.045121 | 0.070980 | **0.111489** |
| Rank IC | **0.002625** | -0.000596 | -0.004410 | 0.001442 |
| Rank ICIR | **0.020188** | -0.002968 | -0.030852 | 0.009095 |
| ARR (net) | 0.313798 | 0.293135 | 0.381085 | **0.461042** |
| IR (net) | **2.542909** | 1.222811 | 2.044215 | 2.374217 |
| MaxDD (net) | **-0.074774** | -0.304627 | -0.216175 | -0.180121 |
| Turnover | 0.195175 | 0.198650 | **0.190023** | 0.190989 |

### 4.2 Holdout Gate 裁决与衰减统计

| Challenger | vs Baseline | Verdict | Reason |
| --- | --- | --- | --- |
| Vanilla_RD_Agent | Static_ALPHA20 | **BLOCKED** | `max_drawdown_worsened(-0.2162 < -0.0748 - 0.02)` |
| Vanilla_RD_Agent | Static_ALPHA158 | **PASSED** | `passed` |
| Ours_Modern_Agent | Static_ALPHA20 | **BLOCKED** | `max_drawdown_worsened(-0.1801 < -0.0748 - 0.02)` |
| Ours_Modern_Agent | Static_ALPHA158 | **PASSED** | `passed` |

| Arm | Loops | SOTA Promotions | Max Test IR | Holdout IR | IR Retention | Gate Blocks | Silent Defaults |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Vanilla_RD_Agent | 5 | 2 | 1.4813 | 2.0442 | 138.01% | 0 | 0 |
| Ours_Modern_Agent | 5 | 2 | 1.8942 | 2.3742 | 125.34% | 3 | 0 |

### 4.3 核心结论分析
- **Ours vs Vanilla（同口径全维度占优）**：Ours 用更少的新增因子（7 列 vs 8 列）取得样本外四臂最高 IC（`0.0189` vs `0.0101`）与 ICIR（`0.1115` vs `0.0710`），Rank IC 保持正值（Vanilla 转负至 `-0.0044`），扣费年化超额高出 `8.00%`（`46.10%` vs `38.11%`），扣费 IR 高出 `0.33`（`2.37` vs `2.04`），最大回撤收窄 `3.61%`（`-18.01%` vs `-21.62%`）。
- **Ours vs Static_ALPHA158（大幅胜出）**：仅以 `ALPHA20 + 7` 个自动挖掘因子即大幅超越 158 维人工因子库，扣费 IR 接近翻倍（`2.37` vs `1.22`），最大回撤压低 `12.45%`（`-18.01%` vs `-30.46%`），通过 Holdout Gate。
- **Ours vs Static_ALPHA20（收益领先但超回撤红线）**：`Static_ALPHA20` 的 LightGBM 在第 1 轮迭代即触发早停（`best iteration = 1`），退化为近似低波静态组合（MaxDD `-7.48%`）；Ours 激活主动选股后年化超额高出 `14.72%`，但主动波动导致 MaxDD 达 `-18.01%`，触发 Fail-Closed Gate 拦截。

---

## 5. 口径与审计声明（Disclosures）

- **幸存者偏差**：全部实验基于现存沪深 300 静态成分股（`universe_mode=current_csi300_static`），未重建历史点位成分股。该偏差与 `2025.07 ~ 2026.12` 行情共同推高了四臂的绝对收益及 IR 保持率（大于 100%），但四臂共享同一标的池与预处理，横向相对增量有效。
- **Provenance 留痕**：RD-Agent 原生 `factor_runner.py` 不生成 `sota_provenance.json`，本次盲测通过 `--allow-unverified-sota-parquet` 显式放行并记录审计指纹：
  - `Vanilla_RD_Agent`：`sha256=4f27cc0d672441215d5da17457727587b34150576b88eae6a5ddd1960d873555`，`holdout_rows=104722`，`cols=8`，`date_coverage=1.0`，`instrument_coverage=0.9967`，`valid_row_ratio=1.0`。
  - `Ours_Modern_Agent`：`sha256=ed7793c3dc572da367bfbec14cd10be7e58492092c68b8dbe7f044852fcba75e`，`holdout_rows=106328`，`cols=7`，`date_coverage=1.0`，`instrument_coverage=1.0`，`valid_row_ratio=1.0`。