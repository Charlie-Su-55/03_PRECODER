# RZF 逐列归一化重新打分（twc_v1_k8_rzf_norm_v1）

## 1. 来源与动机

TWC 投稿 v7.5 第 3 页审阅意见：预编码器应按列归一化，而不是按整体 Frobenius 范数归一化。

现有实现（`utils/twc_v1_k8_downlink.py:design_rzf`）在每个 tone 上把整个 RZF 矩阵除以它的 Frobenius 范数，每 tone 总功率为 1，但 8 个用户之间的功率分配是正则化求逆的副产物：估计信道较弱的用户对应的列范数更大，于是悄悄拿到更多功率。教科书约定是每列单独归一化再乘 `1/sqrt(K)`，每 tone 总功率同样是 1，只有用户间的分配不同。

所以这是**打分约定**之争，不是功率预算之争。本实验用同一批重构结果、两种归一化各打一次分，给出配对差值。

## 2. 改了什么，没有改什么

- 不训练、不产生新权重、不加载新的 checkpoint 组合：encoder / CE / decoder / 配对规则全部与已发表结果相同。
- 复用 `design_rzf` 的求解结果，只做缩放。逐 tone 的公共系数在逐列归一化中会被约掉，因此 Frobenius 路径与论文里每一个数字逐比特相同。
- test 集不动。只用 validation 的 `final` 片段（`cfg.FINAL_FIRST=1024` 起 256 个 batch，每 batch 4 个完整 MU）。
- 反馈噪声、sounding 噪声、pilot 极性与 `twc_v1_k8_extended_eval_v1`、`twc_v1_k8_paired_ft_v1` 完全同种子，所以 `fdma_baseline`、`hybrid_final`、`hybrid_paired`、`ft_paired` 的 `sum_rate_bps_hz` 必须复现那两份报告。

## 3. 两种归一化

设某个 tone 上 RZF 解为 `W`（列 `w_k` 对应第 k 个用户）：

- `frobenius`（论文现用）：`W / ||W||_F`，每 tone 总功率 1，列功率不等。
- `column`（本次新增）：`w_k / (||w_k|| * sqrt(K))`，每 tone 总功率 1，每列功率恰为 `1/K`。

代码在 `twc_v1_k8_rzf_normalization.py`：`designs()` 一次求解返回两种归一化，`score()` 调用未改动的 `evaluate_sum_rate`，`power_split()` 给出 Frobenius 路径下每用户功率占比的最大/最小/极值比（逐列归一化下恒为 0.125 / 0.125 / 1）。

## 4. 变体与指标

变体（`evaluate_twc_v1_k8_rzf_norm.py`）：`fdma_baseline`、`hybrid_final`、`hybrid_paired`、`ft_paired`、`perfect_csi_rzf`。`--skip-ft` 可以在没有 fine-tune 终态的机器上去掉 `ft_paired`。

每个变体在两种归一化下都记录：和速率、最小用户速率、干扰功率、期望信号功率、速率 Jain 公平指数；以及配对差值 `sum_rate_colnorm_minus_fro`、`min_user_rate_colnorm_minus_fro`、`rate_jain_colnorm_minus_fro`。另外从同一个预编码器出发，补打 DL SNR 10/15/20/30 dB，以及 alpha ∈ {0.003, 0.01, 0.1, 0.3} 的诊断网格。

alpha 网格只是诊断：论文仍然固定 `alpha=0.03`（注意 `K/SNR_dl = 8·10^{-2.5} ≈ 0.025`，与现用值同量级）。本实验不据此选模型、不选 alpha、不挑 gamma 子集。

配对统计沿用 `twc_v1_k8_final_results`：先在同一个完整 MU 内对六个 gamma 取平均，再按 4 个 MU 一组算 batch 区间。

## 5. 自检

运行时对每个变体比较两条 Frobenius 代码路径（`final_runtime.sample_metrics` 的 `rate_objective` 与本模块的 `evaluate_sum_rate`）。两者在 float32 下本应逐比特相同（同一个 `design_rzf` 解、同样的算子次序），所以**期望值恰好是 0**：这是接线检查，不是数值精度检查。非 0 说明 alpha 或 DL SNR 填错、配对后用错了信道（`hybrid_paired`、`ft_paired` 会重排用户）、预编码器方向接反，或者 `design_rzf` 被改过。相对差超过 `1e-3` 直接报错中止；实际最大相对差写进 `provenance.json` 的 `frobenius_cross_check_max_relative_difference`。

云端 CPU 回归：

```bash
python3 -B -m unittest discover -s tests -p 'test_twc_v1_k8_rzf_norm*.py'
python3 -B -S tools/check_03_layout.py
```

21 个用例覆盖：列功率与总功率、逐 tone 公共系数不变性、单用户时两种归一化重合、Frobenius 张量与 `design_rzf` 逐比特相同、与 `rate_objective` 的数值一致、等增益正交信道下两种约定重合、Jain 指数端点、指标名唯一且全部进入 `tools/results_digest.py` 的 `PRIORITY`（否则 digest 会丢掉逐 gamma 的点）。

## 6. 服务器上怎么跑

新机，`conda activate precoder`，仓库根目录：

```bash
tools/start_twc_v1_k8_rzf_norm.sh --smoke     # 4 个 batch，前台，写到 smoke 子目录
tools/start_twc_v1_k8_rzf_norm.sh             # 全量 256 个 batch，tmux 会话 k8_rzf_norm
```

脚本会检查账号、conda、相关源文件是否 tracked 且无本地改动，并打印一行 `nvidia-smi`。全量报告落在 `runs/twc_v1_k8_rzf_norm_v1/reports/attempt_<id>/`，含 `samples.csv.gz`、`summary.csv`、`comparisons.csv`、`provenance.json`、`export_manifest.json`。

回传仍然只回传标量摘要（完整报告留在服务器）：

```bash
python3 -B tools/results_digest.py runs/twc_v1_k8_rzf_norm_v1/reports/attempt_<id> --push
```

（`<id>` 由上一步的 `REPORT` 行给出，需要手工替换，不要整段粘贴这一条。）

## 7. 现在还不能声称什么

本文件写成时，代码已实现并通过云端 CPU 回归，但**没有任何真实环境结果**：既没有 GPU 验收，也没有性能证据。终端回传的摘要在审计完整 CSV 之前一律标注"未审计"。无论结果对 Hybrid 有利与否，全部 gamma 点都要保留；与冻结 FDMA 的比较要写明训练预算不同（Hybrid 累计更新更多）。

## 8. 实测结果（2026-12-16，已审计）

新机 RTX 5090，全量 256 个 batch（1024 个完整 MU），耗时约 6 分钟。报告 `runs/twc_v1_k8_rzf_norm_v1/reports/attempt_eb6668ac1c47`，标量摘要在分支 `results-digest/twc_v1_k8_rzf_norm_v1/eb6668ac1c47`。

两项校验：`frobenius_cross_check_max_relative_difference = 0`；摘要自带的独立重算 1044 个条件全部匹配，`max_relative_mean_difference = 0`。另外把 Frobenius 那一路逐 γ 和已发布的 `twc_v1_k8_extended_eval_v1__5ee320e2360f`、`twc_v1_k8_paired_ft_v1__180e3d7891b1` 摘要对过，`sum_rate_bps_hz` 每个点差值都是 0，确认只换了归一化。

结论：γ ≥ 5 dB 时 Hybrid 仍显著优于 FDMA，幅度缩小。`ft_paired − fdma` 在 Frobenius 下为 −0.31/+0.64/+0.97/+1.03/+1.05/+1.05，逐列下为 −0.63/+0.47/+0.87/+0.96/+0.99/+0.98（γ = 0…25 dB）。固定分组 `hybrid_final` 在 γ = 5 dB 由打平（−0.02，区间跨 0）变为显著落后（−0.25，[−0.31, −0.19]）。等功率后所有方案绝对和速率涨 1.07–1.23（理想 CSI 涨 2.61），upper bound 差距由 1.77 扩到 3.29。最小用户速率绝对值全都下降，但 Hybrid 对 FDMA 的差距由 +0.07 扩到 +0.11，Jain 由"略低于 FDMA"变成"略高于 FDMA"。Frobenius 下每 tone 最强/最弱用户功率比约 3.8–4.0（理想 CSI 8.8）。α = 0.03 在五点网格上两种归一化都是最优。

这些数字写进了论文 v8 新增的 IV-F《Precoder Normalization》小节；正文主结果（test 集、Frobenius）未改动。
