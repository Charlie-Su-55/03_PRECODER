# 理想 SIC 上界（twc_v1_k8_sic_bound_v1）

## 1. 来源与动机

教授的意见：在多址信道上，叠加＋SIC 本来就是最优的，所以交叉点不可能来自"叠加"这件事本身。论文 Remark 2 把交叉点归因于"不完美 UL CSI ＋ 线性分离"。本实验直接量化这个归因，不重训、不产生新权重。

已有的旁证（`twc_v1_k8_extended_eval_v1` 已发布摘要）：给 BS 真实 UL 信道后，配对 Hybrid 在**每一个** γ 上都赢 FDMA（+0.87 到 +0.99 bps/Hz，含 0 dB），而真实 UL 信道对 Hybrid 的增益（0 dB 时 +1.55）远大于对 FDMA 的增益（+0.29）。本实验补的是另一半：**线性分离**本身差理想 SIC 多少。

## 2. 做法

M=2 时，理想 SIC 等价于"接收端已知搭档发了什么符号，在解码前把它从共享块里减掉"。信道对发送栅格是线性的（`transmit` 就是 `(H·x).sum(1) + sqrt(N0)·ξ`），所以在同一次噪声抽样下，减去搭档贡献后的观测**精确**等于真实观测减去那一项。

- pilot 和 UL 信道估计都来自**真实的叠加观测**，所以只有分离这一步变了；
- 只减共享块上的符号，搭档的 pilot 和独占 RE 原样保留（它们本来就正交）；
- 配对后 pairs 落在 slot (0,1),(2,3),…，所以**两趟**就够：一趟让偶数 slot 干净，一趟让奇数 slot 干净，每个 UE 的重建取自它干净的那一趟。

两个变体的区别只在减法用哪个信道：

- `hybrid_paired_sic_est`：用 **CE 估计**的信道去减（接收端真实拥有的东西）。相当于"第一级判决全对、但信道仍有误差"的 SIC。
- `hybrid_paired_sic_true`：用**真实**信道去减（genie）。这是基于当前编码器的任何 SIC 接收机的上界。

两者都**不可达**，报告里必须写明：解码器是在"共享块上有两个人"的分布上训练的，喂给它一个干净的共享块属于分布外；而真实 SIC 的第一级一定有判决误差。

## 3. 变体与指标

`fdma_baseline`、`hybrid_paired`、`hybrid_paired_sic_est`、`hybrid_paired_sic_true`、`hybrid_paired_genie_ul`、`perfect_csi_rzf`。指标沿用 `evaluate_twc_v1_k8_final.METRICS`，配对统计沿用 `twc_v1_k8_final_results`（先在同一个完整 MU 内对六个 γ 平均，再按 4 个 MU 一组算区间）。

噪声、sounding 噪声、pilot 极性与 `twc_v1_k8_extended_eval_v1` 同种子，所以 `fdma_baseline`、`hybrid_paired`、`hybrid_paired_genie_ul` 必须复现那份报告——这是本实验的自检。test 集不动，只用 validation 的 `final` 片段。

## 4. 云端 CPU 回归

```bash
python3 -B -m unittest discover -s tests -p 'test_twc_v1_k8_sic_bound*.py'
python3 -B -S tools/check_03_layout.py
```

11 个用例覆盖：掩码只抹掉另一半 slot 的共享块、pilot 与独占 RE 永不被抹、两趟恰好覆盖每个 UE 一次、非成对 layout 被拒、`transmit` 对栅格线性（在真实 simulator 上验证减法恒等式）、用估计信道减会留下残差、按奇偶拼接取对了行、report 元数据声明了这是上界。

## 5. 服务器上怎么跑

新机，`conda activate precoder`，仓库根目录：

```bash
tools/start_twc_v1_k8_sic_bound.sh --smoke     # 4 个 batch，前台，写到 smoke 子目录
tools/start_twc_v1_k8_sic_bound.sh             # 全量 256 个 batch，tmux 会话 k8_sic_bound
```

报告在 `runs/twc_v1_k8_sic_bound_v1/reports/attempt_<id>/`，回传照旧只推标量摘要：

```bash
python3 -B tools/results_digest.py "$(ls -dt runs/twc_v1_k8_sic_bound_v1/reports/attempt_* | head -1)" --push
```

## 6. 结果怎么进论文

用户的要求是：不画新图，跑完之后写成文字，或者加进合适的表。预期落点是 Sec. III 的 Remark 2 附近或 Sec. IV-D（UL 估计误差那一节）加一两句：线性分离相对理想 SIC 差多少、其中有多少是信道误差造成的（`sic_true` 与 `sic_est` 之差）。写的时候必须标明这是**上界**且解码器处于分布外。

本文件写成时没有任何真实环境结果：代码已实现、云端 CPU 回归通过，GPU 验收和性能证据都还没有。
