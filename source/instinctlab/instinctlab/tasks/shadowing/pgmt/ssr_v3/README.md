# PGMT SSR v3：普通走跑数据集 + 惩罚形式 SSR

Gym ID：`Instinct-PGMT-SSRv3-WalkRunPlain-G1-Newton-v0`。复用 `ssr_walkrun` 的在线 predictor、标签和门槛，
只替换奖励几何与形式（来自 Roban `ssr_online_v016` v3，在该任务上楼梯踩实率 0.63→0.87）。
`ssr_walkrun/runner.py` 仅加了 `expected_motions` 类属性（默认仍检查 16 段 LAFAN walk/run）。

## 与 ssr_walkrun 的差别

| 项 | ssr_walkrun | ssr_v3 |
|---|---|---|
| 奖励 | `w·dt·score`（正数，存活加分） | `w·dt·(score-1)`（≤0，踩实/坡面为 0），w=2.0 |
| 支撑图 | 5cm 策略/WM 高度图，最近邻 | 同一地形另烘 2.5cm 图（WM/观测仍用 5cm） |
| 摆腿 Gaussian | σ=std∈[1,5]cm，半径 3 格 | σ=sqrt(std²+2cm²)，半径 6 格（15cm） |
| 支撑脚 | 硬阈值或 soft_height（脚底点对地高度） | 与摆腿同一套"脚掌下格子是否低于最高格"的纯地形判据，按实际脚 yaw |
| 落脚诊断 | 无 | `Foothold/{flat,slope,stairs,boxes,rough}_{support,safe75,touchdowns}` |

支撑脚不用"脚底点离地高度"：preflight 中 soft_height 在平地上的支撑率只有 0.52（脚跟着地、
脚尖抬起被当作缺失），会把正常步态当作踩空罚。v3 只看地形本身在脚掌范围内是否有台阶边。

## 数据

`prepare_dataset.py` 把 `/home/thl/Documents/g1-mimic-npz-seed/subsets/walk_run_plain`（12584 段，22.86h，
walk/jog/run，无风格化动作）转成 PGMT named 格式并生成接触标签：
- 关节/身体名取自 LAFAN `run1_subject2.named.npz`，先验证它与种子数据中同名文件所有数组逐元素相等。
- 接触标签用 `mdp/contact_labels.make_labels` + `pgmt_g1/urdf/g1/main.urdf`，先在 LAFAN 上复现原标签（一致率 1.0）。
- 八卡机：`/home/xiechunyang/Datasets/g1_walk_run_plain/{source,prepared}`，prepared 内 `named/ contacts/ manifest.json`。

课程：使用本地主仓 `mdp/terrain_commands.py` 的修改，`time_out` 或 `motion_end` 都算完成
（`max_level_resample_motion_end_v2`），其余条件不变。

## 参考行进方向的进度奖励

`ssr_v3.train` 的 `--progress-reward stairs` 复用 T3_27 的楼梯奖励（v013），
`--progress-reward all` 将同一个公式用于全部地形（v014 起）。默认 `off`。
真实步和想象步共用过去 0.32 秒的根部 XY 净位移，reset 时用新出生位置填满前史。
参考速度至少 0.20 m/s 时，沿参考方向的实际速度从 0.05 m/s 到参考速度的一半，
正奖励倍率从 0 线性升到 1。另加有符号进度项，系数为 0.5，按控制步长计入，倒退扣分。
例如参考走 0.5 m/s，实际沿该方向走 0.15 m/s 时拿到一半正奖励。SSR 落脚惩罚独立结算。

`--require-center-exit` 启用 v015 起的升级条件，适用于平地在内的所有地形。
机器人须在同一 episode 内先进入或出生在中心 1 m × 1 m 的方框内，再走到框外，
并正常完成参考动作或超时，且没有失败或越地块。v017/v018 的这两项设置为
`--progress-reward all --require-center-exit`。此方框仅供课程和离开平台指标使用。

## 执行优化（不改奖励/学习语义）

- 支撑判定预计算为 uint8 表 `[foot, 16 yaw bins, y, x]`（约 2.6GB 显存），每个候选格查一次表；
  yaw 在 bin 间线性插值。bin 上与逐采样点版本逐元素一致，随机 yaw 平均差 0.002。
- 摆腿 stencil 9×9（±10cm，σ≤3.8cm 时与 13×13 几乎相同），支撑脚 7×7。
- `ssr_imagination_batch_size=32768`（原 4096）。
- `SSRPolicyLearnerV3`：critic 更新始终 CUDA Graph；actor 更新按 `ssr_actor_cuda_graph`（默认开），
  权重 0 时总是开。`ssr_walkrun` 的 `SSRPolicyLearner` 把两者都关了，没有留下失败记录；
  `parity.py` 在同一输入/权重/RNG 下比较 eager 与 CUDA Graph 的 actor 更新（loss 相对误差 <1e-4，
  参数变化相对 L2 <0.002），通过才开启。
- 实测（不含上述优化）：基准 `1116_1414__R8-PGMT-G1Vision-v001C` 1.20 s/it；关闭 CUDA Graph 的
  SSRRunner 对照组 2.14–2.26 s/it；第一版 v3（未查表）3.56 s/it，查表版 2.67 s/it。

## 与 Loco v3 的语义差别

- 权重 2.0（Loco 0.5）：PGMT 每步总奖励约 0.245、Loco 任务奖励约 0.06，相对占比一致。
- 摆腿 stencil 9×9（Loco 13×13）：仅大 σ 截断不同。
- 支撑脚：只看地形（脚掌下格子是否低于最高格），Loco 是脚底点高度 vs 地面。PGMT 跟踪人类动作有
  脚跟着地，Loco 判据在平地只有 0.52 支撑率。`Foothold/*_z` 按 Loco 判据另记，供跨任务比较。

## 2026-11-27 对比实验（从零训练，默认全尺寸配方）

运行时：`runtime/pgmt/20261127_ssr_v3_walkrun_plain/`（冻结源码快照、`python.sh`、`launch_*.sh`、`logs/`）。
v005A/B/C 为优化前的版本，已停（B 为未查表版，C 为查表版）；正式对比见下方 v006。

### v006（2026-11-27 16:41 启动，当前正式对比）

| 组 | GPU | run（`instinctlab-local/pgmt_ssr/`） |
|---|---|---|
| A 无 SSR（predictor 照常训练） | 2 | `1127_1641__R8-PGMT-SSR-v006A__..._NoSSR_PredictorOnly_CudaGraph_...` |
| B SSR v3 w=2.0 | 3 | `1127_1641__R8-PGMT-SSR-v006B__..._SSRv3Table_Penalty_W2_CudaGraph_...` |

CUDA Graph：actor/critic/WM 均为 1。`parity.py`（`validation/pgmt_ssr/20261127_ssr_v3_graph_parity2/`）：
SSR 生效时 6 次 actor 更新 loss 相对误差 ≤6e-7，参数变化相对 L2 ≤4e-4；actor 更新 eager 1.16s → 回放 0.72s，峰值显存 43.9→46.1GB。
第一次验证失败的原因是摆腿 stencil 的 `taper.prod(-1)`：`prod()` 的反向在 host 上检查零值，不能被 CUDA Graph 捕获；
改为显式 `x*y` 后通过。`ssr_walkrun` 的 guidance 有同样的 `prod`，很可能就是它当初"验收未通过"的原因。

每轮耗时（启动后约 140 轮）：A 1.70s、B 1.71s（SSR 本身约 +1%）。分项 A/B：采集 0.47/0.46、WM 0.36/0.35、actor+critic 0.87/0.90。
与 `v001C`（11-16，1.20s：0.31/0.20/0.61）相比三项都慢，包括 SSR 完全不涉及的 WM；11-26 的 v003A 在同一台机器上 WM 也是 0.35s。
这部分差距更像整机负载（当前 8 卡全满），不是 SSR 或数据集造成的；未在空闲机器上复测。
