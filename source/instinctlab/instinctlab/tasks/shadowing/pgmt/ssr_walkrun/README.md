# Heightscan PGMT：walk/run + 在线 SSR

基于 `8c99440b970b26e3a2dd5f9a424e0ed922fcc60a` 的标准 G1 Height187/Contact5/Boxes20 配方。
新 Gym ID：`Instinct-PGMT-SSRWalkRun-G1-Newton-v0`。不修改已有 PGMT runner、奖励、模型或任务配置；共享想象环境仅增加默认原样返回的轨迹扩展入口。

## 动作数据

只加载 `config.py::WALK_RUN` 明确列出的 16 段原始 Unitree LAFAN named 数据：12 walk、4 run，共 193027 帧、50Hz。
runner 在实际加载后检查文件集合，试验记录保存每个 NPZ 的 SHA256。其他 24 段不进入参考、采样器或新训练 replay。
本次短试验从既有 Height187 模型 `model_30000.pt` 微调；父模型历史使用 LAFAN40，不声称从头只训练过 walk/run。

## 预测器跟随策略更新

- 每次真实采集保存当前特权状态/动作特征，以及 reset 前的脚底中心位置和接触状态。
- 每 10 个策略轮次，对最近最多 200 个真实控制步回看第一次未来接触，标签时域最多 100 步。终止/超时、没有未来触地以及 shard 尾部不产生跨边界标签；仅监督摆腿脚。
- 以当前机身 heading XY 表示下一次脚底中心，预测左右脚各自的二维高斯均值和标准差。特征含本体状态、足端位置/速度、187 点高度、当前参考关节/速度、上一动作和当前动作，不含未来仿真状态。
- 每次刷新用真实数据做 20 次 Adam/NLL 更新，batch1024，lr5e-4。输入统计只从首次有效训练样本拟合；网络权重继续跟随新数据更新。
- 按固定环境 ID（与 WM holdout stride 一致）拆分训练和验证，验证环境不参与预测器拟合。
- SM actor 更新期间预测器参数固定且不积累梯度，但对状态/动作的输入梯度保留；更新前后检查参数版本。下次真实数据刷新时再次训练预测器。不是永久冻结。
- 至少 20 次监督更新且当前 holdout 平均落点误差 <12cm 才开启奖励；每次刷新重新检查，不合格则关闭。该门槛是本适配的工程选择，不是论文的地形等级门槛。

## 奖励

摆腿脚用预测 Gaussian 上的期望支撑缺失率；支撑脚用当前真实/想象脚底高度评价。合并后为
`0.25 * dt * exp(-(rho_left+rho_right)^2/0.0625)`。坡面按论文例外置为常数得分；不把平坦低洼处额外判成悬空。

脚底窗口沿用当前 G1 URDF 提取的原 AnalyticFootRewards 网格。摆腿脚的硬支撑标签在原有 **5cm world heightfield** 上最近邻查询，Gaussian 查询半径为 3 cells；权重使用 C1 stencil taper，标准差限制为 1–5cm。保留 mean/std 到 actor 的梯度。
这是保留现有高度图的 SM 适配：不是 X2 的固定矩形/2.5cm 地形采样，也没有引入 SSR 的 MoE、镜像等变或三 critic。
原 Contact5、解析足奖励、动作/本体顺序、H32、原奖励统计口径不变。新增 episode 指标仍使用累计奖励除以原最大 episode 秒数；RealReward/ImaginedReward 单独加上新项，不改名冒充 episode 指标。

### 连续支撑脚奖励

新配置使用 `stance_mode="soft_height"`；缺少该字段的旧 checkpoint 配置仍走原 `hard` 分支，
不将新公式静默应用于旧实验。当前运行的冻结源码也不会随本工作树修改。

对每个经过完整足部旋转和平移的足底点 `p`，双线性查询同一张底图得到 `h(p_xy)`，令
`support = coverage(p_xy) * exp(-0.5 * ((p_z - h(p_xy))/stance_height_scale)^2)`，
支撑缺失率为 `1 - mean(support)`。高度尺度为2cm，替代原来距离2cm的硬阈值；
二者数值不等价（新公式在距离2cm处约为0.607支撑度）。有限底图边界的 coverage 是
到四边距离的 sigmoid 乘积，尺度 `stance_boundary_scale=1cm`，避免把图外零填充当作支撑。

位置XY/Z、足部姿态以及其上游WM/actor都能通过此分支反传。双线性插值几乎处处可微，
网格接缝处导数不连续；平坦区域的水平梯度、准确贴地处的垂直梯度可以合法为0。
远离表面的Gaussian也会饱和，不保证任何位置都有有效梯度。
接触门控依旧 detach、坡面依旧固定满分、摆腿脚公式不变；没有让策略通过修改接触概率降低惩罚。
地形底图、margin和原Contact5均未修改，不另外添加高度偏移。

## 代码隔离和运行

独立开发分支：`exp/pgmt-ssr-walkrun-20261126`。主仓增加本目录及共享环境的轨迹扩展入口，保留其他人的未提交改动。
执行使用独立冻结快照，不将当前主仓中其他实验的未提交修改混入运行：

`/home/xiechunyang/workspace/instinctlab_ws/instinctlab-local/runtime/pgmt/20261126_ssr_walkrun/source_final/`

该 runtime 的 `python_final.sh` 复用已安装 Newton 环境、只覆盖本次 PYTHONPATH，并用独立缓存；不重装共享 Python。
原试验执行的 `source/` 与 `python.sh` 保持冻结，保存原始来源哈希；`source_final/` 是格式整理及 episode 计数生命周期修正后的交付代码。
GPU 用 `PGMT_TRIAL_GPU` 选择，缓存分组用 `PGMT_TRIAL_ARM` 选择。运行模板：

```bash
PGMT_TRIAL_GPU=6 PGMT_TRIAL_ARM=trial \
  /home/xiechunyang/workspace/instinctlab_ws/instinctlab-local/runtime/pgmt/20261126_ssr_walkrun/python_final.sh \
  -m instinctlab.tasks.shadowing.pgmt.ssr_walkrun.trial \
  --checkpoint /absolute/path/to/heightscan/model_30000.pt \
  --out /absolute/path/to/validation/pgmt_ssr/TIMESTAMP_trial/RUN_NAME \
  --iterations 200 --num-envs 512 --policy-batch 512 --wm-batch 512 --wm-updates 4 --execution none --viz none
```

该入口是改变数据分布的显式 warm start：保留 actor/EMA/critic、WM、normalizers、optimizers 和训练时钟；重建 walk/run 采样器、清空 replay/旧 holdout。不是跨数据配置的精确 resume。
在线预测器和其 optimizer、更新次数、启用状态、独立 RNG 都写入 checkpoint；同配置继续训练用 `SSRRunner.load()`，会检查完整配置契约。

短试验使用 eager FP32、512 环境、actor batch512、WM batch512×4，H32/H8、critic5×4、Muon 和原学习率时钟保留；这些缩减项均写入 params 和 experiment.json。
正式配方默认仍继承原参数，正式规模/编译运行需另行验证和设置预算。

长训入口默认4096环境、10亿次新增更新、每1000轮永久保存，batch和执行设置继承正式配方
（actor4096、WM2048×10、选择性编译和WM CUDA Graph）。短测参数需显式传入。
整段SSR Actor反向CUDA Graph验收未通过，因此SSRPolicyLearner显式保留host调度；
actor/critic网络函数的选择性编译和WM CUDA Graph保持，实际边界写入experiment.json。
`--resume`调用严格SSR checkpoint恢复，要求配置契约一致；不传时仍为显式数据筛选warm start。
2026-11-26长训A/B从共同的原Height187模型30000轮开始，未使用各自短试验后的不同权重。

### 想象奖励的执行优化

`PGMTWorldModelEnv.evaluate_trajectory()` 将已计算的完整轨迹状态和 FK 交给
`augment_trajectory()`；默认实现原样返回，SSR 子类在此追加奖励，不缓存跨轮 autograd 图。
SSR 当前帧和下一帧的身体位置、旋转和速度直接从这份 FK 切片，梯度继续连接原轨迹。
分块大小由 `WalkRunRunnerCfg.ssr_imagination_batch_size=4096` 控制，与预测器监督 batch1024 分开。
该参数仅控制执行，不加入奖励/学习配置契约；实际值和 FK 复用标记保存到 checkpoint。
SSR weight 为0时不构建想象 SSR 图，末尾奖励均值标签仍补0；真实采集、标签和预测器训练保持。

优化源码冻结于 `runtime/pgmt/20261126_ssr_optimized/source/`；同输入梯度与满尺寸训练验证产物
位于 `validation/pgmt_ssr/20261126_optimized/`。
`--resume` 可继续写入原正式 run，恢复记录和生效参数写入带时间戳的文件，保留原启动配置和同一个 TensorBoard run。

## 指标与检查

观察 `SSR/predictor_updates`、`SSR/validation_distance_m`、`SSR/active`，以及 `RealReward/ssr_foothold` / `ImaginedReward/ssr_foothold`。
目标是检查网络持续更新、接触标签边界和 actor 梯度，而不是只看加了新奖励后的 total 是否变大。
checkpoint 保存包含整个在线预测器；预检覆盖实际策略更新和严格重载。

计算服务器上运行 tensor 检查：

```bash
python -m pytest -q source/instinctlab/instinctlab/tasks/shadowing/pgmt/ssr_walkrun/test_guidance.py
```

8 项检查已通过，覆盖数据选择、标签边界、Gaussian mean/std 梯度、预测器冻结和序列化、episode 累积量清空、CUDA Graph 足端索引，以及零权重跳过 SSR 图后原奖励梯度不变。
实际预检为32环境、20次策略更新，预测器完成8次监督更新、checkpoint重载通过。
成对短试验与报告位于同级 `InstinctLab-local/validation/pgmt_ssr/20261126_walkrun/`；源码哈希与启动参数位于 `runtime/pgmt/20261126_ssr_walkrun/`。
A 组 SSR weight0、B 组0.25；两组均训练预测器以保持其开销/数据路径一致。固定同一起点和seed42，每组200次策略更新，只作为单种子短试验。

本目录 pre-commit hooks 通过。仓库全量检查也已运行；原 `scripts/interactive_batch_motion_filter.py` 第31行的拼写错误及其他原有格式问题不属于本次改动，未修改公共代码来消除它们。检查日志保存在本次 runtime 目录。
