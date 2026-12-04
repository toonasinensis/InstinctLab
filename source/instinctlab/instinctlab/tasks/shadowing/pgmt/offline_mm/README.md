# 离线 MM 平台停走训练

环境名为 `Instinct-PGMT-SuperMimic-T3_27-Newton-OfflineMM-v0`。将 `PGMT_MM_PACKETS` 设置为数据集目录。训练只读取预生成文件。生成时使用部署版 MM 包及与其匹配的 SDK。

```bash
cd "$PROJECT_DIR"
local_dir="$PROJECT_DIR/../InstinctLab-local"
src=source/instinctlab/instinctlab/tasks/shadowing/pgmt/online_mm
mkdir -p "$local_dir/online_mm"
g++ -std=c++17 -O2 -fPIC -shared -I"$MM_SDK/include" "$src/live_mm.cpp" \
    "$MM_SDK/lib/x86_64-linux-gnu/libmmr_core.a" -static-libstdc++ -static-libgcc \
    -pthread -Wl,--exclude-libs,ALL -o "$local_dir/online_mm/libmm_branches.so"
export PYTHONPATH="$PROJECT_DIR/source/instinctlab${PYTHONPATH:+:$PYTHONPATH}"
python -m instinctlab.tasks.shadowing.pgmt.offline_mm.generate \
    --package "$MM_PACKAGE" --library "$local_dir/online_mm/libmm_branches.so" --output "$PGMT_MM_PACKETS"
```

每个控制步保存部署 MM 当时实际输出的 12 个姿态。前 11 点是观测参考，第 12 点用于计算末帧速度。生成器在行进轨迹的多个相位保存快照，验证还原快照后继续前进的窗口逐点相同，并生成另一条松杆、制动、回正、保持和起步的分支。回正候选按保持阶段相对楼梯方向的最大航向误差与根部低速占比选择。`manifest.json` 记录每段的长度、分支点、保持时间和文件 SHA-256。

重置时以 30%、15%、20%、20%、15% 抽取平地跟踪、平地专用站立、连续上下楼、楼顶停走、楼底停走。楼梯宽 1.2 m，顶部连续水平面长 1.5 m，每阶踏面 0.30 m，阶高按地形等级在 0.02～0.25 m 之间变化。制动分支依据机器人当前骨盆在平台内的位置和该步态相位的参考制动距离触发。楼顶回正仅选用整个保持阶段参考航向误差均在 5° 内的分支。楼底停走回合有一半以完成保持阶段结束。实际机器人能否停稳需要另外评测。

物理仿真和想象轨迹按相同的片段编号与控制步索引读取参考。世界模型 replay 保存终止重置前的后继索引，避免在分支点使用继续行走的未来帧。保持阶段中，根部速度和支撑脚切向速度的平方、额外的动作变化量通过原有 action-rate 权重计入两条路径。站立标签按当前参考步读取。`align_lower_std_on_flat_or_standing` 控制平地或稳定站立时是否使用上肢跟踪 sigma。

## 平地原地转身微调

用 `python -m instinctlab.tasks.shadowing.pgmt.offline_mm.generate_turns --base "$PGMT_MM_PACKETS" --output "$TURN_PACKETS" --package "$MM_PACKAGE" --library "$local_dir/online_mm/libmm_branches.so"` 生成含转身的独立数据集，再将训练脚本的 `PGMT_MM_PACKETS` 指向新目录。转身片段采用零平移转向输入，左右各有 0.35、0.65 和 1.0 三档。每一档包含 2、4、6 秒的持续转身，以及一个前进、松杆、转身 3 秒再松杆的片段。站立附加代价仅在中立输入且连续 0.4 秒参考根部 XY 范围对角线不超过 2 厘米、航向范围不超过 2 度时生效。转身收尾至少包含 1.5 秒松杆和连续 0.4 秒稳定标签。

含转身片段的数据集按回合重置抽取平地跟踪 20%、平地站立 15%、连续楼梯 20%、顶部停走 20%、底部停走 15%、平地转身 10%。转身片段等概率抽取。

## 转身摆动脚净空实验

`Instinct-PGMT-SuperMimic-T3_27-Newton-OfflineMM-TurnClearance-v0` 继承离线转身任务。仅在平地转身片段从推转向杆至松杆之前，选取参考足底离地超过 8 毫米、且比对侧足底高超过 5 毫米的脚。以部署参考窗口当前帧的 URDF 碰撞几何最低点为目标。实际足底高度使用同一几何和地面支撑高程。设缺口为参考净空减实际净空、下限取零。每只摆动脚的代价为 `1 - exp(-缺口 / 0.02 m)`，奖励权重为 −1，按控制步长积分。物理仿真和世界模型使用相同的目标与代价函数。

## 转身摆腿净空与 SSR v3

`Instinct-PGMT-SuperMimic-T3_27-Newton-OfflineMM-TurnClearance-SSR-v0` 在相同 MM 数据、地形和净空目标上增加落脚支撑奖励。实现移植自 `feat/pgmt-ssr-stepping-stones` 的 `b0750e5`。预测器每 10 轮从最近 200 个仿真步提取摆腿到首次触地的标签。至少完成 20 次监督更新且留出环境的平均落点误差小于 0.12 m 时，启用权重 2.0 的惩罚。每次刷新重新判断门槛。

摆腿时按预测的落点分布计算支撑，支撑时用实际或想象的脚掌位姿计算支撑。判据使用 2.5 cm 地形栅格和 T3_27 的脚掌碰撞几何。脚掌完全受支撑时惩罚为零，斜坡豁免。训练指标包括 `SSR/active`、`SSR/validation_distance_m`、`RealReward/ssr_foothold`、`ImaginedReward/ssr_foothold`。楼梯上触地时，`Foothold/stairs_safe75` 记录脚底支撑比例达到 75% 的次数占比。

4096 环境的 RTX4090 配方按 8192 个想象时间步样本分块计算 SSR，反向传播时重算块内激活。actor 更新使用常规执行，critic 和世界模型沿用原配方的 CUDA Graph。
