# 在线 MM 楼梯停走验证

每个并行环境拥有一个部署版 MM runtime。每个 20 ms 控制步读取真实手柄协议生成的参考窗口。策略使用连续 11 帧，额外一帧用于计算末帧速度。预览需要延伸时，从当前 runtime 的快照计算，保留主时间线。世界模型从同一环境、同一回合的 replay 读取每一步实际生成的窗口，然后按预测的机器人状态计算朝向和速度修正。

验证入口是 `$PROJECT_DIR/scripts/pgmt/benchmark_online_mm.py`。先激活项目的 PGMT 训练环境，并将部署 SDK 目录赋给 `MM_SDK`、部署包目录赋给 `MM_PACKAGE`、基线 checkpoint 路径赋给 `CHECKPOINT`。checkpoint 旁需要有同次训练的 `params/env.yaml` 与 `params/agent.yaml`。

```bash
cd "$PROJECT_DIR"
local_dir="$PROJECT_DIR/../InstinctLab-local"
src=source/instinctlab/instinctlab/tasks/shadowing/pgmt/online_mm
mkdir -p "$local_dir/online_mm"
g++ -std=c++17 -O2 -fPIC -shared -I"$MM_SDK/include" "$src/live_mm.cpp" \
    "$MM_SDK/lib/x86_64-linux-gnu/libmmr_core.a" -static-libstdc++ -static-libgcc \
    -pthread -Wl,--exclude-libs,ALL -o "$local_dir/online_mm/libmm_play.so"
export PYTHONPATH="$PROJECT_DIR/source/instinctlab${PYTHONPATH:+:$PYTHONPATH}"
python scripts/pgmt/benchmark_online_mm.py --checkpoint "$CHECKPOINT" --mode online \
    --library "$local_dir/online_mm/libmm_play.so" --package "$MM_PACKAGE" \
    --output "$local_dir/validation/mm_landing/online"
python scripts/pgmt/benchmark_online_mm.py --checkpoint "$CHECKPOINT" --mode offline \
    --output "$local_dir/validation/mm_landing/offline"
```

默认用 4 个环境，在无障碍物的楼梯通道第一段平台执行停走。接近平台时保持前进，进入后松杆。每回合松杆 1～4 秒后恢复前进。试验平台长 1.5 m、宽 1.2 m。额外记录双脚投影位于平台内且骨盆水平速度低于 0.18 m/s 的最长连续时长，以衡量机器人的实际站稳表现。平地与站稳期间沿用上下半身跟踪 sigma 对齐的设置。

两个模式使用同样的小批量训练参数和计时口径，先预热，再计时 12 轮。在线模式在测速后另开回合记录手柄输入和机器人站立、起步情况，对照真实与想象轨迹中的参考窗口，再做一次带平台数据的训练更新。

结果中 `command_cycle` 表示同一回合已经松杆并再推杆。`completed` 要求双脚在平台上连续站稳至少 1 秒，在平台上再推杆，并在随后走过平台远端。可用 `--actor-lr 1e-5` 复测小批量微调的效果。结果位于各自的 `result.json`。离线基线从原 H5 读取一个匀速和一个变速前进片段。
