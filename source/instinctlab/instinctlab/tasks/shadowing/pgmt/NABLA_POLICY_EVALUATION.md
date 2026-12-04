# Nabla actor 在 PGMT Newton 评测中加载

`models/nabla_policy.py` 加载 Nabla 的 encoder–decoder MLP（v1）与地形 CNN＋SiLU MLP（v2）导出，不加载其仿真器、critic、优化器或 world model。现有验证范围是 G1、R8 对齐的 D1S2 输入合同：930维历史、935维goal、29维绝对关节动作。

## 导出与输入转换

在 Nabla 项目的固定环境执行 `NablaMimic/tools/export_instinctlab_actor.py`，传入 `--checkpoint`、`--config`、`--output`。导出格式是可用 `allow_pickle=False` 读取的 NPZ，包含权重、关节名、默认姿态、动作缩放及目标限幅；同时保存原JAX网络的测试输入与输出。

`NablaActor.bind_environment` 从评测环境读取关节名、动作默认值、缩放及观测布局并检查合同。输入按名称处理：

- native各term历史展开重新组合为按帧排列的10×93。
- 参考关节位置/速度映射到Nabla关节顺序，组合为11×59；参考高度保留原值。
- 未来姿态66维、修正速度33维、heightscan187维直接拼接为286维context。
- 默认关节姿态不同则补偿关节位置及参考位置；历史动作先还原实际目标，再换到Nabla动作坐标。
- actor输出先按训练时默认值、缩放和限幅还原关节目标，再换成评测环境动作顺序与缩放。

评测的外部normalizer使用Identity。v002/v003网络没有观测归一化；v005的v2导出在actor内部使用训练时冻结的累计RMS，以 `(x-mean)/(sqrt(var)+0.01)` 归一化，最后187维高度扫描保留原值。原R8策略保留其checkpoint里的冻结normalizer，不能把它套在Nabla输入上。

## v005同轮EMA对比

导出器的 `--weights ema` 明确选择checkpoint的 `actor_ema`，缺少EMA时直接报错。默认 `--weights auto` 在存在EMA时选择EMA，旧checkpoint继续选择raw。v2导出包含CNN、地形投影、动作MLP及RMS统计；加载后先完成native→Nabla输入转换，再归一化并重排为逐项展开的1678维输入与17×11扫描。

`InstinctLab-local/validation/pgmt/20261117_v005_sm_same_iteration/` 使用8000、10000、50000轮的v005 EMA与同轮SM v008A EMA对照，沿用已冻结的4000个配对首episode、10秒、六类L9地形、seed42与自碰撞设置。旧SM评测只有在初态、观测和地形逐位校验通过时复用。TensorBoard的 `Eval10s/error_all_cm` 是世界坐标全身位置误差，`Eval10s/fail_percent` 是失败百分比；它们是独立评测数据，不是训练期间的reward或error。

## 历史v002评测

两边固定8000轮：R8-v008A使用EMA；NablaR8-v002使用其唯一raw actor。双方在同一Newton环境评测，4000个配对首episode、seed42、六类地形均L9、平台参数1.0m、20m地块、时间上限9999秒、自碰撞开启。

正式产物在项目同级 `InstinctLab-local/validation/pgmt/20261116_nabla_r8_8000/`。这里保存冻结评测源码、加载适配、命令、版本、网络数值一致性检查和初态/地形逐位一致性检查。当前分支没有旧的`policy_evaluation.py`入口，本次基于此前飞书出表实际使用的冻结版本增加加载分支，不改运行中的训练源码。

失败包括世界坐标身体误差、根部高度/倾斜、地形越界或非有限值；并不等同于摔倒。错误包含终止步，不对失败后补零。按六类地形等权宏平均，同时报告两策略共同存活前缀上的误差。置信区间为固定checkpoint、按地形分层的配对case bootstrap，不表示训练seed间不确定性。

这是两次完整训练结果及sim-to-sim迁移表现的比较。相同checkpoint迭代不等于相同优化步数、训练时间或网络容量；Nabla的8次动作目标回归、MLP与解析物理，和R8的Muon、EMA、CNN及学习world model均保留。
