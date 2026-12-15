# DAROM-MCTS

DAROM-MCTS 使用蒙特卡洛树搜索（MCTS）控制 SUMO 中的单辆 Ego。车辆从 Antwerp J2 的 O3 经 E75、E76、E77 驶向 D3。规划器读取实时 TraCI 状态，通过独立 SUMO 实例重放已执行的动作前缀，再评估候选动作。V3 使用同一仿真模型规划和驾驶，无需加载训练权重。

## V4-B 根节点搜索与冻结权重对照

V4-B 沿用 [V4 入口](src/j2_mcts_v4.py)、J2 观测、真实 SUMO 分支、严格死胡同回传、子树复用与两项搜索预算。旧配置默认继续使用 V4-A 的 PUCT 与访问次数标签。

### 搜索和训练参数

- `search.root_mode` 默认 `puct`。设为 `score` 时，仍用 PUCT 搜索，最终改按联合评分选择。设为 `halving` 时，在根节点逐轮筛选，树内常规搜索沿用 PUCT。
- [联合评分](src/j2_mcts_v4b.py)为 `g + log(P) + (c_visit + max N) × c_scale × Q_adj`。P 取网络先验，下限 1e−30。最大 N 取当前根全部未证实失败动作的累计访问数。两个系数默认 50 和 1。仅已访问、未证实失败的候选可执行，同分先比较 N，再按动作顺序。竞争淘汰仅对本次决策有效，最后候选均失败时可重新考虑其余动作。
- `halving` 从所有可用动作起步，按本阶段新增次数均衡分配，继承统计仍计入评分。阶段间等待在途仿真和推理返回，再保留得分靠前的一半，向上取整。若阶段预算连一次完整覆盖都无法支持，保留所有当前候选并用剩余预算继续比较。搜索次数或 SUMO 微步任一耗尽即停。
- `search.verify_fraction` 默认 0，仅供 `halving` 使用。正数时为最后一至两个候选预留相应比例的次数和微步上限。每个候选只允许一条在途路径，沿刚展开的路径继续向下搜索，终局或触及深度上限后重新按 PUCT 选路。并发度降低可能增加延迟，遇到预算不足时无法保证达到指定深度。
- `search.q_shrinkage` 默认 0。正数 λ 仅作用于联合评分，使用 `Q_adj = (N × Q + λ × V_mix) / (N + λ)`。V_mix 按[论文附录 D](https://openreview.net/pdf?id=bERaNdoegnO)将网络状态值与有效已访问动作的先验加权平均 Q 按 1 与总有效访问数混合。深度验证和 Q 收缩是本项目的扩展。
- 仅策略迭代采集时，`score` 和 `halving` 使用顶层 `"root_noise": {"gumbel_scale": 1.0}`，每次决策抽一次，筛选与最终选择共用。设为 0 时关闭。评估和开发验证均关闭噪声。PUCT 基线保留 Dirichlet 配置。
- `search.policy_target` 默认 `visits`。设为 `completed_q` 时，用 V_mix 补未访问项，按网络 log 先验与缩放后的 Q 求 softmax。策略标签不含噪声或决策收缩。非法与已证明失败项概率为零，整根无解时仍仅训练价值头。

### EPlus 根换道短推演

在原版 EPlus 的 `halving` 配置设置 `search.lc_rollout_macros=5`（默认 0）。每个未判死的合法换道动作在本次决策首次访问时先走 0.5 秒，再以零横向意图闭环跟车最多 2.5 秒。复用根保留全部历史统计。每轮首次覆盖按需从后续筛选阶段借微步，128/1200、末轮占 40% 时筛选共用 720 微步。一次完整首评预留 30 微步，终局按实际步数结算。后缀终局只影响估值，首步子节点保留原始策略和价值。`decisions.jsonl` 中的 `lc_rollouts`、`lc_backups` 记录实际回传次数和折扣前后数值。成功项按 250 秒指数折扣，失败项不衰减，配置只接受 `speed_time_scale=250`、`fail_decay_scale=null`。

末轮验证时，每个候选在独立的 SUMO 子进程内沿相同路径继续，仅推进新增后缀。计费和回传仍包含完整路径，日志以 `cached_verify_microsteps` 标记省去的重复仿真步数。路径改变或终局时重新从根派发，下个决策不复用进程。若后续筛选预算不足以重访已首评的全部候选，标记 `partial_rescreen`，按已有分数进入双候选验证，保留末轮预算。异步返回顺序可能变化。

可用 `--prepare-only` 在独立输出目录检查 manifest。LC5 迭代每轮保留模型与轨迹，末轮另存 `update/replay.pt`。续跑时使用原配置，将 `rounds` 增至目标总轮次，新增 `resume_from` 指向原运行目录，另指定新的 `--output`。程序核对源码、输入、原配置、种子前缀和模型哈希，恢复回放张量及抽样计数，从下一轮开始。Adam 沿用原版每轮重建方式。

### 训练动作采样与同状态分叉

以下两个顶层选项只适用于 `iterate`，默认都为 0，开发验证和正式评估均不启用。

- `visit_temperature` 仅允许在 PUCT 模式设为正数。0 保留原始决策。正数 τ 在每个训练决策点按有效访问次数的 `N^(1/τ)` 次方归一化采样。τ=1 按次数比例采样，0.5 更偏重高访问动作。日志另存 `greedy_action` 与 `behavior_pi`。策略训练仍使用搜索标签，下一拍复用实际执行动作的子树。Gumbel 模式使用自身的探索机制。
- `branch_probability` 为每个完整主回合生成至多一条分叉的概率，范围 [0,1]。从有合格替代动作的决策点均匀选一个，保持纵向加速度不变，在保持和换道之间切换。替代动作必须合法、已访问且未证实失败。没有合格动作时跳过。分叉不会递归。

分叉从原交通种子重放动作前缀，核对源日志哈希、状态指纹、观测和合法掩码。首步强制执行替代动作，随后从新树用本轮同一模型和搜索配置续驶，使用独立随机流。强制步和原前缀不重复入池，后续状态使用自身搜索标签与分叉终局训练；未判定终局的分叉不生成样本。此方法增加后续状态的训练覆盖，不能仅凭一次续驶差异认定首动作收益。

主回合统计保持独立。`round-N/branches.json` 记录分叉位置、原轨迹及分叉终局，`round-N/branches/<seed>/` 记录从替代动作开始的决策和微步。耗时沿用原回合时间轴，驾驶指标仅涵盖分叉段。训练回放来源用 `branch_step` 标记。额外状态可能增加梯度更新次数，比较学习效果时需报告实际预算。

### 五组开发集评估

在单环境冻结权重的 `evaluate` 配置基础上，将 `stage` 改为 `compare`，基准搜索使用 `puct` 和 `visits`。将开发种子按两组顺序写入 `seeds`，增加 `"first_count": 5` 和 `"comparison": {"verify_fraction": 0.4, "q_shrinkage": 4}`。仅使用指定的一档预算，禁用正式留出集。该入口不更新模型。

| 组 | 根节点分配 | 执行动作 | 深度验证 | Q 收缩 |
| --- | --- | --- | --- | --- |
| A | PUCT | 最大访问次数 | 关 | 关 |
| B | PUCT | 联合评分 | 关 | 关 |
| C | 逐轮淘汰 | 联合评分 | 关 | 关 |
| D | 逐轮淘汰 | 联合评分 | 开 | 关 |
| E | 逐轮淘汰 | 联合评分 | 开 | 开 |

先完成第一组种子的 A–E，再处理第二组。每组的 `group-N/组名/results.json` 保存时延与深度统计，决策日志逐动作记录继承和新增访问、路径深度。两份 `through-group-N.json` 分别汇总截至该批的回合和相对本次 A 的挽回、退化、共同到达耗时差（本组减 A，秒），并提供 DeadEnd 前 3 至 5 秒的所选动作 Q 排名与搜索深度。请求、提交和物理完成单列。观测到换道完成不能单独证明该动作带来时间收益。

## V4-A 异步搜索与长期价值学习

V4-A 使用独立入口 [src.j2_mcts_v4](src/j2_mcts_v4.py)。V3-B 的入口和权重要求保持原样。V4-A 沿用 15 个联合动作、每 0.5 秒决策、每层最多 5 个 0.1 秒 SUMO 微步。路径深度由 `search.max_depth` 控制，默认 12 层，遇到新叶子直接估值。没有树外 Rollout、额外后备制动验证、TTC 奖励或强制 500 ms 截止。

### O3 → D3 观测与终局第一版

在配置中显式填写 `"contract": "src.j2_mcts_v4_contract"`，启用 [J2 实现](src/j2_mcts_v4_contract.py)（版本 `j2_mcts_v4_live_204_v1`）。主车、搜索叶子和示范回放共用同一套实时观测。完整 SUMO 状态用于推进仿真和判断子树是否可复用。网络只接收以下 204 维，不读取未来轨迹、搜索统计或延迟观测队列。

| 维度（从 1 开始） | 内容 |
| --- | --- |
| 1–15 | 本车车道内位置、速度、车道、路线索引、内部路段标志、距终点、带方向的最少换道数、横向位置和速度、换道请求阶段、方向、剩余时间、实际运动阶段、目标车道和恢复就绪标志。 |
| 16–33 | 当前、左、右车道各取前后 100 m 内最近车辆。每辆提供净间距、相对速度、状态（1 有车、0 未发现、−1 不可用）。 |
| 34–183 | 排除上述车辆后，取 50 m 内最近 30 辆，按横向、纵向位置和车辆 ID 排序。每辆提供相对纵向和横向位置、纵向相对速度、同路段车道编号（异路段为 −1）、存在标志，空位补零。 |
| 184–198 | 按 `ACTION_ORDER` 排列的 15 维合法动作掩码，同时单独用于屏蔽策略输出。 |
| 199–201 | 本车实际纵向加速度除以 5 m/s²、到 E77 末端的剩余路线距离除以 1000 m（经过后为零）、剩余任务步数占总步数的比例。 |
| 202–204 | 已确认的有效通行窗口占 10 s 的比例、窗口内累计进展除以 100 m、是否处于阻塞或恢复确认期。只读停滞检测器，不重复采样。 |

J2 在每个微步判定任务结果。主车首次搜索前及主车和分支每个宏步结束时检查终局。已有微步结局优先。若此时已满足 J2 动作前错过出口的条件，立即判为 `Missed Exit`，不再派发动作或估值。主车在上一条决策中记录 `boundary_outcome`，回放时核对 V3-B 的零步占位记录并跳过该记录。

| 情况 | 终点 (S, F) | 搜索与训练 |
| --- | --- | --- |
| 严格 `Arrived` | (1, 0) | 仅驶入 D3 仍需继续行驶到目标。 |
| `Collision`、`Emergency Braking`、`Missed Exit` | (0, 1) | 在任意深度排除导致硬失败的动作。急刹按 SUMO 的本车紧急停车事件判定。 |
| `Stalled`、`Timeout` | (0, 1) | 计入价值，保留根动作。沿用 J2 有效通行 10 s 内进展不足 20 m 的判定及 3 s 阻塞处理。任务时限默认 2500 微步，即 250 s。 |
| `DeadEnd` | (0, 1) | 根节点确认无解，立即结束回合，不提交动作。单独统计规划失败。 |
| 新叶、深度或搜索预算上限 | 无 | 非终局叶使用网络估值，预算耗尽后按有效访问选择动作。 |
| 无有效动作、计算中断、无法解释的仿真终止 | 无 | 不生成整回合训练样本。未知终止报错。 |

### 可插拔接口

配置中的 `contract` 指向可导入的 Python 模块，模块须导出名为 `contract` 的对象，实现 [DrivingContract](src/j2_mcts_v4_tree.py)。

| 接口 | 约定 |
| --- | --- |
| `version`、`obs_dim` | 非空版本字符串和观测维度。观测或判定语义变化时更新版本。训练和推理都校验版本及维度。 |
| `observe(env, legal)` | 从当前实时仿真状态读取有限浮点向量。合法动作按照 `ACTION_ORDER` 的顺序单独传入，网络输入维度不预设。 |
| `outcome(env, terminal)` | 初始根节点和每个宏步结束后返回 `Outcome(reason, arrived, hard)`，继续驾驶时返回 `None`。即使 `terminal` 为空，也需要检查当前状态。底层 SUMO/J2 已停止但插件无法判定时报告错误。 |

插件应只读，主车和分支共用同一个实现。底层微步停止条件仍由 J2 执行器处理。分支通过 `hard` 标记确定性硬失败。

### 死胡同回传（V4-A-DP）

父进程结算每次推演后照常更新访问数和 Q。若某个动作直接导致硬失败，或其后继节点已确认无解，则后续 PUCT 和最终选取均跳过该动作。仅当节点的合法动作集合非空且每个动作均已确认失败时，才标记该节点无解并向上递推。未探索或在途动作、网络估值、深度和预算上限均不能作为证明。该判断仅适用于当前仿真快照和离散动作集合，依赖可重复的状态转移。

π 只按剩余动作的访问数归一化，原始访问和 Q 保留在 `root_stats`。根节点确认无解时，两组都将整条轨迹（含最终状态）用于 S=0、F=1 的价值学习，最终状态的 π 记为 null，训练时以零向量跳过该行策略损失。若未证明无解且没有有效访问，仍按 `no_valid_action` 中断，整回合不生成标签。

每次决策记录根节点标志 `dead_end`、本次新增无解节点数 `dead_end_nodes`、单次最多连续标记层数 `dead_end_max_propagation_depth`、被排除的根动作数 `dead_end_root_actions` 及其累计访问数 `dead_end_removed_visits`。确认根无解时若搜索次数和微步预算仍足够再尝试一个宏步，`dead_end_early_stop` 为真。汇总结果用 `dead_end_episodes` 单列回合数，碰撞仍按实际轨迹统计。

### 搜索与训练

父进程按 PUCT 选路，预留一次搜索和整条路径的微步数，返回后按实际推进结算。未扩展叶子在途时改选其他可用路径，完成或中断均撤销虚拟损失。空闲仿真槽可在其他叶子等待推理时接新任务。独立推理进程满批或到达等待时间即返回。根指纹 `root_state` 与合法掩码均匹配时才继承已执行动作的子树。继承访问计入 π，当前周期的预算只计新增搜索。访问数并列时依次比较 Q 和原动作顺序。

共享两层 256 单元 ReLU 网络，策略头屏蔽非法项，价值头输出两个 Sigmoid 分量。按完整回合结局 z 和剩余仿真秒数训练 `S = z exp(−(T−t)/250)`、`F = 1−z`。回传每条边时仅对 S 乘以 `exp(−Δt/250)`，以 `S−cF` 更新 Q。逐轮继承权重。中断不生成样本，不引入模型晋升门槛。

策略迭代时 π、S、F 共用同一批状态，保留采集时的搜索分布和整条轨迹的终局标签，不按成败分层。当轮没有有效样本时停止并报错。每次启动独立建池，外部检查点只提供初始权重。以下两种模式互斥。

- **全历史回放**。设置顶层 `replay_volume=10` 和 `fit.epochs=1`，保留本次运行全部经验。当轮新增 N 个有效状态、此前有 H 个状态时，使用全部 N 个新状态，再从历史状态中等概率无放回抽取 `min(9N, H)` 个，合并打乱后分批更新。首轮只学习新数据一次。10 是总样本量相对新增量的上限。不同轮次的同一交通种子按独立轨迹保留。
- **滑动窗口**。未指定 `replay_volume` 时使用 `replay_rounds`（默认 10，含当轮）。每个 epoch 从窗口中无放回均匀抽取 N 个状态，设为 1 只使用当轮经验。

#### 全历史实验配置（V4-A-DP-FR）

在 `iterate` 配置中合并以下字段，同时提供初始权重、交通归档和包含 200 个不同训练种子的 `seeds`。示例开发种子须在实际索引中存在。可在 `validation` 中另指定 `traffic` 和 `traffic_index`。

```json
{
  "rounds": 60, "episodes_per_round": 10, "environments": 2,
  "replay_volume": 10,
  "fit": {"optimizer": "Adam", "lr": 0.0003, "batch_size": 256, "epochs": 1,
          "weights": [1, 1, 1], "seed": 42},
  "root_noise": {"epsilon": 0.15, "alpha": 0.3},
  "search": {"workers": 16, "searches": 128, "microsteps": 1200, "max_depth": 20,
             "c": 1, "exploration": 1.5, "virtual_loss": 1, "batch_size": 8, "wait_ms": 1},
  "validation": {"every": 5, "seeds": [46401, 46402, 46403, 46404, 46405,
                                      46406, 46407, 46408, 46409, 46410]}
}
```

`episodes_per_round` 须整除种子池大小。每遍用 `fit.seed` 初始化的同一随机流重新打乱，示例的 60 轮恰好遍历 3 次。省略该字段时每轮沿用原始种子列表。`manifest.json` 中的 `spec.seed_schedule` 记录实际轮次顺序。

可选的 `validation` 在指定轮次更新后，用新模型、单环境、原搜索预算、无根噪声运行固定开发集。输出位于 `round-N/validation`，不进入训练和模型选择。开发种子不得与训练种子或正式保留集重叠。正式评估独立运行 `evaluate`，指定 `round-60/update/model.pt`、同样的 `search.max_depth=20` 和完整保留集，自动执行 128、64、32 三档。

每轮 `update/training.json` 的 `samples` 和 `policy_samples` 只计当轮新增样本。`replay.sources` 按采集轮次记录模型哈希、回合种子、终局、样本数及该轮样本的累计抽取总次数。`replay.epochs` 记录实际更新步数和新旧、策略有效、失败样本数量。`pool_dead_end_samples` 包含所有 DeadEnd 轨迹的全程状态。

可选顶层 `probes` 指向固定观测 JSON，含 `version`（观测版本）及 `states` 数组。每条提供 `seed`、`obs`、布尔掩码 `legal`。风险样本另填 `lead_s` 和布尔值 `failed`，成功对照使用对应失败样本的提前秒数。换道样本另填 `side`（1 右、2 左）。禁止正式保留种子。首轮同时测量初始权重，逐轮在 `update/probes.json` 记录两类状态的 S/F 均值、F 的 AUROC、目标方向概率、策略熵和上一轮到当前轮的 KL。固定训练轨迹用于诊断遗忘，泛化表现单独看开发集。

训练和评估的 `results.json` 按已提交决策统计深度、超过 12 层的比例、深度触顶比例、根覆盖率和允许换道时访问过横向动作的比例。深度直方图只统计本周期完成的路径，`selected_depth_histogram` 只计首动作与最终选择相同的路径。根覆盖率和横向访问包括继承访问。

第一版实验采用上述 204 维观测和六种任务终局。主组取 `c=1`，失败回报为 −1。消融组取 `c=0`，失败回报为 0。两组都训练 S 和 F，使用同一份 V3-B 预训练权重初始化，分别迭代，在相同交通种子和搜索预算下配对评估。比较严格到达率、碰撞率、双方均到达时的行程时间和决策时延，单列无有效动作及计算中断回合。

| 第一版实验分组 | 训练采集 | 评估 128 次 | 评估 64 次 | 评估 32 次 | 总回合数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 主组 `c=1` | 200 | 50 | 50 | 50 | 350 |
| 消融组 `c=0` | 200 | 50 | 50 | 50 | 350 |
| 合计 | 400 | 100 | 100 | 100 | 700 |

共享的 V3-B 示范预训练单独计数。每组 `iterate` 的 `rounds × len(seeds)` 应为 200。中断回合计入采集次数，实际可训练的完整回合数另报。两组在每档搜索上限下均使用同一批 50 个 Medium 保留种子（22001–22050），每个种子各跑一次。300 个评估回合覆盖 50 个不同交通场景。保留种子不用于预训练或训练采集。

#### 500 ms 决策时延验证

每组固定模型权重、仿真并行度、推理参数和环境并发数，依次评估 128、64、32 次搜索上限。每次决策仍最多消耗 1,200 个 SUMO 微步。每档 `results.json` 中的 `mean_completed_searches`、`mean_microsteps` 和 `reached_search_limit_fraction` 分别给出已提交决策的平均实际搜索次数、平均微步数和达到搜索次数上限的比例。

计时从开始读取当前观测到首次提交本车动作。500 ms 是统计阈值，不强制截断搜索。每组每档汇总所有实际提交的决策，报告样本数、P95、P99、最大值（单位秒）、按时比例（≤500 ms）、超时次数及比例（>500 ms）。无提交的决策不计入分母，空样本的时延和比例记为空。对照各档的到达率、碰撞率、无有效动作和计算中断情况解读时延。

仅在 `iterate` 的在线采集阶段加入根节点狄利克雷噪声。两组每次决策都在当前合法动作上抽取一次 `η ~ Dirichlet(α, …, α)`，根节点 PUCT 用 `(1−ε)P + εη`。默认 ε 为 0.15，α 为 0.3。复用子树时重新抽样，保留原始先验和已有统计。更深节点、V3-B 示范回放和评估均不加噪声。未启用训练温度时，实际动作仍按最大有效访问次数选择。

训练随机种子、轮次和交通种子共同确定每回合的噪声序列。每条决策的 `root_stats` 同时记录网络先验 `prior` 和搜索先验 `search_prior`，`manifest.json` 记录生效的噪声参数。异步分支返回顺序仍可能影响搜索结果。

### 运行接口

在 Linux 的单线程 Libsumo 1.18.0 父进程环境使用，仍需匹配的 SUMO 1.18.0 可执行文件。独立仿真环境各自建树，分别启动分支和推理进程。实验前应按项目要求确认参数并登记。配置文件为 JSON，输出须为新目录。

```bash
python -B -m src.j2_mcts_v4 --config /path/to/run.json --output /path/to/new-output
```

所有阶段需要 `stage`、`contract`、`binary`、`traffic`、`traffic_index`、`seeds`（交通种子列表）和 `environments`（并发环境上限）。可选 `wall_seconds` 限制单回合墙钟时间。交通归档使用 V3 Medium 格式，校验配置、路线和种子。下表列出各阶段的额外字段。

| stage | 输入及输出 |
| --- | --- |
| `expert` | `expert` 指向含各交通种子目录的已完成 V3-B 归档。按 `decisions.jsonl` 回放，核对 `summary.json`、步号和终局。仅以 `verified_feasible` 的已执行动作监督策略。配置 `fit`，输出 `initial/model.pt`。 |
| `iterate` | `checkpoint` 指向初始模型，另传 `rounds`、`search`、`fit`。可选回放、种子轮换、根噪声、固定观测和开发验证设置见上文。每轮生成 `round-N/update/model.pt` 和训练损失。不同 c 使用独立运行目录。 |
| `evaluate` | 传 `checkpoint` 和基准 `search`（`searches=128`、`microsteps=1200`）。一次运行自动生成 `search-128/`、`search-64/`、`search-32/` 三套结果。可用 `native` 指向同种子 Native 归档，只在双方到达时计算行程时间差。 |

- `search` 必填 `workers`（8/16/32）、`searches`（基准 128）、`microsteps`（基准 1200）、`c`、`exploration`、`virtual_loss`、`batch_size`（推理批量）和 `wait_ms`（首个叶子开始等待的毫秒数）。
- `fit` 必填 `optimizer`（Adam 或 SGD）、`lr`、`epochs`、`batch_size`、`seed`（训练种子）和 `weights`（按策略交叉熵、S 均方误差、F 均方误差顺序填写三个正权重）。
- `manifest.json` 保存配置与源码指纹。各阶段的 `results.json` 汇总实际回合数、严格到达、碰撞、每小时完成回合数及从提取观测到首个实际提交的 P95、P99、超过 500 ms 比例。无提交步骤不进入时延分母。对照 TTC 仅取当前车道前车。各回合 `decisions.jsonl` 保留观测、策略、有效访问、根统计、深度分布和覆盖率，`steps.jsonl` 保存微步控制与交通轨迹。

## V3 变体

| 参数 | 根节点决策 |
| --- | --- |
| `--variant v3-a` | 筛掉首个宏步内出现硬失败的候选，优先选择平均回报最高的动作，再按访问次数打破平局。 |
| `--variant v3-b` | 沿用 V2 的访问次数优先排序，实施动作前单独推演候选及其后续制动保持轨迹。 |
| `--variant v3-c` | 在 V3-B 的基础上加入 `−5 m/s²` 纵向候选，并允许同等强度的后备制动。 |

三个变体默认每个根节点执行 20 次 UCT 推演，时域为 12 个宏步（6 秒），使用确定性跟驰与出口准备策略补全推演。每个宏步由五个 0.1 秒仿真步组成，持续提交纵向动作，并在第一步提交横向意图。V3 变体默认使用串行搜索，`--variant v2` 可用于基线对照。

V3-B/C 每个根节点最多额外检查六条轨迹，每条后备最多推演 8 秒。检查依据包括实际制动减速度、沿途净间隙、端点停车余量和横向稳定性。检查结果区分可行、不可行和证据不足。缺少可行证据时，控制器按推演结果执行风险最小化动作。后备检查的适用范围限于仿真中的观测和模型假设。

## 安装与检查

在仓库根目录运行以下命令。使用支持项目依赖的 Python，例如 Python 3.11。驾驶入口要求单独安装 SUMO **1.18.0**，并通过 `--sumo-binary` 传入可执行文件的路径。

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
python -B -m src.j2_mcts --help
python -B -m pytest -q
```

## 运行 V3

驾驶入口使用归档的 J2 Medium 交通输入。仓库提供固定路网、探测器和基础场景。逐回合交通归档需另行准备。每个种子的 `episode.sumocfg` 指向其路线 XML 和固定 J2 路网，两个输入文件的 SHA-256 均须匹配清单。清单默认由 `--traffic` 指向目录内的 `input-index.json` 提供，也可用 `--traffic-index` 指定。

```text
<traffic>/
├── input-index.json
└── inputs/
    └── medium/
        └── <seed>/
            ├── episode.sumocfg
            └── <路线文件>.rou.xml
```

以下短诊断使用开发种子 44001，每个根节点执行四次基础 UCT 推演，最多执行两次驾驶决策。该种子的输入指纹收录在 [开发清单](conf/j2-mcts-development.json)。

```bash
python -B -m src.j2_mcts \
  --variant v3-b \
  --traffic /path/to/development-archive \
  --traffic-index conf/j2-mcts-development.json \
  --sumo-binary /path/to/sumo-1.18.0 \
  --seed 44001 --search-seed 42 --iterations 4 --max-decisions 2 \
  --output outputs/v3b-smoke
```

`--output` 须指向新目录。完整驾驶可省略 `--max-decisions`，并按需用 `--max-wall-seconds` 限制单回合计算时间。正式保留集的 `--formal-all` 要求完整的 Medium 22001–22050 清单和逐种子输入。

## V3-B 预测时域实验

使用 Linux、SUMO 1.18.0 及同版本 Libsumo Python binding，指定 `--replay-backend fork`。V3-B 的基础搜索支持 12、6、4、2 个宏步，分别对应 6、3、2、1 秒和 60、30、20、10 步基础推演上限。15 个联合动作、V1 评分、跟驰与出口准备策略及真实驾驶协议沿用 Fork/COW 冻结版本。后备检查仍先执行 0.5 秒候选动作，再最多推演 16 个宏步（8 秒）的制动保持轨迹。正式种子使用 6 秒、20 次串行搜索。

```bash
python -B -m src.j2_mcts \
  --variant v3-b --replay-backend fork \
  --traffic /path/to/development-archive \
  --sumo-binary /path/to/sumo-1.18.0 \
  --seed 44001 --search-seed 42 --driving-evaluation \
  --horizon-macros 6 --iterations 20 --output outputs/v3b-3s-44001
```

原生 V3-B 用 `--horizon-macros 12 --iterations 20 --fork-workers 8` 启用根节点并行。按合法动作原顺序将独立首访分成最多 8 路的批次，父进程按原顺序提交结果；后续依赖访问次数和分数的 UCT 与后备检查仍串行。用 `--fork-workers 1` 在相同配置下运行串行对照。原有 `--iterations 5 --fork-workers 8` 开发对照仍支持。Fork 模式的 `decisions.jsonl` 记录 `submitted_wall_s`（从决策开始到首个真实控制提交）和 `macro_wall_s`（含实际宏步执行）。

开发种子可加 `--ttc-exposure` 启用既有前车 TTC 暴露惩罚，与 `--fork-workers 1` 或 `--fork-workers 8` 配合使用。惩罚在推演回报中，对每个可测且 TTC 小于 1.5 秒的物理步累加 `0.1 × (1 − TTC / 1.5)`，总扣分为 `0.04 × min(1, 累积暴露)`。该开关默认关闭。硬失败回报与原有后备安全检查保持原样。

### V3-B 并行与 TTC 基线

闭环对照采用 6 秒时域、20 次推演、最多 8 路独立首访和前车 TTC 暴露惩罚。以下命令使用包含种子 48121 的 Medium 输入归档。

```bash
python -B -m src.j2_mcts \
  --variant v3-b --replay-backend fork \
  --traffic /path/to/development-archive \
  --sumo-binary /path/to/sumo-1.18.0 \
  --seed 48121 --search-seed 42 --driving-evaluation \
  --horizon-macros 12 --iterations 20 --fork-workers 8 --ttc-exposure \
  --output outputs/v3b-parallel-ttc-48121
```

## 结果文件

| 路径 | 内容 |
| --- | --- |
| `manifest.json` | 仓库提交、源码和输入指纹、评分配置、动作网格及计算预算。 |
| `status.json` | 各种子的运行结果及对应回合摘要。 |
| `<seed>/decisions.jsonl` | 根节点统计、后备检查、实际动作及搜索耗时。 |
| `<seed>/steps.jsonl` | 驾驶实例的逐步状态、控制和事件。 |
| `<seed>/summary.json` | 终止原因、通行时间、速度、TTC 及换道计数。 |

使用 `--driving-evaluation` 可额外记录稳定换道和实际超越。判定换道有效性需要同一驾驶前缀下的 LC/KEEP 配对分支。

核心入口在 [src/j2_mcts.py](src/j2_mcts.py)，后备检查在 [src/j2_mcts_safety.py](src/j2_mcts_safety.py)，分支恢复诊断入口在 [src/j2_branch_validate.py](src/j2_branch_validate.py)。此发布快照的 DAROM-TPR 源码提交为 `b75745433d99ccf9e05589c4a3473ac4e938c80c`。

[Apache License 2.0](LICENSE)
