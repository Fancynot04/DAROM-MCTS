# DAROM-MCTS

DAROM-MCTS 使用蒙特卡洛树搜索（MCTS）控制 SUMO 中的单辆 Ego。车辆从 Antwerp J2 的 O3 经 E75、E76、E77 驶向 D3。规划器读取实时 TraCI 状态，通过独立 SUMO 实例重放已执行的动作前缀，再评估候选动作。V3 使用同一仿真模型规划和驾驶，无需加载训练权重。

## V4 运行和评估协议

[训练配置](conf/j2-mcts-v4-a-lc5-250-train.json) 使用 `inputs/initial.pt`，训练 300 轮，每轮 2 局，共 600 局。每 25 轮（50 局）在 46401–46410 验证。训练输出目录为 `outputs/lc5-250`。[评估配置](conf/j2-mcts-v4-a-lc5-250-eval.json) 读取第 300 轮冻结权重，128 和 64 两档并行，每档使用相同的 22001–22050 共 50 个种子，每次决策最多 1200 微步。两档各自保留 `results.json`，总计 100 局。

### 采集频率与学习量

每轮两个主线环境使用同一份冻结权重，收齐本轮主线和已配置的分叉后统一训练。新一轮加载这次保存的模型，Adam 每轮重建。分叉和开发验证不占主线局数。调整轮长时，按轮号生成的随机序列和优化器重置次数也会变化。

顶层 `gradient_steps` 仅用于 `iterate`。默认 `"auto"` 沿用原抽样与分批规则，最后一个不足整批的批次也更新一次。指定正整数时要求 `fit.epochs=1`，每轮执行指定次数的完整批次。候选样本过多时，全历史模式优先抽新样本，过少时重新洗牌循环取用，重复取用计入回放统计。固定步数模式可能增加样本复用或只用部分新样本。

每轮 `update/training.json` 记录 `updates`、`cumulative_updates` 和 `next_batch`。第 N 轮训练前，用第 N−1 轮更新前后的两份网络给第 N 轮的新主线决策打分，跳过分叉和仅有价值标签的状态。每局先求均值，再对有数据的局等权平均。指标为搜索分布到网络分布的 KL（nat）及成功、失败价值的未加权均方误差。`delta` 为更新后减更新前，负数表示误差下降。首轮只有初始网络的分数，末次更新没有下一批时不推测效果。

`round-N/timing.json` 记录采集（含分叉）和训练保存耗时。运行目录的 `timing.json` 另列各次开发验证耗时，异步阶段可重叠，总时长使用 `wall_s`。

本训练模板的策略窗口为 50 轮（100 个主线回合），每轮历史权重乘以 `0.9^(1/5)`。下文回放参数表列出的是省略字段时的兼容默认值。

[运行默认值](conf/j2-mcts-v4-runtime.json) 由入口相对源码位置读取。实验文件显式填写的同名参数优先。训练默认 2 个环境，每环境 16 个搜索进程。正式评估中 `environments` 表示每档环境数，默认每档 1 个。单次运行的所有并发环境合计乘以 `search.workers` 不得超过 `max_search_workers`（默认 32）。此限制不含推理进程和其他作业，不保证机器独占。训练对照可以显式设为 3×10、4×8 或 2×12，异步返回次序可能影响轨迹。

配置了开发验证且训练环境数大于 1 时，默认异步验证。验证与主线、分叉共享同一批环境名额。每批验证用一个环境，固定本轮权重及哈希。下一批验证提交前等待上一批完成，退出前等待末批，异常会传递给主任务。设顶层 `"async_validation": false` 可恢复同步验证。单环境自动同步。开发验证不参与训练。

启动前可对训练或评估加 `--prepare-only`，在新目录中检查 `manifest.json` 的生效参数、检查点哈希和并发度。预检需要实际输入索引和权重文件，不启动 SUMO。训练模板已用 `checkpoint_hash` 锁定本组专家权重。更换初始模型时需同时核对路径和 SHA-256。运行成功后以输出根目录 `timing.json` 的 `wall_s` 统计实际总用时，重叠阶段的时间不能相加。并行时延受资源竞争影响，和历史串行延迟分开报告。

```bash
python -B -m src.j2_mcts_v4 --config conf/j2-mcts-v4-a-lc5-250-train.json --output outputs/lc5-250
python -B -m src.j2_mcts_v4 --config conf/j2-mcts-v4-a-lc5-250-eval.json --output outputs/lc5-250-eval
```

## V4-A 异步搜索与长期价值学习

V4-A 使用独立入口 [src.j2_mcts_v4](src/j2_mcts_v4.py)。V3-B 的入口和权重要求保持原样。V4-A 沿用 15 个联合动作、每 0.5 秒决策、每层最多 5 个 0.1 秒 SUMO 微步。路径深度由 `search.max_depth` 控制，默认 12 层。默认直接估值新叶子，可为根节点换道首访开启短推演。没有额外后备制动验证、TTC 奖励或强制 500 ms 截止。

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
| `Collision`、`Emergency Braking`、`Missed Exit` | (0, 1) | 树内任意深度排除直接导致硬失败的动作。树外短推演只影响估值。急刹按 SUMO 的本车紧急停车事件判定。 |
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

π 只按剩余动作的访问数归一化，`root_stats` 保留各动作的访问数和 Q，包括已排除的动作。根节点确认无解时，整条轨迹按失败处理，终局步的 S=0、F=1、S 权重为 1，之前各步按配置折扣，关闭失败衰减时同为 (0, 1)，S 权重为 1。终局步的 π 记为 null，训练时以零向量跳过该行策略损失。若未证明无解且没有有效访问，仍按 `no_valid_action` 中断，整回合不生成标签。

每次决策记录根节点标志 `dead_end`、本次新增无解节点数 `dead_end_nodes`、单次最多连续标记层数 `dead_end_max_propagation_depth`、被排除的根动作数 `dead_end_root_actions` 及其累计访问数 `dead_end_removed_visits`。确认根无解时若搜索次数和微步预算仍足够再尝试一个宏步，`dead_end_early_stop` 为真。汇总结果用 `dead_end_episodes` 单列回合数，碰撞仍按实际轨迹统计。

### LC5 250 秒融合验证

[离线示范配置](conf/j2-mcts-v4-a-lc5-250-expert.json) 和 [300 轮配置](conf/j2-mcts-v4-a-lc5-250-train.json) 均设定成功尺度 250 秒、失败尺度 null 和 c=0.5。此时下文公式中的所有失败折扣因子均为 1。换道首步后额外推演最多 2.5 秒，按实际额外时长和首步时长依次折扣 S。每个决策的 `lc_rollout_steps` 记录本次完成的额外微步数及各自次数。

1. 将原始 V3-B 示范回放归档放在 `inputs/expert`，保留 `manifest.json` 和 `expert/<seed>/{summary.json,decisions.jsonl}`。用 `python -B -m src.j2_mcts_v4 --config conf/j2-mcts-v4-a-lc5-250-expert.json --output outputs/expert` 按原顺序离线重拟合。该路径不加载任何旧权重。专家标签不依赖 c，专家检查点的 c 和 parent_hash 均为空。
2. 验货后，将新生成的 `outputs/expert/initial/model.pt` 作为 `inputs/initial.pt`，可用顶层 `checkpoint_hash` 锁定 SHA-256。沿用下文训练输入，通过 `--config conf/j2-mcts-v4-a-lc5-250-train.json --output outputs/lc5-250` 运行。附加 `--prepare-only` 仅在新目录写出清单。每轮保留权重及 `save_replay=true` 导出的 `update/replay.pt`（原始张量、来源、目标、轮次、抽样参数和模型哈希）。R300 开发验证后训练结束，正式评估使用文首的独立入口。

`fit.obs198_dropout` 默认 0。本组在两阶段均为 0.5，每次训练前向按样本独立将第 199 维实际加速度置零，其余值原样保留。随机流独立于洗牌及模型初始化，种子为 `fit.dropout_seed`（默认 20261215）加轮号，专家轮号为 0。配置写入 manifest，实际种子和遮蔽行数写入 training.json。原始 204 维输入、回放、推理与固定探针不受影响。

### 搜索与训练

每次决策优先派发根节点的首次访问。根指纹 `root_state` 与合法掩码均匹配时继承已执行动作的子树，已有访问计入覆盖率和 π。父进程按搜索先验从高到低并行派发尚未访问且未在途的合法根动作，每条首访路径只扩展一层。首访全部派发后，空闲仿真槽即可按 PUCT 沿已展开的分支深入，无需等其他首访全部回传。在途首访不重复派发，回传后才计入实际访问。若预算不足以补齐，按已有有效访问决策，未访问动作不判失败。

父进程为每条路径预留一次搜索和相应微步数，返回后按实际推进结算。首次访问与深入搜索共用当次预算，继承访问不扣预算。未扩展叶子在途时改选其他可用路径，完成或中断均撤销虚拟损失。独立推理进程满批或到达等待时间即返回。搜索结束前收齐在途结果，按有效访问数选择动作，并列时依次比较 Q 和原动作顺序。

每次成功复用子树时，先从叶向根对继承访问打一次折，再派发新搜索。未访问的边保持 0。已访问的边取 `N′ = max(1, round(N × reuse_visit_decay), 已折扣的子边访问数之和)`。最后一项保证父边访问数足以覆盖各子动作的保底次数。停在叶子估值的访问只经过父边，因此父边访问数可以更大。S、F 和 Q 的累计和均乘以 `N′/N`，均值不变。新访问按 1 次计入。未被排除的已访问动作按 `argmax(N)` 选择，策略标签为 `π(a) = N(a)/ΣN`，其余动作概率为 0。

共享两层 256 单元 ReLU 网络，策略头屏蔽非法项，价值头输出两个 Sigmoid 分量。示范预训练和策略迭代使用相同的标签。设 `d = T−t` 为距本回合终局的仿真秒数，`τs = speed_time_scale`，`τf = fail_decay_scale`。

| 已判定的结局 | S 目标 | F 目标 | S 损失权重 w |
| --- | ---: | ---: | ---: |
| 严格到达 | `exp(−d/τs)` | 0 | 1 |
| 碰撞、紧急制动、错过出口、停滞、超时或 DeadEnd | 0 | `exp(−d/τf)` | `exp(−d/τf)` |

每批的 S 损失为 `Σ wᵢ(S预测ᵢ−S目标ᵢ)² / Σ wᵢ`，若权重全为 0 则该项为 0。F 仍按所有样本的均方误差训练，策略交叉熵仅对有策略标签的样本取平均。以默认参数为例，失败前 20 秒的 F 目标和 S 权重均约为 0.368，失败前 80 秒均约为 0.018。F 表示按时间衰减的失败回报，不能直接解读为最终失败概率。

从终局或网络叶值向上回传时，每经过一条实际耗时 Δt 秒的边，先计算 `S ← S × exp(−Δt/τs)` 和 `F ← F × exp(−Δt/τf)`，再累计 `S−cF`，取访问均值作为 Q。最后一个宏步按实际微步数折算时长。硬失败证明与打分独立。逐轮继承权重，中断不生成样本。

策略迭代时 π、S、F 共用同一批状态，保留采集时的搜索分布和整条轨迹的终局标签，不按成败分层。当轮没有有效样本时停止并报错。每次启动独立建池，外部检查点只提供初始权重。以下两种模式互斥。

- **全历史回放**。设置顶层 `replay_volume=V`（正整数）和 `fit.epochs=1`，保留本次运行全部经验。当轮新增 N 个有效状态、此前有 H 个状态时，使用全部 N 个新状态，默认按轮龄加权无放回抽取至多 `min((V−1)N, H)` 个历史状态，合并打乱后分批更新。首轮只学习新数据一次。V 是总样本量相对新增量的上限。不同轮次的同一交通种子按独立轨迹保留。
- **滑动窗口**。未指定 `replay_volume` 时使用 `replay_rounds`（默认 10，含当轮）。每个 epoch 从窗口中无放回均匀抽取 N 个状态，设为 1 只使用当轮经验。

#### 回放衰减与策略窗口

以下两个顶层参数只允许在 `stage="iterate"` 时提供。全历史回放默认开启衰减和策略窗口。若要恢复原有的均匀抽样顺序和不限轮次的策略训练，请显式设置 `"replay_round_decay": 1.0` 和 `"policy_window_rounds": null`。

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `replay_round_decay` | 全历史 `0.9`，滑动窗口 `1.0` | 取值范围为 `(0, 1]`。只有全历史回放可设为小于 1 的值，影响三个头共同使用的历史样本。 |
| `policy_window_rounds` | `10` | 两种回放均可使用。设为正整数 W 后，仅最近 W 轮（含当轮）且有原始策略标签的样本参与策略训练。设为 1 时仅训练当轮策略，设为 `null` 时不限轮次。 |

设轮龄 `a = 当前轮次 − 采集轮次`。当衰减系数 `d < 1` 时，每条历史样本的权重为 `w = d^a`，抽取条数为 `min((V−1)N, H, round(Σw))`。按 Python 的 `round` 取整，允许抽取 0 条历史样本。用 `fit.seed` 派生的当轮随机流为各历史样本生成独立的 `u ∈ (0, 1)`，按 `a × log(d) − log(−log(u))` 从大到小无放回选取。若第 2 轮和第 1 轮各有 100 条样本，设置 `replay_volume=10`、`replay_round_decay=0.8` 时，第 2 轮使用全部 100 条新样本和 80 条历史样本。

策略交叉熵只按当前小批次中有策略标签且轮龄小于 W 的样本数取平均。超窗样本和无策略标签的 DeadEnd 终局行不计入分母。若整批均无有效策略标签，策略损失为 0，启用窗口时跳过该批的策略头更新。S 和 F 仍使用整批样本，沿用各自的损失权重及归一化方式。回放池保留原始标签。

#### 第三组：根节点换道短推演

`search.lc_rollout_macros` 为非负整数，默认 0 关闭。第三组设为 5。仅当合法左、右换道动作在根节点尚无访问且首步未终局时，同一仿真 worker 才继续推演最多 5 个宏步。每步用 V3 跟驰规则重新计算纵向加速度，横向意图保持为 0，保留已有换道请求。直行、已有访问的根动作和第 2 层及以后沿用原流程。

树中只保留 0.5 秒处的子节点。一次推理请求同时取得该节点的策略先验和推演终点的 S、F，推演已终局时只需要首步策略，价值直接取终局值。先按额外实际耗时分别用 `speed_time_scale` 和 `fail_decay_scale` 折回子节点，再按首步时长回传。首步硬失败参与 DeadEnd 剪枝。短推演期间的失败只折算 (0, 1)，该根动作仍可继续搜索。

每次首访按剩余预算能容纳的完整宏步数预留，最多 6 个宏步（30 微步，3.0 秒），返回后按实际微步数扣费。短推演不增加搜索次数或树深度。启用时每次决策的总预算不超过 1,200 微步。

#### 全历史实验配置（V4-A-DP-FR）

原有 dp-fr 冒烟、训练和评估模板均为第三组，设为 `c=0.2`、`search.lc_rollout_macros=5`。对照组可将后者设为 0 或省略该字段。两者均使用 `replay_volume=10`。冒烟配置沿用`replay_round_decay=0.9`、`policy_window_rounds=10`。请使用与当前时间尺度匹配的初始权重（成功 100 秒、失败 20 秒）。

复现历史实验 `734a34` 时，使用源码提交 `59f0facf0355416013f650675952456bc62a1e06` 和提交 `f668772` 中的原始配置模板。该实验使用 `c=1`、250 秒成功尺度、无衰减 F 和全历史均匀抽样。

| 配置 | 用途与输入 |
| --- | --- |
| [冒烟](conf/j2-mcts-v4-a-dp-fr-smoke.json) | 两轮各 1 回合，第 2 轮验证 1 回合。独立输出，不用于正式初始化。 |
| [训练](conf/j2-mcts-v4-a-dp-fr-train.json) | 从 `inputs/new_initial_100s.pt` 开始，300 轮 × 2 回合，训练种子 46101–46300。每 25 轮验证 46401–46410。 |
| [评估](conf/j2-mcts-v4-a-dp-fr-eval.json) | 读取 `outputs/train-c0.2/round-300/update/model.pt`，对 22001–22050 并行运行两档搜索，并与 `inputs/Native` 配对。 |

在远程仓库根目录运行。先将配置中的路径指向已准备的 SUMO 1.18.0 可执行文件、权重和数据。冒烟和训练共用 `inputs/traffic`、`inputs/medium-index.json` 和固定诊断集 `inputs/observations.json`。评估使用独立归档 `inputs/evaluation` 及其中的 `input-index.json`。这些外部输入不随配置发布。每次使用新的输出目录，若更改训练输出目录，需同步修改评估的 `checkpoint`。

```bash
python -m src.j2_mcts_v4 --config conf/j2-mcts-v4-a-dp-fr-smoke.json --output outputs/smoke
python -m src.j2_mcts_v4 --config conf/j2-mcts-v4-a-dp-fr-train.json --output outputs/train-c0.2
python -m src.j2_mcts_v4 --config conf/j2-mcts-v4-a-dp-fr-eval.json --output outputs/eval-c0.2
```

`episodes_per_round` 须整除种子池大小。每遍用 `fit.seed` 初始化的同一随机流重新打乱，示例的 300 轮恰好遍历 3 次。省略该字段时每轮沿用原始种子列表。`manifest.json` 中的 `spec.seed_schedule` 记录实际轮次顺序。

可选的 `validation` 在指定轮次更新后，用新模型、单环境、原搜索预算、无根噪声运行固定开发集。输出位于 `round-N/validation`，不进入训练和模型选择。开发种子不得与训练种子或正式保留集重叠。正式评估独立运行 `evaluate`，指定 `round-300/update/model.pt`、同样的 `search.max_depth=20` 和完整保留集，并行执行 128、64 两档。

迭代运行的 `manifest.json` 的 `spec` 和每轮 `update/training.json` 的 `replay` 都记录生效的 `replay_round_decay` 与 `policy_window_rounds`。训练日志顶层 `samples` 和 `policy_samples` 分别只计当轮新增样本和其中带原始策略标签的样本。`replay.sources` 按采集轮次记录模型哈希、回合种子、终局、样本数及该轮样本的累计抽取总次数。`replay.epochs` 记录实际更新步数、新旧样本数和失败样本数，其中 `policy_samples` 只计该 epoch 抽中且通过策略窗口筛选的有效策略样本。`pool_dead_end_samples` 包含池内所有 DeadEnd 轨迹的全程状态。

可选顶层 `probes` 指向固定观测 JSON，含 `version`（观测版本）及 `states` 数组。每条提供 `seed`、`obs`、布尔掩码 `legal`。风险样本另填 `lead_s` 和布尔值 `failed`，成功对照使用对应失败样本的提前秒数。换道样本另填 `side`（1 右、2 左）。禁止正式保留种子。首轮同时测量初始权重，逐轮在 `update/probes.json` 记录两类状态的 S/F 均值、F 的 AUROC、目标方向概率、策略熵和上一轮到当前轮的 KL。固定训练轨迹用于诊断遗忘，泛化表现单独看开发集。

训练和评估的 `results.json` 按已提交决策统计深度、超过 12 层的比例、深度触顶比例、根覆盖率和允许换道时访问过横向动作的比例。深度直方图只统计本周期完成的路径，`selected_depth_histogram` 只计首动作与最终选择相同的路径。根覆盖率和横向访问包括继承访问。

以下为历史三档实验，当前协议见文首。第一版实验采用上述 204 维观测和六种任务终局。主组取 `c=1`，失败回报为 −1。消融组取 `c=0`，失败回报为 0。两组都训练 S 和 F，使用同一份 V3-B 预训练权重初始化，分别迭代，在相同交通种子和搜索预算下配对评估。比较严格到达率、碰撞率、双方均到达时的行程时间和决策时延，单列无有效动作及计算中断回合。

| 第一版实验分组 | 训练采集 | 评估 128 次 | 评估 64 次 | 评估 32 次 | 总回合数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 主组 `c=1` | 200 | 50 | 50 | 50 | 350 |
| 消融组 `c=0` | 200 | 50 | 50 | 50 | 350 |
| 合计 | 400 | 100 | 100 | 100 | 700 |

共享的 V3-B 示范预训练单独计数。每组 `iterate` 的 `rounds × len(seeds)` 应为 200。中断回合计入采集次数，实际可训练的完整回合数另报。两组在每档搜索上限下均使用同一批 50 个 Medium 保留种子（22001–22050），每个种子各跑一次。300 个评估回合覆盖 50 个不同交通场景。保留种子不用于预训练或训练采集。

#### 500 ms 决策时延验证

每组固定模型权重、仿真并行度、推理参数和环境并发数，并行评估 128 和 64 次搜索上限。每次决策仍最多消耗 1,200 个 SUMO 微步。每档 `results.json` 中的 `mean_completed_searches`、`mean_microsteps` 和 `reached_search_limit_fraction` 分别给出已提交决策的平均实际搜索次数、平均微步数和达到搜索次数上限的比例。

计时从开始读取当前观测到首次提交本车动作。500 ms 是统计阈值，不强制截断搜索。每组每档汇总所有实际提交的决策，报告样本数、P95、P99、最大值（单位秒）、按时比例（≤500 ms）、超时次数及比例（>500 ms）。无提交的决策不计入分母，空样本的时延和比例记为空。对照各档的到达率、碰撞率、无有效动作和计算中断情况解读时延。

仅在 `iterate` 的在线采集阶段加入根节点狄利克雷噪声。两组每次决策都在当前合法动作上抽取一次 `η ~ Dirichlet(α, …, α)`，根节点 PUCT 用 `(1−ε)P + εη`。默认 ε 为 0.15，α 为 0.3。复用子树时保留网络先验，访问打折后重新抽样。更深节点、V3-B 示范回放和评估均不加噪声。实际动作仍按有效访问次数选择。

训练随机种子、轮次和交通种子共同确定每回合的噪声序列。每条决策的 `root_stats` 同时记录网络先验 `prior` 和搜索先验 `search_prior`，`manifest.json` 记录生效的噪声参数。异步分支返回顺序仍可能影响搜索结果。

### 运行接口

在 Linux 的单线程 Libsumo 1.18.0 父进程环境使用，仍需匹配的 SUMO 1.18.0 可执行文件。独立仿真环境各自建树，分别启动分支和推理进程。实验前应按项目要求确认参数并登记。配置文件为 JSON，输出须为新目录。

```bash
python -B -m src.j2_mcts_v4 --config /path/to/run.json --output /path/to/new-output
```

仿真阶段需要 `stage`、`contract`、`binary`、`traffic`、`traffic_index` 和 `seeds`（交通种子列表）。`iterate` 和 `evaluate` 的 `environments` 可继承运行默认值。可选 `wall_seconds` 限制单回合墙钟时间。交通归档使用 V3 Medium 格式，校验配置、路线和种子。下表列出各阶段的额外字段。

| stage | 输入及输出 |
| --- | --- |
| `expert` | `expert` 指向含各交通种子目录的已完成 V3-B 归档。按 `decisions.jsonl` 回放，核对 `summary.json`、步号和终局。仅以 `verified_feasible` 的已执行动作监督策略。配置 `fit`，输出 `initial/model.pt`。 |
| `iterate` | `checkpoint` 指向初始模型，另传 `rounds`、`search`、`fit`。可选回放、种子轮换、根噪声、固定观测和开发验证设置见上文。每轮生成 `round-N/update/model.pt` 和训练损失。不同 c 使用独立运行目录。 |
| `evaluate` | 传 `checkpoint` 和基准 `search`（`searches=128`、`microsteps=1200`）。一次运行并行生成 `search-128/` 和 `search-64/` 两套结果。可用 `native` 指向同种子 Native 归档，只在双方到达时计算行程时间差。 |

三个阶段的 `manifest.json` 均在 `spec.search` 写入下列生效值，省略时使用默认值。示范预训练只使用两个时间尺度，无需提供搜索预算。

| search 字段 | 默认值 | 约束与作用 |
| --- | ---: | --- |
| `c` | 0.2 | 有限非负数，可取小数。控制 Q 中 F 的扣分系数。 |
| `speed_time_scale` | 100.0 | 有限正数，单位秒。控制成功目标和 S 回传。 |
| `fail_decay_scale` | 20.0 | 有限正数（秒）或 null。null 表示所有失败状态的 S=0、F=1、S 权重为 1，树边及换道短推演均不折扣 F。 |
| `reuse_visit_decay` | 0.3 | 范围 (0, 1]，取 1 保留全部继承访问。 |

配置兼容旧字段 `search.success_tau_s`，与 `speed_time_scale` 只能填一个。训练记录和检查点保存两个时间尺度。加载时检查尺度是否一致。旧检查点缺少成功尺度时按 250 秒读取，缺少失败尺度时提示旧 F 未折扣。建议用同一组新尺度从 `expert` 生成初始模型，再迭代和评估。不同 c 或时间尺度的经验不能混入同一回放池。

- `iterate` 和 `evaluate` 的 `search` 合并默认值后需要 `workers`（8/10/12/16/32）、`searches`（基准 128）、`microsteps`（基准 1200）、`exploration`、`virtual_loss`、`batch_size`（推理批量）和 `wait_ms`（首个叶子开始等待的毫秒数）。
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
