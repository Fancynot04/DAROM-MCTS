# DAROM-MCTS

DAROM-MCTS 使用蒙特卡洛树搜索（MCTS）控制 SUMO 中的单辆 Ego。车辆从 Antwerp J2 的 O3 经 E75、E76、E77 驶向 D3。规划器读取实时 TraCI 状态，通过独立 SUMO 实例重放已执行的动作前缀，再评估候选动作。V3 使用同一仿真模型规划和驾驶，无需加载训练权重。

## V3 变体

| 参数 | 根节点决策 |
| --- | --- |
| `--variant v3-a` | 筛掉首个宏步内出现硬失败的候选，优先选择平均回报最高的动作，再按访问次数打破平局。 |
| `--variant v3-b` | 沿用 V2 的访问次数优先排序，实施动作前单独推演候选及其后续制动保持轨迹。 |
| `--variant v3-c` | 在 V3-B 的基础上加入 `−5 m/s²` 纵向候选，并允许同等强度的后备制动。 |

三个变体默认每个根节点执行 20 次 UCT 推演，时域为 12 个宏步（6 秒），使用确定性跟驰与出口准备策略补全推演。每个宏步由五个 0.1 秒仿真步组成，持续提交纵向动作，并在第一步提交横向意图。所有 V3 变体使用串行搜索，`--variant v2` 可用于基线对照。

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

## V3-B Fork/COW 与 Double DQN 根节点引导

Fork/COW 源码来自已冻结的 DAROM-TPR `39f7c157ec47a5b40ab2a36ccca954c0d39663fb`。使用 Linux 单原生线程的 libsumo 1.18.0，每次推演只启动和回收一个 Fork 子进程。所有模式保留五档加速度与三种横向意图的 15 个联合动作，物理步长 0.1 s，每 0.5 s 决策一次，跟驰 Rollout 时域 6 s。V1 评分与 V3-B 后备检查使用原有实现。

| 模式 | 根节点搜索和采集 |
| --- | --- |
| `baseline` | 原 V3-B，默认关闭学习与新增日志。加 `--collect-experience` 可收集完整基线体验。 |
| `shadow` | 用 Q 值预测候选集合，原 V3-B 搜索和驾驶照常执行。 |
| `guided` | 按合法动作的 Q 排序调整根展开优先级，UCT 的统计量、评分和后备机制继续按原协议工作。 |
| `pruned` | 保留合法 Q Top-K，加上受保护动作。K 支持 3、5、8 和 all。 |

保护项包括 −4 m/s² 制动保持、换道等待或执行期间的 −2 m/s² 与 0 m/s² 保持动作，以及沿必要换道方向的制动与 0 m/s² 动作。横向保持沿用已在途请求，遵循现有执行器状态。首次后备选择沿用最多六次检查的上限。保留动作均没有可行证据时，按原动作顺序重新开启当轮被剪动作，使用同一个短后备轨迹检查。找到首个可行证据或触及截止时间即停止。若完全缺少可行证据，沿用 V3-B 的风险最小化规则并记录状态。实际额外推演次数由 `backup_probes` 给出。每个根独立重建，`--rl-explore`（剪枝模式默认 0.10）以固定种子的独立随机流恢复原顺序的完整根搜索，训练数据也可混入同期基线回合。

### 无延迟观测和执行数据

`j2_mcts_live_v1` 共 198 维。观测只在真实宏步边界采集。与 DAROM 的 31×3 观测共用车身坐标投影、近邻筛选和空间排序，保留 J2 已有的路线位置、当前控制状态、车道关系和前后车测量。这个网络的输入不包含延迟快照、历史堆叠、搜索回报、安全轨迹或未来车辆状态。

| 维数 | 特征及变换 | 用途 |
| ---: | --- | --- |
| 5 | 车道内位置 ÷ 1000 m、Ego 速度 ÷ 30 m/s、车道号 ÷ 5、路线索引 ÷ 4、是否位于内部连接道 | 标识物理位置、速度和可执行车道状态。 |
| 2 | 到 D3 目标点的剩余路线距离 ÷ 1000 m、所需带符号换道数 ÷ 5（不可达占位为 1.2） | 提供任务进度与必要换道方向，包含可映射的内部连接道。 |
| 8 | 横向位移 ÷ 1.6 m、横向速度 ÷ 1 m/s、请求阶段、请求方向、请求余时（秒，上限 1）、物理阶段、目标车道（车道号加一再 ÷ 6，0 表示无目标）、恢复标记 | 区分请求与物理执行并识别在途换道。两个阶段字段按阶段映射到 0、0.33、0.67、1。 |
| 18 | 当前、左邻、右邻车道各有前后两个槽。每槽为净间隙 ÷ 100 m、相对速度 ÷ 30 m/s、状态（1 有车、0 窗口内无车、−1 不可测） | 显式给出当前及候选目标车道的前后车。 |
| 150 | 半径 50 m 内最多 30 辆其他周车。每槽为纵向相对位移 ÷ 50 m、横向相对位移 ÷ 20 m、纵向相对速度 ÷ 30 m/s、同路车道号 ÷ 5（异路 −1）、存在位。缺槽全零。 | 描述其余交通，已作为前后车入槽的车辆从通用列表排除。位移、间隙和相对速度比例值裁剪到 [−1, 1]。 |
| 15 | 固定联合动作顺序的布尔合法掩码 | 区分当前允许的动作与网络或安全筛选。 |

`experience.jsonl` 每行是一条实车仿真宏步。记录当前与后继观测、合法掩码、建议和实际搜索掩码、N/Q、后备证据、网络推荐、交给控制器执行的动作 ID、第一物理步的执行记录、终止原因和耗时。N=0 的动作 Q 为空，未探查的后备证据保留为未知。终局后继观测为空且不 bootstrap。诊断截断保留有效后继。决策前判定的终止及其奖励归到前一个真实执行动作。

### 训练与奖励

网络结构为 `198 → 256 → 256 → 15`，两层 ReLU，每个网络 120,591 个参数。独立 PyTorch 进程维护 Online、Target 和 Replay，目标网络按更新步数硬同步。训练端可选 CUDA。仿真进程仅加载发布的 JSON 权重，以 Python 完成一次根节点前向；Fork 父进程拒绝导入 PyTorch 的运行环境。

1. **排序预训练**使用通过人工验收的高预算基线体验文件。验收 JSON 填写 `iterations`、`experience_sha256` 列表和 `evidence`。仅比较各合法动作均有访问的根，按不同 MCTS 平均值构造动作对并使用 pairwise logistic loss。参考预算等搜索次数实验确认后再填写。
2. **离策略 Double DQN**用实际执行动作填充 Replay。在有效后继状态上，Online 在合法集合内取 argmax，Target 计算该动作的价值。目标为 `r + gamma * Q_target(s_next, argmax_legal Q_online)`，终局目标为 `r`。剪枝掩码只用于数据审计。预训练只做排序初始化，TD 更新使用独立的实车仿真奖励。

原 DAROM 使用位置、车道、速度和周车观测，J2 的历史奖励还包含效率、前车 TTC、路线准备、合流及终止项。每 0.1 s 的稠密效率与路线项会随驾驶时间累计，合流项可能在道路连接时触发。原批次也出现过零物理换道和同一奖励下效率与安全不同方向的变化。审计时应把终止类别、自然连接和主动换道分别计数。

本轮保留当前环境奖励的逐物理步实测和作为审计字段。拟定的 Double DQN 宏步目标由实际耗时成本、前车风险暴露成本和一次性终止奖惩组成。前车风险积分使用 `0.1 * max(0, 1 - TTC / 1.5)`，存在有效且正在接近的前车 TTC 时计入。奖励权重由外部 JSON 明确提供 `time_cost_per_second`、`front_risk_cost_per_second` 和 `terminal_rewards`，后者包含 Arrived、Collision、Emergency Braking、Missed Exit、Stalled 和 Timeout。折扣按 0.5 s 决策周期指定。首次定权前应在固定轨迹上比较成功、碰撞、迟到式漏出口、正常排队和无谓停车的累计回报排序。

### 复现入口

以下命令使用开发输入与未训练的诊断网络。Linux 中的 Python 环境须能加载已安装的 libsumo 1.18.0。若绑定在独立目录，可添加 `--libsumo-path /path/to/binding`。命令假定已创建忽略目录 `tmp/ai/rl-smoke`。

```bash
python -B -m pytest -p no:cacheprovider --basetemp tmp/ai/rl-smoke/pytest -q
python -B -m src.j2_mcts_dqn init --seed 42 --output tmp/ai/rl-smoke/q.json
python -B -m src.j2_mcts --variant v3-b --replay-backend fork \
  --traffic /path/to/development-archive --traffic-index conf/j2-mcts-development.json \
  --sumo-binary /path/to/sumo-1.18.0 --seed 44001 --search-seed 42 --max-decisions 3 \
  --rl-mode shadow --rl-top-k 3 --rl-checkpoint tmp/ai/rl-smoke/q.json \
  --output tmp/ai/rl-smoke/shadow
```

去掉三个 `--rl-*` 选项并使用新输出目录可对照冻结基线。开发模式下可加 `--development-budget --iterations 5` 或 `10`，显式修改该回合搜索预算。基线、Shadow、Guided 或 Pruned 的经验采集可传多个开发 `--seed` 并指定 `--episode-workers 8`，运行八个独立进程、各一棵串行 UCT。正式保留种子 22001–22050 的驾驶入口拒绝经验采集与学习开关，训练入口也拒绝这些回合。批量调度与单进程输出各自保留清单和子进程日志。

后续 A–H 矩阵比较同种子相同预算的驾驶质量、树深、实际耗时和安全重开频次，并单独审计唯一可行避险动作、必要路线动作及高价值换道动作是否被剪。随机剪枝与规则剪枝保留为对照组设计。高预算参考留待搜索预算实验验收。
