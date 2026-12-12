# DAROM-MCTS

DAROM-MCTS 使用蒙特卡洛树搜索（MCTS）控制 SUMO 中的单辆 Ego。车辆从 Antwerp J2 的 O3 经 E75、E76、E77 驶向 D3。规划器读取实时 TraCI 状态，通过独立 SUMO 实例重放已执行的动作前缀，再评估候选动作。V3 使用同一仿真模型规划和驾驶，无需加载训练权重。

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
