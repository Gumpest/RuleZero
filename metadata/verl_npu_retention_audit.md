# verl_npu 保留建议与依赖审计

审计日期：2026-12-03。审计对象：`verl_npu` 公共框架及用户指定的四个 proposer 包。仅新增本报告和文件清单，没有删除、迁移或修改训练代码，没有启动训练。

## 1. 建议

保留整个 `verl/`、四份 proposer 源码与配置、根目录共享训练启动脚本、两份 ARC 公共脚本、安装依赖与许可证。四份 proposer 是独立实验实现，互不导入；保留旧包不是新包运行的要求，但对保留基线与实验对照很有价值。其体积很小，暂不值得通过合并代码来节省空间。

真正应单独管理的是 `runs/` 和 checkpoint。全目录 `du` 约 5.7 TiB，根目录 `runs/` 约 5.3 TiB，visual reward 包内约 444 GiB。`data` 是指向 `../verl-arc/data` 的绝对路径软链接，以上体积不包含链接目标的数据。

推荐源码文件清单：`verl_npu_core_files.txt`，路径相对于 `verl_npu/`。共 **658 个文件，实际文件内容合计 6.23 MiB**；包含四个包的测试和两份已修改的公共框架测试，不含外部依赖、Git 历史、大数据、权重、缓存与示例图片。保留全部 `verl/` 是为了覆盖 Hydra、动态加载与后端依赖；这里没有尝试进一步裁剪框架内部模块。

| 目录 | 推荐保留文件数 | 文件内容体积，含包内测试/文档/配置 |
| --- | ---: | ---: |
| `verl` | 445 | 4.455 MiB |
| `proposer` | 35 | 0.258 MiB |
| `proposer_arc_raven` | 48 | 0.383 MiB |
| `proposer_arc_raven_math` | 56 | 0.501 MiB |
| `proposer_arc_raven_math_visual_reward` | 59 | 0.528 MiB |

四份 proposer 合计 1.67 MiB。

## 2. 四份 proposer 的实际差异

以下以当前源码和 `rsi_vlm.json` 为准，README 部分描述已过时。

| 包 | 实现能力 | 当前默认配置 | 保留价值 |
| --- | --- | --- | --- |
| `proposer` | ARC planner/coder/solver，BARC grounded v3，顺序 proposer/solver 更新 | Qwen3.5-9B；ARC；3 轮；每轮 4000 候选 | ARC 基线 |
| `proposer_arc_raven` | 在 ARC 能力之上增加 I-RAVEN-Mesh DSL、生成/校验及 MathVista 验证 | Qwen3.5-27B；当前仅启用 I-RAVEN-Mesh；MathVista testmini 验证 | RAVEN 单任务与较大模型实验 |
| `proposer_arc_raven_math` | 增加 DynaMath DSL、可信 renderer、自由度审计及多任务混合 | Qwen3.5-4B；ARC/RAVEN/DynaMath；训练比例 1:4:4 | 三任务常规奖励对照 |
| `proposer_arc_raven_math_visual_reward` | 增加 ARC 文本/视觉配对评分与 visual bridging reward | Qwen3.5-9B；三任务；训练比例 1:1:1 | 视觉桥接奖励主实验 |

visual reward 对 ARC 使用 `4 * a_v * max(a_t - a_v, 0)`；RAVEN/DynaMath 的生成奖励仍采用成功率相关规则。因此它不能直接替代前三个实验的历史实现。其新增 `arc_prompts.py`、`arc_scoring.py` 必须保留。

数学包与 visual reward 包的 43 个共同顶层文件中有 31 个逐字相同，另有 12 个不同；visual reward 额外增加 2 个文件。重复代码可以将来重构为公共库，但不能在现有结构下直接删除某个包内的副本。

## 3. verl_npu 内必须保留的部分

| 路径 | 必要原因 |
| --- | --- |
| `verl/` 整体，排除 `__pycache__` | PPO/GRPO、Ray、多模态数据集、rollout、Megatron、checkpoint 与 Hydra 配置。只复制 proposer 无法运行。 |
| `ray_platform_qwen3_5_9b_arc_megatron.sh` | 四份正式 `train.sh` 共用此启动脚本；脚本名字含 9B，但实际模型由实验配置设置。 |
| 四份 proposer 的全部顶层 `*.py` | 任务管线、生成、验证、记忆、奖励、训练与恢复；启动协议会校验全部顶层 Python 文件。 |
| 四份 `rsi_vlm.json`、`train.sh`、`agent_loop.yaml` | 正式入口、实验参数与动态 agent loop 类注册。 |
| `examples/data_preprocess/arc_agi.py` | ARC 图像/文本导出助手，并被四份实验的源码协议校验。 |
| `examples/reward_function/arc_symbol_reward.py` | ARC exact 解析及混合奖励，部分包通过文件路径动态加载。 |
| `setup.py`、`pyproject.toml`、`requirements*.txt` | 安装及环境信息。GPU 与 NPU 依赖不要混装，按实际环境选择。 |
| 根 README、LICENSE、Notice.txt | 包装元数据、使用说明、许可证；安装脚本会读取 README 与版本文件。 |

四包内部文件建议按职责整组保留：

- 训练接入：`main_ppo.py`、`trainer.py`、`verl_client.py`、`cached_agent_loop.py`、`rl.py`。
- 轮次与状态：`evolve.py`、`rounds.py`、`pipeline.py`、`memory.py`。
- ARC：`arc.py`、`prompts.py`、`barc_grounding.py`、`verify.py`、`sandbox.py`、`sandbox_worker.py`。
- RAVEN 包及后续包：全部 `raven*.py`、`task_adapters.py`、`prompt_types.py`、`mathvista.py`、`reward.py`。
- 两份数学包：全部 `dynamath*.py`，特别包括通过子进程加载的 worker 和 renderer。
- visual reward：`arc_prompts.py`、`arc_scoring.py`，以及该包经过修改的 `arc.py`、`pipeline.py`、`reward.py`、`rl.py`、`verl_client.py`、`task_adapters.py`。
- 预检、文档、维护：`preflight.py`、`check_dataset.py`、包 README、requirements、tests、runtime_env.yaml。它们不一定每次训练都执行，但体积很小，建议保留。

当前 `verl/` 有本地改动，不能用普通上游安装包替代而假定行为一致：

- `verl/trainer/ppo/ray_trainer.py`：加入 batch/repeat 扩展点，保留各样本采样 temperature。
- `verl/utils/dataset/rl_dataset.py`：多模态超长输入的预检查。
- `verl/workers/rollout/llm_server.py`：取消调用时同步终止引擎请求。
- `verl/workers/rollout/vllm_rollout/vllm_async_server.py`：同步清空多模态缓存。
- `verl/trainer/runtime_env.yaml`：运行环境设置。

当前 Git HEAD：`0f6e814a22283093fd166e8d369c5438a243d06a`。四个 proposer 目录、两个 ARC examples 文件等仍是 Git 未跟踪文件；保留 Git 历史并不能替代保留当前工作目录内容。

## 4. 项目外的小型必要依赖

具体文件列在 `verl_npu_external_dependencies.txt`，路径相对于工作区。该清单不包含任何模型分片或验证数据。

| 路径 | 必要范围 |
| --- | --- |
| `utils/datazoo/BARC/seeds/common.py` | 所有包的实验协议都读取并校验；ARC sandbox 使用的可信 helper。位置在 `seeds/` 内。 |
| `utils/datazoo/BARC/seeds/*.py` 中 162 个手写 seed | `barc_v3` proposal 必需，当前 `proposer` 启用。其他包当前 native/RAVEN/DynaMath 出题不依赖这些 exemplars。 |
| `utils/I-RAVEN-Mesh/I-RAVEN/` 及其许可证/依赖说明 | 三个带 RAVEN 的包需要。源代码按固定版本校验，生成器代码本身很小。无需保留生成出的海量题目。 |
| 选用模型目录内 tokenizer、vocab、merges、chat template、config 与 processor 配置 | 即使模型分片另存，也建议保留这些资产以固定输入协议，尤其 `tokenizer.json`、`chat_template.jinja`、`preprocessor_config.json`。 |

`proposer` 还需要 ARC 验证 parquet；另三个包需要 MathVista testmini 原始 parquet。它们属于数据，可以独立存储，但应保留数据版本、来源、校验值和访问路径。DynaMath renderer 在包内，不依赖官方 DynaMath 题库。

## 5. 可以不放入四个 proposer 的核心备份

| 项目 | 建议 |
| --- | --- |
| 根 `recipe/` | 四份 proposer 没有运行时导入此目录。这里的其他算法实验可独立归档；保留原仓库开发用途时也可整份保留。 |
| 根 `docs/`、`docker/`、`.github/` | 训练运行不要求。部署镜像、上游开发与查文档时有用。 |
| 根 `examples/` 除两份必需 ARC 文件 | 其他算法样例可选；别直接删除整个 examples。 |
| 根 `scripts/` | 训练入口不直接调用；模型转换、checkpoint 迁移、查看 rollout 时有用，推荐作为维护工具归档。 |
| 根 `tests/` | 不参与训练。建议保留，至少保留与本地框架改动相关的回归测试。 |
| `.git/` | 运行不需要；建议保留用于追溯，当前约 14 MiB。 |
| `.agent/`、`.agents/`、`.claude/`、`.codex/`、`.gemini/`、`.trae/`、`.vscode/` | 工具/编辑器配置，运行不需要。 |
| 两份数学包的 `res.png` | 两份内容完全相同，每份约 1.50 MiB，没有找到代码或文档引用；可作为示例图单独归档。 |
| `proposer_arc_raven/train27b.sh` | 与同目录 `train.sh` 逐字相同，保留一份入口即可；模型大小来自 JSON。 |
| `proposer_arc_raven_math/train4b.sh` | 仅将公共脚本改成不存在的 `ray_platform_qwen3_5_4b_arc_megatron.sh`。当前应以正式 `train.sh` 为准；该替代入口可单独处理。 |
| 根 `run.sh` | 旧的单数据集训练快捷入口，不被四个 proposer 调用。 |

根目录另有近期的 multimodal difficulty 实验，不属于这四份 proposer 的运行依赖。若还要保留这一实验，应成组保留：`run_qwen3_5_9b_multimodal_difficulty.sh`、`examples/data_preprocess/prepare_multimodal_difficulty.py`、`examples/generation/multimodal_difficulty.py`、`examples/reward_function/multimodal_difficulty_reward.py`、对应测试、`verl/trainer/runtime_env_shared_fs.yaml`，以及启动脚本实际引用的外部 `.runtime_deps/verl_npu/kernels_0_10_5`。不能因为它没有被 proposer 导入，就判断它对整个项目没有价值。

## 6. runs 中哪些值得保留

代码备份可以排除完整 runs；实验结果归档应先提取记录。恢复训练则需要保留对应轮次数据、轨迹、记忆及完整 checkpoint，两种用途需要的产物不同。

建议每个需要保留结论的实验至少归档：

- `experiment.json`：最终设置和源码/数据校验值。
- `validation_summary.json`、`validation_lengths.json`，以及需要复核的逐题验证结果。
- 每轮 `source.json`、`ready.json`、`manifest.json`、`export_summary.json`、`*_protocol.json`。
- 数学混合实验的 `train_mix_summary.json`、`freedom_contract_summary.json` 等审计汇总。
- 有需要时保留 `proposer_train.json`、`difficulty.jsonl`、候选程序与接受题目，用于分析奖励和生成分布；这些可能很大。
- 有效运行的 Hydra `.hydra/config.yaml` 和 `overrides.yaml`；根 `outputs/` 总共只有约 2.6 MiB，全部清理节省空间很少。

visual reward 实验实际内容，按文件内容字节统计：

| 类别 | 约占体积 |
| --- | ---: |
| checkpoints，含模型/优化器等 | 414.07 GiB |
| Solver 轨迹 | 10.39 GiB |
| Proposer 轨迹 | 0.46 GiB |
| JSON/JSONL，含题目、图片编码和 memory | 18.08 GiB |
| parquet | 0.27 GiB |

`task_memory/` 自身约 2.79 GiB。不要按扩展名把所有 JSON 都视作小配置，也不要只排除 `*.safetensors`：Megatron optimizer 的 `*.distcp` 同样很大。

代码归档常用排除项：`runs/`、`checkpoints/`、`ckpts/`、`outputs/`、`wandb/`、`__pycache__/`、`.pytest_cache/`、`*.pyc`、模型分片、生成数据。仅在旧实验不需要恢复时，才把相关轨迹和记忆放入可清理范围。

## 7. 已核对的问题与验证范围

- 对四个包的顶层 Python 文件做了 AST 导入分析，没有缺失的包内相对导入，也没有四包之间的运行时代码导入。
- 已核对 `train.sh`、Hydra 配置、动态 agent loop、按文件路径加载的 reward/preprocessor、sandbox 子进程与外部生成器；这些动态依赖不能仅凭 import 列表删除。
- 初始打包前源码与四个对应主实验 `experiment.json` 的全部记录哈希一致：ARC 24 个、RAVEN 47 个、math 54 个、visual reward 56 个文件均没有缺失或变化。该检查不代表运行环境、全部未登记源码或大数据完全一致。
- `proposer/README.md`、`evolve.py` 和 `check_dataset.py` 仍引用缺失的 `evolve.json`/`evolve_barc_v3.json`；目前正式 main_ppo 默认读取 `rsi_vlm.json`。部分包内测试也引用旧配置。归档时应以当前入口为准，并保留报告中的缺失说明。
- 多处配置和数据链接使用绝对路径。迁移机器后要更新路径，开启新实验输出目录；旧实验恢复有严格的配置/源码一致性校验。
- 本次验证为静态依赖、文件存在性、目录体积、逐字比较与实验源码哈希核对；没有运行训练或测试套件。

## GitHub 上传布局更新

依赖目录现为 `utils/`，上传副本的训练/评测路径已同步调整，四份配置改为相对仓库根目录的路径。原项目、原压缩包与历史实验记录保持原样。初始审计中的哈希与体积统计对应改名前的源码；当前文件状态以 `file_manifest.json` 和 `SHA256SUMS` 为准。
