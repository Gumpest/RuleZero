# Qwen3.5 ARC + I-RAVEN-Mesh 自进化：单个 verl 训练任务

这是从 `verl_npu/proposer` 隔离出来的实验包；它不要求修改原 `proposer`、
平台启动脚本或 `examples/reward_function`。新目录自己的 `train.sh`、agent loop、
reward 和配置均指向 `proposer_arc_raven` 包。

同一个 Qwen3.5-9B 承担 planner、coder 和 solver，采用 AZR 式共享策略训练。
当前策略出题后，冻结参数完成 solver 试解；随后先更新 proposer，再复用同一批
试解轨迹更新 solver。两者是共享 actor 的两个顺序 optimizer step。
所有推理复用 verl 管理的 vLLM replicas。

## Ray 平台启动

在已有 Qwen3.5 / Megatron / vLLM 训练环境中，把平台任务命令设为：

```bash
bash verl_npu/proposer_arc_raven/train.sh
```

这是唯一支持的生成与训练入口。它直接运行 `python3 -m proposer_arc_raven.main_ppo`，不执行
`ray job submit`，也不启动独立推理服务。平台负责提交一次任务；任务内部由 verl
创建 rollout replicas，并由 `VerlClient` 统一完成 proposer 和 solver 采样。
`train.sh` 当前设置为 4 节点 × 8 卡、训练 TP4/PP2、rollout TP2。
不同资源配置沿用环境变量，例如 `NNODES`、`NGPUS_PER_NODE`、`train_tp`、`train_pp`、`gen_tp`。
任务 driver 需能访问现有 Ray 集群及共享模型、BARC helpers 和输出目录。
在已启动 Ray 的平台 worker 内运行时，入口默认以 `RAY_ADDRESS=auto` 连接现有集群。
`http://...` Dashboard 地址只用于 job submission，保存在 `RAY_JOB_ADDRESS`；
它不能直接交给 `ray.init()`。已有的非 HTTP `RAY_ADDRESS` 会保留。

不传 `arc_config` 时默认使用 I-RAVEN-Mesh 单任务训练、MathVista OOD 验证配置
[rsi_vlm.json](rsi_vlm.json)：

- 原始权重：`utils/modelzoo/Qwen3.5-9B`。
- 默认 3 轮；I-RAVEN-Mesh 每轮生成 1,600 个首稿候选，每题 8 次试解，
  保留正确次数为 1–6 的题。
- validation 不再使用 ARC：固定采用带公开标签的 MathVista testmini 1,000 题，
  使用数据集自带的 answer-type-aware `query` 和原始图片。
- 每轮目标至少 400 道、最多 1,600 道，每家族最多 8 道；低于目标会告警，
  过滤后不足一个训练 batch 才会停止。
- BARC 默认每轮 12 个 solver GRPO step；solver prompt batch 根据题量取 32 或 64，
  每题复用 8 条试解轨迹，mini batch 为 32 × 8 条轨迹。
- Solver 输入上限 16,384，输出上限 49,152；thinking 开启、temperature=1、top_p=1、top_k=-1。
- Planner/coder 关闭 thinking、top_p=1，BARC 配置 temperature=0.7；生成、校验和 frontier 设置可在 `pipeline` 中调整。
- Planner 要求显式给出目标唯一性、边界、非恒等、非退化及多样性保证；coder
  将实现草图视作可修正的伪代码，并按实际无参生成器、外部 RNG 和 sandbox 契约实现。
- sandbox 仅规范化精确的顶层 `if __name__ == "__main__"` 手工测试块，并只允许
  NumPy 自身的内部惰性导入；生成程序的显式 import 和其他模块导入仍会被拒绝。

## I-RAVEN-Mesh proposal 与验证

`tasks` 决定启用哪些任务，每个任务的 `candidates` 同时决定候选数量和联合题库的
目标混合比例。只保留 `arc` 或 `iraven_mesh` 即可做单任务实验。例如：

```json
"tasks": {
  "arc": {"candidates": 4000},
  "iraven_mesh": {
    "candidates": 4000,
    "raven_generator_root": "utils/I-RAVEN-Mesh",
    "raven_generator_commit": "2c2630f8ed1c5427c1bda2e196db61b7756be0ec",
    "raven_validation_seeds": 4
  }
}
```

RAVEN proposer 与 ARC 一样采用 planner → coder，但使用独立 prompt 和受限 Python DSL。
Coder 必须实现 `build_task(rng)`，以代码选择 configuration、ordinary component 规则、
Mesh 规则和三个干扰属性；官方 generator 负责 AoT、候选构造、打乱和渲染。因此模型
仍学习程序设计，而不会通过自由像素代码或固定 JSON 绕过规则。

当前 prompt 使用实测的 exact contract：轮转覆盖 7 种 configuration，明确其 1/2 个
component 数量、四个 rule slot、Mesh 兼容组合、distractor 签名和跨 seed 不变量；最终
输出仍是自由 Python。`feedback_repair=true` 会把首轮 verifier 的精确 stage/error 交给
模型完整重写一次，保存为独立 `repair_candidates.jsonl` 并重新运行同一 verifier。
repair 题可进入 Solver curriculum，但 `proposer_train.json` 只读取首稿候选，因此首稿
reward 不会被修复结果回填。

候选数始终固定为 8：三个不同的可修改属性产生 `2^3` 个选项，且至少一个属性来自
Mesh。验证器依次检查 Python AST 白名单、隔离执行、同 seed 确定性、DSL/规则合法性、
跨 seed 多样性、8 个候选视觉唯一性，以及唯一未修改 target；再按程序、规则结构、
固定 probe 行为和实例内容跨轮去重。Solver 只看到两张 montage（3×3 context 和 A–H
choices），答案必须是 `\\boxed{A}` 到 `\\boxed{H}`。训练 reward 为 0.1 格式分加
0.9 exact 分；难度筛选和 proposer outcome credit 与 ARC 共用同一套逻辑。

官方 GPL generator 保持在 verl 仓库外，不复制其源码。实验协议同时记录配置中的 commit、
实际 generator 源码 SHA256 和 RAVEN 验证器 SHA256；源码变化后必须使用新的 `output_dir`。

## BARC-grounded v3 proposal

BARC-grounded v3 只用于启用 ARC 时的 proposal。它只读取
`utils/datazoo/BARC/seeds` 中的 162
个手写 seed，固定其组合 SHA256，不读取 BARC 的 generated descriptions、code
或 problems。Planner 检索 3 张 abstract cards，coder 检索 2 个经过 sandbox
兼容性过滤的实现示例；每个 plan 仍通过一次 `n=4` 请求生成四个候选。

通用 `proposer_arc_raven.pipeline` 默认使用 `native`；当前 RAVEN-only 配置直接使用上面的
exact-contract prompt，不读取 BARC exemplars。

每轮的 `generation_protocol.json` 会记录 proposal mode、检索参数、162 个手写
seed 的数量和 SHA256、grounding 源码 SHA256，并显式记录
`barc_generated_artifacts_used=false`。seed 内容或协议变化后必须使用新输出目录。

使用另一份实验配置：

```bash
bash proposer_arc_raven/train.sh +arc_config=/absolute/path/to/my_evolve.json
```

新实验应使用新的 `output_dir`。训练参数仍可用 Hydra 覆盖，例如
`actor_rollout_ref.actor.optim.lr=5e-7`。模型、轮次数、总步数、保存/验证间隔、
数据路径和 greedy 单次验证由 recipe 从实验配置统一设置；试解的输入与采样参数
直接取训练配置。默认图片上限为 15，覆盖固定验证集。
长度过滤固定使用 `data.filter_overlong_prompts_workers=null`，在 Ray actor 当前
进程内执行。`datasets` 的 `num_proc=1` 仍会 fork 子进程，可能在 Torch/tokenizer
线程池初始化后挂起；这里用 `null` 避免 fork，仍完整检查每个输入的长度。

## 提交前检查

在仓库根目录执行：

```bash
python -m proposer_arc_raven.evolve --config proposer_arc_raven/rsi_vlm.json --dry-run
bash proposer_arc_raven/train.sh --cfg job
```

第一条只检查配置、模型分片及 MathVista 原始 shard，显示平台入口；第二条只展开 Hydra
启动配置。两条均不连接 Ray、不启动推理、不训练。`--cfg job` 是 Hydra 原始配置，
recipe 进入执行后再统一设置 `rounds × train_steps`、固定数据路径等派生字段。

如果通过 Ray working_dir 上传仓库，使用 [runtime_env.yaml](runtime_env.yaml)
排除生成数据和 checkpoint；在共享目录直接运行则使用平台已有环境即可。

## 每轮数据和权重生命周期

```text
verl 初始化 actor / 固定 reference / rollout replicas
  → 恢复完整训练 checkpoint，同步 rollout 权重
  → 固定 1,000 道 MathVista testmini 做 OOD 评估
  → 当前权重出题 → 首轮校验 → 独立 feedback repair → 同标准复验和跨轮去重
  → 冻结参数，用同一 rollout 服务试解并保存完整轨迹
  → 计算出题奖励 → frontier 筛选 solver 题库
  → 第 1 步：proposer GRPO 更新 → 复用试解轨迹做 solver GRPO 更新
  → 本轮剩余步：继续无放回复用尚未训练的试解轨迹更新 solver
  → train_steps 步后保存 checkpoint、评估固定验证集 → 下一轮
```

全程保留同一 actor、优化器和学习率调度器。KL reference 固定为原始模型。
下一轮 proposer 直接使用同步后的权重，不需要中间导出/重载 HF 模型。
难度试解的回答、逐次 exact 标签、分数及完整成功请求的 token/mask/log-prob 继续保存，
solver 训练直接读取这些轨迹，不再重新采样回答。每条 solver 轨迹在一轮中最多训练
一次；每轮首步使用原始 planner/coder 轨迹更新 proposer，后续不再重放 proposer。
缓存中的 rollout log-prob 作为 PPO old log-prob。

Planner 在完全相同的条件、历史上下文与检索 prompt 下采样 `plans_per_group=4` 个 plan；
每个 plan 在相同 coder prompt 下采样 `programs_per_plan=4` 个程序。三种角色使用独立
UID 分组计算 GRPO advantage，再拆成 proposer、solver 两次更新；actor minibatch 开启 shuffle。

Coder 使用与 Solver frontier 对齐的 AZR 分段奖励；`k` 是成功次数，`n` 是试解次数，
`p = k / n`：

| 条件 | 奖励 |
| --- | ---: |
| 首稿 parse error | -1 |
| 首稿 static → diversity 阶段失败 | -0.9 → -0.55 |
| 题目有效，且 `k = 0` 或 `k = n` | -0.5 |
| 题目有效，且 `1 <= k <= n - 1` | `1 - p` |

Planner 奖励是全部子程序奖励的平均值，包含负分失败样本；plan 本身解析失败为 -1。
不添加新颖性、多样性或复杂度奖励；重复候选继续过滤，排除受影响的不完整训练组。
生成请求失败或测题未完成时同样排除对应组，不伪造负奖励。
奖励在 frontier 和家族数量筛选之前计算；测题全错或全对的有效题仍参与 proposer
更新并获得 -0.5；`7/8` 保留原 `verl_npu/proposer` 行为，按 `1 - p` 获得 0.125。
Solver 继续使用现有混合 reward，固定 reference 的 KL 通过 actor KL loss 处理。

`proposer_batch_size=256` 是首步 proposer 轨迹数预算，planner/coder 各占一半，
按完整组确定性抽样；不足预算的部分用零 loss mask 补齐，不产生策略或 KL 梯度。
预算必须是 `ppo_mini_batch_size × rollout.n` 的倍数。`planner_weight=1`、
`coder_weight=2` 只表示 proposer 更新内部的相对贡献，并归一化为 1/3 和 2/3；
solver 的独立更新不缩放。在 GRPO 标准化后按角色有效 token 数
（`seq-mean-token-mean` 时按样本数）调整 proposer advantage，KL 不参与角色缩放。

出题和解题都要求 top_p=1、top_k=-1；各自 temperature 随样本传递给 log-prob 和
actor 更新。出题轨迹校验 SHA256、策略 step、长度和组内 prompt/sampling 一致性，
防止恢复时混入其他策略或不同条件的样本。`arc/planner/*`、`arc/coder/*` 记录首步
采样量和奖励，solver 指标单独记在 `arc/solver/*`。

每轮按实际 accepted 数量构造确定性的无放回数据流，以 32 个 prompt 为量子选择
32 或 64 的 batch；题目不循环、不重复。长度过滤后至少需要
`ppo_mini_batch_size × train_steps` 道题。

训练集由本轮出题和筛选产生，因此 `train.sh` 的 `TRAIN_FILE=[]` 表示不加载
静态训练集。`prepare_round()` 写出 `<output_dir>/round_001/accepted_train.parquet`，
`RoundDataLoader` 把该路径交给 `ArcTrainer._load_round()`，通过标准
`create_rl_dataset(..., is_train=True)` 加载并组成 batch。下一轮自动切换到
`round_002/accepted_train.parquet`。首次启动时这些文件尚不存在，训练更新会等待
出题、试解与最低数据量检查完成。验证集不会作为训练样本使用。

内部试解通过 `RLHFDataset._build_messages`、相同 vision/template/processor helpers
构造 prompt tokens 和 PIL 图片。没有 OpenAI 图片转换路径。超长输入在推理前被拒绝；
进入训练时再经实际数据集长度过滤，过滤后不足最低行数则停止。
训练及验证 reward 由本目录的 `reward.py` 按 `data_source` 分派：ARC 保留网格混合 reward，
I-RAVEN-Mesh 使用 A–H 格式与 exact reward；MathVista 使用离线、确定性的 answer extraction、
answer-type normalization 和 exact accuracy。

## 固定验证与恢复

来源固定为 `utils/ood_eval/MathVista/data/testmini-*.parquet`。首次运行在本包内将
原始 shard 转换成 Verl RL schema：每题使用 `<image>` + 官方 `query`，图片直接读取
`decoded_image.bytes`，答案类型、choices、precision 和标签以 JSON 写入 ground truth。
随后按真实 processor token 长度过滤并冻结 1,000 题到 `validation.parquet`；长度报告记录
全部长度和过滤 ID。后续检查原始 shard、转换协议和冻结文件校验值。默认 greedy 单次验证
在 step 0、12、24、36 执行，汇总 `mathvista_testmini_local` exact accuracy。

这里采用的是 `eval/evaluation/mathvista_eval.py` 中的 local extraction 与
归一化语义，不调用 LLM judge，因此完全离线、可复现，适合训练过程中的固定验证；它不等价于
MathVista 官方 leaderboard 的 judge-based extraction 分数。若需要正式可比结果，应继续用
`ood_eval` 的 `official_judge` 模式单独评测。

失败后用相同配置重新提交平台任务即可。默认 `trainer.resume_mode=auto` 加载
最近完整 checkpoint 的模型、optimizer 和 batch 位置。已准备好的轮次直接加载
parquet；未完成生成按候选/任务 ID 继续。试解超时按终态排除，客户端同时取消引擎请求。
任务中途未保存的训练步会重跑，不能保证故障前后采样回答完全相同。

checkpoint、轮次数据或配置/协议不匹配时直接报错；不会用较新权重重新生成
丢失的旧轮题库。恢复时需保留完整实验目录，不能只搬运 actor 分片。
修改实验配置或代码后请另开 `output_dir`。实验目录有独占文件锁，防止并发写入。
若上次仅完成初始化预检，尚无轮次、checkpoint 或逐题评估产物，修复后可用原目录
重试：任务持有锁后将旧协议留档到 `startup_protocols/`，再继续初始化。固定验证集
仍检查来源及文件校验值，生成或训练开始后仍执行严格的协议一致性检查。

## 题库与产物

单任务兼容模式使用 `task_memory.json`；多任务模式使用 `task_memory/<task>.json`。
RAVEN memory 只保留去重、来源、家族和历史难度所需字段，不复制两张 base64 图片；
planner 最多引用三个历史家族，标明旧模型测得的难度。每轮保存 `memory_after.json`
快照，失败恢复从上一轮快照重建，避免未来轮次或部分导出记录混入历史。

ARC 去重覆盖程序 AST、规范化结构、固定 8 个 seed 的行为及题目对称指纹；
RAVEN 使用程序结构、固定 probe spec、规则家族和渲染实例指纹。这些有限指纹
不等价于完整的程序语义判定。

```text
rsi_vlm_arc_iraven_mesh/
  experiment.json            # 配置、源码与数据校验值
  validation.parquet
  validation_lengths.json
  validation_summary.json    # 各评估 step 的 exact accuracy
  task_memory.json
  validation/                # verl 逐题评估输出
  checkpoints/global_step_*/ # 模型、optimizer、extra、data.pt
  round_001/
    source.json / ready.json
    arc/                    # ARC 独立 generation/verify/score/export 与轨迹
    iraven_mesh/           # RAVEN 独立产物、轨迹与 memory_after.json
    proposer_train.json       # 合并后的完整出题组；UID 带任务前缀
    accepted_train.parquet    # 按 candidates 比例限额后合并
    accepted_val.parquet     # 零行兼容文件，训练不读取
    memory_after.json
    manifest.json / export_summary.json / *_protocol.json
```

出题奖励、组选择和缓存校验集中在 `rl.py`；`cached_agent_loop.py` 加载 proposer 和
solver 轨迹，不执行二次推理。`ArcTrainer` 在标准 PPO 的小型扩展点上完成顺序更新，
复用其 log-prob、GRPO、KL、optimizer 和 checkpoint 流程。当前显式使用本仓库 `trainer.use_v1=False` 的
`RayPPOTrainer` 接口，后续 verl 升级需核对这一接入点。

## 本地验证

```bash
OMP_NUM_THREADS=1 python -m unittest discover -s proposer_arc_raven/tests -v
bash -n proposer_arc_raven/train.sh ray_platform_qwen3_5_9b_arc_megatron.sh
```

测试不加载模型权重，包含 mock 生成→执行程序→试解→parquet、跨轮记忆与去重、
确定性无放回 batch、真实 PPO 循环的两轮顺序更新模拟、缓存轨迹复用、出题奖励与组恢复、零梯度 padding、超时取消、
真实 Qwen processor 的图文/纯文本拼接和各角色 temperature 传递。
若 CPU 检查环境的默认 FlashInfer 缓存不可写，可为测试设置
`FLASHINFER_WORKSPACE_BASE=/tmp/arc_flashinfer`。

如果启动卡在验证集长度过滤，可在相同环境单独执行以下 CPU 诊断。它读取该实验已保存
的配置和固定验证集，使用临时缓存，预热真实 processor 后执行过滤，不连接 Ray、不加载权重。

```bash
python -m proposer_arc_raven.check_dataset
```

正常结束应输出 `PASS: 37 tasks ...`。超过 60 秒会自动打印当前进程所有 Python 线程栈，
便于区分图像处理、缓存 I/O 与等待。排查旧模式可用
`timeout --kill-after=5s 90s python -m proposer_arc_raven.check_dataset --num-proc 1`。

本次没有提交 Ray job 或运行 GPU 训练；分布式执行和能力收益需在平台实际验证。
生成与试解不再提供独立 HTTP/OpenAI 客户端；请始终通过 `train.sh` 使用训练任务注入的
`VerlClient`。
Sandbox 沿用 AST 检查和资源受限 worker；auto 优先 bubblewrap，否则使用 subprocess。

## 仓库依赖路径

共享依赖位于仓库根目录的 `utils/`。`rsi_vlm.json` 中的路径字段相对于仓库根目录解析，也支持绝对路径。模型权重及验证数据需单独准备；历史实验记录保留当时的原始路径，不能直接用于恢复本次整理后的源码。
