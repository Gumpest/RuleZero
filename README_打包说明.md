# verl_npu 源码整理包

这个包按照已核对的保留清单整理，保留原始相对目录结构。原项目没有被移动或修改。

## 内容

- `verl_npu/`：公共 verl 框架、四份 proposer、共享训练入口、ARC 预处理/奖励文件、安装依赖、包内测试及两份公共回归测试。
- `utils/datazoo/BARC/seeds/`：可信 common helper 和 162 个手写 seed。
- `utils/I-RAVEN-Mesh/`：固定版本的生成器源码及许可证/依赖说明。
- `utils/modelzoo/Qwen3.5-4B|9B|27B/`：tokenizer、模型配置、chat template、processor 配置及权重索引。这里不含权重分片。
- `experiment_records/`：各实验的小型配置、结果汇总、协议记录和 Hydra 配置，保留来源相对路径。
- `metadata/`：完整盘点报告、原保留清单、文件 SHA-256/来源清单、Git 状态和已跟踪文件的本地修改补丁。
- `SHA256SUMS`：包内所有其他文件的 SHA-256。

实验记录仅用于追溯设置和结果，不是完整训练目录。大数据、模型权重、optimizer checkpoint、solver/proposer 轨迹、大型 task memory、运行缓存和示例图片没有放入包内。

## 解压与迁移

```sh
tar -xzf verl_npu_source_bundle_20261203.tar.gz
cd verl_npu_source_bundle_20261203
sha256sum -c SHA256SUMS
```

上传目录中 `verl_npu/` 与 `utils/` 并列。四份实验配置的路径字段相对于仓库根目录解析，也支持绝对路径。模型权重与验证数据仍需单独准备；历史实验记录保留当时的原始路径。旧实验恢复有严格的一致性检查。

正式入口为各包的 `train.sh`，读取各自的 `rsi_vlm.json`。`proposer` 的旧文档/诊断脚本仍存在缺失配置引用，详见审计报告。`train4b.sh` 与重复的 `train27b.sh` 不在核心清单中。

源代码 Git HEAD 为 `0f6e814a22283093fd166e8d369c5438a243d06a`。该包保存了工作目录中的实际源码，也保存了 Git 未跟踪的 proposer 文件；补丁仅补充已跟踪文件的本地修改，不应当被视作全包内容。

本包不包含根目录其他算法 recipe、完整上游 docs/docker/examples、Git 历史，以及独立的 multimodal difficulty 实验。

## GitHub 上传目录整理

上传目录已去掉 `experiment_records/verl_npu/` 中重复的 `verl_npu` 前缀，记录现在直接位于 `experiment_records/runs/`、各 proposer 的记录子目录及 `experiment_records/outputs/`。原仓库的 `eval/` 与 LICENSE 保留，根 README 增加目录和入口说明。上传副本中的路径引用已同步调整为 `utils/`；原项目和原压缩包未修改。校验清单已按当前上传目录重新生成。

依赖目录已改为 `utils/`，对应训练默认路径、评测默认模型路径、实验配置、测试数据路径和文档已更新。历史实验记录未改写，保留原始来源信息。
