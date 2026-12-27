# VLM 关键状态提取与 Policy 训练

## 一键运行前三阶段

在 dit 根目录设置 DEEPSEEK_API_KEY 后执行。正式运行将向 DeepSeek 发送全部训练轨迹图片。

```bash
PYTHONPATH=src python -m awbc_training.criticality_pipeline --config configs/criticality_pipeline.json
```

首次运行使用新目录。中断后追加 --resume，复用同配置的图像和请求指纹匹配的标注。只调整窗口时追加 --export-only --set criticality.window_before=10。离线预览可追加 --dry-run --set frames.max_episodes=1 --set output_dir=outputs/preview，不需要密钥。正式导出要求两处 max_episodes 为空。以下为各阶段独立调试命令。

每条训练轨迹单独交给多模态模型识别决策时刻。离线将这些时刻扩展为原始状态帧集合，按动作窗口起点生成标签。训练时标签只控制窗口被抽到的概率。推理时无需 VLM 或标签。

## 第一阶段：提取训练轨迹

在 dit 根目录运行，使用已安装项目依赖的环境。以下命令沿用附件数据路径，训练和导出应使用相同的数据集、划分、horizon 与 stride。

```bash
export PYTHONPATH=src
data=../artifacts/block_insertion_rgb_640x480_300_iql
python -m awbc_training.prepare_critical_frames \
  --config configs/criticality_pipeline.json --set dataset.root="$data"
```

按 tasks 分组，以 seed 42 和 10% 验证比例划分完整轨迹。附件的 300 条轨迹中，270 条训练、30 条验证。仅导出训练轨迹。每隔 2 帧抽一张，额外保留末帧并去重。按数据集顺序将 eye、left_wrist、right_wrist 的 RGB 横拼为 1920×480 JPEG，质量 90。可用 frames.camera_names 调整顺序。输出目录须为新目录。

outputs/criticality/frames_manifest.jsonl 每条轨迹一行，保存原始帧号、相对图片路径、相机顺序和抽帧间隔。图片在 frames/episode_XXXXXX/ 下。

## 第二阶段：离线标注

```bash
python -m awbc_training.annotate_critical_frames --dry-run --set vlm.max_episodes=1
python -m awbc_training.annotate_critical_frames --resume
```

正式运行前设置环境变量 DEEPSEEK_API_KEY。第二条命令会将训练轨迹的拼接图片发给 DeepSeek。每条轨迹独立请求，按时间交替输入原始 Frame ID 和 JPEG。提示词在 prompts/criticality.txt，模型优先选择精确操作之前的决策时刻。超过 600 张或请求体超过 48 MiB 时跳过并记录。

annotations/ 保存逐条结果。critical_frames.jsonl 汇总成功标注，每条记录包含 trajectory_id 和 critical_frames，后者的元素包含 frame_index、event、reason。检查 annotation_report.json 中的 failed、skipped 和覆盖情况。有效空列表表示没有关键帧，缺失或失败会阻止第三阶段导出。--resume 会按请求指纹复用有效标注。

## 第三阶段：从帧生成动作窗口标签

```bash
python -m awbc_training.export_criticality --config configs/criticality_pipeline.json \
  --set dataset.root="$data" --set action_horizon=40 --set dataset.train_stride=1
```

流水线和 criticality_fm.json 默认 horizon 均为 40，以上命令按训练配置导出。修改前后扩展范围可追加 --set criticality.window_before=10 --set criticality.window_after=5。改变扩展范围、horizon 或训练步幅时，只需从本阶段重新导出，前提是轨迹划分和原始标注仍一致。

关键帧 f 默认覆盖 [f−5, f+5] 的全部整数帧，截断到本轨迹范围，重叠部分取并集。只检查窗口起点。例如 f=52，起点 47 到 57 标为关键，起点 46 即使覆盖第 52 帧也属于普通窗口。N 帧对应 N−1 个动作，末帧能影响前面的标签，最晚起点为 N−2，短尾有效长度为 min(horizon, N−1−start)。

critical_chunks.jsonl 保存所有训练窗口，critical_chunks.metadata.json 保存划分、窗口参数与文件摘要，criticality_report.json 保存实际占比及理论倍率对照。重新导出会替换这三份文件。

## 第四阶段：训练

以下命令适用于已配好 CUDA 和仿真环境的机器。若只跑离线训练，追加 --set sim_eval.enabled=false。

```bash
python -m awbc_training.train --config configs/criticality_fm.json --set dataset.root="$data"
```

按轨迹 ID、起点、horizon 匹配最终训练窗口。关键权重 m 默认 3，普通权重 1。每轮以 seed + epoch 全局有放回抽取训练集长度次。关键窗口原占比 p 对应理论抽取比例 m*p/(m*p+1-p)。例如 p=20%、m=3 时为 42.86%。实际比例会波动，日志中 sampling/actual_critical_ratio 记录抽中关键窗口的次数占比，sampling/unique_sample_ratio 记录本轮不同样本数除以训练集大小。

新实验可追加 --set criticality_sampling.critical_multiplier=5。倍率 1 为均匀有放回对照，--set criticality_sampling.enabled=false 为原始无放回对照。续训使用 --resume <实验目录>/checkpoints/latest_checkpoint.pt，保留原采样配置和标签。

fm、awr_fm、iql_fm、iql_dense_awbc 均可在原命令追加下列参数。State-conditioned AWBC 沿用 awr_fm，状态条件 Advantage 和关键标签需与训练窗口对齐。

```bash
--set criticality_sampling.enabled=true \
--set criticality_sampling.labels_path=outputs/criticality/critical_chunks.jsonl \
--set criticality_sampling.metadata_path=outputs/criticality/critical_chunks.metadata.json \
--set criticality_sampling.critical_multiplier=3
```

抽取样本后，Policy 用多相机图像和本体状态预测动作块的速度场。普通 FM 按有效动作计算误差，AWBC 继续按已有 Advantage 权重计算损失。关键倍率只在采样时生效。验证沿用普通 FM，仿真使用策略输出。当前实验预测 40 步，执行前 20 步再获取新观测。
