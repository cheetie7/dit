# DiT Flow Policy

## VLM 关键状态采样

在仓库根目录执行。先用 `pip install -e .` 安装依赖，设置环境变量 `DEEPSEEK_API_KEY`。正式运行会将训练轨迹的多相机拼接图发给 DeepSeek，请先确认数据集路径和图片发送范围。

```bash
data=../artifacts/block_insertion_rgb_640x480_300_iql
python -m awbc_training.criticality_pipeline --config configs/criticality_pipeline.json \
  --set dataset.root="$data"
python -m awbc_training.train --config configs/criticality_fm.json --set dataset.root="$data"
```

第一条命令完成抽帧、标注和窗口标签导出。首次运行使用新目录，中断后追加 `--resume`。检查 `outputs/criticality/criticality_report.json` 后再启动第二条命令。训练配置默认启用 CUDA 和仿真评测，无仿真环境时追加 `--set sim_eval.enabled=false`。

默认按 40 步预测长度、步幅 1 建窗。关键帧前后各 5 帧内的窗口起点按 3 倍权重有放回抽样。倍率只影响抽样概率。离线预览、调整窗口、采样对照和 AWBC 接入见[完整流程](docs/CRITICALITY.md)。

使用共享 ResNet-18、Observation Transformer 和 Conditional DiT 学习机器人动作块，支持普通 Flow Matching、RoboMeter Advantage 加权及 IQL critic 导出的 Q−V 加权。

推荐流程是先独立训练 Q/V critic，导出训练窗口的 Advantage，再训练 DiT policy。已有 critic checkpoint 时，从 Advantage 导出开始即可。

## 1. 安装训练环境

项目支持 Python ≥3.10，纯训练建议 Python 3.12。需要加载 simulation-simple 时使用 Python 3.11。GPU 训练应先安装与本机驱动、CUDA 环境匹配的 PyTorch 和 torchvision，再安装项目。

~~~bash
git clone https://github.com/cheetie7/dit.git
cd dit

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'

python -c 'import torch; print(torch.__version__); print("CUDA:", torch.cuda.is_available()); print("MPS:", torch.backends.mps.is_available())'
awbc-train --help
python -m awbc_training.iql --help
python -m awbc_training.iql_dense --help
awbc-eval-sim --help
pytest -q
~~~

CPU 可运行数据检查和合成测试，pytest 无需 MuJoCo。首次使用预训练 ResNet-18 会下载 ImageNet 权重，可显式指定缓存目录。WandB 是可选依赖。

~~~bash
export TORCH_HOME="$PWD/artifacts/torch"
python -m pip install -e '.[wandb]'
~~~

后续命令默认从 DiT 根目录执行，且已经激活训练环境。配置中的相对路径相对于命令运行目录，实际数据建议使用绝对路径。新实验的输出目录必须尚不存在。

## 2. 配置与入口

| 配置 | 用途 | 入口 |
|---|---|---|
| configs/fm.json | 普通 FM policy | awbc-train |
| configs/awr_fm.json | RoboMeter Advantage 加权 policy | awbc-train |
| configs/iql_critic.json | 稀疏成功奖励 Q/V critic | python -m awbc_training.iql train |
| configs/iql_dense_critic.json | 进度塑形奖励 Q/V critic | python -m awbc_training.iql_dense train |
| configs/iql_fm.json | 用 sparse/dense critic 的 Q−V 加权 policy | awbc-train |
| configs/iql_dense_awbc.json | 融合 Dense critic 与 RoboMeter 两路权重 | awbc-train |
| configs/eval_sim_block_insertion.json | 仿真映射 | awbc-eval-sim |
| configs/smoke.json、overfit.json | 小规模诊断 | awbc-train |

直接编辑 JSON，或通过多次 --set key=value 覆盖。数字、列表、布尔值和 null 按 JSON 解析。Critic 使用顶层 num_steps，policy 使用 training.num_steps，均表示成功的 optimizer update 次数。梯度累积的多个 microbatch 合计一次 policy 更新。Policy 指定 num_steps 后优先于 num_epochs。

## 3. 准备数据与标签

输入为 LeRobot v3.0 Parquet 数值列和时间戳对齐的 RGB MP4。数据、终止标签、RoboMeter 评分和模型权重由调用方准备。

~~~text
dataset/
├── meta/
│   ├── info.json
│   └── episodes/**/*.parquet
├── data/**/*.parquet
├── videos/**/*.mp4
├── episode_end_labels.jsonl
└── boundary_progress_iql.jsonl
~~~

训练入口按完整轨迹划分 train/val，状态和动作的 min-max 统计只从训练轨迹计算。图像按配置 resize 或 letterbox，使用 ImageNet mean/std。验证与推理复用训练统计。

### 状态、动作和窗口

当前 iql_critic、iql_dense_critic、iql_dense_awbc 配置选择本项目 block insertion 数据中的左臂七个关节角及夹爪状态，动作选择左臂七个关节命令及夹爪命令。

~~~json
{
  "dataset": {
    "state_indices": [0, 1, 2, 3, 4, 5, 6, 28],
    "action_indices": [0, 1, 2, 3, 4, 5, 6, 7],
    "train_stride": 10
  }
}
~~~

索引依据该数据集 meta/info.json 的原始 44 维状态和 16 维动作顺序。其他机器人需按各自字段定义配置。列表顺序会保留，省略或设为 null 时使用完整列。模型维度自动匹配切片结果。

iql_fm.json 默认使用完整状态和动作，消费左臂 critic 标签时也要填写上述索引。

Critic 的 action_horizon 和 policy 的 policy.dit.action_horizon 定义窗口名义长度 H。dataset.train_stride 定义训练起点间隔，null 时等于 H。验证 stride 等于 H。起点 t、有效长度 L 的样本使用动作 [t,t+L)，下一观测是同一轨迹 t+L 帧。短尾块补齐到 H，padding 不参与 loss。

### 终止标签

IQL 需要 episode_end_labels.jsonl，每条轨迹一行。

~~~json
{"episode_index": 12, "success": true, "end_type": "terminated", "end_frame_index": 347}
~~~

end_type 为 terminated 或 truncated。episode_index 使用保存后的 ID，采集 seed 可能与其不同。数据约定 N 帧包含 N−1 个有效 transition；end_frame_index 必须是最后有效动作执行后的第 N−1 帧。成功终止的最后一个有效动作给 +1，折算到窗口起点为 gamma 的 L−1 次方。真正终止时 bootstrap_mask=0，有有效下一观测的截断为 1。

本地曾对 300 条仿真轨迹补入复制末帧，补丁版为 60,509 帧和 60,209 个有效动作。该补丁数据是独立准备的产物，需连同终止标签一起使用。使用其他原始导出时，先核实末动作后的观测语义。

### 原始进度标签

Dense IQL 和 Dense AWBC 读取 boundary_progress_iql.jsonl。

~~~json
{"episode_index": 12, "relative_frame_index": 0, "progress_raw": 0.2}
{"episode_index": 12, "relative_frame_index": 20, "progress_raw": 0.6}
{"episode_index": 12, "relative_frame_index": 347, "progress_raw": 0.78}
~~~

按 episode_index 和 relative_frame_index 对应数据的 episode_index、frame_index。使用 progress_raw，保留实际末帧分数。旧评分中的 progress_used 可能把终点强制设为 1，Dense 路径读取原始值。

每条轨迹必须覆盖首末帧，相邻评分之间按帧号线性插值，允许下降。原始标签间隔 20 帧与训练 horizon、stride 独立。复制出来的末帧应显式增加同一观测的原始分数。已有补丁数据的 boundary_progress_iql.jsonl 已补齐；缺失边界、重复键、非有限值和越界帧都会报错。

Dense critic 的数据奖励和 TD target 为：

~~~text
discount = gamma ** L
progress_reward = progress_raw(t+L)                         # end_progress
reward = reward_sparse + shaping_scale * progress_reward
TD target = reward + bootstrap_mask * discount * V(next_observation)
~~~

`configs/iql_dense_critic.json` 默认使用 `progress_reward_mode="end_progress"`，直接使用执行完 L 个有效动作后的原始进度（需要时线性插值），默认 `shaping_scale=0.2`。进度项无需相减、裁剪或折扣。用 `--set progress_reward_mode=difference` 可切回 `clip(progress_raw(t+L) - progress_raw(t), -clip, clip)`，其中 `clip` 由 `progress_reward_clip` 控制，默认 `0.25`。TD bootstrap 按实际有效长度 L 折扣，`bootstrap_mask` 只作用于 TD bootstrap。终止窗口仍使用原始末帧进度。`shaping_scale=0` 时训练奖励等于稀疏奖励。原始 RoboMeter 评分工具和额外依赖见 [标注工具说明](tools/labeling/README.md)。

## 4. 独立训练 critic

设置实际数据路径和新输出目录。下面 sparse 和 dense 两种训练选择一种执行。

~~~bash
data=/absolute/path/to/block_insertion_rgb_640x480_300_iql
mkdir -p outputs

test -f "$data/meta/info.json"
test -f "$data/episode_end_labels.jsonl"
~~~

基础 IQL 使用稀疏成功奖励。

~~~bash
critic_run="$PWD/outputs/critic_left_run1"

python -m awbc_training.iql train \
  --config configs/iql_critic.json \
  --set dataset.root="$data" \
  --set labels_path="$data/episode_end_labels.jsonl" \
  --set device=cuda \
  --run-dir "$critic_run"
~~~

Dense IQL 增加原始进度塑形奖励。

~~~bash
critic_run="$PWD/outputs/dense_critic_left_run1"

python -m awbc_training.iql_dense train \
  --config configs/iql_dense_critic.json \
  --set dataset.root="$data" \
  --set labels_path="$data/episode_end_labels.jsonl" \
  --set progress_path="$data/boundary_progress_iql.jsonl" \
  --set device=cuda \
  --run-dir "$critic_run"
~~~

### 默认视觉架构

Sparse 和 Dense critic 默认使用 `vision_encoder_mode="shared_trainable"` 和 `vision_feature_mode="avg_pool_1x1"`。每个相机各用一个独立的 RGB ResNet-18，输出全局平均池化为 512 维，再按相机顺序拼接。三个相机得到 1536 维视觉特征，加上 8 维 state 后供 Q1、Q2、V 共享。Q head 还接收动作块与 padding mask。

三个 Head 各有四层 512 维隐藏层，每层使用 `Linear → LayerNorm → GELU`。对同一个当前观测只做一次在线视觉编码，用单个 Adam 对 `q_loss + v_loss` 反传一次。ResNet 参数组使用 `backbone_learning_rate=1e-5`，Q/V Head 分别使用 `q_learning_rate` / `v_learning_rate`。TD target 和 expectile target 均停止梯度。冻结的 target encoder 和 target Q Head 通过 Polyak 更新，导出的 Advantage 仍为 `min(target_Q1,target_Q2)−V`。

切换到共享可训练架构应启动新实验。使用已保存的配置可继续训练或导出同架构 checkpoint，已有旧架构 checkpoint 也可按其保存的配置使用。旧版 Dense 奖励 checkpoint 适用上面的奖励版本限制。

### 可选：复现分别训练 Q 和 V 的视觉编码器

Sparse 和 Dense critic 的顶层 `backbone_learning_rate` 默认为 `1e-5`，用于可训练的 Q/V ResNet-18，可通过 `--set backbone_learning_rate=...` 配置。Q/V head 和 Spatial Softmax 的 50 维投影分别使用 `q_learning_rate` / `v_learning_rate`。共享冻结模式下没有 backbone optimizer 参数组。恢复旧 checkpoint 时会保留已有 Adam 状态，并对可训练 ResNet 应用当前配置的 backbone 学习率。

旧 checkpoint 缺少 `vision_encoder_mode` 时按 `shared_frozen` 处理。`separate_trainable` 模式下 Q1/Q2 共享一个可训练 ResNet-18，V 使用另一个独立可训练 ResNet-18。使用 `avg_pool_2x2` 时，每个相机的特征池化至 2×2，再按相机顺序展平并拼接 state。两个编码器均使用 `pretrained` 指定的初始化方式。

设置数据目录后，分别启动 sparse 或 dense 实验：

~~~bash
export DATASET_ROOT="<DATASET_ROOT>"

python -m awbc_training.iql train \
  --config configs/iql_critic.json \
  --set dataset.root="$DATASET_ROOT" \
  --set labels_path="$DATASET_ROOT/episode_end_labels.jsonl" \
  --set vision_encoder_mode=separate_trainable \
  --set vision_feature_mode=avg_pool_2x2 \
  --set 'hidden_dims=[256,256]' \
  --run-dir outputs/iql_separate_trainable

python -m awbc_training.iql_dense train \
  --config configs/iql_dense_critic.json \
  --set dataset.root="$DATASET_ROOT" \
  --set labels_path="$DATASET_ROOT/episode_end_labels.jsonl" \
  --set progress_path="$DATASET_ROOT/boundary_progress_iql.jsonl" \
  --set vision_encoder_mode=separate_trainable \
  --set vision_feature_mode=avg_pool_2x2 \
  --set 'hidden_dims=[256,256]' \
  --run-dir outputs/iql_dense_separate_trainable
~~~

V loss 仅更新 V 编码器和 V head；Q loss 仅更新共享 Q 编码器和两个 Q head。target Q 编码器与 heads 从在线 Q 复制初始化，参数统一按 `target ← (1−ρ) target + ρ online` 更新，目标计算无梯度。奖励、TD target 和 MLP 不变。模式保存在 checkpoint 配置及 Advantage metadata 中；恢复时必须保持模式一致。导出命令与下节相同，计算 `min(target_Q1,target_Q2)−V` 时分别使用 target Q 编码器和 V 编码器。

按旧实验的 3 相机、8 维 state、8 维 action、horizon=10、隐藏层 [256,256]，参数量如下；状态、相机数或 horizon 改变时，head 参数量随之变化。

| 分支 | separate_trainable 可训练参数 | shared_frozen 可训练参数 |
| --- | ---: | ---: |
| V 编码器 + V head | 12,808,129 | 1,641,217 |
| 共享 Q 编码器 + Q1/Q2 heads | 14,495,426 | 3,328,514 |
| target Q 编码器 + heads | 0 | 0 |

每个 ResNet-18 编码器含 11,166,912 个参数；新模式在线可训练参数合计 27,303,555，target Q 保存 14,495,426 个冻结参数。FrozenBatchNorm 的固定统计量不计入可训练参数。

### 可选：复现 Spatial Softmax 视觉特征

旧 checkpoint 缺少 `vision_feature_mode` 时按 `avg_pool_2x2` 处理。复现 Spatial Softmax 实验时，使用 `separate_trainable` 与 `spatial_softmax` 的组合，开启新 run：

~~~bash
export DATASET_ROOT="<DATASET_ROOT>"

python -m awbc_training.iql train \
  --config configs/iql_critic.json \
  --set dataset.root="$DATASET_ROOT" \
  --set labels_path="$DATASET_ROOT/episode_end_labels.jsonl" \
  --set vision_encoder_mode=separate_trainable \
  --set vision_feature_mode=spatial_softmax \
  --set 'hidden_dims=[256,256]' \
  --run-dir outputs/iql_spatial_softmax

python -m awbc_training.iql_dense train \
  --config configs/iql_dense_critic.json \
  --set dataset.root="$DATASET_ROOT" \
  --set labels_path="$DATASET_ROOT/episode_end_labels.jsonl" \
  --set progress_path="$DATASET_ROOT/boundary_progress_iql.jsonl" \
  --set vision_encoder_mode=separate_trainable \
  --set vision_feature_mode=spatial_softmax \
  --set 'hidden_dims=[256,256]' \
  --run-dir outputs/iql_dense_spatial_softmax
~~~

相机按数据集顺序沿 RGB 通道拼接为 `[B,3N,H,W]`；ResNet-18 的首层 RGB 卷积核重复 N 次并除以 N，其他 stride、FrozenBatchNorm 和预训练初始化方式保持不变。layer4 输出的每个通道独立在空间位置上做温度 1 的 softmax，然后在 `[-1,1]` 网格上计算期望坐标。x 从左到右递增，y 从上到下递增；1024 维向量顺序为 `(x0,y0,x1,y1,...)`，再通过 `Linear(1024,50) → LayerNorm(50) → tanh`。

50 维视觉特征直接拼接归一化 state：8 维 state 时 V 输入为 58 维；8 维 action、horizon=40 时 Q 输入为 `58 + 40×8 + 40 = 418` 维。上述命令沿用配置中的 horizon、stride、MLP、奖励和 TD 目标设置。

Q1/Q2 共享 ResNet 和投影，V 的 ResNet 和投影独立；target Q 的 ResNet、投影及两个 heads 一起 Polyak 更新。checkpoint 和 Advantage metadata 保存 `vision_feature_mode`，恢复时禁止改变模式。旧 checkpoint 缺少该字段按 `avg_pool_2x2` 解释。Spatial Softmax checkpoint 的恢复及导出仍使用原有 sparse/dense 子命令，导出的 Advantage 仍为 `min(target_Q1,target_Q2)−V`，policy 标签格式不变。

默认 10000 次更新、batch 16。CPU 设置 device=cpu。需要 stride=2 时增加 --set dataset.train_stride=2。训练步数及保留 checkpoint 数量可直接编辑 critic JSON，例如：

~~~json
{
  "num_steps": 5000,
  "batch_size": 16,
  "checkpoint_interval": 1000,
  "checkpoint_keep_last_n": 5
}
~~~

`checkpoints/` 保存 `latest_checkpoint.pt` 和最近指定数量的 `step_XXXXXXXX.pt`，训练结束时也保存。有验证数据时，`best_checkpoint.pt` 独立保留 `val/q_loss + val/v_loss` 最低的一步，可用于续训或导出 Advantage。首次小规模验收可设置 num_steps=3、batch_size=2、validation_interval=3；无预训练缓存时可设 pretrained=false。

## 5. 从已有 checkpoint 导出 Advantage

使用与 critic 奖励模式对应的模块。仅遍历 checkpoint 所对应的训练窗口，输出原始 min(target_q1,target_q2)−V，保留正负值。

~~~bash
checkpoint="$critic_run/checkpoints/latest_checkpoint.pt"

# 基础 IQL checkpoint
python -m awbc_training.iql export \
  --checkpoint "$checkpoint" --output "$critic_run/advantages.jsonl" --device cuda
~~~

Dense IQL checkpoint 则执行：

~~~bash
python -m awbc_training.iql_dense export \
  --checkpoint "$checkpoint" --output "$critic_run/advantages.jsonl" --device cuda
~~~

旧版无折扣进度差（v3）checkpoint 缺少 `progress_reward_mode` 时按 `difference` 读取，可按保存的配置续训或导出。切换到 `end_progress` 需要重新训练 Dense critic 后再导出。使用更早的折扣进度项训练的 Dense checkpoint，请使用训练它时的代码版本导出。已导出的标签仍可用于对应实验。

若 checkpoint 保存了旧数据路径，可覆盖路径，继续读取同一份数据和标签。

~~~bash
python -m awbc_training.iql_dense export \
  --checkpoint "$checkpoint" --output "$critic_run/advantages.jsonl" --device cuda \
  --set dataset.root="$data" \
  --set labels_path="$data/episode_end_labels.jsonl" \
  --set progress_path="$data/boundary_progress_iql.jsonl"
~~~

产物为 advantages.jsonl、advantages.metadata.json。Metadata 保存 critic 标识、数据划分、奖励来源、horizon、stride、状态和动作选择，policy 加载时会核对。

## 6. 训练 IQL-FM policy

Sparse 和 Dense critic 的标签都可接入 iql_fm.json。下面配置与前述单左臂 critic 的 H=10、stride=10 一致。

~~~bash
actor_run="$PWD/outputs/iql_fm_left_run1"

awbc-train --config configs/iql_fm.json \
  --set dataset.root="$data" \
  --set 'dataset.state_indices=[0,1,2,3,4,5,6,28]' \
  --set 'dataset.action_indices=[0,1,2,3,4,5,6,7]' \
  --set dataset.train_stride=10 \
  --set policy.dit.action_horizon=10 \
  --set advantage_weighting.labels_path="$critic_run/advantages.jsonl" \
  --set advantage_weighting.metadata_path="$critic_run/advantages.metadata.json" \
  --set training.device=cuda \
  --set training.num_steps=10000 \
  --run-dir "$actor_run"
~~~

如果 critic 使用其他 horizon、stride 或列选择，上面也需保持一致。验证使用普通 FM loss，标签只需覆盖训练窗口。

IQL-FM 的默认权重配置为 normalization=none、beta=1、min_weight=0.1、max_weight=10。每个窗口使用 exp(A/beta) 并裁剪，每个有效动作继承所在窗口的权重。FM、AWBC 和 IQL 均按有效动作归一化。若窗口平均误差为 L、有效长度为 K、权重为 w，则一次更新的损失为 `sum(w*K*L)/sum(w*K)`，梯度累积共享总分母。普通 FM 和验证使用 w=1。

希望启动命令简短时，将参数写入独立 JSON。

~~~bash
cp configs/iql_fm.json configs/iql_fm.local.json
# 编辑数据路径、列索引、窗口、标签路径和 training.num_steps
awbc-train --config configs/iql_fm.local.json
~~~

configs/*.local.json 由 Git 忽略。修改既有配置即可使用，不需要修改训练源码。

已有 FM 或 IQL actor 时，可以用其权重初始化新的 `iql_fm` 实验。保留新配置中的 critic Advantage 路径，并指定新的输出目录。

~~~bash
awbc-train --config configs/iql_fm.json \
  --init-actor-checkpoint /path/to/actor/checkpoints/best_checkpoint.pt \
  --init-actor-weights ema \
  --run-dir outputs/iql_fm_from_actor
~~~

权重类型默认 `raw`，选择 `ema` 时源文件必须含 EMA 权重。源 actor 与新配置的网络结构、相机顺序、状态及动作列选择和 horizon 应一致。新实验使用自己的归一化统计和 Advantage 标签，optimizer、scheduler、EMA 和更新步数从头初始化。初始化来源记录在 `metadata.json`。`--init-actor-checkpoint` 与 `--resume` 互斥。

当前 policy 默认预测 10 步、执行前 8 步。policy.n_action_steps 控制执行块长度，想一次执行全部预测动作可设为 horizon。动作先在归一化空间生成，再按 checkpoint 中保存的动作统计反归一化。

| Policy 字段 | 用途 |
|---|---|
| training.num_steps | 总更新预算，优先于 num_epochs |
| training.batch_size | 每个 microbatch 的样本数 |
| training.gradient_accumulation_steps | 每次更新累积多少个 microbatch |
| validation.update_interval | 普通 FM 验证间隔 |
| checkpoint.update_interval | checkpoint 保存间隔 |
| checkpoint.keep_last_n | 保留最近多少个定期文件 |
| logging.use_wandb / wandb_mode | 是否启用 WandB 及 online/offline 模式 |

### 其他 policy 模式

~~~bash
awbc-train --config configs/fm.json \
  --set dataset.root="$data" --set training.device=cuda
~~~

普通 FM 可以直接读取数据，状态/动作默认使用完整维度。awr_fm.json 使用已算好的 RoboMeter chunk Advantage，支持 Parquet annotation 或外部标签及其来源信息，见 [数据说明](docs/DATA.md)。

iql_dense_awbc.json 读取 Dense critic 标签，并额外融合原始无折扣进度差。设置 advantage_weighting.labels_path、metadata_path 和 dense_awbc.progress_path。默认固定 RoboMeter scale=1，关闭衰减；scale_start=0 为纯 critic 对照。该模式 critic 权重为 exp(min(beta_q*A, log(critic_weight_cap)))，其中 beta_q 乘在 A 上，IQL-FM 则使用 A/beta。

## 7. 结果与断点恢复

~~~text
<actor_run>/
├── config.json / policy_config.json
├── normalization_stats.json / split.json
├── advantage_provenance.json / advantage_stats.json
├── metrics.jsonl / metrics.csv / train.log
├── advantage_analysis/
├── checkpoints/
│   ├── latest_checkpoint.pt
│   ├── best_checkpoint.pt           # 最低验证损失，完成验证后生成
│   └── step_XXXXXXXX.pt
└── sim_eval/                         # 启用仿真验证时生成
~~~

恢复 policy 会沿用原输出目录及 optimizer、scheduler、EMA、随机状态、数据位置。

Policy 的最佳文件按验证损失选择。启用 EMA 且 `validation.use_ema=true` 时使用 `val/ema_loss`，其他情况使用 `val/loss`。损失相同时保留已有最佳文件；在同一目录续训时继续比较同一指标的历史最佳。训练的 `result.json` 和 checkpoint 中的 `best_validation` 记录该步的指标、损失、更新步数及 `raw` 或 `ema` 权重类型。旧版按仿真成功率保存的最佳文件将在首次完成新验证时替换。

~~~bash
awbc-train --resume "$actor_run/checkpoints/latest_checkpoint.pt"
~~~

恢复 Dense critic：

~~~bash
python -m awbc_training.iql_dense train \
  --resume "$critic_run/checkpoints/latest_checkpoint.pt"
~~~

基础 critic 使用 awbc_training.iql。Policy 同一次恢复需保持原总训练预算、batch 和梯度累积设置。窗口、状态/动作选择、数据划分或标签版本变化时启动新实验。恢复和推理直接使用 checkpoint 的视觉权重与统计。

## 8. 配置可选仿真环境

仿真使用私有仓库 [Songan-Lab/simulation-simple](https://github.com/Songan-Lab/simulation-simple)，需要 Python 3.11 和 uv。先安装 GitHub CLI，用具有读取权限的账号登录。

~~~bash
gh auth status --hostname github.com
# 未登录时执行
gh auth login --hostname github.com --git-protocol https --web
gh repo view Songan-Lab/simulation-simple

mkdir -p external
gh repo clone Songan-Lab/simulation-simple external/simulation-simple
git -C external/simulation-simple submodule update --init --recursive
~~~

已有目录先核对 origin，再复用 checkout。external/simulation-simple 由 .gitignore 忽略，仿真仓库维护自己的版本和 mujoco_menagerie 子模块。

如果尚未安装 uv，可使用其安装脚本；重新打开终端或将安装目录加入 PATH 后，再检查版本。

~~~bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv --version
~~~

在支持 MuJoCo 渲染的机器上执行：

~~~bash
uv python install 3.11
uv sync --project external/simulation-simple --locked
uv pip install --python external/simulation-simple/.venv/bin/python --no-deps -e .

sim_python="$PWD/external/simulation-simple/.venv/bin/python"
"$sim_python" -c 'import torch, torchvision, av, pyarrow, mujoco; print(torch.__version__, torchvision.__version__, mujoco.__version__)'
"$sim_python" -m awbc_training.eval_sim --help
~~~

仿真环境需要能够导入 DiT 训练依赖。使用独立的已有环境时，将 sim_python 及评测配置的 python、simulation_root 改成实际位置。

Linux NVIDIA EGL 渲染需要驱动和 EGL/OpenGL 库。例如 Ubuntu：

~~~bash
sudo apt-get update
sudo apt-get install -y build-essential linux-libc-dev git curl ca-certificates   ffmpeg libegl1 libgl1 libopengl0

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
~~~

## 9. 独立评测策略成功率

在同一 shell 中设置 data、actor_run、sim_python 后执行：

~~~bash
"$sim_python" -m awbc_training.eval_sim \
  --checkpoint "$actor_run/checkpoints/latest_checkpoint.pt" \
  --weights ema --device cuda \
  --dataset-root "$data" \
  --mapping configs/eval_sim_block_insertion.json \
  --simulation-root external/simulation-simple \
  --seed 10000 --noise-seed 20000 --episodes 20 \
  --max-control-ticks 2500 \
  --output-dir "$actor_run/eval_20"
~~~

weights=raw 加载普通权重，ema 加载 EMA。每次评测用新输出目录。

`--simulation-root` 应指向实际使用的仿真仓库。评测支持新版 `tasks/registry.py` 任务注册表（`block_insertion` 对应 `tasks/block_insertion/v1`），也兼容旧版 `mujoco_sim/envs/block_insertion.py` 布局。若同时存在顶层仓库和 `external/simulation-simple` 副本，请显式传入已更新仓库的绝对路径。

添加 `--save-video` 可将每个正常结束的 episode（包括失败、截断和步数上限）保存为 `<output-dir>/videos/seed_<seed>.mp4`，对应 rollouts.jsonl 记录包含相对路径 `video_path`。`--video-camera` 默认为 `eye_rgb`，无效名称会在 rollout 前报错并列出可用相机。视频使用解析出的 action FPS，包含 reset 帧、每个动作保持周期后的画面和提前结束的最后一帧。推理或录像异常时清理未完成视频，错误仍写入 errors.jsonl。

单 episode 录像示例（路径均由运行时提供）：

~~~bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "<PYTHON_ENV>/bin/python" -m awbc_training.eval_sim \
  --checkpoint "<CHECKPOINT.pt>" --weights ema --device cuda \
  --dataset-root "<DATASET_ROOT>" --simulation-root "<SIMULATION_SIMPLE_ROOT>" \
  --mapping "<DIT_ROOT>/configs/eval_sim_block_insertion.json" \
  --episodes 1 --save-video --video-camera eye_rgb --output-dir "<NEW_OUTPUT_DIR>"
~~~

映射文件明确相机对应关系、原始状态顺序和动作语义，维度仅用于校验。默认适配本项目原始 44 维状态、16 维动作及单左臂控制。原始状态依次拼接 joint_pos、joint_vel、gripper_pos、ee_pos、ee_quat，各字段内部左臂在前。关节角用弧度、速度用弧度每秒，夹爪状态是驱动关节角；末端位置用米，四元数为 WXYZ。动作是绝对位置目标，关节用弧度，夹爪用 actuator coordinate。

默认相机为 eye、left_wrist、right_wrist 的 640×480 uint8 RGB。推理接收完整原始状态，由 checkpoint 切片并归一化，反归一化动作写入选定臂，另一臂保持 reset 后的控制目标。

动作频率来自 checkpoint 或 meta/info.json，也可显式 --action-fps 25。100 Hz 控制对 25 Hz 动作，每个动作保持 4 个 tick。每 tick 检查成功、终止、截断和预算。2500 tick 为最多 25 秒，1500 tick 为 15 秒。

输出 rollouts.jsonl、summary.json 和 errors.jsonl。成功取环境 info.success。异常时 complete=false、success_rate=null，保留已完成记录。当前本地评测验收使用假环境；真实 MuJoCo 闭环和任务成功率需在可渲染机器上确认。

## 10. 训练中验证成功率

在 policy JSON 增加 sim_eval。评测期间训练暂停，由独立 Python 子进程加载当前 step 的 actor 快照。

~~~json
{
  "sim_eval": {
    "enabled": true,
    "start_step": 10000,
    "update_interval": 5000,
    "weights": "ema",
    "python": "/absolute/path/to/simulation-simple/.venv/bin/python",
    "simulation_root": "/absolute/path/to/simulation-simple",
    "mapping": "/absolute/path/to/dit/configs/eval_sim_block_insertion.json",
    "device": "cuda",
    "seed": 10000,
    "noise_seed": 20000,
    "episodes": 20,
    "max_control_ticks": 2500,
    "timeout_seconds": 3600
  }
}
~~~

默认关闭仿真验证。以上配置在第 10000 次更新首次评测，然后为 15000、20000……。训练结束且达到 start_step 时补评最终 step，恢复后去重。低于开始步数的短训练不会启动仿真。普通离线 FM 验证单独由 validation 配置管理。

结果在 actor_run/sim_eval/step_XXXXXXXX/，包含 actor.pt、evaluation.json、stdout.log、stderr.log 和 results/。日志记录成功率、成功和完成条数、完整性及耗时。异常或超时后训练继续，该次成功率为 null。训练与评测共用 GPU 时，训练模型及优化器仍占用显存。


### 推理轨迹导出为 LeRobot v3

独立评测命令增加 `--save-lerobot`，会在 `<output-dir>/lerobot` 生成 `data/`、`videos/`、`meta/`（包含 episode 索引、任务和统计）。评测 Python 环境需安装 `lerobot==0.4.4`，可在兼容环境中运行 `python -m pip install -e '.[lerobot]'`；simulation-simple 环境已包含此依赖。

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "<PYTHON_ENV>/bin/python" -m awbc_training.eval_sim \
  --checkpoint "<CHECKPOINT.pt>" --weights ema --device cuda \
  --dataset-root "<TRAINING_DATASET>" --simulation-root "<SIMULATION_ROOT>" \
  --mapping configs/eval_sim_block_insertion.json \
  --episodes 1 --save-lerobot --save-video --output-dir "<NEW_OUTPUT_DIR>"
```

数据频率使用 action FPS（导出要求整数），记录完整 44 维状态、16 维实际执行动作及 mapping 中的全部 RGB 相机。`--video-camera` 只控制独立预览视频，不影响数据集相机。每个动作保持周期的奖励求和；提前结束的短周期也会保存。末帧保留终态观测，动作填零并以 `annotation.action_valid=false` 标记；其余动作有效。DiT 读取器以 N 帧对应 N−1 个 transition 的约定读取，不将末帧占位动作作为训练目标。重置即成功的单帧 episode 无有效 transition，训练时应排除。

成功和正常结束的失败 episode 均保存，rollouts.jsonl 包含 `dataset_path` 和 `dataset_episode_index`。推理异常时丢弃当前 episode 缓冲，保留已完成 episode。导出编码或写盘错误会记录到 errors.jsonl，该数据集须检查后再用于训练。这里只导出基础轨迹和动作有效性标记，不生成 RoboMeter、advantage、进度或 IQL 标签。普通 policy 训练请关闭 advantage weighting；IQL 标签仍需另行准备。

## 一键导出状态条件 Advantage（Stage 1–4）

推荐通过 `configs/state_advantage_pipeline.json` 统一设置实验。配置包含数据集路径和划分、进度标签路径、DINOv3 模型、设备、动作 horizon、检索 Top-K、Batch Size、相似度权重及 `sigma_min`。默认 horizon=20、Top-K=50、`sigma_min=0.005`；三个参数分别只配置一次。默认读取数据集根目录的 `boundary_progress_iql.jsonl`。

首次使用需安装 DINOv3 可选依赖，并取得 Hugging Face 模型访问权限（或配置本地预训练模型目录）。在 DiT 根目录执行：

~~~bash
python -m pip install -e '.[dinov3]'
python -m awbc_training.state_advantage_pipeline --config configs/state_advantage_pipeline.json
~~~

也可使用安装后的 `awbc-state-advantage` 命令。通过 `--set dataset.root=/path/to/dataset`、`--set action_horizon=40` 或 `--set device=cpu` 覆盖单项设置，GPU 训练服务器默认使用 CUDA。

~~~text
outputs/state_advantage_pipeline/
├── pipeline_config.json
├── state_features/
├── state_neighbors/
├── state_baselines/
└── advantages/
    ├── advantages.jsonl
    ├── advantages.metadata.json
    └── advantage_report.json
~~~

中间阶段缓存保存在同一个输出目录下。执行中断时，对同一数据和配置追加 `--resume` 即可复用已经完成的阶段，继续执行后续阶段。如果修改实验参数，指定新的 `output_dir`。

最终 `advantages/advantages.jsonl` 和 `advantages/advantages.metadata.json` 可直接提供给 `awr_fm` 训练，设置 `advantage_weighting.advantage_field=advantage_raw` 或 `advantage_normalized` 选择版本，`advantage_weighting.normalization=none` 保留其各自的尺度。训练使用相同的数据划分及 horizon。

以下各阶段也可单独执行，供调试和复用已有缓存。

## 离线状态特征提取（Stage 1）

独立使用冻结的 DINOv3 ViT-S/16，按数据集相机顺序提取每帧的 384 维 CLS Token 并做 L2 归一化。图像保持宽高比缩放后居中补黑边至 224×224，像素归一化使用预训练 processor 的参数。默认本体状态为左臂七个关节角度，使用训练轨迹的均值和标准差做 Z-score。

首次获取 Hugging Face 权重需要在模型页面获得访问权限并登录。也可将 `vision.model_name` 配置为已下载的本地模型目录。

~~~bash
python -m pip install -e '.[dinov3]'
python -m awbc_training.extract_state_features --config configs/state_features.json \
  --set dataset.root=/absolute/path/to/dataset \
  --set extraction.device=cuda \
  --set output_dir=outputs/state_features
~~~

`extraction.batch_size` 表示每次模型前向最多处理的图像数量。默认 `device=auto`，输出目录应为新目录。缓存包含全部观测帧及终态帧，按 episode_index、frame_index 排序。`state_features.pt` 保存视觉特征 `[N,C,384]`、标准化关节角度 `[N,D]`、三个索引张量以及本体均值和标准差；`sample_indices` 对应原始 LeRobot 的 `index`。`state_features.metadata.json` 保存相机顺序、数据划分、模型和预处理信息。对于 300 条轨迹的补丁数据集，N=60509、C=3、D=7。

## 跨轨迹状态匹配（Stage 2）

读取 Stage 1 缓存及其 metadata，沿用其中的训练轨迹划分。按 stride=1、horizon=40 构造有效动作窗口，短尾窗口以实际末帧作为结束观测。进度标签沿用 Dense IQL 的 `progress_raw` 线性插值规则，仅用于确认窗口两端具有有效进度，标签覆盖范围之外的窗口会被排除。数据集路径默认取 Stage 1 metadata，进度文件默认为数据集根目录的 `boundary_progress_iql.jsonl`。

~~~bash
python -m awbc_training.match_state_features --config configs/state_matching.json \
  --set retrieval.device=cuda \
  --set output_dir=outputs/state_neighbors
~~~

检索使用 FP32 分块矩阵乘法，默认每批 512 个查询。视觉相似度为各相机归一化向量内积映射至 [0,1] 后的平均值，本体相似度为标准化关节角度平均平方距离的 RBF（带宽 1.0），二者各占 0.5。每条其他训练轨迹只取融合相似度最高的一帧，所有候选按分数降序保存。默认取前 50 条用于后续局部基线。

输出 `state_neighbors.pt` 与 `retrieval_report.json`。缓存索引均为原始数据集的全局 `index`，并保存候选的 episode/frame ID 以及三种相似度。报告包含候选数量、Top-K 分布、重复/自身轨迹检查、耗时和 CUDA 峰值分配显存。当前 270 条训练轨迹对应 54186 个查询，每个查询有 269 个候选；若实际候选不足 50，报告记录不足的查询数并保留已有结果。

Stage 2 无需安装 DINOv3 模型依赖，直接使用生成好的 Stage 1 缓存。可通过 `--set state_features_path=/path/to/state_features.pt`、`--set dataset_root=/path/to/dataset` 或 `--set progress_path=/path/to/progress.jsonl` 指定移动后的文件。输出目录应为新目录。

## 状态条件基线（Stage 3）

从 Stage 2 的 `state_neighbors.pt` 读取每个查询按相似度排序的前 K 个跨轨迹邻居。默认 K=50、action_horizon=20，使用 `progress_raw` 的线性插值计算每个有效动作窗口的 `G=P(end)-P(start)`。短尾窗口以实际末帧为终点，保留正、负及零进度差。基线为邻居 G 的等权均值，局部标准差使用总体标准差（`correction=0`）。

~~~bash
python -m awbc_training.estimate_state_baseline --config configs/state_baseline.json \
  --set action_horizon=20 --set output_dir=outputs/state_baselines_h20
~~~

输出 `state_baselines.pt` 和 `baseline_report.json`，包括与 Stage 2 查询顺序对齐的 `query_indices`、`episode_ids`、`frame_indices`、`end_frame_indices`、`valid_lengths`、`progress_deltas`（G）、`baseline`（V）及 `local_std`（σ）。进度差与统计量为 float64。通过 `--set action_horizon=40` 或 `--set top_k=20` 可调整计算设置；只要新的 horizon 下有效训练窗口集合与 Stage 2 一致，即可复用其匹配缓存。若窗口集合变化，需用对应 horizon 重新运行 Stage 2。基线要求每个查询具备 K 个有效且来自不同轨迹的邻居。

## 状态条件 Advantage（Stage 4）

一次性导出两种 Advantage，`advantage_raw = G - V`，`advantage_normalized = (G - V) / max(local_std, sigma_min)`。默认 `sigma_min=0.005`，horizon 和邻居数量沿用 Stage 3，局部归一化不依赖训练 batch。

~~~bash
python -m awbc_training.export_state_advantage --config configs/state_advantage.json \
  --set state_baselines_path=outputs/state_baselines_h20/state_baselines.pt \
  --set sigma_min=0.005
~~~

默认输出 `outputs/state_advantages/advantages.jsonl`、`advantages.metadata.json`、`advantage_report.json`。每条记录含两种 Advantage、原始进度端点、局部均值及标准差、全局样本索引和前 K 个邻居的相似度统计。报告记录标准差下限触发比例及两种 Advantage 的分布。

Policy 可以使用已有的 `awr_fm` 目标，通过 `advantage_weighting.advantage_field` 选择其中一个字段。两种实验均使用 `normalization=none`，使权重计算直接采用选择的 Advantage 尺度。训练 horizon 和轨迹划分须与 Stage 4 标签一致，验证沿用普通 FM loss。

~~~bash
awbc-train --config configs/fm.json \
  --set dataset.root=/absolute/path/to/dataset \
  --set policy.dit.action_horizon=20 \
  --set training.objective=awr_fm \
  --set advantage_weighting.enabled=true \
  --set advantage_weighting.normalization=none \
  --set advantage_weighting.advantage_field=advantage_raw \
  --set advantage_weighting.labels_path=outputs/state_advantages/advantages.jsonl \
  --set advantage_weighting.metadata_path=outputs/state_advantages/advantages.metadata.json
~~~

比较局部归一化版本时，将 `advantage_weighting.advantage_field` 改为 `advantage_normalized`，并使用新的实验目录。

## 11. 离线推理

~~~python
from awbc_training.inference import load_policy

policy = load_policy("/path/to/actor.pt", use_ema=True, device="cpu")
# raw_images 是相机名到原始 uint8 RGB 图像的字典。
# raw_state 是完整原始状态向量，顺序与训练 metadata 一致。
raw_observation = {"images": raw_images, "state": raw_state}
observation = policy.prepare_observation(raw_observation)
prediction = policy.predict_action_chunk(observation)
execution = policy.predict_action(observation)
~~~

相机名使用 policy.config.camera_names。需要对比预测块与执行块时，两个调用传入同一份 initial_noise；执行块应等于完整预测块的前 n_action_steps 步。已由 dataset 切片、归一化的 batch 直接进入模型前向。

## 12. 常见问题与源码

| 现象 | 检查 |
|---|---|
| 找不到 awbc-train | 激活安装环境，或 python -m awbc_training.train |
| CUDA 为 False | 当前 PyTorch 构建、驱动、设备可见性 |
| Advantage 对齐失败 | critic 和 policy 的索引顺序、窗口、split、有效长度 |
| 导出找不到旧路径 | 用 export --set 覆盖数据与标签路径 |
| 缺少末帧进度 | 为当前实际末帧提供原始评分，复制帧显式沿用被复制帧评分 |
| 没触发仿真验证 | enabled、start_step 及训练实际完成的更新数 |
| success_rate 为 null | 对应 errors.jsonl、evaluation.json、stderr.log |
| 新实验目录已存在 | 更换输出目录，继续原实验使用 --resume |

src/awbc_data 负责轨迹、窗口和标签，src/awbc_models 负责模型、loss 和权重，src/awbc_training 负责训练、导出、推理与评测。

更多接口见 [数据说明](docs/DATA.md)、[模型结构](docs/ARCHITECTURE.md)、[训练说明](docs/TRAINING.md) 和 [数据审计](docs/data_audit/README.md)。


IQL Dense AWBC 的最终融合权重可通过 `dense_awbc.min_weight` 和 `dense_awbc.max_weight` 裁剪。
当前配置使用 0.1 和 10.0：先计算 `w = exp(log_b_Q + lambda * g)`，再取
`w_clipped = clip(w, min_weight, max_weight)`，最后在本次 optimizer update 的全部样本上
按有效长度 K 计算窗口损失系数 `alpha = w_clipped*K / sum(w_clipped*K)`。代码在 log 空间完成裁剪，避免指数溢出。
上下限约束的是归一化前的融合权重，softmax 后的系数不受这两个数值范围约束。
`critic_weight_cap` 仍只限制 critic 分支。两项设为 `null` 可保持原有不裁剪行为；
旧 checkpoint 缺少这两项时按 `null` 解释，恢复训练必须保持原来的裁剪设置。
