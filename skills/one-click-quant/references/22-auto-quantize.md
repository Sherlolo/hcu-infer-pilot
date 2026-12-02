# AutoQuantize：混合精度位宽计划（`utils/auto_quantize`）

> **权威来源**：`utils/auto_quantize/README.md`、`python -m utils.auto_quantize --help`、
> `utils/auto_quantize/api.py` / `scope.py` / `model_load/`。
> **与 `main.py --analysis` 的区别**见本文 §1 与 `20-analysis.md` 文首指针。
>
> **本工具只生成精度计划 JSON，不导出量化权重。** 真正量化仍走 MoE-Quant / examples / 其它后端。

## 1. 定位：何时用 / 何时不用

| | `utils.auto_quantize` | `main.py --analysis`（`20`） |
|--|--|--|
| 目标 | 在 `--effective-bits` 预算下，自动决定搜索范围内模块 **INT4 还是 INT8** | 诊断敏感层，指导 `--ignore` / 换算法 |
| 产出 | `autoquantize_plan.json`（完整 `module_bits`）+ Top-10 敏感度报告 | 文本层排序报告 |
| 是否量化 | 否（假量化评分） | 否；部分模式要**已有**量化产物 |
| 典型下游 | 读 plan → 制定混合 W4/W8 方案 → 再跑 GPTQ/RTN/examples | 改 ignore 后重跑 PTQ |

**选用 AutoQuantize 当**：要做 **混合 W4A8（或 W4/W8 分配）**、希望机器给出按组位宽，而不是手猜 ignore。  
**选用 `--analysis` 当**：量化已跑完、掉点排查、要找该忽略哪几层。

---

## 2. 使用限制（硬约束）

1. **环境**：需适配当前 NVIDIA/DCU 的 PyTorch，并安装 `nvidia-modelopt[hf]==0.47.0`（版本以 README 为准；保留厂商 PyTorch）。
2. **工作目录**：从 **one-click-quant 仓库根**运行；`--output` **不得覆盖已有文件**。
3. **模型输入**：本地 HF 目录（`config.json` + safetensors）。支持浮点；已接入解码的 Block FP8 / MXFP4 等可分析（须先解码到 FP16/BF16/FP32 工作精度）。架构须被 Transformers + ModelOpt 支持。
4. **单卡模式**：默认 `--parallel single` 需单卡装下**完整解码模型 + 评分开销**。装不下则不得强制坚持单卡。
5. **EP 模式（`--parallel ep`）**：
   - **仅**已实现 runtime：`mimo_v2`、`kimi_k3`、`kimi_k31`（见 `model_load/__init__.py`）
   - 须 `torchrun` 多进程；**专家数 % nproc == 0**；校准序列块数须为进程数的正整数倍
   - **无通用 TP**；未注册 EP 的模型不要传 `--parallel ep`
6. **候选配方固定**：权重 channel INT4/INT8 + 动态 per-token A8（见 plan `policy`）；不是任意 scheme 搜索器。
7. **校准**：文本决定梯度敏感度与 MoE 路由覆盖；`samples`/`seq_length` 影响分数与覆盖，**绝对分数不可跨设置横比**。
8. **输出语义**：score 是梯度扰动**代理**，不是实测 ΔPPL；Top-10 报告**不能**代替主 plan 做量化。
9. **每次跑完 AutoQuantize**用 `skills/scripts/plan_to_scheme.py` 生成方案（普通角色模式输出 `autoquantize_scheme.json`，极致模式输出 `exact_groups.json`）；普通角色配方参考该 scheme 报告，极致模式按 §9 导出精确目标（见 §6），不要只拿 Top-10 敏感度报告开跑。

---

## 3. 使用方法

### 3.1 依赖

```bash
python -m pip install "nvidia-modelopt[hf]==0.47.0"   # 勿覆盖厂商 PyTorch
```

### 3.2 单设备（通用 / 能装下的模型）

```bash
python -m utils.auto_quantize \
  --model /path/to/model \
  --calibration-data open-platypus \
  --calibration-samples 8 \
  --calibration-seq-length 512 \
  --effective-bits 4.2 \
  --device cuda:0 \
  --output /path/to/analysis/autoquantize_plan.json
```

- `open-platypus` 可换成本地 `.txt` / `.json` / `.jsonl`（每行一条文本字段）。
- 需要自定义代码时加 `--trust-remote-code`。
- DCU 设备名仍用 `cuda:0`（配合 `HIP_VISIBLE_DEVICES`）。

### 3.3 EP（仅 MiMo / Kimi）

```bash
CUDA_VISIBLE_DEVICES=0,1 HIP_VISIBLE_DEVICES=0,1 \
python -m torch.distributed.run --standalone --nproc_per_node=2 \
  -m utils.auto_quantize \
  --parallel ep --trust-remote-code \
  --model /path/to/mimo_or_kimi \
  --calibration-data open-platypus \
  --calibration-samples 8 --calibration-seq-length 512 \
  --effective-bits 4.2 --device cuda:0 \
  --output /path/to/autoquantize_plan.json
```

- 可加 `--dry-run`：只做元数据/分片预检，不解码大权重、不写计划。
- 可选：`--mxfp4-decode`、`--prefetch-blocks` 等（**仅 EP**；见 `--help`）。

### 3.4 常用参数

| 参数 | 含义 |
|------|------|
| `--effective-bits` | 搜索权重平均位宽上限，范围 **4～8**（预算，不是带宽） |
| `--exclude` / `--include` | 额外保留浮点 / 缩小搜索范围（源 config ignore 仍生效；exclude 优先） |
| `--policy` | JSON：仅允许 `exclude` / `include` / `grouping_rules` |
| `--calibration-samples` | 最多生成的 token **序列块**数（非原始行数） |
| `--dtype` | 分析工作精度：`bfloat16`（默认）/ `float16` / `float32` |

完整列表：`python -m utils.auto_quantize --help` 与工具 README。

### 3.5 一次运行写出的文件

| 文件 | 用途 |
|------|------|
| `--output`（主 plan） | **完整** `module_bits` / `groups` / `policy` / 覆盖与成本；量化决策以此为准 |
| 同 stem 的 `.sensitivity.txt` | 人读 Top-10 组（按 W4A8 分数） |
| 同 stem 的 `.sensitivity.json` | Top-10 结构化；含 `field_descriptions` |

---

## 4. 新模型适配规则

按需分层，**不要**混用 preprocess / MoE-Quant 注册表。

### 4.1 通用单卡路径（多数 Dense / 标准 MoE）

若 Transformers 能加载为普通 `nn.Linear`（或已支持的 3D fused experts），且单卡装得下：

1. 直接跑 §3.2；缺分组时用默认 `ModelAdapter` + ModelOpt 内置 grouping。
2. 若报 `Unsupported matrix module ...`：为该模块写 `ModelAdapter.targets_for_module`，或 `--exclude` 掉。
3. 融合组（q/k/v、gate/up、同层 experts）须同 bit：用 `grouping_rules`（capture group 正则）或子类 `grouping_rules`。
4. `in_features % 8 != 0` 的目标默认只允许 INT8（`allowed_bits`）。

### 4.2 需要自定义加载 / EP

| 扩展点 | 位置 | 何时 |
|--------|------|------|
| 源权重解码 / 架构加载 | `utils/auto_quantize/model_load/<family>.py` + `get_model_loader` | Block FP8、MXFP4、非标准 checkpoint |
| EP runtime | 同文件 `*Runtime` + `_MODELS` 注册 | 装不下单卡、需专家分片逐块加载 |
| 范围 / 分组 / 排除 | 子类 `ModelAdapter`（如 `MiMoScopeAdapter` / `KimiScopeAdapter`） | 特殊 fused 名、整层 experts 一组决策 |

注册 EP：在 `model_load/__init__.py` 的 `_MODELS` 增加 `model_type → (模块, Runtime类)`。  
**未注册则禁止对该模型宣称「可 EP」。**

### 4.3 适配检查清单

- [ ] `config.json` 的 `model_type` / architectures 已确认
- [ ] 单卡试通或已挂 EP runtime
- [ ] 源 ignore / `--exclude` 覆盖 vision、mtp、router 等不应搜的层
- [ ] `--dry-run`（EP）或小 `--include` smoke 通过后再全量
- [ ] plan `coverage` / `uncertain_groups` 可接受后再制定方案

---

## 5. 结果分析

### 5.1 先读主 plan，再读 Top-10

1. **`coverage`**：`complete=true` ≠ 所有专家都被校准触发；看 `uncertain_groups` / `unobserved`
2. **`effective_bits_target` vs `actual_effective_bits`**：实际平均位宽；未用满预算属离散组选择正常现象
3. **`module_bits`**：每个搜索目标的最终 4 或 8（量化执行的权威字段）
4. **`groups[*].scores`**：组级 W4/W8 代理分；`upgrade_gain ≈ S4−S8`
5. **敏感度 TXT**：仅 Top-10，按 **W4A8 分数**排序——**不是**升级收益排序，也不是最终升 W8 的充分条件

### 5.2 表格列怎么读（敏感度报告）

| 列 | 含义 |
|----|------|
| Rank | 按 W4 分数降序 |
| Group | **一次统一位宽**的决策组（可能是整层全部 routed experts） |
| W4A8 / W8A8 score | 敏感度代理；越大越敏感；非实测 loss |
| S4−S8 | 升 W8 的代理收益 |
| Bit | 预算求解后的选定位宽 |
| Params / Members | 计入预算的权重元素数 / 组内模块数 |
| Coverage | `unobserved=N` 等；`zero_scores` ≠ 可安全 INT4 |

### 5.3 预算直觉（候选仅 4/8 时）

```text
B_actual = 4 + 4 * p8    →   p8 ≤ (B_target − 4) / 4
```

例：`4.2` → 至多约 5% 权重元素为 W8。组大小不等时必须用加权，不能「数层数」。

---

## 6. 从 plan 到 scheme（必做）再量化

AutoQuantize **只**写 `autoquantize_plan.json`。普通角色级配方每次跑完后再生成 `autoquantize_scheme.json`，后续量化按 scheme（审过 `_exceptions`）执行，而不是直接啃完整 `module_bits` 或 Top-10 报告。

```text
源模型 → auto_quantize → autoquantize_plan.json
       → plan_to_scheme.py → autoquantize_scheme.json   ← 必做
       → 按 scheme 角色多数位宽 + _exceptions 翻译到后端
       → GPTQ/RTN/打包 → check_artifact + HumanEval
```

### 6.1 转换命令

单文件脚本（内置通用 MoE fnmatch + 位宽 atom 标签；**本脚本** Python ≥ 3.8 即可；量化执行仍须仓库 Python ≥ 3.10，见 `01`）：

```bash
python3 ./skills/scripts/plan_to_scheme.py \
  --plan /path/to/autoquantize_plan.json \
  --out  /path/to/autoquantize_scheme.json
```

| 产物 / 选项 | 角色 |
|-------------|------|
| `skills/scripts/plan_to_scheme.py` | plan → 角色级 scheme 报告（默认零外部依赖） |
| `--out` 写出的 `autoquantize_scheme.json` | **后续量化的权威方案报告** |
| `--profile`（可选） | 覆盖内置 role→fnmatch；JSON 形如 `{"patterns":{role:[...]}}` |
| `--atoms`（可选） | 覆盖内置 atom id 集合；JSON 形如 `{"wo":{...},"wa":{...}}` |

规则摘要：

- 按内置（或 `--profile`）fnmatch 把 `module_bits` 映到 role
- 每 role 取 **多数** bit → 映射到 weight atom 标签；A8 来自 plan `policy.activation_bits`
- **role 级方案表达不了逐层混位**：少数派层进 `_exceptions`，开跑前必须人工审

命名非常规时：用 `--profile` 扩 pattern 后再转换；禁止未经适配强制套用未匹配结果。

### 6.2 落到本仓库执行链

1. 确认 plan `model` 指纹与当前源模型一致；`coverage` / `uncertain_groups` 可接受  
2. 跑 §6.1，打开 `autoquantize_scheme.json`：读 `roles`（多数票）+ `_exceptions` + `_unmapped_module_bits`  
3. 翻译到后端（scheme 是报告，不是 `main.py --scheme` 现成键）：
   - **仅路由专家 W4A8**：多数 INT4 落在 experts、其余应保持浮点 → `--quantize_only_experts` + pack A8（见 `13` §3.1）
   - **混合 W4A8**：INT4 + INT8 并存 → `--force_int8` + pack A8
   - **examples 离线脚本**：按该目录 README / 单脚本参数写入 `mixed_precision`（或等价分组），一次跑完
4. 跑量化 → `check_artifact` → 按 `04` 做 HumanEval。pass@1 掉点 **≤ 2 个百分点**才达标，超线按 `00` F / `05` 升级
5. 例外层过多或 unmapped 偏大：加大校准 / 调 `effective-bits` 重跑 AutoQuantize，或手工覆盖例外层后再量化

---

## 7. 与其它文档的分工

| 文档 | 职责 |
|------|------|
| **本文 `22`** | AutoQuantize 限制、用法、适配、读结果、制定方案 |
| `20` | `main.py --analysis` 五模式诊断 |
| `13` | MoE-Quant 执行与仅路由专家 · 混合 W4A8 |
| `05` | 精度掉点排查阶梯（量化后） |
| 工具 README | 参数细节、预算公式、校准数据说明 |

## 8. 红线（本工具）

- 不得把 Top-10 敏感度报告当成完整量化配方  
- 不得对未注册 EP 的模型使用 `--parallel ep`  
- 不得伪造 plan 或跳过 `coverage` 审查直接开向量化  
- 不得声称 AutoQuantize「已完成量化」——量化交付须通过产物校验和 `04` §3.2 精度验收

## 9. 极致量化（用户允许混合 W4A8/W8A8 时）

1. **锁定搜索空间。** 固定模型、源配置保护项、量化算法、动态逐 token INT8 激活、逐输出通道 INT4/INT8 权重、目标推理版本与 TP。记录优化目标（默认实际权重字节最少，用户也可指定吞吐或时延）、校准集、KL 留出轨迹及候选数/机时预算。沿用任务预算；未指定时先测一个可执行的历史参考，最多再构建三个不同方案。明确要求全 W4 的任务继续走普通模式。
2. **盘点历史配方。** 对参考产物用 `report_quant_coverage.py --src "$SOURCE_MODEL" --artifact "$REFERENCE" --detail "$WORK/coverage.json"`。从明细选取 still_float、ignore、only_in、other 中的矩阵，按源参数量排序。对照模型 forward、checkpoint 索引和服务加载器，记录物理权重 → 运行时模块 → 融合/TP 后算子、共享或绑定关系、现有位宽、允许位宽和验证方式。共享参数只计一次。没有历史产物时先做源/源盘点，结合配方建立真实参考产物后复核。逐项区分用户硬保护、工具未支持和可验证的历史排除。源配置的 ignore 优先于 AutoQuantize include。拟扩展只在隔离 adapter/任务配方内具名开放授权候选，验证其余保护不变。自定义 ParallelHead、函数式投影、融合专家可需 adapter；embedding 查表单列。
3. **在预算内提案。** 从执行 checkout 核对 `utils/auto_quantize/__main__.py`、ModelOpt 版本及加载能力。缺入口可在独立工作树使用已核验包含该工具的执行版本，本地已核验 one-click-quant 的 `origin/moe-quant-v2` 含此入口。示例使用核验过的提交，`git -C "$QUANT_ROOT" worktree add --detach "$WORK/quant-search" 47bad06b2cc53c995dad409c4ac10c74abd11b03`（本地有该对象时）。若尚无该引用且允许联网，先 `git -C "$QUANT_ROOT" fetch origin moe-quant-v2`，核实 `FETCH_HEAD:utils/auto_quantize/__main__.py` 并固定该提交。记录分析与打包各自版本。先验证单卡能容纳完整解码与评分，或模型有已注册的兼容 EP runtime；服务 TP4 不能给分析工具提供通用 TP。DeepSeek 如不满足这两种条件，在授权预算内先适配并冒烟，否则标注自动搜索待适配，仅验证可运行的历史参考。在具备能力的执行根目录按 §3 运行 AutoQuantize，常用起始预算 4.2。低位宽候选 KL 退化时可试 4.5 或 5.0，稳定则向更低的可行预算试探。这是搜索范围内参数加权的预算。融合组、绑定权重以及仅支持 W8 的模块约束优先；相同模块位宽表与角色范围只构建一次。未覆盖的专家先补校准覆盖，仍不足则沿用已验证精度并标注。
有目标海光环境和代表负载时，在构建候选前按 §10 复用实测热点和原生计划生成性能候选。

4. **按完整模块表构建。** 在分析环境先用 `utils.auto_quantize.api.load_plan(path)` 校验成本、分组、形状元数据，按 §6 核对模型身份。极致模式运行下方转换，执行依据为 `module_bits`。输出只含明确命名的 W4/W8 目标和实际激活配置，保留同角色中的逐层例外。通用 Linear 且名称一致时，将该 JSON 作为 `GPTQModifier(config_groups=groups, ignore=protected)` 的 config_groups 输入既有 oneshot 校准与打包链。特殊 MoE/TP 路径按实际物理权重别名翻译到 examples 或 MoE-Quant，映射表逐项对账。无法表达某组时在任务 checkout 扩展 packer 或保留参考方案并注明。每个目标必须恰好命中，核对 pack 后位宽、scale、保护层及真实运行时分发。可用下方 `--verify-plan` 对账搜索范围内的落盘位宽，非零退出时定位缺失或冲突。名称不一致时按已核实映射传 `--module-map`，JSON 值是实际张量的规范化键列表（例如 `{"lm_head":["head.weight"]}`）。源精度、布局或别名使脚本无法推断时，用后端 packer、原始形状和 scale 取证，仍无法证明则保留待验证状态。该对账只验证存储，A8 分发另行取证。角色级多数票与 Top-10 摘要只用于解释。
5. **增加历史未覆盖角色。** 先验证真实形状的加载、scale 切分、动态 A8 和目标 DCU 内核。以同一参考逐次只变一个角色，预算允许再测组合。以 DeepSeek-V4.1-Flash 为例，先核实现有 shared experts 的 gate/up 和 down 是否已执行 W8A8；分别尝试主模型 `head.weight → lm_head` 和草稿 `mtp.*.markov_head.head.weight`，后者与 `markov_head.embed` 查表分别盘点。新增头用 W8A8 起步。草稿实验启用 DSpark，固定负载和草稿长度，对照接受率、每次验证平均接受长度及吞吐；未触发路径列为待适配。独立候选通过后，组合也须重新取证。
6. **筛选与停止。** 按 `04` §3.4 用同一 BF16 缓存给参考和每个真实候选打 KL 分。优先对核验了目标内核、KL 与目标成本构成非劣解的产物做长生成和最终 HumanEval。最小字节目标用实际所有权重分片字节（含 scale、padding、浮点保留项）；速度目标用相同负载的无 Prof 吞吐/时延。按目标优先验收，在已测且达标的候选中选择；首选失败时，在剩余预算内按客户目标重看其余已打包候选，包括 KL 较差但可能通过任务验收的方案。预算不足时将未测者列为未验收。所有实验共用预算。没有达标新候选时，可交付已通过相同验收且满足客户约束的历史参考，说明此次未取得改进；否则报告未达标或待验证。

```bash
python3 "$QUANT_SKILL/scripts/plan_to_scheme.py" --exact-targets \
  --plan "$WORK/autoquantize_plan.json" --out "$WORK/exact_groups.json"
# 使用 exact_groups 完成真实打包后
python3 "$QUANT_SKILL/scripts/report_quant_coverage.py" --src "$SOURCE_MODEL" \
  --artifact "$CANDIDATE" --verify-plan "$WORK/autoquantize_plan.json"
```

## 10. 用海光 GEMM 实测细化原生 ILP

AutoQuantize 已调用 ModelOpt 的全局 ILP。在 `moe-quant-v2` 的 `utils/auto_quantize/api.py` 和 `ep.py` 中，每组候选提供梯度扰动分数，成本为 `weight_elements × bits / 16`。EP 先汇总各 rank，再求一次全局解。保留此结果为参考方案。普通 W4A8 或只需按平均位宽分配的任务直接用原生入口。极致模式有实际海光环境和负载时，由 Agent 完成下面的取数和比较。缺测时记录覆盖范围，继续用原生计划做可执行的工作。

**取热点与调用次数。** 从 InfraFlow 的 `hcu-infer-analyze` 及 `profile-analyze` 复用已验证的归因、rank、phase、`operators[].key/calls/attributed_us/in_hot_set`。先测累计墙钟贡献高或逻辑 FLOPs 高的投影。用实际调用链将 key 映射到 AutoQuantize 的完整 group 名。M/N/K 取 TP 后本 rank 的实际形状；MoE 取路由命中的专家和实际 token 数。各 phase 取代表性 rank，prefill/decode 按业务频率加权。对每次物理调用列出内部所有 GEMM 的 [M,N,K]（batch/grouped 按实际矩阵计），逻辑 FLOPs 为 `calls × Σ2MNK`。同一融合调用需要共同定宽的组放进一个 bundle。单 key 聚合了不同层时，有归因证据才可按调用数拆分。无法归因的组保留在原计划。

**在目标设备跑算子。** 按相同本地 shape、stride、并行方式、输入/输出 dtype、路由分布、epilogue 比较原精度、逐通道 W4A8/W8A8。包括运行时动态 A8、scale 和必要的在线变换。预先完成离线权重打包；先核实算子数值及实际分发。优先运行绑定的 LightOp / hipBLASLt / rocBLAS 或引擎已有 benchmark。需调用引擎层时，Agent 在任务 checkout 为其已有推理入口写薄适配器，在目标容器中运行以下命令。客户只需给模型、目标环境和业务负载。适配器由实际模型/后端决定。

```bash
PYTHONPATH="$WORK${PYTHONPATH:+:$PYTHONPATH}" python3 "$QUANT_SKILL/scripts/bench_gemm_paths.py" --case "$WORK/case.json" \
  --adapter task_bench:prepare --out "$WORK/case-timing.json"
```

`task_bench:prepare(case, precision)` 放在 `$WORK/task_bench.py` 中。工厂加载/准备一次权重、输入及路由，返回零参数函数，一次调用对应一整个已映射算子。CUDA API 在 DTK PyTorch 上使用；函数在当前设备和 stream 完成工作，辅助 stream 须先 join。本入口测单 rank 本地算子；跨 rank 同步/通信留给服务实测。case 的 hardware 字段使用 `torch.cuda.get_device_name()` 实际返回值。case JSON 提供 `target`（下例五项）、`layout_id`（含权重/激活格式、stride、融合及路由标识）、`gemms` 及 `expected_kernels`。后者按 `original`、`4`、`8` 列出从实际引擎确认的特异内核正则，第一条匹配实际 GEMM 主内核，其余覆盖独立 A8 或必要的融合内核。核名无法分辨精度时，须进一步取证，本入口只对分发可区分的路径做性能求解。缺乏支持的位宽省略。脚本先预热，单独检查 profiler 分发，再在关闭 profiler 的情况下用设备事件重复计时。已有 benchmark 可直接转换为相同 JSON 契约，保留原始日志引用：`target, layout_id, gemms, measurements`，同时存实际设备名 `device`。每条 measurement 含捕获的内核列表 `kernel`、其中的 GEMM 主内核列表 `compute_kernels` 和重复测量的 `samples_us`。

**把读到的证据交给整数规划。** 下例是 `measurements.json` 的字段示意。路径相对于该文件，哈希来自对应文件的原始字节，window 指向 InfraFlow `profile-analyze` 输出。一个 window 只选一个代表 rank；可为另一 phase 添加独立 window。`weight` 表示每个业务周期内该观测窗口的重复次数。使用相同样本权重，使不同长度窗口可比。

```json
{
  "plan_sha256": "<原生计划 SHA256>",
  "target": {"hardware":"<卡型>", "engine":"<引擎及提交>", "driver":"<DTK及驱动>", "tp":4, "workload":"<固定负载指纹>"},
  "windows": {"prefill":{"profile":"prefill-profile.json","sha256":"<profile SHA256>","rank":0,"weight":1}},
  "bundles": [{"groups":["<plan.groups 的实际键>"],"cases":[
    {"window":"prefill","key":"<operators[].key>","layout_id":"<同 bench>",
     "physical_callsite":"<组/phase/形状桶>", "mapping_log":"anchors.json", "mapping_sha256":"<映射文件 SHA256>",
     "gemms":[[128,4096,2048]],"bench":"case-timing.json","sha256":"<bench SHA256>"}
  ]}]
}
```

```bash
python3 "$QUANT_SKILL/scripts/solve_gemm_bits.py" --plan "$WORK/autoquantize_plan.json" \
  --measurements "$WORK/measurements.json" --objective latency --out "$WORK/gemm-plan.json"
python3 "$QUANT_SKILL/scripts/plan_to_scheme.py" --exact-targets \
  --plan "$WORK/gemm-plan.json" --out "$WORK/gemm-groups.json"
```

`anchors.json` 由 Agent 对照 trace 关联 ID、框架 callsite 和运行时层名生成。以唯一 physical_callsite 为键，每项包含 `profile_sha256, rank, anchor_key, groups, calls, events_per_call, evidence`。选每次逻辑调用恰好出现一次的 GEMM 主事件作锚，`events_per_call=1`，`calls` 是已核实的物理调用数。分阶段/形状分别建桶，不再把同次动态 A8 等辅助事件算作另一整条路径。evidence 写关联材料位置。Prof 缺少 matched 标记时，只有独立运行时 hook 或调用计数证据完成了对应才填 `independent_mapping: true`，无法验证的留在原生方案。

求解器在 CPU 使用 SciPy 的 `optimize.milp`。每个 bundle 一个二元变量（0=W4A8，1=W8A8）。只允许在所有已列负载下实测有实现、且所有融合组均支持的位宽；原精度作耗时对照，保护层保持源精度。未纳入本轮实测的组沿用原生分配，校准不确定组锁住原分配。保持原平均位宽预算，默认全模型搜索组的加和敏感度上限取原生分配的实际分数。同一份校准允许用 `--max-proxy` 调整代理预算生成另一候选，记录该取舍，最终精度门槛不变。

目标 `latency` 最小化 `Σ(业务权重 × 实测调用数 × 该位宽的中位耗时)`。时间相同时优先把逻辑 FLOPs 更多的调用放在低位宽。客户优先体积时用 `size` 先最小化搜索权重载荷，再按实测时间和 FLOPs 打破平局。FLOPs 指导选测与同分取舍；时间项已经包含 M/N/K 的影响，不再乘一次 FLOPs。报告列原精度和所选位宽的加权算子耗时、覆盖组、逻辑 FLOPs、代理预算与实际值、计划指纹。保护层与未测组不计入算子耗时估算。若与原生方案相同则复用其产物；无可行解时列冲突约束。新分配仍须按 §9 打包对账、目标后端 KL/长生成、HumanEval 验收。性能目标用原精度、原生计划与新候选的同负载无 Prof 服务 benchmark 核对吞吐、TTFT、TPOT。
