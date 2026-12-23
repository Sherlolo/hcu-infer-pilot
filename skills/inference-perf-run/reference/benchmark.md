# 推理测试参数与核验规则

以下命令从 `inference-perf-run` 目录运行。请替换为已确认的脚本路径，输出目录用独立的可写路径。

## 1. 确认环境和输入

先核对服务脚本中的模型路径。A1 默认使用实际权重目录名，`--name` 只能补充可核实的模型名或量化信息，不能用测试任务名替代模型。不要用调度测试的 AI 名称冒充被测模型。模拟测试要明确标注模拟模型和模拟设备。

用已确认的节点信息设置 `--supernode yes` 或 `--supernode no`，也可在该节点预设 `PERF_SUPERNODE=yes` 或 `no`。不能用“单机”或卡数推断。卡型、单卡显存默认取自所选设备的 hy-smi 结果。采集不可用时，预览时可传已核实的 `--card-model` 和 `--card-memory`。未知字段写“待确认”，只在有证据时补齐。

- 在用户授权的 Linux 节点和容器中运行，使用服务对应的 Python、Bash、模型权重和 tokenizer。核对 `orjson` 和对应框架原生客户端。Excel 依赖已随工具包提供。SGLang 用 `python -m sglang.benchmark.serving`，旧版仅在核对 `--help` 后加 `--legacy-sglang`。vLLM 用同环境的 `vllm bench serve`。缺少必要选项、逐请求明细或可核验的服务配置时停止并报告。
- 仅执行可信的单服务前台 Bash 脚本。可用简单变量赋值、`export`、反斜杠续行及 `sglang serve`、`vllm serve`、常见 `python -m` 命令（含 `hcu_sglang.launch_server`）。遇到后台进程、管道、动态命令或未解析变量，先取得等价的前台启动命令。不要执行未知包装脚本来猜配置。启动命令会进入工作簿，先移除凭据，检查注释和环境变量。
- 核对模型、框架、设备、TP、端口和实际物理卡数。HCU 测试先按当前 Cookbook 和项目约定预约测试卡、检查占用、固定并记录实际核心与显存频率。可用时结合 `hcu-sglang-deploy` 和 `model-bench`。工具的显存检查不能代替预约和锁频。程序采集所选 HCU 的实际型号、显存和启动前频率快照。默认拒绝显存占用超过 64 MiB 的卡。仅在用户明确同意共用指定卡且已核查占用时，才能传 `--shared-device 卡号:允许已用MiB上限`，不得修改其他用户的进程或共享卡设置。
- 用可核实的信息补 `--name`、`--hardware`、`--card-model`、`--card-memory`。默认按 TP 估算各阶段卡数。实际卡数与 TP 不同或使用流水并行时显式传 `--card-count`。卡数不能低于 TP × PP，不能超过脚本开放的设备数。单机请用一组不重复的数字卡号指定可见设备，不使用非零 GPU 偏移或非默认步长。此参数对全部阶段生效，无法共用同一折算口径的配置分开测试。IFB 共卡时 P、D 都按同一组卡数计算。

## 2. 选定测试阶段

- `--stages` 和 `--concurrency` 均未指定时，普通 SGLang 前台脚本默认执行 IFB、在线首 token、模拟单 D。需要独立 P 时加 `--prefill-mode dedicated`。独立 P 或模拟单 D 脚本默认只测自身角色。
- 普通 vLLM 脚本或用 `--attach` 复用的普通服务默认测 IFB 和在线首 token。复用模式不切换角色。vLLM 另给 `--decode-script` 可增加模拟 D。
- 用户指定阶段时设置 `--stages`，多个名称以英文逗号连接。显式传入 `--concurrency` 且未指定 `--stages` 时只测原脚本角色。若用户明确要求自定义档位及多阶段测试，必须同时传入这两个参数。下表以普通服务脚本为起点。

| 需求 | 参数与实际服务 |
| --- | --- |
| IFB | `--stages IFB`。正常服务完整生成，记录 TTFT、TPOT 和整轮吞吐，端到端结果单列 IFB 摘要。 |
| 在线首 token | `--stages Prefill`。默认 `first-token`，沿用普通服务，只生成 1 token，计入调度和排队。 |
| 独立单 P | `--stages Prefill --prefill-mode dedicated`。SGLang 派生 `prefill` 服务，使用 `mooncake_tcp` 和独立 bootstrap 端口。客户端的 `--fake-prefill` 在这里模拟对端，P 仍执行真实输入处理。 |
| 指定缓存目标 | Prefill 加 `--prefill-cache-hit-rate 0.90`，IFB 加 `--ifb-cache-hit-rate 0.90`。vLLM 使用普通服务。SGLang 受控 P 默认用独立 P，在线首 token 需显式指定。 |
| 模拟单 D | `--stages Decode`。SGLang 服务使用 `decode` 和 `fake` KV 后端，客户端带 `--fake-prefill`。vLLM 服务须启用 `DecodeBenchConnector`。模拟 D 不参与 P 选档，TTFT 留空。仅用于评估生成阶段的性能。 |
| SGLang 单 P 或单 D 需要 Mooncake | 确认插件要求 Mooncake 且镜像支持按请求模拟对端时，预览加 `--sglang-pd-backend mooncake`。保留原脚本的 DSPARK 等参数。原生压测须核对 `result.bootstrap.json`，指定命中率的单 P 核对每条请求的 `fake_peer` 和 `cached_tokens`。未通过核验时停止，保留日志。 |
| SGLang 三阶段，含独立 P | `--stages IFB,Prefill,Decode --prefill-mode dedicated`。同一模型只交付一份 Excel。 |

SGLang 自动派生独立 P 和模拟 D 时会移除 `--enable-gdn-ssm-replay`，保留原脚本并在报告中说明差异。可用 `--prefill-script`、`--decode-script` 指定同模型同框架的独立脚本，同时用 `--stages` 选中对应阶段。vLLM 不自动派生独立角色。只有普通服务时可测 IFB 和在线首 token，不得把两者当作独立 P、D。

### IFB 与 Prefill 的缓存目标

只给用户明确指定的阶段传目标。两个参数相互独立，组合测试时也不影响 Decode。90% 可以写 `0.9` 或 `90`。取值范围为 [0, 1) 或 (1, 100)，每条输入至少留一个新 token。明确指定 0 时用独立随机 token ID，不预热。省略参数时沿用原生客户端，每档正式 P 和 IFB 重新取种，记录在 `case.json`，无需清空服务缓存。

普通 vLLM 服务支持以下预览。第一条只测 IFB。第二条用普通服务测 IFB 和在线首 token。普通 SGLang 服务也可用相同参数。

```bash
python -B scripts/run_suite.py ./serve.sh --stages IFB --ifb-cache-hit-rate 0 --plan
python -B scripts/run_suite.py ./serve.sh --stages IFB,Prefill --ifb-cache-hit-rate 0.50 --prefill-mode first-token --prefill-cache-hit-rate 90 --plan
```

- 对 vLLM 受控 P 及两个框架的受控 IFB，使用本地模型目录的 `tokenizer.json`（也支持 `tokenizer-compat/tokenizer.json`），通过原生流式接口直接发送 token ID。IFB 保持指定输出长度，P 输出 1 个 token。正式组每档保持 `5 × C` 个请求。
- 正值场景每个副本串行预热两次，每次只生成 1 个 token。仅预热指定副本，正式组由服务调度。vLLM 使用 `X-data-parallel-rank` 并检查 `/metrics` 各 engine 输入增量，SGLang 多副本检查 `dp_rank`。漏预热、额外流量或计数缺失时停止该档。使用能看到所有副本的独占服务端点。
- 核对 `warmup.json`、`result.json` 和 vLLM 的 `after.json`。预热、短请求与正式组计时和命中计数隔离。按实际计数报告命中率，KV 块对齐可能使实测与配置存在偏差。保持用户指定的输入长度，不调整目标来凑整数。
- 不同目标分别使用新的结果目录，保留 `inputs.json`、`pool.json` 和每档请求摘要供离线复核。

#### SGLang 受控 Prefill

只要求 Prefill 时显式传 `--stages Prefill`。以下命令预览独立 P 的默认十档。

```bash
python -B scripts/run_suite.py ./serve.sh --stages Prefill --prefill-mode dedicated --prefill-cache-hit-rate 0.90 --plan
```

组合测试可将阶段改为 `--stages IFB,Prefill,Decode`，`--prefill-cache-hit-rate` 只影响 P。先核实预览中的阶段、`config.prefill_cache_hit_rate` 和启动命令。要求 Mooncake 的 HCU 服务显式加 `--sglang-pd-backend mooncake`。保留 MTP / DSPARK 配置。

1. 工具按服务实际页大小分配各请求的前缀长度。目标针对每个并发档的输入 token 总数。若不能整除，按整页取最接近的可用值并报告实际比例与偏差。每条请求保留至少一个新 token。
2. 仅使用原生请求。每档每个参与的 DP rank 先预热各个非零前缀，再换新尾部发送探针。部分版本对模拟 D 对端请求跳过前缀缓存写入。若探针计数与计划不符，保留该档 `warmup/` 和 `probe/` 响应并停止，不发该档正式请求。报告实际计数和服务角色。禁止复制或修改插件、替换模块、注入环境或清空服务缓存来凑目标。
3. 预热和探针均排除出正式轮。核对每条响应的命中数和计划，再按每档 `Σcached_tokens / Σprompt_tokens` 计算实测命中率。缺计数、与计划不符或无法生成有效前缀时停止并说明，不得把目标当实测。按新增输入吞吐选档。交付说明须标明受控前缀和服务角色。多比例对照见第 6 节。
4. 只在用户明确选择普通 SGLang 服务的在线首 token 时使用 `--stages Prefill --prefill-mode first-token --prefill-cache-hit-rate 0.90`。此时使用普通启动脚本，省略 PD 后端和对端字段，核实逐请求 `fake_peer=false`。独立 P 的模拟对端模式为 `fake_peer=true`。此字段记录客户端发送方式，实际命中数来自服务返回的 `cached_tokens`。两种结果分别标注，不自动切换，不混合选优。

## 3. 预览后执行

在本技能目录执行，替换脚本路径，使用绝对路径引用模型和依赖。下面是用户只给启动脚本时的默认预览命令。用户指定的阶段或测试范围在预览时就要传入。

```bash
python -B scripts/run_suite.py ./serve.sh --plan
```

核对后执行返回的 `run_command`。它会在启动前比对本轮脚本与所选参数。校验仅用于检查一致性，不证明授权或脚本可信。

1. 核对计划中的阶段、命令、长度和每档请求数。`--plan` 只做静态检查，不启动或发请求。省略 `--out` 会新建带时间的目录，指定目录时须使用新路径。只有明确复用已授权实例时才加 `--attach`，该模式不启停服务或切换启动脚本。端口或卡被占用时先核对归属，禁止停止别人的服务。
2. 每档维持并发上限 C，完成一个请求补一个，发满 `5 × C` 个正式请求。每阶段先做一次 C=1 的短请求冒烟，冒烟和预热另计。IFB 和 D 默认 131072/1024 token，P 为 131072/1。按用户要求用 `--input-len`、`--output-len` 调整，P 仍固定输出 1。容量不足时报告上限，不自行缩短场景。
3. 脚本检查健康状态、模型、有效服务配置、角色与上下文。普通服务还做一次已知答案短生成，先续写法国首都，未匹配时再试聊天接口。两次都未得到 Paris 或巴黎就停止。这个检查适用于通用文本模型，只是最低限度的可用性检查，不能替代精度评测。独立 P 和模拟 D 无法据此验证答案质量。逐档核对完成数、输入输出总数及逐请求长度。默认不主动清缓存，记录种子、实际缓存命中和 Draft 配置。可用 `--note` 说明模拟接受长度、缓存条件或配置差异。服务就绪和单档客户端超时分别由 `--ready-timeout`、`--case-timeout` 控制，单位为秒。
4. 超时、显存不足或核验失败时立即停止。检查 `manifest.json`、对应的 `*.server.log`、阶段的 `effective.json` 及该档 `case.json`、`client.log`、原始结果。仅清理本次创建的进程，确认端口和测试卡释放。保留原目录，修复后在新目录重测。不要手改完成标记或用其他档位补缺。

## 4. 核对固定档位

| 并发上限 C | 1 | 2 | 4 | 8 | 12 | 16 | 20 | 24 | 28 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 正式请求数 | 5 | 10 | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 160 |

- 预览必须有 `preview.adaptive=false` 和 `preview.final_grid_known=true`。`preview.initial_requests` 列出每档并发和请求数。默认每阶段共 735 个正式请求，三阶段共 2,205 个。核对每个阶段的 `concurrency` 与 `config.search_policy.levels` 一致。计划不符时停止。
- 仅在用户明确指定上限时传 `--max-concurrency N`，只保留默认表中不超过 N 的档位。例如上限为 15 时测 1、2、4、8、12。若用户指定其他档位，则传 `--concurrency` 和完整的升序列表。两者互斥。
- 按计划顺序每档测一次。吞吐下降或 D 超出时延门槛时仍要测完计划档位。即使最后一档吞吐仍在上升，也不能额外加档。所有正式请求成功且原始记录核验通过后，才从本轮计划内的实测结果中选档。

## 5. 核对并交付

- 单测 IFB 时回读两页的 A1 和 C4:N4。测 P/D 时回读两页的 A1、第 3/6/7/8 行 E、G、H、I、J 和各档明细 D。检查 `metadata_pending`，非空时列出待确认的配置，不能称为配置均已核实。E 取同阶段实测的投机解码配置，明确关闭写“未启用”，不能根据权重名含 MTP 判断。已测但没有达标档位时保留已核实的配置，性能数值留空。未测阶段 E、J 和性能数值留空，F 仅保留测试名和门槛。

- 成功后查命令末尾 JSON 的 `excel` 和 `audit` 路径，读取 `search` 的执行顺序和入选并发。按 `summary` 返回 P/D 选档，有 `ifb_summary` 时一并返回 IFB 整轮输出吞吐最高一档的实测值。按 `results` 核对各档实测值及单位。逐项确认 `audit.json` 中 `complete=true`、各档 `raw_verified=true`、阶段和档位齐全。核对工作簿中的实际启动命令、卡数、日期、明细和汇总来源。原始文件与审计记录留在测试机，远端运行后取回实际生成的 Excel。每个模型、每组可比条件返回一份可打开的 `.xlsx`，无需写入飞书。
- 检查“测试明细”第 10 行的场景标题是否与实际测试配置一致，C12 是否显示“并行策略”和 `Attention + MoE`。首条明细和启动命令从第 13 行开始。确认总表链接跳转到对应的实测档位。
- P 选实测新增输入吞吐最大的一档。新增量按本轮输入减实测缓存 token，缺计数不推定零命中。D 按 Mean TPOT 严格 `<20 ms`、`<30 ms`、`<50 ms` 分别取最大输出吞吐，允许同一档入选多行。每行时延和吞吐来自同一档。区分未测与未达标。实际平均并发为各请求在途时长之和除以整轮时长，可低于并发上限。
- 必须交付填有结果的“性能总表”。第 3 行为 P，第 6、7、8 行为三个 D 门槛，F 列给出 C 和明细行。数值留空时区分 `untested` 和 `no_passing_point`。IFB 单独汇总为 `ifb_summary`，核对 `audit.json` 的 `ifb_source`。只测 IFB 时，两页顶部第 4 行显示 IFB 实测结果，四行未测 P/D 隐藏。混合测试在总表停止说明下方另列 IFB。不可把 IFB 数据代入 P/D 的门槛。导出后程序会核对总表和明细顶部与来源数据是否一致。
- 并行策略统一写 `Attention + MoE`，如 `dp4/tp2 + ep8`。同一组卡分别做两种计算，无需累加卡数。按服务实际 Attention DP、CP 和 MoE EP、DP 折算各自的 TP。普通副本与流水并行另标。省略 DP1。经权重配置确认的稠密模型只写 Attention 策略，如 `tp2`。MoE 模型保留专家并行度，如 `tp1 + ep1`。未知项标待核。
- 三阶段的 `input_all`、`output_tps`、`total_tps` 分别按全部输入、全部输出、二者之和除以正式轮耗时。按输入 token 减实测缓存 token 计算 `input_new`，无可靠缓存计数就留空。输出 1 token 的 P 也计入输出吞吐。模拟 D 的缓存命中率和 TTFT 留空，逻辑输入可包含模拟 KV，不参与 P 选档。
- 接受率按整轮接受草稿数除以提议草稿数。SGLang 接受长度按输出 token 除以 verify 次数。vLLM 按原生计数计算 `1 + 接受草稿数 / 草稿轮数`。缺少可靠计数就留空。峰值与整轮吞吐分开，在线首 token、独立 P、离线固定 batch、模拟 D 和 IFB 分开解释。只报告已测档位中的最高值，不外推到生产容量。
- 附带的 `make_prompts.py` 和 `bench_stream.py` 仅供单独诊断 SGLang IFB。前者默认每轮生成新 ID，指定相同 `--seed` 与 `--round-id` 可重放同一 tokenizer 的输入。后者检查输入摘要，TPOT 无法可靠观测时留空。诊断结果不混入 `run_suite.py` 的原生测试。

## 6. 可选的单 P 前缀复用对照

仅在用户明确要求比较多个复用比例或另做固定并发对照时使用。单一目标的正式单 P 测试按第 2 节执行，不能用本节对照替代。保留启动脚本的实际配置，不更改缓存开关、不清空缓存、不模拟命中计数。用户同时要求标准测试和对照时，先完成标准测试并释放服务，再在同一环境执行对照。只要求对照时可独立运行。不要向正在压测的实例插入额外请求。

从本技能目录运行。以下示例使用 8 个 Attention DP 分组、固定并发 8、三档目标复用率。并发优先按用户指定值，未指定时每个可核实的 Attention DP 分组用一条并发通道，只有一组时用 1。长度、卡数、预约、超时和共卡授权按实际情况核实。需有 SGLang 本地模型目录和 tokenizer.json，服务须支持指定 DP 路由及返回逐请求 cached_tokens。

```bash
python -B scripts/run_prefix_check.py ./serve.sh --prefix-reuse-pct 0,50,90 --compare-concurrency 8 --plan
```

已有同模型完整 Excel 时，在预览中加 `--base-excel /实际路径/模型.xlsx`。逐项核对预览，只执行其返回的 `run_command` 一次。工具在新目录生成带“前缀缓存对照”页的副本，只交付合并后的一份。原文件、总表选档、正式明细不变。单独对照只生成对照页。结果保留在新目录的 audit.json 和各组原始响应文件。

- 每档独立构造 token ID，每通道固定路由。0% 使用新输入，不预热。非零目标先发一次同前缀、不同后缀的预热请求，预热不计入正式请求和耗时。每档 5×并发个正式请求，输出 1 token。此处平均 TTFT 为非流式单 token 请求的往返时间。仅在本次对照组之间比较。
- 目标占比是共享 token 数除以输入长度，页对齐、路由、回收或禁用缓存都会影响实际命中。汇报目标、实测整轮命中率、单请求范围、总输入和新增输入吞吐。缺计数停止，不用目标替代实测。模拟 D 无真实 P，不能做这个对照。
- MTP / DSPARK 的草稿接受率来自有解码的 IFB 或单 D 正式轮计数。单 P 不填草稿接受率。模拟 D 的结果只适用于该模拟条件。若启动脚本带模拟接受参数，注明条件并与自然接受率分开，不代填指标。
- vLLM 服务可通过 `--speculative-config` JSON 或对应点号参数配置 `rejection_sample_method=synthetic`。例如每轮 3 个草稿，`synthetic_acceptance_length=3` 时目标为 `(3-1)/3 ≈ 66.67%`。输出截断和起止轮次会影响实测值。报告注明模拟条件，实测接受率只取正式轮计数。
- 用户只要求单 D 模拟接受率时，单独生成 D 脚本，保留原始脚本和单 P 配置。先查当前框架实现。例如 HCU SGLang 0.5.22 的 DSPARK 在静态全量验证下，块大小为 5、固定猜中 4 个时，使用 `SGLANG_SIMULATE_ACC_LEN=5` 和 `SGLANG_SIMULATE_ACC_METHOD=match-expected`，长度包含 1 个额外 token。核对服务进程的运行参数，逐档检查候选数、猜中数和验证次数。没有计数时报告未验证，不能将目标 80% 写成实测值。
