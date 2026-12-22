# 核验与导出规则

以下命令从 `inference-perf-fill` 目录运行，输入与输出请使用实际路径。

## 核对档位与总表来源

默认每阶段固定测 `1,2,4,8,12,16,20,24,28,32` 十档，每档 `5 × C` 个正式请求，共 735 个。用户明确指定其他档位或上限时，以本次核准的固定计划为准。核对 `config.search_policy.levels`、各阶段的 `search.order` 与升序明细。缺档、额外档位、误标完成或配置不一致时停止正式交付。历史测试按原清单核验，不能混入本轮标准结果。

只比较通过核验的计划内实测档位，全部指标取同一来源行。IFB 单列整轮输出吞吐最高的档位。第 3 行选 P 扣除缓存命中后的最高新增输入吞吐。第 6、7、8 行分别在 D 的平均 TPOT 严格小于 20、30、50 ms 的档位中选最高输出吞吐。没有达标档时标明未达标，数值留空。额外的前缀复用对照只进独立工作表。

清单有 `config.prefill_cache_hit_rate` 时，该值是 SGLang Prefill 测试的目标。按服务角色和原始请求核对 `method`。独立 P 为 `dedicated`，普通服务在线首 token 为 `first-token`，不得替换或混合。曾修改插件的测试结果不纳入原生测试。明细 K 和总表 D3 只填逐请求实测缓存命中率，不能照填目标值。若目标未满足或缺少实测计数，保留证据并报告。草稿接受率与 KV 缓存命中率分开，单 P 不填草稿接受率。

## 交付 Excel

IFB 端到端结果独立汇总，按 `ifb_source` 核对来源。单测 IFB 时，性能总表和测试明细顶部直接展示 IFB，隐藏四行未测 P/D。混合测试保留 P/D 原布局，另在总表下方展示 IFB。只测一档须说明不能判断峰值。

核对两页的 A1 模型、E 列 MTP / DSPARK、G 卡型、H 单卡显存、I 超节点和 J 并行策略。检查 JSON 的 `metadata_pending` 待确认单元格列表。即使指标核验通过，也要说明仍未确认的配置。已验证的投机解码配置在各阶段明细 D 列保留，确认关闭则填“未启用”。不能从权重名称、API 调用者或其他阶段推断。

有整轮测试目录时，优先在本技能目录执行 `python scripts/collect_suite.py RUN_ROOT RESULT.xlsx`。RUN_ROOT 内须有 manifest.json。只收清单列明的阶段，可只测一个或两个阶段。stages 中每个阶段的 cases 为相对目录列表，须与 concurrency 中各档对应。每个目录须有恰好一条 rows.jsonl 记录，原始结果文件与它同目录，文件名取自 evidence。拷贝服务器结果时保留整个目录结构。

新版清单的顶层 schema_version 为 2。普通服务须有可复核的已知答案短生成。保留同版本的 inference-perf-run 和 inference-perf-fill 两个并列目录。收集时只读解析阶段目录的 effective.json、每档 case.json、result.jsonl 或 result.json，以及存在时的 result.spec。按启动脚本和清单核对实际客户端参数、服务角色、并发、请求数与长度。调用原生结果解析器复核逐请求长度、总计数、耗时、吞吐和延迟等字段，不执行归档中的命令，不访问服务端。可在 audit.json 中逐档查看 raw_verified。旧版清单无 schema_version 或值为 1 时，核对明细字段、原始文件存在且非空，未重算原生结果。两者均不提供来源真实性证明。

完整模式要求清单 complete=true 且每个计划档位都通过。产物包括指定位置的 RESULT.xlsx 和 RUN_ROOT 下的 rows.jsonl、config.json、audit.json。合并行的证据路径相对 RUN_ROOT，audit.json 同时保留原路径、核对原因、各阶段完成状态和代表行来源。四个目标中有任意文件存在时均拒绝覆盖。已有合并结果时，可用下方单文件导出命令另存 Excel。

仅查看中断的测试时显式追加 `--partial`。两页均标明部分结果，明细 A13 和 audit.json 说明缺项。阶段有缺失或无效档位时，保留可追溯的明细，仅完整阶段可参与汇总。没有任何可追溯明细时停止导出。部分导出也会生成上述四个文件，可在整轮目录的副本中执行以保留后续正式收集的空间。

用 Python 执行 `python scripts/export_excel.py rows.jsonl config.json 结果.xlsx`。离线导出使用随包的 assets/performance.xlsx，无需飞书账号。脚本会拒绝覆盖文件，输出总表、明细页顶部四行及逐档数据。它会在写盘前回读明细、代表行吞吐与延迟、单卡公式缓存，并输出 summary_sources 和 excluded。交付时附实际生成文件，说明未测、未达标和待核项。核实来源时查看 AL 列以及对应原始结果。可在仓库根目录执行 `python3 -m pytest tests/inference_perf`，测试仅使用合成数据和临时文件。

核对“测试明细”B10:AL10 的日期、并行策略、投机解码配置、卡型与单卡显存。不同阶段的配置有差异时，标题要分阶段标明。A11:A12 显示日期。第 11 行为指标分组，第 12 行为列名。C12 在“并行策略”下标明 `Attention + MoE`。逐档结果从第 13 行开始，预留至第 32 行。更多档位由 Excel 导出脚本自动扩展。核对汇总跳转和单卡公式均指向实际明细行。

“测试明细”不冻结 A、B 列。两页顶部未测阶段的 E、J 和性能数值均留空，F 只保留测试名和门槛，共用硬件信息照常填写。保留已测阶段的未达标或无法核验提示。

## 正式测试与历史数据

各阶段用同轮计数和时长复算 `input_all`、`input_new`、`output_tps` 及 `total_tps`。没有可靠缓存计数时 `input_new` 留空。模拟 D 的 `cache_hit` 一律留空。旧版 schema 2 的单 P 输出、单 D 输入和两者的总吞吐可用原始结果补齐，已有字段仍须逐项核对。

vLLM 模拟单 D 如有 `decode_metrics.json`，保留该档前后快照。复核正式输入输出 token 总数，检查缓存和投机计数增量与 `result.json` 是否一致。对 `synthetic` 服务，明细 D 标注模拟条件，L 只展示实际提议、接受和草稿轮数算出的接受率与长度。不得把配置的目标写入实测栏。

同一份工作簿只放同模型、框架、硬件、日期和负载场景的各并发档。允许合并 Prefill、Decode、IFB 三个阶段。默认固定并发 C，每档发出并完成 5×C 个正式请求，预热和冒烟另计。默认单 P 为 131072/1，单 D 及 IFB 为 131072/1024。单 P 的输出长度按实际首 token 测试填写。离线固定批次的结果另表保留，不与在线固定并发结果比较。

指定 Prefill 命中率时，保留阶段目录下的 `pool.json`、`inputs.json`、冒烟、服务配置、各档预热、非零前缀的 `probe/` 记录和逐请求原始响应，使用 `collect_suite.py` 复核实际命中数。预热和探针不计入正式请求、时间、吞吐和命中率。仅在正式响应逐条符合页对齐计划时汇总，报告实际命中率和因对齐产生的偏差。显式选用 Mooncake 时，框架原生压测客户端还需要各档 `result.bootstrap.json` 中的模拟对端计数。

配置文件使用 JSON。以下示例中的括号内容由本轮实测信息替换，缺少的可选项删除。只有一种命令时 launch_command 可直接用字符串。多阶段命令先去除密钥、鉴权头及带凭据的 URL。

```json
{
  "model": "<含量化和并行策略的展示名>",
  "framework": "<框架及版本>",
  "hardware": "<机器数 × 每机卡数、卡型及平台>",
  "date": "<实际测试日期>",
  "card_model": "<卡型>",
  "card_memory": "<单卡显存>",
  "supernode": "<是或否>",
  "sla": "<实际约束>",
  "p_cards": 2,
  "d_cards": 2,
  "input_len": 131072,
  "prefill_output_len": 1,
  "output_len": 1024,
  "waves": 5,
  "launch_command": {
    "Prefill": "<单 P 服务实际启动命令和必要环境变量>",
    "Decode": "<单 D 服务实际启动命令和必要环境变量>",
    "IFB": "<IFB 服务实际启动命令和必要环境变量>"
  }
}
```

- 卡数示例为每阶段 2 卡，按实际替换。每行可提供 launch_command 覆盖本阶段命令。命令放在日期下方，AL 保留原备注、证据路径、入选总表行号或待核原因。
- 仅在事先明确的自定义场景中改长度及 waves。也可用 `"requests_by_concurrency": {"2": 12}` 单独指定 C=2 发 12 条，其余档位仍用 waves×C。自定义场景单独导出。配置不会将原本 eligible=false 的记录改为可入选。
- 每行保留 type、sending、concurrency、requests、completed、success、eligible、input_len、output_len、duration_s、evidence 和本阶段指标。evidence 指向该轮原始结果。保留已采集的 total_input_tokens、total_output_tokens、total_cached_tokens、方法、并行策略、Draft 和缓存配置，方便复核。在原始客户端只有汇总结果时，不补造计数或请求级数据。
- 同一文件内各正式行的命令行模型标识必须一致。若要限定服务模型，另填 benchmark_model，值须与客户端 model 一致。model 展示名可包含 TP 和量化。显式场景标识可用 scenario_id。分开在线首 token、独立单 P、不同 Draft 或不同缓存策略。同一档的随机种子若有变化，分开统计。
- 旧结果缺证据、服务配置不清、计数不符或原始信息不完整时，保留明细并查看 excluded。没有足够信息确认可比性的行手动保留 eligible=false。脚本只核对已提供的元数据和指标，不能判断文件路径对应的远端结果是否真实，不能自动还原缺失的测试条件。

仅在用户另行明确要求直接写入指定飞书工作簿时，才读取[飞书写入说明](feishu.md)。
