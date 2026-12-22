---
name: inference-perf-run
description: 按用户提供的 SGLang 或 vLLM 启动脚本跑固定并发档位，测试 IFB、Prefill 或 Decode，核验原始结果并按模型交付 Excel。适合已有部署命令的标准化测试。触发词：启动脚本压测、推理性能测试、固定十档、单 P、单 D、KV 缓存命中率、性能总表。
---

# 从服务启动脚本到推理性能 Excel

## 适用场景

用户已有前台启动脚本，希望用统一的请求长度、并发和时延门槛测一轮。只有已有结果、需要复核或重导时，使用 [inference-perf-fill](../inference-perf-fill/SKILL.md)。若要跨框架搜索候选部署参数，使用仓库的 `llm-serving-auto-benchmark`。

## Workflow

1. **核对脚本和授权范围。** 先读[运行与核验规则](reference/benchmark.md)。只接受可信、可读的单服务前台脚本。核实模型、量化、设备、卡数、端口、时钟和服务角色，启动命令会写进 Excel，先排除凭据。使用用户给出的实际路径。不要改动他人进程或占用未经授权的设备。
2. **选定阶段和请求。** 普通 SGLang 脚本默认测 IFB、在线首 token、模拟单 D。普通 vLLM 脚本默认测 IFB 和在线首 token。已有独立角色脚本只测相应阶段。用户限定范围时显式传 `--stages`。独立 P 和普通服务首 token 分开报告。缓存与投机解码配置默认沿用启动脚本。用户明确指定命中率时，Prefill 用 `--prefill-cache-hit-rate`，IFB 用 `--ifb-cache-hit-rate`，只给指定的阶段传值。先核实服务角色，禁止修改插件或伪造命中计数。
3. **单独预览。** 在授权的服务环境中运行下方命令，将示例路径替换为实际路径，所有选项在预览时给齐。预览不启动服务。只要求预览时在此停止。

   ```bash
   python3 -B scripts/run_suite.py /path/to/serve.sh --out /path/to/new-run --plan
   ```

4. **核对计划后执行。** 检查阶段、脚本、长度、卡数、`preview.adaptive=false` 和 `preview.final_grid_known=true`。默认并发为 `1,2,4,8,12,16,20,24,28,32`，每档 `5 × C` 条正式请求，每阶段 735 条。默认 IFB 和 D 输入/输出为 131072/1024，P 为 131072/1。直接执行预览 JSON 返回的完整 `run_command`，保留 `--expect-plan`。预览异常、指令缺失或计划不符时停止。失败时保留日志，检查原因，只清理本轮启动的服务。不要擅自重跑、缩短输入、跳档或额外加档。
5. **核验并交付。** 检查 `audit.json` 的完成状态、逐档 `raw_verified` 和 `metadata_pending`，回读 Excel。P 取新增输入吞吐最高档。D 在平均 TPOT 严格小于 20、30、50 ms 的档位中分别取最高输出吞吐。IFB 单独汇总。每个模型交付一份工作簿，按 `report_text` 说明阶段、实测范围、模拟条件与待确认项。额外前缀对照只在用户要求时运行。

## 推荐提示词

```text
$inference-perf-run
用 /path/to/serve.sh 跑默认十档，只从实测档位选结果，返回性能总表和明细 Excel。
```

```text
$inference-perf-run
用这份普通 SGLang 启动脚本，只测 128K 在线首 token，KV 缓存目标命中率 90%。
按每档正式请求核对实际命中率，排除预热和探针。
```

第二个例子的预览参数为 `--stages Prefill --prefill-mode first-token --prefill-cache-hit-rate 0.90`。SGLang 指定 Prefill 命中率时默认使用独立 P，探针失败后不自动切换角色。vLLM 受控 Prefill 使用普通服务首 token。

## 运行上下文

- 同一版本的两个 Skill 须并排安装。命令从 `inference-perf-run` 目录执行，使用服务对应的 Linux、Bash、Python、原生压测工具和 `orjson`。指定前缀需要本地 tokenizer。SGLang 校验逐请求命中计数，vLLM 从同一个服务的 `/metrics` 核对各副本增量。
- 预览、正式执行应在同一工作目录和环境进行。使用独立可写的新输出目录。复用已获授权的在运行服务才用 `--attach`，此模式不重启服务或切换角色。
- 详细参数、缓存探针、共卡授权、故障处理和输出检查见[运行与核验规则](reference/benchmark.md)。
