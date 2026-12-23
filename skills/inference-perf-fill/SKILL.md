---
name: inference-perf-fill
description: 从已有推理测试目录核验原始记录和入选档位，生成或重导含性能总表、逐档明细及来源链接的本地 Excel。适合离线复核，不启动模型。触发词：推理性能填表、核对测试结果、复核吞吐、重导 Excel、汇总 benchmark、性能明细。
---

# 从推理测试结果核验并交付 Excel

## 适用场景

用户提供已有测试目录、清单或合并后的明细，需要核对计数和选档、整理历史记录或重新生成工作簿。拿到服务启动脚本并要求实测时，使用 [inference-perf-run](../inference-perf-run/SKILL.md)。

## Workflow

1. **识别输入。** 阅读[核验与导出规则](reference/reporting.md)，核对模型、日期、框架、硬件、负载和服务角色。仅处理用户指定的目录。不要运行归档中的命令。已有完整 Excel 时，先核对原始记录与工作簿再交付。
2. **收集或重导。** 有完整 `manifest.json` 和各档原始文件时使用 `collect_suite.py`。保留目录结构。收集会写出 `rows.jsonl`、`config.json`、`audit.json` 和工作簿，拒绝覆盖。只重导已经核验的合并结果时用 `export_excel.py` 另存新文件。按实际输入选择一条命令。

   ```bash
   python3 -B scripts/collect_suite.py /path/to/run /path/to/new-result.xlsx
   ```

   ```bash
   python3 -B scripts/export_excel.py /path/to/run/rows.jsonl /path/to/run/config.json /path/to/new-result.xlsx
   ```

3. **复核证据。** 检查计划档位和 `audit.json`。新版整轮清单需要 `complete=true` 且每档 `raw_verified=true`。单文件重导不能替代原始响应核验。缺档或核验失败时说明原因。只在用户明确要求查看中断结果时才使用 `--partial` 并标明缺项。历史明细的复核范围单独说明。
4. **核对总表。** 参照[格位和汇总规则](reference/cells.md)，P 选最高新增输入吞吐，D 分别按平均 TPOT 严格小于 20、30、50 ms 选最高输出吞吐，IFB 单独汇总。时延与吞吐必须来自同一条记录。P 和 IFB 的缓存命中率取正式轮实测计数，排除预热和探针。模拟 D 的缓存命中率留空。分开标注模拟条件与实测草稿接受率。
5. **回读并交付。** 核对两页的模型、配置、汇总链接、明细行和单卡公式。未测阶段的投机解码、并行策略和性能数值留空，F 列保留测试名和门槛。已测但未达标时保留原因。测试明细不冻结 A、B 列。每个模型单独交付一份 Excel，列出 `metadata_pending` 和排除项。

## 推荐提示词

```text
$inference-perf-fill
复核 /path/to/run 的清单和原始响应，按三个 TPOT 门槛填写性能总表，每个模型返回一份 Excel。
```

```text
$inference-perf-fill
这轮已核验过，请从 rows.jsonl 和 config.json 另存一份新版 Excel，保留原文件，不重启模型。
```

## 运行上下文

- 从 `inference-perf-fill` 目录执行，使用本地 Python 和可写的输出目录。新版原始记录复核需要同级的 `inference-perf-run/scripts`。Excel 模板与离线依赖在 [assets](assets/)。
- 默认只生成本地工作簿。只有用户另外要求写入指定飞书工作簿时才阅读[飞书写入说明](reference/feishu.md)。
