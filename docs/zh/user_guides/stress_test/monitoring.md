# 单次压测指标采集

在现有原生 `evalscope perf` 命令末尾增加 `--monitor @examples/perf/monitor-collection.json`，并替换示例地址。也支持内联 JSON、不带 `@` 的文件路径，以及 Python 的 `Arguments(monitor=...)`。省略参数不采集；外部 AgentX 场景不支持此选项。

每个并发阶段都会周期抓取配置的 HTTP 端点。指标名称不限于预定义硬件清单。`dcgm`、`npu`、`node`、`vllm`、`sglang` 共用解析与存储。机器名称须唯一；多端点需要同时添加来源指标选择及对应节点地址。引擎地址可为多个 worker URL 的数组，仅保留实际部署的来源。

## 指标选择与失败策略

- `metrics: "*"`：端点暴露且解析器支持的全部标量样本。
- `metrics: ["sample_name"]`：精确样本名，保留各标签实例。
- `metrics: {"families": ["latency_seconds"], "samples": ["requests_total"]}`：完整指标族与精确样本的并集。
- `match_labels: {"gpu": ["0", "1"]}`：按 exporter 实际标签筛选；标签之间 AND，同标签值之间 OR。
- `interval_s` 默认 1 秒，`timeout_s` 默认 2 秒，各来源可覆盖。
- `on_error`、`missing_metric` 默认 `warn`，设为 `fail` 时中止阶段。缺失检查针对标签筛选后未出现的指定名称，不核验物理设备是否采齐。
- `exposition_format` 支持 `auto`、`prometheus`、`openmetrics`；SGLang 默认 Prometheus 文本。

保存 Gauge、Counter、经典 Histogram、Summary 等解析器支持的原始标量组件，不计算派生统计。不支持 Native Histogram 和 protobuf。抓取周期不代表 exporter 的硬件刷新周期。

硬件来源需要显式 URL。引擎没有配置显式端点时，可从推理地址推导同源根路径 `/metrics`。只有同源 vLLM／SGLang 在运行时继承推理 Authorization，可通过 `inherit_api_key: false` 关闭；鉴权不写入产物。URL 不允许内嵌凭据、查询参数或 fragment。初版硬件来源没有独立鉴权配置。

## 产物与身份

每个阶段保存独立的 `monitoring/monitoring.db`，并导出 `config.csv`、`raw_samples.csv`、`events.csv`、`targets.csv`、`identity.csv` 和 `manifest.json`。请求写入结束后，将监控表合并到 `benchmark_data.db`；重复导入幂等，失败保留原始库。

| 表 | 内容 |
|---|---|
| `monitor_config` | 运行 ID、配置、客户端单调／UTC 时钟锚点、状态 |
| `monitor_targets` | 目标 ID、来源类型、节点名、端点配置及状态 |
| `monitor_data` | 原始样本、类型、标签、数值、时间戳、HELP／UNIT 和受支持的 exemplar |
| `monitor_events` | 抓取、失败、跳过周期、启停事件 |
| `monitor_identity` | 样本／来源事件与目标的关联 |

以样本 `id` 连接 `monitor_identity.record_id`（`record_type='sample'`），再通过 `target_id`、`run_id` 连接目标表。目标、样本名称和完整标签共同标识序列，不同端点上的相同标签不会合并。

`scrape_end_perf_ns / 1e9` 与请求 `start_time`、`completed_time` 使用客户端同一时钟。接口测量时间戳单独保留；抓取时间不是精确的远端测量时间。设备或引擎读数可能包含其他业务。

非有限值保留原始表达，数值列为空并标记无效。同次抓取的同名同标签重复样本保留并标记无效。未知指标保留 exporter 元数据，不猜测单位或进行厂商专用范围校验。不以平均值代替逐样本数据，不将缺失补零。

## 生命周期与边界

独立进程在请求生产前尝试首次抓取，阶段清理时停止。最多五个端点并发，每端点最多一个在途请求，错过的周期记录为事件而不积压。HTTP 总时限包括 DNS 和响应流读取，单次响应上限 32 MiB。

取消时尽可能保留已提交样本。需要结合 manifest 和事件判断数据质量；完成不代表整个阶段的指标始终齐全。`warn` 不使正常压测因采集故障失败，显式 `fail` 仍中止；清理错误不会替换已有请求异常或取消。

本次贡献仅保存原始数据，不包含 HTML、速率／分位数分析、硬件探测、物理设备覆盖核验和 exporter 部署工具，后续可接入官方报告。

离线测试：`python -m pytest tests/perf/test_monitoring.py -q`。测试使用本地合成 exporter 和模拟推理，不代表生产监控开销测量。
