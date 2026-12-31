# Per-run metric collection

Append `--monitor @examples/perf/monitor-collection.json` to an existing native `evalscope perf` command. Replace the example endpoint before running. An inline JSON object or a file path without `@` is also accepted. Python callers pass the same structure as `Arguments(monitor=...)`. Omission disables collection; external AgentX scenarios reject this option.

The load generator periodically reads configured HTTP endpoints during each concurrency stage. Metric names are not restricted to a built-in hardware list. Source categories are `dcgm`, `npu`, `node`, `vllm` and `sglang`; their metrics use the same parser and storage. Each configured node needs a unique name. Add corresponding source selections and node endpoint entries to collect multiple endpoints. A node's engine address can also be a list of worker URLs. Keep only sources deployed in your environment.

## Selection and failure policy

- `metrics: "*"`: all supported scalar samples exposed by an endpoint.
- `metrics: ["sample_name"]`: exact sample names, retaining every matching label set.
- `metrics: {"families": ["latency_seconds"], "samples": ["requests_total"]}`: union of whole families and exact sample names.
- `match_labels: {"gpu": ["0", "1"]}`: select values of actual exporter labels. Different labels are ANDed; values for one label are ORed.
- `interval_s` (default 1) and `timeout_s` (default 2): seconds, optionally overridden per source.
- `on_error` and `missing_metric`: `warn` by default; `fail` aborts the stage. Missing checks detect absent selected names after label filtering, not completeness of the physical device inventory.
- `exposition_format`: `auto`, `prometheus`, or `openmetrics`; SGLang defaults to Prometheus text.

The response must use supported Prometheus text or OpenMetrics text. Gauge, Counter, classic Histogram, Summary and other scalar components understood by the parser are stored without computing derived statistics. Native histograms and protobuf responses are unsupported. The collection interval does not control the exporter's hardware refresh rate.

Hardware sources need explicit URLs. Engine endpoints can be derived from the inference URL's origin and root `/metrics` when no explicit engine endpoints are configured. Only same-origin vLLM/SGLang endpoints inherit inference Authorization at runtime; use `inherit_api_key: false` to disable this. Authorization is not stored. URL credentials, query strings and fragments are rejected. Hardware sources have no dedicated authentication configuration in this initial contribution.

## Artifacts and identity

Each stage saves:

```text
parallel_.../
  benchmark_data.db
  monitoring/
    monitoring.db
    config.csv
    raw_samples.csv
    events.csv
    targets.csv
    identity.csv
    manifest.json
```

The raw SQLite database is independent of request writes. After request writers close, monitoring tables are imported into `benchmark_data.db`. Re-imports are idempotent; failed imports leave the raw database available. CSV files contain the corresponding raw tables.

| Table | Contents |
|---|---|
| `monitor_config` | Run ID, configuration, client monotonic/UTC clock anchor, collection status |
| `monitor_targets` | Target ID, source category, node name, endpoint configuration and status |
| `monitor_data` | Raw samples, family/type, full labels, value, timestamps, HELP/UNIT and supported exemplars |
| `monitor_events` | Scrapes, failures, skipped ticks and lifecycle events |
| `monitor_identity` | Association of each sample/source event with its target |

Join sample `id` to `monitor_identity.record_id` with `record_type='sample'`, then join `target_id` and `run_id` to `monitor_targets`. Use target identity, sample name and full labels to distinguish series. Matching labels from different endpoints do not identify the same device.

`scrape_end_perf_ns / 1e9` uses the same client clock as request `start_time` and `completed_time`. The source's measurement timestamp is retained separately. Scrape timestamps identify receipt windows, not precise remote measurement times. Device or engine measurements may include other workloads.

Non-finite readings retain their raw representation with a null numeric value and invalidity marker. Duplicate name/label pairs within one scrape remain recorded and are marked invalid. Unknown metrics retain exporter metadata without guessed units or vendor-specific range validation. Raw samples are not replaced with averages or missing-value zeros.

## Lifecycle and limits

Collection runs in a separate spawned process, attempts an initial scrape before request production, and stops during stage cleanup. At most five endpoints are in flight and each endpoint has at most one pending request. Missed scheduling ticks are recorded rather than queued. HTTP deadlines include DNS and response streaming; responses are limited to 32 MiB.

Cancellation retains committed samples where possible. Read `manifest.json` together with events: completion does not prove every selected metric was available throughout the run. With `warn`, collection errors do not invalidate an otherwise successful benchmark; explicit `fail` policies remain fatal. Cleanup errors do not replace an existing request failure or cancellation.

This initial contribution saves raw data only. It does not add HTML reports, derived rates/percentiles, hardware discovery, physical device coverage checks, or an exporter deployment tool. A separate change can integrate these artifacts with upstream reports.

Run the offline integration tests with:

```bash
python -m pytest tests/perf/test_monitoring.py -q
```

Tests use local synthetic exporters and mock inference; they do not measure production monitoring overhead.
