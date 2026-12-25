import { useState } from 'react'
import { TracedTimeline } from '@/components/chat/AgentTraceView'
import { buildStepGroups } from '@/domain/trace/stepGroups'
import { formatProportion } from '@/domain/metric/metricFormat'
import type { TraceDetailResponse, TraceListResponse, TraceScoreResponse, TraceSummary } from '@/api/generated/contracts'
import { useLocale } from '@/contexts/LocaleContext'

const input = 'rounded-lg border border-[var(--border)] px-3 py-2 bg-[var(--bg)] text-sm min-w-0'
const button = 'rounded-lg bg-[var(--accent)] text-white text-sm font-medium px-4 py-2 disabled:opacity-50'

function StoredTimeline({ detail, visible }: { detail: TraceDetailResponse; visible: Set<string> }) {
  const [step, setStep] = useState<number | null>(null)
  if (!detail.agent_trace) return null
  const events = detail.agent_trace.events.filter(e => visible.has(e.payload.node_id))
  if (!events.length) return null
  const ids = new Set(events.map(e => e.message_id))
  const messages = (detail.messages ?? []).filter(m => m.id && ids.has(m.id))
  const trace = { ...detail.agent_trace, events }
  const groups = buildStepGroups(messages, trace).map((group, i) => ({ ...group, displayStep: i + 1 }))
  return <TracedTimeline groups={groups} trace={trace} messages={messages}
    anchorPrefix="stored" highlightStep={step} onStepClick={setStep} />
}

export default function TracePanel({ traceKey }: { traceKey?: string }) {
  const { locale } = useLocale()
  const label = (zh: string, en: string) => locale === 'zh' ? zh : en
  const [token, setToken] = useState('')
  const [records, setRecords] = useState<TraceSummary[]>()
  const [selection, setSelection] = useState<{ key: string; detail: TraceDetailResponse }>()
  const [root, setRoot] = useState('')
  const [reference, setReference] = useState('')
  const [score, setScore] = useState<TraceScoreResponse>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function request<T>(path: string, body?: string): Promise<T> {
    const response = await fetch(path, {
      method: body === undefined ? 'GET' : 'POST', body, redirect: 'error',
      headers: { Authorization: 'Bearer ' + token, 'Content-Type': 'application/json' },
    })
    if (response.status === 409) throw new Error(label('轨迹有更新，请刷新后重新选择', 'Trace changed. Reload and select again.'))
    if (response.status === 404) throw new Error(label('未启用轨迹服务或记录不存在', 'Trace service disabled or record missing'))
    if (!response.ok) throw new Error('HTTP ' + response.status)
    return response.json()
  }
  async function run(action: () => Promise<void>) {
    setBusy(true)
    setError('')
    try { await action() }
    catch (e) { setError(String(e)) }
    finally { setBusy(false) }
  }
  function reset() {
    setSelection(undefined)
    setRoot('')
    setReference('')
    setScore(undefined)
  }
  async function reload(file?: File) {
    reset()
    if (traceKey) {
      setSelection({ key: traceKey, detail: await request<TraceDetailResponse>('/api/v1/traces/' + traceKey) })
      return
    }
    if (file) await request('/v1/traces', await file.text())
    setRecords((await request<TraceListResponse>('/api/v1/traces')).records)
  }
  const nodes = selection?.detail.nodes ?? []
  const visible = new Set(root ? [root] : nodes.map(n => n.id))
  if (root) {
    const children = new Map<string, string[]>()
    for (const n of nodes) {
      if (!n.parent) continue
      const siblings = children.get(n.parent)
      if (siblings) siblings.push(n.id)
      else children.set(n.parent, [n.id])
    }
    for (const id of visible) for (const child of children.get(id) ?? []) visible.add(child)
  }
  const selectedNodes = nodes.filter(n => visible.has(n.id))
  const metrics: { identity: { name: string }; score: number }[] = score?.reports.recorded_agent?.metrics ?? []
  return (
    <div className="space-y-4 p-4 min-w-0">

      <p className="text-sm text-[var(--text-muted)]">
        {traceKey ? label('仅对已保存的轨迹评分，不会覆盖原始评测结果。', 'Score this saved trace independently of the benchmark result.') : label('导入 OTLP 后可按任务或子 Agent 评分。令牌只保留在当前页面。', 'Import OTLP and score a task or an agent subtree. The token stays on this page.')}
      </p>
      <fieldset disabled={busy} className="flex flex-wrap gap-2 items-center">
        <input type="password" autoComplete="off" className={input} placeholder="EVALSCOPE_TRACE_TOKEN" value={token}
          onChange={e => { setToken(e.target.value); setRecords(undefined); reset() }} />
        <button className={button} disabled={!token} onClick={() => run(() => reload())}>{label('加载轨迹', 'Load traces')}</button>
        {!traceKey && <label className={input}>{label('导入 OTLP JSON', 'Import OTLP JSON')}
          <input type="file" accept=".json" className="ml-2 max-w-52" disabled={!token} onChange={e => {
            const file = e.target.files?.[0]
            e.target.value = ''
            if (file) void run(() => reload(file))
          }} />
        </label>}
      </fieldset>
      {error && <p role="alert" className="text-sm text-red-500">{error}</p>}
      {records && !records.length && <p>{label('暂无轨迹', 'No traces yet')}</p>}
      {(selection || !!records?.length) && <fieldset disabled={busy} className={traceKey ? 'min-w-0' : 'grid min-w-0 items-start gap-5 lg:grid-cols-[18rem_1fr]'}>
        {records && <div className="max-h-[60vh] overflow-auto rounded-lg border border-[var(--border)]">
          {records.map(r => <button key={r.key} aria-pressed={selection?.key === r.key}
            className="block w-full border-b border-[var(--border)] text-left p-3 text-sm aria-pressed:bg-[var(--accent-dim)]"
            onClick={() => run(async () => {
              reset()
              setSelection({ key: r.key, detail: await request<TraceDetailResponse>('/api/v1/traces/' + r.key + '?timeline=1') })
            })}>
            <strong>{r.execution?.framework || r.source}</strong> · {r.spans} spans
            {r.execution && <span className="block mt-1 text-xs break-all">
              {[r.execution.benchmark, r.execution.task || r.execution.sample, r.execution.engine, r.execution.run].filter(Boolean).join(' · ')}
              {r.execution.error && <span className="block text-[var(--danger)]">{r.execution.error}</span>}
            </span>}
            <span className="block break-all font-mono text-xs mt-1">{r.trace_id}</span>
          </button>)}
        </div>}
        {selection && <section className="min-w-0 space-y-4" data-trace-detail>
          <div className="flex flex-wrap gap-2">
            <select className={input} value={root} onChange={e => { setRoot(e.target.value); setScore(undefined); setReference('') }}>
              <option value="">{label('完整任务', 'Whole task')}</option>
              {nodes.filter(n => n.kind === 'agent').map(n => <option key={n.id} value={n.id}>{n.name} · {n.id}</option>)}
            </select>
            <input className={input} placeholder={label('参考答案（可选）', 'Reference (optional)')} value={reference}
              onChange={e => { setReference(e.target.value); setScore(undefined) }} />
            <button className={button} onClick={() => run(async () => {
              const row = { key: selection.key, version: selection.detail.version, root: root || null, reference }
              setScore(await request<TraceScoreResponse>('/api/v1/traces/score', JSON.stringify({ records: [row] })))
            })}>{label('按选定范围评分', 'Score selection')}</button>
          </div>
          {score && <div role="status" className="rounded-lg bg-[var(--accent-dim)] p-4 text-sm">
            {metrics.map(m => <strong key={m.identity.name} className="mr-5">{m.identity.name} · {formatProportion(m.score).primary}</strong>)}
            {!metrics.length && label('没有可评分的证据', 'No scorable evidence')}
            <p className="mt-1 break-all font-mono text-xs">{score.snapshot}</p>
          </div>}
          {!traceKey && <StoredTimeline key={selection.key + root} detail={selection.detail} visible={visible} />}
          <details data-raw-trace>
            <summary className="cursor-pointer text-sm">{label('原始节点', 'Raw nodes')} ({selectedNodes.length})</summary>
            {selectedNodes.map(n => <details data-trace-node key={n.id} className="text-sm border-b border-[var(--border)] pb-2">
            <summary className="cursor-pointer break-all">
              <strong>{n.kind}</strong> · {n.name} · {n.success == null ? '—' : n.success ? 'OK' : 'Error'}
              <span className="block text-xs font-mono text-[var(--text-muted)]">{n.parent && n.parent + ' → '}{n.id}</span>
            </summary>
            <pre className="text-xs mt-3 max-h-80 overflow-auto">{JSON.stringify(n.data, null, 2)}</pre>
            </details>)}
          </details>
        </section>}
      </fieldset>}
    </div>
  )
}


export function TraceDisclosure({ metadata, context }: { metadata?: unknown; context?: string }) {
  const { locale } = useLocale()
  const [open, setOpen] = useState(false)
  const key = (metadata as { trace_ref?: {key?: unknown} } | null)?.trace_ref?.key
  if (metadata !== undefined && (typeof key !== 'string' || !/^[a-f0-9]{64}$/.test(key))) return null
  const traceKey = typeof key === 'string' ? key : undefined
  const label = traceKey
    ? (locale === 'zh' ? '查看轨迹并独立评分' : 'Inspect and score trace')
    : (locale === 'zh' ? '导入或评测执行轨迹' : 'Import or evaluate traces')
  return (
    <details className="min-w-0 rounded-lg border border-[var(--border)] bg-[var(--bg-card)]"
      onToggle={event => setOpen(event.currentTarget.open)}>
      <summary className="cursor-pointer px-4 py-3 text-sm font-medium text-[var(--accent)]">
        <span>{label}</span>
        {context && <span className="ml-3 font-mono text-xs text-[var(--text-muted)]">{context}</span>}
      </summary>
      {open && <TracePanel key={traceKey} traceKey={traceKey} />}
    </details>
  )
}
