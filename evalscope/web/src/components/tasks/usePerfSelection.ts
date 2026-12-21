import { perfOptions } from '@/api/perf'
import { useAsyncResource } from '@/hooks/useAsyncResource'
import { activePerfOption, type ConnectionApi, type PerfDraft } from './taskConfig'

export function usePerfSelection(api: ConnectionApi, draft: PerfDraft, enabled: boolean) {
  const lookup = useAsyncResource(async signal => ({ api, result: await perfOptions(api, signal) }), [api], { enabled })
  const options = lookup.data?.api === api && !lookup.error ? lookup.data.result : undefined
  const dataset = draft.dataset.trim() || options?.default_dataset || 'openqa'
  const option = options && Object.hasOwn(options.datasets, dataset) ? activePerfOption(options.datasets[dataset], draft) : undefined
  return { lookup, options, dataset, option }
}
