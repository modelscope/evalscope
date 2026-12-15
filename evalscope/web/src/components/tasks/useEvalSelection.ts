import { useEffect, useState } from 'react'
import { evalOptions } from '@/api/eval'
import { useAsyncResource } from '@/hooks/useAsyncResource'
import { datasetNames, requirements, type EvalDraft } from './evalConfig'

/** Keep inactive connection settings in the draft, outside templates and requests. */
export function useEvalSelection(draft: EvalDraft, enabled: boolean) {
  const datasets = datasetNames(draft.datasets)
  const names = datasets.join(',')
  const [lookup, setLookup] = useState(names)
  useEffect(() => {
    const timer = window.setTimeout(() => setLookup(names), 150)
    return () => window.clearTimeout(timer)
  }, [names])
  const { data: options, error } = useAsyncResource((signal) => evalOptions(lookup, signal), [lookup], { enabled })
  const environments = Object.entries(options?.dataset_environments ?? {}).filter(([name]) => datasets.includes(name))
  const { required, unknown } = requirements(datasets, options)
  const useSandbox = !environments.length || required.length > 0 || unknown.length > 0
  const effective = useSandbox ? draft : {
    ...draft,
    sandbox: {},
    customE2B: false,
    sandboxE2BKey: '',
    omitted: draft.omitted.filter((key) => key !== 'sandbox' && key !== 'sandboxE2BKey'),
  }
  return { options, lookupFailed: Boolean(error), environments, useSandbox, effective }
}

export type EvalSelection = ReturnType<typeof useEvalSelection>
