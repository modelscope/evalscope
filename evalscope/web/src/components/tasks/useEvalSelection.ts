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
  const execution = requirements(datasets, options)
  if (draft.agent_config.mode && !execution.environments.length) execution.useSandbox = true
  const effective = execution.useSandbox
    ? draft
    : {
        ...draft,
        sandbox: {},
        customE2B: false,
        e2bProvider: '',
        sandboxE2BKey: '',
        omitted: draft.omitted.filter((key) => key !== 'sandbox' && key !== 'sandboxE2BKey'),
      }
  return { draft, options, lookupFailed: Boolean(error), execution, effective }
}

export type EvalSelection = ReturnType<typeof useEvalSelection>
