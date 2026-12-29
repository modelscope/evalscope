import { useEffect, useState } from 'react'
import { evalOptions } from '@/api/eval'
import { useAsyncResource } from '@/hooks/useAsyncResource'
import { datasetEnvironment, datasetNames, requirements, type EvalDraft } from './evalConfig'

/** Keep inactive connection settings in the draft, outside templates and requests. */
export function useEvalSelection(draft: EvalDraft, enabled: boolean) {
  const datasets = datasetNames(draft.datasets)
  const names = datasets.join(',')
  const [lookup, setLookup] = useState(names)
  useEffect(() => {
    const timer = window.setTimeout(() => setLookup(names), 150)
    return () => window.clearTimeout(timer)
  }, [names])
  const { data, error, reload } = useAsyncResource(
    async signal => ({ names: lookup, options: await evalOptions(lookup, signal) }), [lookup], { enabled },
  )
  const options = data?.options
  // Keep suggestions visible, but never submit with the previous selection's rules.
  const pending = Boolean(names && data?.names !== names)
  const execution = requirements(datasets, draft.dataset_args, options)
  if (draft.agent_config.mode === 'native' && datasets.some(name => options?.benchmarks?.[name]?.inference === 'single'))
    execution.useSandbox = true
  if (draft.agent_config.framework && !draft.agent_config.environment && draft.sandbox.engine && !execution.environments.length)
    execution.useSandbox = true
  const sharedE2B = draft.agent_config.mode === 'external' && !execution.required.length && (
    draft.agent_config.environment === 'e2b' ||
    execution.environments.some(([name]) => datasetEnvironment(draft.dataset_args, name) === 'e2b')
  )
  const connected = sharedE2B ? {
    ...draft,
    sandbox: draft.sandbox.engine === 'e2b' ? draft.sandbox : { enabled: true, engine: 'e2b' },
    e2bProvider: draft.e2bProvider || 'official',
  } : draft
  if (sharedE2B) execution.useSandbox = true
  const effective = execution.useSandbox
    ? connected
    : {
        ...draft,
        sandbox: {},
        e2bProvider: '',
        sandboxE2BKey: '',
        omitted: draft.omitted.filter((key) => key !== 'sandbox' && key !== 'sandboxE2BKey'),
      }
  return { draft: connected, sharedE2B, options, pending, reload, lookupFailed: Boolean(error && names === lookup), execution, effective }
}

export type EvalSelection = ReturnType<typeof useEvalSelection>
