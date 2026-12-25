import React from 'react'
import { singleCommand, type StepGroup } from '@/domain/trace/stepGroups'
import { User, Bot, Monitor, Shield, Wrench } from 'lucide-react'
import { bubbleAccent, type BubbleRole } from '@/components/ui/ChatBubble'

export type Role = 'system' | 'user' | 'assistant' | 'tool' | 'environment'

export interface RolePalette {
  icon: React.FC<{ size?: number; style?: React.CSSProperties; className?: string }>
  /** Accent color for the icon stroke and label text. */
  labelColor: string
  label: string
}

/** Map the chat-domain `Role` to the canonical `BubbleRole` token family in ChatBubble. */
export function roleToBubble(role: Role): BubbleRole {
  switch (role) {
    case 'assistant': return 'bot'
    case 'user': return 'user'
    case 'tool': return 'tool'
    case 'environment': return 'environment'
    case 'system':
    default: return 'system'
  }
}

export function rolePalette(role: Role, t: (k: string) => string): RolePalette {
  switch (role) {
    case 'user':
      return { icon: User, labelColor: bubbleAccent('user'), label: t('trace.user') }
    case 'assistant':
      return { icon: Bot, labelColor: bubbleAccent('bot'), label: t('trace.assistant') }
    case 'tool':
      return { icon: Wrench, labelColor: bubbleAccent('tool'), label: t('prediction.toolResult') }
    case 'environment':
      return {
        icon: Monitor,
        labelColor: bubbleAccent('environment'),
        label: t('trace.environmentObservation'),
      }
    case 'system':
    default:
      return { icon: Shield, labelColor: 'var(--text-muted)', label: t('prediction.systemPrompt') }
  }
}

/** Use the same label in the timeline, sidebar and embedded step picker. */
export function stepLabel(group: StepGroup, t: (key: string) => string): string {
  const events = group.traceEvents.filter(e => e.type === 'tool_call')
  const keys = events[0]?.payload.arguments?.keystrokes
  if (typeof keys === 'string' && keys.trim()) return keys.trim().split('\n')[0].slice(0, 60)
  const names = events.map(({ payload }) => {
    const command = payload.command ?? singleCommand(payload.arguments)
    if (typeof command !== 'string' || !command) return String(payload.name ?? '')
    return command.replace(/^\S*(?:bash|sh)\s+-\w+\s+['"]?/, '').replace(/^cd [^&]+&&\s*/, '')
      .replace(/^echo [^&]+&&\s*/, '').split(/\s*&&|\n/)[0].slice(0, 60)
  }).filter(Boolean)
  if (names.length) return names.join(', ')
  const tools = group.assistant?.tool_calls?.map(call => call.function).filter(Boolean)
  if (tools?.length) return tools.join(', ')
  if (group.traceEvents.some(event => event.type === 'error')) return t('trace.error')
  if (group.assistant) return t('trace.assistant')
  if (group.traceEvents.some(event => event.type === 'env_reset')) return t('trace.envReset')
  if (group.traceEvents.some(event => event.type === 'submit')) return t('trace.submit')
  if (group.traceEvents.some(event => event.type === 'tool_result')) return t('trace.toolResult')
  if (group.traceEvents.some(event => event.type === 'model_generate')) return t('trace.modelGenerate')
  if (group.traceEvents.some(event => event.type === 'run_start')) return t('trace.runStart')
  if (group.traceEvents.some(event => event.type === 'run_end')) return t('trace.runEnd')
  return t('trace.envExec')
}
