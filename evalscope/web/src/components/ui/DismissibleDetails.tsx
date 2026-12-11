import { useEffect, useRef, type ComponentProps } from 'react'

type Props = Pick<ComponentProps<'details'>, 'children' | 'className' | 'name' | 'open' | 'onToggle'>

/** A native disclosure for menus that close on outside click or Escape. */
export default function DismissibleDetails({ children, ...props }: Props) {
  const ref = useRef<HTMLDetailsElement>(null)

  useEffect(() => {
    const details = ref.current
    if (!details) return
    const document = details.ownerDocument

    const dismissOnOutsideClick = (event: MouseEvent) => {
      if (details.open && event.target instanceof Node && !details.contains(event.target)) {
        details.open = false
      }
    }

    document.addEventListener('click', dismissOnOutsideClick, true)
    return () => document.removeEventListener('click', dismissOnOutsideClick, true)
  }, [])

  return (
    <details
      {...props}
      ref={ref}
      onKeyDown={(event) => {
        const details = event.currentTarget
        if (event.key !== 'Escape' || !details.open) return
        event.preventDefault()
        event.stopPropagation()
        details.open = false
        details.querySelector('summary')?.focus()
      }}
    >
      {children}
    </details>
  )
}
