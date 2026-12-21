/** Keep evidence navigation inside an embedded reader when one is present. */
export function scrollToContent(element: HTMLElement | null | undefined): void {
  if (!element) return
  const scroller = element.closest<HTMLElement>('[data-sample-scroll]')
  if (scroller) {
    const target = element.getBoundingClientRect()
    // The step outline moves from a sidebar to a sticky top row on small screens.
    const nav = scroller.querySelector('nav')?.getBoundingClientRect()
    const inset = nav && nav.right > target.left && nav.left < target.right ? nav.height : 0
    scroller.scrollTo?.({ top: scroller.scrollTop + target.top - scroller.getBoundingClientRect().top - inset - 12 })
    return
  }
  element.scrollIntoView?.({ block: 'center' })
}
