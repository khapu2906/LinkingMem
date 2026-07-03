import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import './custom.css'

// Attaches pan/zoom controls (scroll to zoom, drag to pan, +/-/reset buttons)
// to every rendered mermaid diagram. Diagrams render client-side and
// asynchronously, and are torn down/recreated on every SPA route change —
// a MutationObserver reacts to both instead of relying on fixed timing.
function initMermaidZoom() {
  if (typeof window === 'undefined') return

  const svgs = document.querySelectorAll<SVGSVGElement>(
    '.mermaid > svg:not([data-panzoom-init])'
  )
  if (svgs.length === 0) return

  import('svg-pan-zoom').then(({ default: svgPanZoom }) => {
    svgs.forEach((svg) => {
      // Guard again inside the async callback — another mutation batch
      // may have already claimed this node while the import was in flight.
      if (svg.hasAttribute('data-panzoom-init')) return
      svg.setAttribute('data-panzoom-init', 'true')
      svg.style.maxWidth = 'none'
      svg.style.width = '100%'
      svg.style.height = '100%'

      svgPanZoom(svg, {
        zoomEnabled: true,
        panEnabled: true,
        controlIconsEnabled: true,
        fit: true,
        center: true,
        minZoom: 0.3,
        maxZoom: 15,
      })
    })
  })
}

export default {
  extends: DefaultTheme,
  enhanceApp({ app, router }) {
    if (typeof window === 'undefined') return

    const observer = new MutationObserver(() => initMermaidZoom())

    router.onAfterRouteChange = () => {
      // Mermaid renders asynchronously after the route's DOM mounts —
      // give it a tick before the first scan; the observer catches the rest.
      setTimeout(initMermaidZoom, 0)
    }

    // Defer to next macrotask so document.body exists on first client load.
    setTimeout(() => {
      observer.observe(document.body, { childList: true, subtree: true })
      initMermaidZoom()
    }, 0)
  },
} satisfies Theme
