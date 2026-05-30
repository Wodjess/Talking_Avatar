// Generic modal wrapper — backdrop, focus trap, Esc-to-close, role=dialog
// + aria-modal. F4 layers framer-motion enter/exit on top: backdrop fade +
// dialog scale-up.
//
// A11y hardening from the combined frontend LLM-Arena:
//   A5  — prefers-reduced-motion handled at the app root via MotionConfig
//          (App.tsx); this component just declares the transitions.
//   A8  — focus restore deferred to AnimatePresence.onExitComplete so it
//          fires AFTER the exit animation, not synchronously when `open`
//          flips false (avoids restoring focus while the modal is still
//          visibly mounted during the ~180 ms exit).
//   A9  — focus trap also redirects when document.activeElement is NOT in
//          the dialog (e.g. user clicked a non-focusable region) — prior
//          version let Tab escape out of the modal in that case.

import { useEffect, useRef, type ReactNode } from 'react'
import { AnimatePresence, m } from 'framer-motion'

interface ModalProps {
  open: boolean
  onClose: () => void
  title?: ReactNode
  /** ID used for the aria-labelledby pointer. Auto-generated if omitted. */
  labelledBy?: string
  children: ReactNode
}

const FOCUSABLE_SELECTOR = [
  'a[href]',
  'button:not([disabled])',
  'textarea:not([disabled])',
  'input:not([disabled])',
  'select:not([disabled])',
  '[tabindex]:not([tabindex="-1"])',
  'video[controls]',
].join(',')

export function Modal({ open, onClose, title, labelledBy, children }: ModalProps) {
  const dialogRef = useRef<HTMLDivElement>(null)
  const prevFocusRef = useRef<HTMLElement | null>(null)
  const headingId = labelledBy ?? 'modal-heading'

  useEffect(() => {
    if (!open) return
    prevFocusRef.current = document.activeElement as HTMLElement | null
    // Focus the first focusable child or the dialog itself so screen
    // readers announce the modal on open.
    const dialog = dialogRef.current
    if (dialog) {
      const first = dialog.querySelector<HTMLElement>(FOCUSABLE_SELECTOR)
      ;(first ?? dialog).focus()
    }
    // A8: focus restore happens in AnimatePresence.onExitComplete below.
  }, [open])

  function restorePrevFocus() {
    const prev = prevFocusRef.current
    if (prev && document.body.contains(prev)) {
      prev.focus?.()
    }
    prevFocusRef.current = null
  }

  useEffect(() => {
    if (!open) return
    function onKey(e: KeyboardEvent) {
      if (e.key === 'Escape') {
        e.stopPropagation()
        onClose()
        return
      }
      if (e.key !== 'Tab') return
      const dialog = dialogRef.current
      if (!dialog) return
      const focusables = Array.from(
        dialog.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR),
      ).filter((el) => !el.hasAttribute('aria-hidden'))
      if (focusables.length === 0) {
        e.preventDefault()
        dialog.focus()
        return
      }
      const first = focusables[0]
      const last = focusables[focusables.length - 1]
      // A9: if the focused element is OUTSIDE the dialog (e.g. user clicked
      // a non-focusable region and Tab would escape), pull focus back to
      // the appropriate end of the trap.
      if (!dialog.contains(document.activeElement)) {
        e.preventDefault()
        ;(e.shiftKey ? last : first).focus()
        return
      }
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault()
        last.focus()
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault()
        first.focus()
      }
    }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [open, onClose])

  // Lock body scroll while open so the page underneath doesn't scroll-jank.
  useEffect(() => {
    if (!open) return
    const prev = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => {
      document.body.style.overflow = prev
    }
  }, [open])

  return (
    <AnimatePresence onExitComplete={restorePrevFocus}>
      {open && (
        <m.div
          key="backdrop"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.18 }}
          className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm grid place-items-center p-4"
          onClick={(e) => {
            if (e.target === e.currentTarget) onClose()
          }}
        >
          <m.div
            ref={dialogRef}
            role="dialog"
            aria-modal="true"
            aria-labelledby={title ? headingId : undefined}
            tabIndex={-1}
            initial={{ opacity: 0, scale: 0.96, y: 12 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.97, y: 8 }}
            transition={{ duration: 0.18, ease: [0.2, 0.8, 0.2, 1] }}
            className="w-full max-w-[1100px] max-h-[calc(100vh-2rem)] overflow-auto rounded-2xl bg-(--color-surface) border border-(--color-border) shadow-2xl focus:outline-none"
          >
            {title && (
              <div className="sr-only" id={headingId}>
                {typeof title === 'string' ? title : 'Modal'}
              </div>
            )}
            {children}
          </m.div>
        </m.div>
      )}
    </AnimatePresence>
  )
}
