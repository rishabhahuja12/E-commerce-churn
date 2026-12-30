import { useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  Database,
  Download,
  Grid2x2,
  Home,
  LayoutDashboard,
  RotateCcw,
  Search,
  User,
  Users,
} from 'lucide-react'
import { api } from '../lib/api'

export default function CommandPalette({ open, onClose, onNavigate, onOpenCustomer, onResetFilters }) {
  const [query, setQuery] = useState('')
  const inputRef = useRef(null)

  useEffect(() => {
    if (open) {
      setQuery('')
      setTimeout(() => inputRef.current?.focus(), 20)
    }
  }, [open])

  useEffect(() => {
    if (!open) return
    const onKey = (e) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, onClose])

  const commands = useMemo(() => {
    const base = [
      { id: 'home', group: 'Navigate', label: 'Go to Home', icon: Home, run: () => onNavigate('home') },
      { id: 'overview', group: 'Navigate', label: 'Overview', icon: LayoutDashboard, run: () => onNavigate('overview') },
      { id: 'segments', group: 'Navigate', label: 'Customer Segments', icon: Users, run: () => onNavigate('segments') },
      { id: 'churn', group: 'Navigate', label: '90-Day Churn Forecast', icon: Activity, run: () => onNavigate('churn') },
      { id: 'cohorts', group: 'Navigate', label: 'Cohort Retention', icon: Grid2x2, run: () => onNavigate('cohorts') },
      { id: 'pipeline', group: 'Navigate', label: 'Pipeline & Exports', icon: Database, run: () => onNavigate('pipeline') },
      { id: 'reset', group: 'Actions', label: 'Reset all filters', icon: RotateCcw, run: () => onResetFilters() },
      {
        id: 'exp-xlsx',
        group: 'Exports',
        label: 'Download Customer Segments (.xlsx)',
        icon: Download,
        run: () => {
          window.location.href = api.exportUrl('segments.xlsx')
        },
      },
      {
        id: 'exp-csv',
        group: 'Exports',
        label: 'Download Customer Segments (.csv)',
        icon: Download,
        run: () => {
          window.location.href = api.exportUrl('segments.csv')
        },
      },
    ]

    const trimmed = query.trim().replace(/^#/, '')
    const isId = /^\d{3,6}$/.test(trimmed)
    const matched = base.filter((c) => c.label.toLowerCase().includes(query.trim().toLowerCase()))

    if (isId) {
      return [
        {
          id: `cust-${trimmed}`,
          group: 'Jump to Customer',
          label: `Inspect customer #${trimmed}`,
          icon: User,
          run: () => onOpenCustomer(Number(trimmed)),
        },
        ...matched,
      ]
    }
    return matched
  }, [query, onNavigate, onOpenCustomer, onResetFilters])

  if (!open) return null

  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center pt-[14vh] px-4">
      <div
        className="fixed inset-0 bg-slate-900/30 backdrop-blur-[1px]"
        onClick={onClose}
      />
      <div className="relative w-full max-w-lg bg-white border border-slate-200 rounded-xl shadow-2xl overflow-hidden modal-enter z-10">
        <div className="flex items-center gap-2.5 px-4 py-3 border-b border-slate-200">
          <Search className="w-4 h-4 text-slate-400 shrink-0" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Jump to page, export, or enter customer ID (e.g. 1042)..."
            className="flex-1 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none"
          />
          <kbd className="px-1.5 py-0.5 text-[10px] font-medium text-slate-400 bg-slate-100 border border-slate-200 rounded">
            ESC
          </kbd>
        </div>
        <div className="max-h-[340px] overflow-y-auto p-1.5">
          {commands.length === 0 ? (
            <div className="px-3 py-8 text-center text-xs text-slate-500">
              No matching commands. Try typing a customer ID like 1042.
            </div>
          ) : (
            commands.map((cmd) => {
              const Icon = cmd.icon
              return (
                <button
                  key={cmd.id}
                  onClick={() => {
                    cmd.run()
                    onClose()
                  }}
                  className="w-full flex items-center justify-between px-3 py-2 rounded-lg text-left text-xs text-slate-700 hover:bg-slate-100 hover:text-slate-950 transition-colors cursor-pointer"
                >
                  <span className="flex items-center gap-2.5">
                    <Icon className="w-4 h-4 text-slate-400" />
                    <span className="font-medium">{cmd.label}</span>
                  </span>
                  <span className="text-[10.5px] text-slate-400">{cmd.group}</span>
                </button>
              )
            })
          )}
        </div>
      </div>
    </div>
  )
}
