import { useCallback, useEffect, useState } from 'react'
import {
  Activity,
  BarChart3,
  Database,
  Grid2x2,
  LayoutDashboard,
  Menu,
  RotateCcw,
  Search,
  Users,
  X,
} from 'lucide-react'
import { api } from './lib/api'
import { SEGMENT_ORDER } from './lib/format'
import CustomerDrawer from './components/CustomerDrawer'
import CommandPalette from './components/CommandPalette'
import HomeView from './views/HomeView'
import OverviewView from './views/OverviewView'
import SegmentsView from './views/SegmentsView'
import ChurnView from './views/ChurnView'
import CohortsView from './views/CohortsView'
import PipelineView from './views/PipelineView'

const NAV_ITEMS = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'segments', label: 'Customer Segments', icon: Users },
  { id: 'churn', label: 'Churn Forecast', icon: Activity },
  { id: 'cohorts', label: 'Cohort Retention', icon: Grid2x2 },
  { id: 'pipeline', label: 'Pipeline & Exports', icon: Database },
]

const ALL_TIERS = ['Low', 'Medium', 'High']

export default function App() {
  const [screen, setScreen] = useState('home')
  const [nav, setNav] = useState('overview')
  const [mobileOpen, setMobileOpen] = useState(false)
  const [meta, setMeta] = useState(null)
  const [summary, setSummary] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [selectedSegments, setSelectedSegments] = useState(SEGMENT_ORDER)
  const [selectedTiers, setSelectedTiers] = useState(ALL_TIERS)
  const [inspectedCustomerId, setInspectedCustomerId] = useState(null)
  const [paletteOpen, setPaletteOpen] = useState(false)
  const [highRiskPreview, setHighRiskPreview] = useState([])

  // Global Ctrl+K / Cmd+K shortcut.
  useEffect(() => {
    const onKey = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setPaletteOpen((open) => !open)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  useEffect(() => {
    api
      .churn({})
      .then((res) => setHighRiskPreview(res.high_risk_queue || []))
      .catch(() => {})
  }, [meta?.loaded_at])

  const filters = {
    segments: selectedSegments,
    tiers: selectedTiers,
  }
  const hasActiveFilter =
    selectedSegments.length !== SEGMENT_ORDER.length || selectedTiers.length !== ALL_TIERS.length

  const resetFilters = useCallback(() => {
    setSelectedSegments(SEGMENT_ORDER)
    setSelectedTiers(ALL_TIERS)
  }, [])

  const loadMeta = useCallback(async () => {
    try {
      const m = await api.meta()
      setMeta(m)
      setError(null)
    } catch (err) {
      setError(err.message)
    }
  }, [])

  const loadSummary = useCallback(async (segList, tierList) => {
    setLoading(true)
    try {
      const data = await api.summary({
        segments: segList.length === 0 ? ['__none__'] : segList,
        tiers: tierList.length === 0 ? ['__none__'] : tierList,
      })
      setSummary(data)
      setError(null)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    loadMeta()
  }, [loadMeta])

  useEffect(() => {
    loadSummary(selectedSegments, selectedTiers)
  }, [selectedSegments, selectedTiers, loadSummary])

  const handleDataReload = (updatedMeta) => {
    setMeta(updatedMeta)
    resetFilters()
    loadSummary(SEGMENT_ORDER, ALL_TIERS)
    setNav('overview')
  }

  const toggleItem = (list, setter, item) => {
    setter((prev) => (prev.includes(item) ? prev.filter((x) => x !== item) : [...prev, item]))
  }

  const handleSwitchPostgresFromHome = async () => {
    try {
      const updated = await api.switchSource('postgres', meta?.snapshot_date || '2026-06-18')
      handleDataReload(updated)
      setScreen('dashboard')
    } catch (err) {
      setError(err.message)
      setScreen('dashboard')
      setNav('pipeline')
    }
  }

  const handleNavigateFromPalette = (target) => {
    if (target === 'home') {
      setScreen('home')
    } else {
      setNav(target)
      setScreen('dashboard')
    }
  }

  if (screen === 'home') {
    return (
      <>
        <HomeView
          meta={meta}
          summary={summary}
          highRiskPreview={highRiskPreview}
          onEnterDashboard={() => {
            setNav('overview')
            setScreen('dashboard')
          }}
          onOpenUpload={() => {
            setNav('pipeline')
            setScreen('dashboard')
          }}
          onSwitchPostgres={handleSwitchPostgresFromHome}
          onInspectCustomer={(cid) => {
            setScreen('dashboard')
            setNav('segments')
            setInspectedCustomerId(cid)
          }}
        />
        <CustomerDrawer
          customerId={inspectedCustomerId}
          onClose={() => setInspectedCustomerId(null)}
        />
        <CommandPalette
          open={paletteOpen}
          onClose={() => setPaletteOpen(false)}
          onNavigate={handleNavigateFromPalette}
          onOpenCustomer={(cid) => {
            setScreen('dashboard')
            setInspectedCustomerId(cid)
          }}
          onResetFilters={resetFilters}
        />
      </>
    )
  }

  const apiFilters = {
    segments: selectedSegments.length === 0 ? ['__none__'] : selectedSegments,
    tiers: selectedTiers.length === 0 ? ['__none__'] : selectedTiers,
  }

  const sidebarContent = (
    <div className="flex flex-col h-full">
      <div className="px-4 pt-5 pb-4 border-b border-zinc-200">
        <div className="flex items-center justify-between">
          <button
            onClick={() => setScreen('home')}
            className="flex items-center gap-2 cursor-pointer group"
            title="Back to home"
          >
            <div className="w-6 h-6 rounded-md bg-blue-600 text-white flex items-center justify-center">
              <BarChart3 className="w-3.5 h-3.5" />
            </div>
            <span className="font-display text-base font-semibold tracking-tight text-slate-900 group-hover:text-blue-700 transition-colors">
              RetentionOS
            </span>
          </button>
          <button
            onClick={() => setMobileOpen(false)}
            className="lg:hidden p-1 text-zinc-500 hover:text-zinc-950"
            aria-label="Close navigation"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
        <div className="mt-2.5 flex items-center gap-1.5 text-[11px] text-zinc-500">
          <span
            className={`w-1.5 h-1.5 rounded-full ${
              meta?.mode === 'postgres'
                ? 'bg-emerald-600'
                : meta?.mode === 'upload'
                  ? 'bg-amber-500'
                  : 'bg-zinc-400'
            }`}
          />
          <span className="truncate">{meta?.source_label || 'Loading…'}</span>
        </div>
      </div>

      <nav className="px-2.5 py-3 space-y-0.5">
        <button
          onClick={() => setPaletteOpen(true)}
          className="w-full flex items-center justify-between px-2.5 py-1.5 mb-2 rounded-md border border-slate-200 bg-slate-50 text-xs text-slate-500 hover:border-slate-300 hover:text-slate-700 transition-colors cursor-pointer"
        >
          <span className="inline-flex items-center gap-2">
            <Search className="w-3.5 h-3.5" /> Quick jump…
          </span>
          <kbd className="text-[10px] px-1.5 py-0.5 rounded bg-white border border-slate-200 text-slate-400">
            Ctrl K
          </kbd>
        </button>
        {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
          const active = nav === id
          return (
            <button
              key={id}
              onClick={() => {
                setNav(id)
                setMobileOpen(false)
              }}
              className={`w-full flex items-center gap-2.5 px-2.5 py-2 rounded-md text-[13px] transition-colors cursor-pointer ${
                active
                  ? 'bg-blue-50 text-blue-700 font-medium'
                  : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900'
              }`}
            >
              <Icon className={`w-4 h-4 ${active ? 'text-blue-600' : 'text-slate-400'}`} />
              {label}
            </button>
          )
        })}
      </nav>

      <div className="px-4 py-3 border-t border-zinc-200 flex-1 overflow-y-auto space-y-4">
        <div className="flex items-center justify-between">
          <span className="text-[10.5px] font-semibold uppercase tracking-wider text-zinc-500">
            Filters
          </span>
          {hasActiveFilter && (
            <button
              onClick={resetFilters}
              className="inline-flex items-center gap-1 text-[11px] text-zinc-500 hover:text-zinc-950 cursor-pointer"
            >
              <RotateCcw className="w-3 h-3" /> Reset
            </button>
          )}
        </div>

        <div>
          <div className="text-[11px] font-medium text-zinc-700 mb-1.5">Segments</div>
          <div className="space-y-1">
            {SEGMENT_ORDER.map((seg) => {
              const checked = selectedSegments.includes(seg)
              return (
                <label
                  key={seg}
                  className="flex items-center gap-2 text-xs text-zinc-600 hover:text-zinc-950 cursor-pointer select-none py-0.5"
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() => toggleItem(selectedSegments, setSelectedSegments, seg)}
                    className="rounded border-zinc-300 text-zinc-950 focus:ring-zinc-950/20 accent-zinc-950"
                  />
                  <span className="truncate">{seg}</span>
                </label>
              )
            })}
          </div>
        </div>

        <div>
          <div className="text-[11px] font-medium text-zinc-700 mb-1.5">Risk Tier</div>
          <div className="flex gap-1.5">
            {ALL_TIERS.map((tier) => {
              const active = selectedTiers.includes(tier)
              return (
                <button
                  key={tier}
                  onClick={() => toggleItem(selectedTiers, setSelectedTiers, tier)}
                  className={`flex-1 py-1 text-[11px] font-medium rounded border transition-colors cursor-pointer ${
                    active
                      ? 'bg-zinc-950 text-white border-zinc-950'
                      : 'bg-white text-zinc-600 border-zinc-200 hover:border-zinc-400'
                  }`}
                >
                  {tier}
                </button>
              )
            })}
          </div>
        </div>
      </div>

      <div className="px-4 py-3 border-t border-zinc-200 text-[11px] text-zinc-400">
        Retention BI V1.1 · No PII
      </div>
    </div>
  )

  return (
    <div className="min-h-screen flex bg-[#F6F8FB]">
      {/* Desktop fixed sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:w-[236px] lg:fixed lg:inset-y-0 bg-white border-r border-zinc-200 z-20">
        {sidebarContent}
      </aside>

      {/* Mobile overlay drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <div className="fixed inset-0 bg-zinc-950/30" onClick={() => setMobileOpen(false)} />
          <aside className="relative w-[248px] max-w-[82vw] bg-white border-r border-zinc-200 h-full z-50">
            {sidebarContent}
          </aside>
        </div>
      )}

      {/* Main content */}
      <div className="flex-1 lg:pl-[236px] flex flex-col min-w-0">
        {/* Mobile top header */}
        <header className="lg:hidden sticky top-0 z-30 flex items-center justify-between px-4 h-12 bg-white/95 backdrop-blur border-b border-zinc-200">
          <div className="flex items-center gap-2">
            <button
              onClick={() => setMobileOpen(true)}
              className="p-1.5 -ml-1.5 text-zinc-700 hover:text-zinc-950"
              aria-label="Open navigation"
            >
              <Menu className="w-5 h-5" />
            </button>
            <span className="font-display text-sm font-semibold text-zinc-950">RetentionOS</span>
          </div>
          <span className="text-[11px] text-zinc-500 truncate max-w-[180px]">
            {meta?.source_label || ''}
          </span>
        </header>

        <main className="flex-1 px-4 sm:px-6 lg:px-8 py-6 max-w-[1280px] w-full mx-auto">
          {error && (
            <div className="mb-4 px-3.5 py-2.5 rounded-lg border border-red-200 bg-red-50 text-xs text-red-800">
              API Error: {error}
            </div>
          )}

          {nav === 'overview' && (
            <OverviewView
              data={summary}
              loading={loading}
              filters={apiFilters}
              onResetFilters={resetFilters}
              meta={meta}
            />
          )}
          {nav === 'segments' && (
            <SegmentsView
              summary={summary}
              filters={apiFilters}
              onResetFilters={resetFilters}
              onInspectCustomer={(cid) => setInspectedCustomerId(cid)}
            />
          )}
          {nav === 'churn' && (
            <ChurnView
              filters={apiFilters}
              onResetFilters={resetFilters}
              onInspectCustomer={(cid) => setInspectedCustomerId(cid)}
            />
          )}
          {nav === 'cohorts' && <CohortsView filters={apiFilters} onResetFilters={resetFilters} />}
          {nav === 'pipeline' && <PipelineView meta={meta} onReload={handleDataReload} />}
        </main>
      </div>

      <CustomerDrawer
        customerId={inspectedCustomerId}
        onClose={() => setInspectedCustomerId(null)}
      />
      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        onNavigate={handleNavigateFromPalette}
        onOpenCustomer={(cid) => setInspectedCustomerId(cid)}
        onResetFilters={resetFilters}
      />
    </div>
  )
}
