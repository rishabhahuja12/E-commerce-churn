export function Card({ children, className = '' }) {
  return (
    <div className={`bg-white border border-zinc-200 rounded-lg ${className}`}>
      {children}
    </div>
  )
}

export function KpiCard({ label, value, sub, tone = 'neutral' }) {
  const toneClass =
    tone === 'positive'
      ? 'text-emerald-700'
      : tone === 'danger'
        ? 'text-red-700'
        : tone === 'warning'
          ? 'text-amber-700'
          : 'text-zinc-500'

  return (
    <Card className="p-4 transition-colors duration-150 hover:border-zinc-300">
      <div className="text-[11px] font-medium text-zinc-500 tracking-wide uppercase">
        {label}
      </div>
      <div className="font-display tabular-nums text-2xl font-semibold text-zinc-950 mt-1.5 tracking-tight">
        {value}
      </div>
      {sub && <div className={`text-xs mt-1.5 ${toneClass}`}>{sub}</div>}
    </Card>
  )
}

export function EmptyState({ title, body, onReset }) {
  return (
    <div className="bg-white border border-dashed border-zinc-300 rounded-lg p-12 text-center">
      <div className="font-display text-base font-semibold text-zinc-900">{title}</div>
      <p className="text-sm text-zinc-500 max-w-md mx-auto mt-1.5">{body}</p>
      {onReset && (
        <button
          onClick={onReset}
          className="mt-4 inline-flex items-center px-3.5 py-1.5 text-xs font-medium rounded-md bg-zinc-950 text-white hover:bg-zinc-800 transition-colors cursor-pointer"
        >
          Reset filters
        </button>
      )}
    </div>
  )
}

export function PageHeader({ eyebrow, title, description, right }) {
  return (
    <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3 pb-4 mb-5 border-b border-zinc-200">
      <div>
        {eyebrow && (
          <div className="text-[11px] font-medium uppercase tracking-wider text-zinc-500 mb-1">
            {eyebrow}
          </div>
        )}
        <h1 className="font-display text-2xl font-semibold tracking-tight text-zinc-950">
          {title}
        </h1>
        {description && <p className="text-sm text-zinc-500 mt-1 max-w-2xl">{description}</p>}
      </div>
      {right && <div className="flex items-center gap-2 shrink-0">{right}</div>}
    </div>
  )
}

export function ChartTooltip({ active, payload, label, valueFormatter }) {
  if (!active || !payload?.length) return null
  return (
    <div className="bg-white border border-zinc-200 rounded-md shadow-sm px-3 py-2 text-xs">
      {label !== undefined && label !== null && (
        <div className="font-medium text-zinc-900 mb-1">{label}</div>
      )}
      {payload.map((entry, idx) => (
        <div key={idx} className="flex items-center justify-between gap-4 py-0.5">
          <span className="flex items-center gap-1.5 text-zinc-600">
            <span
              className="w-2 h-2 rounded-full inline-block"
              style={{ backgroundColor: entry.color || '#09090B' }}
            />
            {entry.name}
          </span>
          <span className="tabular-nums font-medium text-zinc-950">
            {valueFormatter ? valueFormatter(entry.value, entry.name) : entry.value}
          </span>
        </div>
      ))}
    </div>
  )
}

export function OverviewSkeleton() {
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="h-[96px] skeleton" />
        ))}
      </div>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="h-[300px] skeleton" />
        <div className="h-[300px] skeleton" />
      </div>
    </div>
  )
}
