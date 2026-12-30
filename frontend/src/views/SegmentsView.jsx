import { useEffect, useState } from 'react'
import {
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts'
import { ArrowUpDown, ChevronLeft, ChevronRight, Download, Search } from 'lucide-react'
import { api } from '../lib/api'
import { SEGMENT_COLORS, fmtNum, fmtPct, fmtUsd, riskBadgeClass } from '../lib/format'
import { Card, EmptyState, PageHeader } from '../components/ui'

export default function SegmentsView({ summary, filters, onResetFilters, onInspectCustomer }) {
  const [searchInput, setSearchInput] = useState('')
  const [search, setSearch] = useState('')
  const [sort, setSort] = useState('Monetary')
  const [direction, setDirection] = useState('desc')
  const [page, setPage] = useState(1)
  const [pageSize, setPageSize] = useState(25)
  const [custData, setCustData] = useState({ rows: [], total: 0, page: 1, total_pages: 1, scatter: [] })
  const [loading, setLoading] = useState(true)

  // Debounce search input cleanly (220ms).
  useEffect(() => {
    const id = setTimeout(() => {
      setSearch(searchInput.trim())
      setPage(1)
    }, 220)
    return () => clearTimeout(id)
  }, [searchInput])

  useEffect(() => {
    setPage(1)
  }, [filters.segments.join(','), filters.tiers.join(',')])

  useEffect(() => {
    let active = true
    setLoading(true)
    api
      .customers({
        segments: filters.segments,
        tiers: filters.tiers,
        search,
        sort,
        direction,
        page,
        page_size: pageSize,
        include_scatter: true,
      })
      .then((res) => {
        if (active) setCustData(res)
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [filters.segments.join(','), filters.tiers.join(','), search, sort, direction, page, pageSize])

  const toggleSort = (col) => {
    if (sort === col) {
      setDirection((d) => (d === 'desc' ? 'asc' : 'desc'))
    } else {
      setSort(col)
      setDirection('desc')
    }
  }

  if (summary?.empty) {
    return (
      <EmptyState
        title="No segments match your filters"
        body="Select at least one segment and risk tier to inspect the RFM matrix and customer directory."
        onReset={onResetFilters}
      />
    )
  }

  const startRow = custData.total === 0 ? 0 : (custData.page - 1) * pageSize + 1
  const endRow = Math.min(custData.page * pageSize, custData.total)

  return (
    <div className="view-enter space-y-5">
      <PageHeader
        eyebrow="Behavioral RFM Segmentation"
        title="Customer Segments"
        description="Quintile-scored customers across seven canonical segments. Lower Recency scores higher; higher Frequency and Monetary score higher."
        right={
          <>
            <a
              href={api.exportUrl('segments.csv', filters)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border border-zinc-200 bg-white text-zinc-900 hover:bg-zinc-50 transition-colors"
            >
              <Download className="w-3.5 h-3.5" />
              CSV
            </a>
            <a
              href={api.exportUrl('segments.xlsx', filters)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md bg-zinc-950 text-white hover:bg-zinc-800 transition-colors"
            >
              <Download className="w-3.5 h-3.5" />
              Excel (.xlsx)
            </a>
          </>
        }
      />

      <Card className="p-4">
        <div className="mb-3">
          <h2 className="font-display text-sm font-semibold text-zinc-950">Recency vs. frequency landscape</h2>
          <p className="text-xs text-zinc-500 mt-0.5">
            Bubble area scales with Monetary spend. High-value defection clusters in the bottom-right quadrant.
          </p>
        </div>
        <div className="h-[320px]">
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart margin={{ top: 10, right: 20, bottom: 10, left: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#ECECEF" />
              <XAxis
                type="number"
                dataKey="recency"
                name="Recency"
                unit="d"
                tick={{ fontSize: 11, fill: '#71717A' }}
                axisLine={false}
                tickLine={false}
              />
              <YAxis
                type="number"
                dataKey="frequency"
                name="Orders"
                tick={{ fontSize: 11, fill: '#71717A' }}
                axisLine={false}
                tickLine={false}
              />
              <ZAxis type="number" dataKey="monetary" range={[24, 340]} name="Spend" />
              <Tooltip
                cursor={{ strokeDasharray: '3 3', stroke: '#A1A1AA' }}
                content={({ active, payload }) => {
                  if (!active || !payload?.length) return null
                  const p = payload[0].payload
                  return (
                    <div className="bg-white border border-zinc-200 rounded-md shadow-sm px-3 py-2 text-xs space-y-0.5">
                      <div className="font-semibold text-zinc-950">
                        Customer #{p.customer_id} · {p.segment}
                      </div>
                      <div className="text-zinc-600 tabular-nums">
                        R: {p.recency}d · F: {p.frequency} · M: {fmtUsd(p.monetary, 2)}
                      </div>
                      <div className="text-zinc-600 tabular-nums">
                        90d Churn Risk: <strong>{fmtPct(p.churn_probability)}</strong>
                      </div>
                    </div>
                  )
                }}
              />
              <Scatter data={custData.scatter || []} fillOpacity={0.68}>
                {(custData.scatter || []).map((entry) => (
                  <Cell key={entry.customer_id} fill={SEGMENT_COLORS[entry.segment] || '#09090B'} />
                ))}
              </Scatter>
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      </Card>

      <Card className="overflow-hidden">
        <div className="px-4 py-3 border-b border-zinc-200">
          <h2 className="font-display text-sm font-semibold text-zinc-950">Segment summary & retention playbooks</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-zinc-50 border-b border-zinc-200 text-zinc-500 uppercase tracking-wide text-[10.5px]">
              <tr>
                <th className="px-4 py-2.5 font-medium">Segment</th>
                <th className="px-3 py-2.5 font-medium text-right">Accounts</th>
                <th className="px-3 py-2.5 font-medium text-right">Revenue</th>
                <th className="px-3 py-2.5 font-medium w-32">Rev Share</th>
                <th className="px-3 py-2.5 font-medium text-right">Avg R</th>
                <th className="px-3 py-2.5 font-medium text-right">Avg F</th>
                <th className="px-3 py-2.5 font-medium text-right">Avg Risk</th>
                <th className="px-4 py-2.5 font-medium">Recommended Playbook</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-100">
              {(summary?.segments || []).map((s) => (
                <tr key={s.segment} className="hover:bg-zinc-50/80 transition-colors">
                  <td className="px-4 py-2.5 font-medium text-zinc-950 whitespace-nowrap">
                    <span className="inline-flex items-center gap-2">
                      <span
                        className="w-2 h-2 rounded-full"
                        style={{ backgroundColor: SEGMENT_COLORS[s.segment] || '#09090B' }}
                      />
                      {s.segment}
                    </span>
                  </td>
                  <td className="px-3 py-2.5 text-right tabular-nums text-zinc-700">{fmtNum(s.customers)}</td>
                  <td className="px-3 py-2.5 text-right tabular-nums font-medium text-zinc-950">{fmtUsd(s.revenue, 2)}</td>
                  <td className="px-3 py-2.5">
                    <div className="flex items-center gap-2">
                      <div className="flex-1 h-1.5 bg-zinc-100 rounded-full overflow-hidden">
                        <div
                          className="h-full rounded-full"
                          style={{
                            width: `${Math.min(100, s.share_revenue * 100)}%`,
                            backgroundColor: SEGMENT_COLORS[s.segment] || '#09090B',
                          }}
                        />
                      </div>
                      <span className="tabular-nums text-zinc-500 w-9 text-right">{fmtPct(s.share_revenue, 0)}</span>
                    </div>
                  </td>
                  <td className="px-3 py-2.5 text-right tabular-nums text-zinc-600">{s.avg_recency.toFixed(0)}d</td>
                  <td className="px-3 py-2.5 text-right tabular-nums text-zinc-600">{s.avg_frequency.toFixed(1)}</td>
                  <td className="px-3 py-2.5 text-right tabular-nums text-zinc-700">{fmtPct(s.avg_risk, 0)}</td>
                  <td className="px-4 py-2.5 text-zinc-500">{s.playbook}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <Card className="overflow-hidden">
        <div className="px-4 py-3 border-b border-zinc-200 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="font-display text-sm font-semibold text-zinc-950">Customer directory (no PII)</h2>
            <p className="text-xs text-zinc-500 tabular-nums">
              {custData.total ? `Showing ${startRow}–${endRow} of ${fmtNum(custData.total)} accounts` : '0 accounts'}
            </p>
          </div>
          <div className="flex items-center gap-2">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-zinc-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={searchInput}
                onChange={(e) => setSearchInput(e.target.value)}
                placeholder="Search ID, segment, RFM..."
                className="pl-8 pr-3 py-1.5 text-xs rounded-md border border-zinc-200 bg-zinc-50 focus:bg-white focus:outline-none focus:ring-2 focus:ring-zinc-950/10 focus:border-zinc-400 w-52 transition-colors"
              />
            </div>
            <select
              value={pageSize}
              onChange={(e) => {
                setPageSize(Number(e.target.value))
                setPage(1)
              }}
              className="px-2.5 py-1.5 text-xs rounded-md border border-zinc-200 bg-white text-zinc-700 focus:outline-none"
            >
              <option value={25}>25 / page</option>
              <option value={50}>50 / page</option>
              <option value={100}>100 / page</option>
            </select>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-zinc-50 border-b border-zinc-200 text-zinc-500 uppercase tracking-wide text-[10.5px]">
              <tr>
                {[
                  ['customer_id', 'Customer ID', 'left'],
                  ['Segment', 'Segment', 'left'],
                  ['RFM_Score', 'RFM', 'left'],
                  ['Recency', 'Recency', 'right'],
                  ['Frequency', 'Orders', 'right'],
                  ['Monetary', 'Spend', 'right'],
                  ['ChurnProbability', '90d Churn Risk', 'right'],
                ].map(([key, label, align]) => (
                  <th key={key} className={`px-4 py-2.5 font-medium ${align === 'right' ? 'text-right' : ''}`}>
                    <button
                      onClick={() => toggleSort(key)}
                      className={`inline-flex items-center gap-1 hover:text-zinc-950 cursor-pointer ${sort === key ? 'text-zinc-950 font-semibold' : ''}`}
                    >
                      {label}
                      <ArrowUpDown className="w-3 h-3" />
                    </button>
                  </th>
                ))}
                <th className="px-4 py-2.5 font-medium">Tier</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-100">
              {loading && !custData.rows.length ? (
                <tr>
                  <td colSpan={8} className="px-4 py-8 text-center text-zinc-400">
                    Loading directory…
                  </td>
                </tr>
              ) : custData.rows.length === 0 ? (
                <tr>
                  <td colSpan={8} className="px-4 py-8 text-center text-zinc-500">
                    No customers match &ldquo;{search}&rdquo;.
                  </td>
                </tr>
              ) : (
                custData.rows.map((r) => (
                  <tr
                    key={r.customer_id}
                    onClick={() => onInspectCustomer?.(r.customer_id)}
                    className="hover:bg-blue-50/50 transition-colors cursor-pointer group"
                    title="Click to inspect customer profile & SHAP drivers"
                  >
                    <td className="px-4 py-2 tabular-nums font-medium text-blue-700 group-hover:underline">
                      #{r.customer_id}
                    </td>
                    <td className="px-4 py-2 text-zinc-700">{r.segment}</td>
                    <td className="px-4 py-2 tabular-nums text-zinc-500">{r.rfm_score}</td>
                    <td className="px-4 py-2 text-right tabular-nums text-zinc-600">{r.recency}d</td>
                    <td className="px-4 py-2 text-right tabular-nums text-zinc-600">{r.frequency}</td>
                    <td className="px-4 py-2 text-right tabular-nums font-medium text-zinc-950">{fmtUsd(r.monetary, 2)}</td>
                    <td className="px-4 py-2 text-right tabular-nums text-zinc-700">{fmtPct(r.churn_probability)}</td>
                    <td className="px-4 py-2">
                      <span className={`inline-flex px-2 py-0.5 text-[10.5px] font-medium rounded border ${riskBadgeClass(r.risk_tier)}`}>
                        {r.risk_tier}
                      </span>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        <div className="px-4 py-2.5 border-t border-zinc-200 flex items-center justify-between bg-zinc-50/60 text-xs text-zinc-600">
          <span className="tabular-nums">
            Page <strong>{custData.page}</strong> of <strong>{custData.total_pages}</strong>
          </span>
          <div className="flex items-center gap-1.5">
            <button
              disabled={custData.page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-zinc-200 bg-white hover:bg-zinc-50 disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
            >
              <ChevronLeft className="w-3.5 h-3.5" /> Prev
            </button>
            <button
              disabled={custData.page >= custData.total_pages}
              onClick={() => setPage((p) => Math.min(custData.total_pages, p + 1))}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-zinc-200 bg-white hover:bg-zinc-50 disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
            >
              Next <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </Card>
    </div>
  )
}
