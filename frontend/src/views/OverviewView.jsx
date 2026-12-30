import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { AlertCircle, Download } from 'lucide-react'
import { api } from '../lib/api'
import { SEGMENT_COLORS, fmtNum, fmtPct, fmtUsd } from '../lib/format'
import { Card, ChartTooltip, EmptyState, KpiCard, OverviewSkeleton, PageHeader } from '../components/ui'

export default function OverviewView({ data, loading, filters, onResetFilters, meta }) {
  if (loading && !data) return <OverviewSkeleton />
  if (!data || data.empty) {
    return (
      <EmptyState
        title="No accounts match the active filters"
        body="Select at least one RFM segment and risk tier in the sidebar to restore the overview."
        onReset={onResetFilters}
      />
    )
  }

  const { kpis, filtered_orders, at_risk_count, champions_revenue, segments, monthly, categories } = data
  const champShare = kpis.revenue ? champions_revenue / kpis.revenue : 0
  const rarShare = kpis.revenue ? kpis.revenue_at_risk / kpis.revenue : 0
  const topSeg = [...segments].sort((a, b) => b.revenue - a.revenue)[0]
  const peakMonth = monthly.reduce((acc, m) => (!acc || m.revenue > acc.revenue ? m : acc), null)

  return (
    <div className="view-enter space-y-5">
      <PageHeader
        eyebrow={`${meta?.source_label || 'Portfolio'} · Snapshot ${meta?.snapshot_date || ''}`}
        title="Overview"
        description={
          topSeg
            ? `${topSeg.segment} drives ${fmtUsd(topSeg.revenue)} across ${fmtNum(topSeg.customers)} accounts. ${fmtNum(at_risk_count)} recoverable accounts hold ${fmtUsd(kpis.revenue_at_risk)} (${fmtPct(rarShare)}) at risk.`
            : 'Customer portfolio revenue, retention health, and active risk exposure.'
        }
        right={
          <a
            href={api.exportUrl('segments.xlsx', filters)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border border-zinc-200 bg-white text-zinc-900 hover:bg-zinc-50 transition-colors"
          >
            <Download className="w-3.5 h-3.5" />
            Export Excel
          </a>
        }
      />

      {at_risk_count > 0 && (
        <div className="flex items-start gap-2.5 px-3.5 py-2.5 rounded-lg border border-red-200 bg-red-50/70 text-xs text-red-900">
          <AlertCircle className="w-4 h-4 text-red-600 shrink-0 mt-0.5" />
          <span>
            <strong>{fmtNum(at_risk_count)} accounts</strong> in <em>At Risk</em> and <em>Can&apos;t Lose Them</em> hold{' '}
            <strong className="tabular-nums">{fmtUsd(kpis.revenue_at_risk, 2)}</strong> in historical spend requiring win-back triage.
          </span>
        </div>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
        <KpiCard label="Gross Revenue" value={fmtUsd(kpis.revenue)} sub={`${fmtNum(filtered_orders)} distinct orders`} />
        <KpiCard label="Active Accounts" value={fmtNum(kpis.customers)} sub={`of ${fmtNum(data.total_customers)} total`} />
        <KpiCard label="Avg Order Value" value={fmtUsd(kpis.aov, 2)} sub="revenue / orders" />
        <KpiCard label="Customer LTV" value={fmtUsd(kpis.ltv, 2)} sub="mean historical spend" />
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
        <KpiCard label="90d Inactivity Rate" value={fmtPct(kpis.churn_rate)} sub="eligible repeat buyers (F ≥ 2)" tone="danger" />
        <KpiCard label="Repeat Purchase Rate" value={fmtPct(kpis.repeat_purchase_rate)} sub="accounts with 2+ orders" tone="positive" />
        <KpiCard label="Champions Revenue" value={fmtUsd(champions_revenue)} sub={`${fmtPct(champShare)} share of GMV`} tone="positive" />
        <KpiCard label="Revenue at Risk" value={fmtUsd(kpis.revenue_at_risk)} sub={`${fmtNum(at_risk_count)} accounts flagged`} tone="warning" />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Card className="p-4">
          <div className="mb-3">
            <h2 className="font-display text-sm font-semibold text-zinc-950">Revenue by RFM segment</h2>
            <p className="text-xs text-zinc-500 mt-0.5">
              {topSeg ? `${topSeg.segment} leads at ${fmtPct(topSeg.share_revenue)} of filtered revenue.` : 'Segment GMV distribution.'}
            </p>
          </div>
          <div className="h-[270px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={segments} layout="vertical" margin={{ left: 12, right: 16, top: 4, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#ECECEF" />
                <XAxis
                  type="number"
                  tickFormatter={(v) => `$${Math.round(v / 1000)}k`}
                  tick={{ fontSize: 11, fill: '#71717A' }}
                  axisLine={false}
                  tickLine={false}
                />
                <YAxis
                  type="category"
                  dataKey="segment"
                  width={122}
                  tick={{ fontSize: 11, fill: '#3F3F46' }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  cursor={{ fill: '#F4F4F5' }}
                  content={<ChartTooltip valueFormatter={(v) => fmtUsd(v, 2)} />}
                />
                <Bar dataKey="revenue" name="Revenue" radius={[0, 4, 4, 0]} barSize={20}>
                  {segments.map((s) => (
                    <Cell key={s.segment} fill={SEGMENT_COLORS[s.segment] || '#09090B'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-4">
          <div className="mb-3">
            <h2 className="font-display text-sm font-semibold text-zinc-950">Monthly revenue trend</h2>
            <p className="text-xs text-zinc-500 mt-0.5">
              {peakMonth
                ? `Peaked at ${fmtUsd(peakMonth.revenue)} in ${peakMonth.month} (${fmtNum(peakMonth.orders)} orders).`
                : 'Monthly transaction volume.'}
            </p>
          </div>
          <div className="h-[270px]">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={monthly} margin={{ left: 4, right: 12, top: 8, bottom: 4 }}>
                <defs>
                  <linearGradient id="revFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#2563EB" stopOpacity={0.16} />
                    <stop offset="100%" stopColor="#2563EB" stopOpacity={0.0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#ECECEF" />
                <XAxis
                  dataKey="month"
                  tick={{ fontSize: 10.5, fill: '#64748B' }}
                  axisLine={false}
                  tickLine={false}
                  minTickGap={22}
                />
                <YAxis
                  tickFormatter={(v) => `$${Math.round(v / 1000)}k`}
                  tick={{ fontSize: 11, fill: '#64748B' }}
                  axisLine={false}
                  tickLine={false}
                  width={48}
                />
                <Tooltip content={<ChartTooltip valueFormatter={(v, name) => (name === 'Revenue' ? fmtUsd(v, 2) : fmtNum(v))} />} />
                <Area
                  type="monotone"
                  dataKey="revenue"
                  name="Revenue"
                  stroke="#2563EB"
                  strokeWidth={2}
                  fill="url(#revFill)"
                  activeDot={{ r: 4, fill: '#2563EB' }}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {categories?.length > 0 && (
        <Card className="p-4">
          <div className="mb-3">
            <h2 className="font-display text-sm font-semibold text-zinc-950">Revenue by product category</h2>
            <p className="text-xs text-zinc-500 mt-0.5">Order distribution across cleaned transaction categories.</p>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
            {categories.map((c) => (
              <div key={c.category} className="p-3 rounded-md bg-zinc-50 border border-zinc-100">
                <div className="text-xs text-zinc-500 truncate">{c.category}</div>
                <div className="tabular-nums text-sm font-semibold text-zinc-950 mt-1">{fmtUsd(c.revenue)}</div>
                <div className="tabular-nums text-[11px] text-zinc-500 mt-0.5">{fmtNum(c.orders)} orders</div>
              </div>
            ))}
          </div>
        </Card>
      )}
    </div>
  )
}
