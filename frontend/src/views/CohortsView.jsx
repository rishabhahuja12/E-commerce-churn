import { useEffect, useState } from 'react'
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api } from '../lib/api'
import { fmtNum, fmtPct } from '../lib/format'
import { Card, ChartTooltip, EmptyState, KpiCard, PageHeader } from '../components/ui'

function cellStyle(value) {
  if (value === null || value === undefined) return { backgroundColor: '#F4F4F5', color: '#A1A1AA' }
  const alpha = Math.max(0.08, Math.min(0.92, value))
  const textColor = value >= 0.45 ? '#FFFFFF' : '#064E3B'
  return {
    backgroundColor: `rgba(5, 150, 105, ${alpha.toFixed(2)})`,
    color: textColor,
  }
}

export default function CohortsView({ filters, onResetFilters }) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    let active = true
    setLoading(true)
    api
      .cohorts(filters)
      .then((res) => {
        if (active) setData(res)
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [filters.segments.join(','), filters.tiers.join(',')])

  if (loading && !data) return <div className="h-[360px] skeleton" />
  if (!data?.matrix?.length) {
    return (
      <EmptyState
        title="No cohort data available"
        body="Widen your sidebar filters to display monthly acquisition cohorts."
        onReset={onResetFilters}
      />
    )
  }

  const cp = data.checkpoints || {}

  return (
    <div className="view-enter space-y-5">
      <PageHeader
        eyebrow="Acquisition Cohort Analysis"
        title="Cohort Retention"
        description={
          cp.m1 !== undefined
            ? `Across ${data.matrix.length} monthly cohorts, average Month-1 retention is ${fmtPct(cp.m1)} (a ${fmtPct(1 - cp.m1)} drop from acquisition month).`
            : `Tracking ${data.matrix.length} monthly cohort(s).`
        }
      />

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <KpiCard label="Month 1 Avg" value={cp.m1 !== undefined ? fmtPct(cp.m1) : '—'} sub="onboarding window" />
        <KpiCard label="Month 3 Avg" value={cp.m3 !== undefined ? fmtPct(cp.m3) : '—'} sub="habit formation" />
        <KpiCard label="Month 6 Avg" value={cp.m6 !== undefined ? fmtPct(cp.m6) : '—'} sub="mid-term plateau" />
        <KpiCard label="Month 12 Avg" value={cp.m12 !== undefined ? fmtPct(cp.m12) : '—'} sub="annual retention" tone="positive" />
      </div>

      <Card className="overflow-hidden">
        <div className="px-4 py-3 border-b border-zinc-200">
          <h2 className="font-display text-sm font-semibold text-zinc-950">Monthly retention matrix</h2>
          <p className="text-xs text-zinc-500 mt-0.5">
            Rows show first-purchase month; columns show share returning N months later.
          </p>
        </div>
        <div className="overflow-x-auto p-3">
          <table className="w-full text-[11px] border-separate border-spacing-1">
            <thead>
              <tr className="text-zinc-500">
                <th className="text-left font-medium px-2 py-1 whitespace-nowrap">Cohort</th>
                <th className="text-right font-medium px-2 py-1">Size</th>
                {data.months.map((m) => (
                  <th key={m} className="text-center font-medium px-1.5 py-1 min-w-[42px]">
                    M{m}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.matrix.map((row) => (
                <tr key={row.cohort}>
                  <td className="font-medium text-zinc-900 px-2 py-1 whitespace-nowrap tabular-nums">
                    {row.cohort}
                  </td>
                  <td className="text-right text-zinc-500 px-2 py-1 tabular-nums">{fmtNum(row.size)}</td>
                  {row.values.map((val, idx) => (
                    <td
                      key={idx}
                      style={cellStyle(val)}
                      className="text-center rounded py-1 px-1 tabular-nums font-medium"
                    >
                      {val === null ? '—' : `${Math.round(val * 100)}%`}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <Card className="p-4">
        <div className="mb-3">
          <h2 className="font-display text-sm font-semibold text-zinc-950">Average retention decay curve</h2>
          <p className="text-xs text-zinc-500 mt-0.5">Mean share of cohort remaining active at each month index.</p>
        </div>
        <div className="h-[260px]">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={data.decay} margin={{ left: 4, right: 16, top: 8, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#ECECEF" />
              <XAxis
                dataKey="month_index"
                tickFormatter={(v) => `M${v}`}
                tick={{ fontSize: 11, fill: '#71717A' }}
                axisLine={false}
                tickLine={false}
              />
              <YAxis
                domain={[0, 1]}
                tickFormatter={(v) => `${Math.round(v * 100)}%`}
                tick={{ fontSize: 11, fill: '#71717A' }}
                axisLine={false}
                tickLine={false}
                width={44}
              />
              <Tooltip
                labelFormatter={(v) => `Month ${v}`}
                content={<ChartTooltip valueFormatter={(v) => fmtPct(v)} />}
              />
              <Line
                type="monotone"
                dataKey="retention_rate"
                name="Avg Retention"
                stroke="#059669"
                strokeWidth={2.2}
                dot={{ r: 3, fill: '#059669' }}
                activeDot={{ r: 5 }}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </Card>
    </div>
  )
}
