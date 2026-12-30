import { useEffect, useState } from 'react'
import { Calendar, Layers, ShoppingBag, TrendingDown, TrendingUp, X } from 'lucide-react'
import { api } from '../lib/api'
import { RISK_COLORS, fmtPct, fmtUsd, riskBadgeClass } from '../lib/format'

export default function CustomerDrawer({ customerId, onClose }) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  useEffect(() => {
    if (!customerId) return
    let active = true
    setLoading(true)
    setError(null)
    api
      .customerDetail(customerId)
      .then((res) => {
        if (active) setData(res)
      })
      .catch((err) => {
        if (active) setError(err.message)
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [customerId])

  useEffect(() => {
    if (!customerId) return
    const onKey = (e) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [customerId, onClose])

  if (!customerId) return null

  const maxAbsImpact = data?.local_shap?.length
    ? Math.max(...data.local_shap.map((s) => Math.abs(s.impact)), 0.01)
    : 1

  return (
    <div className="fixed inset-0 z-50 flex justify-end" role="dialog" aria-modal="true">
      <div
        className="fixed inset-0 bg-slate-900/25 backdrop-blur-[1px] transition-opacity"
        onClick={onClose}
      />
      <aside className="relative w-full max-w-[460px] h-full bg-white border-l border-slate-200 shadow-2xl flex flex-col drawer-enter z-10">
        {/* Header */}
        <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between shrink-0">
          <div>
            <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
              Customer Profile · No PII
            </div>
            <h2 className="font-display text-lg font-semibold text-slate-900 tabular-nums">
              Account #{customerId}
            </h2>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-md text-slate-400 hover:text-slate-900 hover:bg-slate-100 transition-colors cursor-pointer"
            aria-label="Close customer profile"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto px-5 py-5 space-y-5">
          {loading && !data && (
            <div className="space-y-3">
              <div className="h-24 skeleton" />
              <div className="h-32 skeleton" />
              <div className="h-44 skeleton" />
            </div>
          )}

          {error && (
            <div className="p-3 rounded-lg border border-red-200 bg-red-50 text-xs text-red-700">
              {error}
            </div>
          )}

          {data && (
            <>
              {/* Risk summary block */}
              <div className="p-4 rounded-lg border border-slate-200 bg-slate-50/70">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
                    90-day churn risk
                  </span>
                  <span
                    className={`px-2 py-0.5 text-[10.5px] font-semibold rounded border ${riskBadgeClass(data.risk_tier)}`}
                  >
                    {data.risk_tier} risk
                  </span>
                </div>
                <div className="flex items-baseline justify-between mt-2">
                  <span
                    className="font-display tabular-nums text-4xl font-semibold tracking-tight"
                    style={{ color: RISK_COLORS[data.risk_tier] }}
                  >
                    {fmtPct(data.churn_probability)}
                  </span>
                  <span className="text-xs font-medium text-slate-700">{data.segment}</span>
                </div>
                <div className="h-1.5 bg-slate-200/80 rounded-full overflow-hidden mt-3">
                  <div
                    className="h-full rounded-full transition-all duration-300"
                    style={{
                      width: `${Math.min(100, data.churn_probability * 100)}%`,
                      backgroundColor: RISK_COLORS[data.risk_tier],
                    }}
                  />
                </div>
                {!data.model_eligible && (
                  <p className="text-[11px] text-amber-700 mt-2">
                    Single-order buyer (F=1) sits outside the repeat-buyer training cohort.
                  </p>
                )}
              </div>

              {/* RFM KPIs */}
              <div className="grid grid-cols-3 gap-2.5">
                {[
                  ['Recency', `${data.recency}d`, `Score ${data.r_score}/5`, data.r_score],
                  ['Frequency', `${data.frequency}`, `Score ${data.f_score}/5`, data.f_score],
                  ['Monetary', fmtUsd(data.monetary), `Score ${data.m_score}/5`, data.m_score],
                ].map(([label, val, scoreLabel, score]) => (
                  <div key={label} className="p-3 rounded-lg border border-slate-200 bg-white">
                    <div className="text-[10.5px] uppercase tracking-wide text-slate-500 font-medium">
                      {label}
                    </div>
                    <div className="font-display tabular-nums text-base font-semibold text-slate-900 mt-0.5">
                      {val}
                    </div>
                    <div className="flex gap-0.5 mt-2">
                      {[1, 2, 3, 4, 5].map((i) => (
                        <span
                          key={i}
                          className={`h-1 flex-1 rounded-full ${
                            i <= score ? 'bg-blue-600' : 'bg-slate-200'
                          }`}
                        />
                      ))}
                    </div>
                    <div className="text-[10px] text-slate-400 mt-1 tabular-nums">{scoreLabel}</div>
                  </div>
                ))}
              </div>

              {/* Playbook */}
              <div className="p-3.5 rounded-lg border border-blue-200/80 bg-blue-50/50 text-xs text-slate-700">
                <div className="text-[10.5px] font-semibold uppercase tracking-wider text-blue-700 mb-1">
                  Recommended retention action
                </div>
                {data.playbook}
              </div>

              {/* Local SHAP drivers */}
              {data.local_shap?.length > 0 && (
                <div>
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-900 mb-1">
                    <Layers className="w-3.5 h-3.5 text-slate-500" />
                    Why this score? (Local TreeSHAP)
                  </div>
                  <p className="text-[11px] text-slate-500 mb-3">
                    Red pushes churn risk higher; emerald lowers churn risk.
                  </p>
                  <div className="space-y-2">
                    {data.local_shap.slice(0, 7).map((item) => {
                      const up = item.impact >= 0
                      const widthPct = Math.max(4, (Math.abs(item.impact) / maxAbsImpact) * 100)
                      return (
                        <div key={item.feature} className="text-[11px]">
                          <div className="flex items-center justify-between mb-0.5">
                            <span className="text-slate-700 font-medium">
                              {item.feature}{' '}
                              <span className="text-slate-400 font-normal tabular-nums">
                                ({item.value})
                              </span>
                            </span>
                            <span
                              className={`inline-flex items-center gap-0.5 tabular-nums font-medium ${
                                up ? 'text-red-600' : 'text-emerald-700'
                              }`}
                            >
                              {up ? (
                                <TrendingUp className="w-3 h-3" />
                              ) : (
                                <TrendingDown className="w-3 h-3" />
                              )}
                              {up ? '+' : ''}
                              {item.impact.toFixed(3)}
                            </span>
                          </div>
                          <div className="h-1.5 bg-slate-100 rounded-full overflow-hidden">
                            <div
                              className={`h-full rounded-full ${up ? 'bg-red-500' : 'bg-emerald-500'}`}
                              style={{ width: `${widthPct}%` }}
                            />
                          </div>
                        </div>
                      )
                    })}
                  </div>
                </div>
              )}

              {/* History meta & recent orders */}
              <div className="pt-2 border-t border-slate-200">
                <div className="flex items-center justify-between text-xs text-slate-500 mb-3">
                  <span className="inline-flex items-center gap-1.5 font-semibold text-slate-900">
                    <ShoppingBag className="w-3.5 h-3.5 text-slate-500" />
                    Recent orders ({data.recent_orders.length})
                  </span>
                  <span className="inline-flex items-center gap-1 text-[11px] tabular-nums">
                    <Calendar className="w-3 h-3" />
                    {data.first_order_date} → {data.last_order_date}
                  </span>
                </div>

                {data.category_breakdown?.length > 0 && (
                  <div className="flex flex-wrap gap-1.5 mb-3">
                    {data.category_breakdown.map((c) => (
                      <span
                        key={c.category}
                        className="px-2 py-0.5 text-[10.5px] rounded-full bg-slate-100 text-slate-700 border border-slate-200"
                      >
                        {c.category} · {c.orders}
                      </span>
                    ))}
                  </div>
                )}

                <div className="border border-slate-200 rounded-lg overflow-hidden">
                  <table className="w-full text-[11px] text-left">
                    <thead className="bg-slate-50 text-slate-500 border-b border-slate-200">
                      <tr>
                        <th className="px-3 py-2 font-medium">Order</th>
                        <th className="px-2 py-2 font-medium">Date</th>
                        <th className="px-2 py-2 font-medium">Category</th>
                        <th className="px-3 py-2 font-medium text-right">Amount</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {data.recent_orders.map((o) => (
                        <tr key={o.transaction_id}>
                          <td className="px-3 py-1.5 tabular-nums text-slate-600">
                            #{o.transaction_id}
                          </td>
                          <td className="px-2 py-1.5 tabular-nums text-slate-600">{o.date}</td>
                          <td className="px-2 py-1.5 text-slate-700">{o.category}</td>
                          <td className="px-3 py-1.5 tabular-nums font-medium text-slate-900 text-right">
                            {fmtUsd(o.amount, 2)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}
        </div>
      </aside>
    </div>
  )
}
