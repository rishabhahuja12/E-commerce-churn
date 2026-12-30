import { useEffect, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { ArrowRight } from 'lucide-react'
import { api } from '../lib/api'
import { RISK_COLORS, fmtNum, fmtPct, fmtUsd, riskBadgeClass } from '../lib/format'
import { Card, ChartTooltip, EmptyState, PageHeader } from '../components/ui'

function SliderControl({ label, value, min, max, step = 1, unit = '', onChange }) {
  return (
    <div>
      <div className="flex items-center justify-between text-xs mb-1.5">
        <span className="text-zinc-600">{label}</span>
        <span className="tabular-nums font-semibold text-zinc-950">
          {unit === '$' ? fmtUsd(value) : `${value}${unit}`}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="clean-slider"
      />
    </div>
  )
}

export default function ChurnView({ filters, onResetFilters, onInspectCustomer }) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [simInput, setSimInput] = useState({
    recency: 45,
    frequency: 5,
    monetary: 520,
    purchase_interval_avg: 28,
    tenure_days: 210,
    category_count: 3,
  })
  const [simResult, setSimResult] = useState(null)

  useEffect(() => {
    let active = true
    setLoading(true)
    api
      .churn(filters)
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

  useEffect(() => {
    if (!data?.model) return
    const id = setTimeout(() => {
      api.simulate(simInput).then(setSimResult).catch(() => {})
    }, 60)
    return () => clearTimeout(id)
  }, [simInput, Boolean(data?.model)])

  if (loading && !data) {
    return (
      <div className="space-y-4">
        <div className="h-[110px] skeleton" />
        <div className="h-[260px] skeleton" />
      </div>
    )
  }

  const model = data?.model
  const win = model?.window
  const lift = model ? model.xgboost.roc_auc - model.baseline.roc_auc : 0
  const cmStr = (cm) =>
    cm?.length === 2 ? `TN ${cm[0][0]} · FP ${cm[0][1]} · FN ${cm[1][0]} · TP ${cm[1][1]}` : '—'

  return (
    <div className="view-enter space-y-5">
      <PageHeader
        eyebrow={model?.training_mode === 'temporal_forward' ? 'Leak-Free Temporal Model' : 'Churn Model'}
        title="90-Day Churn Forecast"
        description={
          model
            ? `XGBoost scores ${model.xgboost.roc_auc.toFixed(4)} held-out ROC-AUC vs. ${model.baseline.roc_auc.toFixed(4)} for Logistic Regression (${lift >= 0 ? '+' : ''}${lift.toFixed(4)} lift).`
            : data?.model_error || 'Model output unavailable.'
        }
      />

      {win && (
        <Card className="p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <div className="text-[10.5px] font-medium uppercase tracking-wider text-zinc-500">
              Observation window (features only)
            </div>
            <div className="text-sm font-semibold text-zinc-950 mt-0.5 tabular-nums">
              Orders ≤ {win.cutoff_date} · {fmtNum(win.eligible_customers)} repeat buyers (F ≥ {win.min_frequency})
            </div>
          </div>
          <ArrowRight className="w-4 h-4 text-zinc-400 hidden sm:block shrink-0" />
          <div className="sm:text-right">
            <div className="text-[10.5px] font-medium uppercase tracking-wider text-zinc-500">
              Outcome window (target label)
            </div>
            <div className="text-sm font-semibold text-zinc-950 mt-0.5 tabular-nums">
              Next {win.horizon_days} days through {win.snapshot_date}
            </div>
          </div>
        </Card>
      )}

      {model && (
        <Card className="overflow-hidden">
          <div className="px-4 py-3 border-b border-zinc-200 flex flex-col sm:flex-row sm:items-center justify-between gap-1">
            <h2 className="font-display text-sm font-semibold text-zinc-950">Held-out test comparison</h2>
            <span className="text-xs text-zinc-500 tabular-nums">
              80/20 stratified split (seed 42) · imbalance {model.imbalance.ratio_negative_to_positive.toFixed(2)}:1 · threshold{' '}
              <strong>{model.threshold.toFixed(3)}</strong> ({model.threshold_source?.replace(/_/g, ' ')})
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="bg-zinc-50 border-b border-zinc-200 text-zinc-500 uppercase tracking-wide text-[10.5px]">
                <tr>
                  <th className="px-4 py-2.5 font-medium">Model</th>
                  <th className="px-3 py-2.5 font-medium text-right">Test ROC-AUC</th>
                  <th className="px-3 py-2.5 font-medium text-right">5-Fold CV AUC</th>
                  <th className="px-3 py-2.5 font-medium text-right">Avg Precision</th>
                  <th className="px-3 py-2.5 font-medium text-right">Precision</th>
                  <th className="px-3 py-2.5 font-medium text-right">Recall</th>
                  <th className="px-4 py-2.5 font-medium">Confusion Matrix</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-100">
                {[
                  ['Logistic Regression (Baseline)', model.baseline],
                  ['XGBoost (Primary)', model.xgboost],
                ].map(([label, m]) => (
                  <tr key={label} className="hover:bg-zinc-50/70">
                    <td className="px-4 py-2.5 font-medium text-zinc-950">{label}</td>
                    <td className="px-3 py-2.5 text-right tabular-nums font-semibold text-zinc-950">{m.roc_auc.toFixed(4)}</td>
                    <td className="px-3 py-2.5 text-right tabular-nums text-zinc-600">
                      {m.cv_roc_auc ? `${m.cv_roc_auc.mean.toFixed(3)} ± ${m.cv_roc_auc.std.toFixed(3)}` : '—'}
                    </td>
                    <td className="px-3 py-2.5 text-right tabular-nums text-zinc-600">{m.average_precision.toFixed(4)}</td>
                    <td className="px-3 py-2.5 text-right tabular-nums text-zinc-700">{fmtPct(m.precision)}</td>
                    <td className="px-3 py-2.5 text-right tabular-nums text-zinc-700">{fmtPct(m.recall)}</td>
                    <td className="px-4 py-2.5 tabular-nums text-zinc-500">{cmStr(m.confusion_matrix)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {model.leakage_note && (
            <div className="px-4 py-2.5 bg-zinc-50 border-t border-zinc-200 text-xs text-zinc-600">
              {model.leakage_note}
            </div>
          )}
        </Card>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <Card className="lg:col-span-7 p-4">
          <h2 className="font-display text-sm font-semibold text-zinc-950">Interactive risk simulator</h2>
          <p className="text-xs text-zinc-500 mt-0.5 mb-4">
            Live inference against the trained XGBoost pipeline using dataset quintiles and all 11 behavioral features.
          </p>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-4">
            <SliderControl
              label="Recency (days since order)"
              value={simInput.recency}
              min={0}
              max={360}
              unit="d"
              onChange={(v) => setSimInput((s) => ({ ...s, recency: v }))}
            />
            <SliderControl
              label="Total spend"
              value={simInput.monetary}
              min={10}
              max={3500}
              step={10}
              unit="$"
              onChange={(v) => setSimInput((s) => ({ ...s, monetary: v }))}
            />
            <SliderControl
              label="Frequency (orders)"
              value={simInput.frequency}
              min={1}
              max={25}
              onChange={(v) => setSimInput((s) => ({ ...s, frequency: v }))}
            />
            <SliderControl
              label="Avg gap between orders"
              value={simInput.purchase_interval_avg}
              min={0}
              max={180}
              unit="d"
              onChange={(v) => setSimInput((s) => ({ ...s, purchase_interval_avg: v }))}
            />
            <SliderControl
              label="Tenure"
              value={simInput.tenure_days}
              min={1}
              max={540}
              unit="d"
              onChange={(v) => setSimInput((s) => ({ ...s, tenure_days: v }))}
            />
            <SliderControl
              label="Distinct categories"
              value={simInput.category_count}
              min={1}
              max={6}
              onChange={(v) => setSimInput((s) => ({ ...s, category_count: v }))}
            />
          </div>
        </Card>

        <Card className="lg:col-span-5 p-5 flex flex-col justify-between">
          {simResult ? (
            <>
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                    90d churn probability
                  </span>
                  <span className={`px-2 py-0.5 text-[10.5px] font-medium rounded border ${riskBadgeClass(simResult.risk_tier)}`}>
                    {simResult.risk_tier} risk
                  </span>
                </div>
                <div
                  className="font-display tabular-nums text-5xl font-semibold tracking-tight mt-2"
                  style={{ color: RISK_COLORS[simResult.risk_tier] }}
                >
                  {fmtPct(simResult.probability)}
                </div>
                <div className="h-1.5 bg-zinc-100 rounded-full overflow-hidden mt-3">
                  <div
                    className="h-full rounded-full transition-all duration-200"
                    style={{
                      width: `${Math.min(100, simResult.probability * 100)}%`,
                      backgroundColor: RISK_COLORS[simResult.risk_tier],
                    }}
                  />
                </div>
                <div className="mt-4 divide-y divide-zinc-100 text-xs">
                  <div className="flex justify-between py-2">
                    <span className="text-zinc-500">Segment</span>
                    <span className="font-medium text-zinc-950">{simResult.segment}</span>
                  </div>
                  <div className="flex justify-between py-2">
                    <span className="text-zinc-500">RFM Score</span>
                    <span className="tabular-nums font-medium text-zinc-950">{simResult.rfm_score}</span>
                  </div>
                  <div className="flex justify-between py-2">
                    <span className="text-zinc-500">AOV / Cadence</span>
                    <span className="tabular-nums font-medium text-zinc-950">
                      {fmtUsd(simResult.avg_order_value, 2)} · {simResult.order_rate_per_month}/mo
                    </span>
                  </div>
                </div>
              </div>
              <div className="mt-3 pt-3 border-t border-zinc-200 text-xs text-zinc-600">
                <strong className="text-zinc-900">Action:</strong> {simResult.playbook}
                {!simResult.model_eligible && (
                  <div className="text-[11px] text-amber-700 mt-1">
                    Note: single-order buyers (F=1) sit outside the repeat-buyer training cohort.
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="text-xs text-zinc-400">Scoring profile…</div>
          )}
        </Card>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Card className="p-4">
          <div className="mb-3">
            <h2 className="font-display text-sm font-semibold text-zinc-950">Feature attribution (native TreeSHAP)</h2>
            <p className="text-xs text-zinc-500 mt-0.5">
              Mean |SHAP| impact across {fmtNum(model?.shap_rows || 0)} customers.
            </p>
          </div>
          <div className="h-[270px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={model?.shap || []} layout="vertical" margin={{ left: 16, right: 16, top: 4, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#ECECEF" />
                <XAxis type="number" tick={{ fontSize: 11, fill: '#71717A' }} axisLine={false} tickLine={false} />
                <YAxis
                  type="category"
                  dataKey="feature"
                  width={136}
                  tick={{ fontSize: 10.5, fill: '#3F3F46' }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip content={<ChartTooltip valueFormatter={(v) => Number(v).toFixed(4)} />} />
                <Bar dataKey="importance" name="Mean |SHAP|" fill="#2563EB" radius={[0, 3, 3, 0]} barSize={14} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-4">
          <div className="mb-3">
            <h2 className="font-display text-sm font-semibold text-zinc-950">Revenue by risk tier</h2>
            <p className="text-xs text-zinc-500 mt-0.5">Canonical bands: Low &lt;33%, Medium 33–66%, High &gt;66%.</p>
          </div>
          <div className="h-[270px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data?.risk_tiers || []} margin={{ left: 8, right: 16, top: 8, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#ECECEF" />
                <XAxis dataKey="tier" tick={{ fontSize: 11.5, fill: '#3F3F46' }} axisLine={false} tickLine={false} />
                <YAxis
                  tickFormatter={(v) => `$${Math.round(v / 1000)}k`}
                  tick={{ fontSize: 11, fill: '#71717A' }}
                  axisLine={false}
                  tickLine={false}
                  width={48}
                />
                <Tooltip content={<ChartTooltip valueFormatter={(v) => fmtUsd(v, 2)} />} />
                <Bar dataKey="revenue" name="Revenue" radius={[4, 4, 0, 0]} barSize={56}>
                  {(data?.risk_tiers || []).map((t) => (
                    <Cell key={t.tier} fill={RISK_COLORS[t.tier] || '#09090B'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {data?.high_risk_queue?.length === 0 ? (
        <EmptyState
          title="No High-risk accounts in current view"
          body="Zero accounts exceed 66% churn probability under the active sidebar filters."
          onReset={onResetFilters}
        />
      ) : (
        <Card className="overflow-hidden">
          <div className="px-4 py-3 border-b border-zinc-200">
            <h2 className="font-display text-sm font-semibold text-zinc-950">Top 50 High-risk win-back queue</h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="bg-zinc-50 border-b border-zinc-200 text-zinc-500 uppercase tracking-wide text-[10.5px]">
                <tr>
                  <th className="px-4 py-2.5 font-medium">Customer ID</th>
                  <th className="px-3 py-2.5 font-medium">Segment</th>
                  <th className="px-3 py-2.5 font-medium text-right">Recency</th>
                  <th className="px-3 py-2.5 font-medium text-right">Orders</th>
                  <th className="px-3 py-2.5 font-medium text-right">Spend</th>
                  <th className="px-3 py-2.5 font-medium text-right">Churn Prob</th>
                  <th className="px-4 py-2.5 font-medium">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-100">
                {data.high_risk_queue.map((r) => (
                  <tr
                    key={r.customer_id}
                    onClick={() => onInspectCustomer?.(r.customer_id)}
                    className="hover:bg-blue-50/50 transition-colors cursor-pointer group"
                    title="Click to inspect customer profile & SHAP drivers"
                  >
                    <td className="px-4 py-2 tabular-nums font-medium text-blue-700 group-hover:underline">
                      #{r.customer_id}
                    </td>
                    <td className="px-3 py-2 text-zinc-700 whitespace-nowrap">{r.segment}</td>
                    <td className="px-3 py-2 text-right tabular-nums text-zinc-600">{r.recency}d</td>
                    <td className="px-3 py-2 text-right tabular-nums text-zinc-600">{r.frequency}</td>
                    <td className="px-3 py-2 text-right tabular-nums font-medium text-zinc-950">{fmtUsd(r.monetary, 2)}</td>
                    <td className="px-3 py-2 text-right tabular-nums text-red-700 font-medium">{fmtPct(r.churn_probability)}</td>
                    <td className="px-4 py-2 text-zinc-500">{r.playbook}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  )
}
