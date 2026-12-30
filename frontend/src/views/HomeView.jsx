import {
  Area,
  AreaChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
} from 'recharts'
import { ArrowRight, BarChart3, ChevronRight, Database, ShieldCheck, UploadCloud } from 'lucide-react'
import { fmtNum, fmtPct, fmtUsd, riskBadgeClass } from '../lib/format'

export default function HomeView({
  meta,
  summary,
  highRiskPreview,
  onEnterDashboard,
  onOpenUpload,
  onSwitchPostgres,
  onInspectCustomer,
}) {
  const kpis = summary?.kpis
  const monthly = summary?.monthly || []
  const dbReady = Boolean(meta?.db_configured)

  return (
    <div className="min-h-screen bg-[#F6F8FB] flex flex-col">
      {/* Crisp sticky header */}
      <header className="sticky top-0 z-20 w-full border-b border-slate-200 bg-white/95 backdrop-blur">
        <div className="max-w-[1200px] mx-auto px-5 sm:px-8 h-14 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div className="w-7 h-7 rounded-md bg-blue-600 text-white flex items-center justify-center shadow-sm">
              <BarChart3 className="w-4 h-4" />
            </div>
            <span className="font-display text-base font-semibold tracking-tight text-slate-900">
              RetentionOS
            </span>
            <span className="hidden sm:inline-flex items-center gap-1 text-[11px] font-medium text-emerald-700 bg-emerald-50 border border-emerald-200 px-2 py-0.5 rounded-full">
              <ShieldCheck className="w-3 h-3" /> Zero PII
            </span>
          </div>

          <div className="flex items-center gap-3">
            <span className="text-xs text-slate-500 hidden md:inline">
              {meta?.source_label || 'Synthetic seed 42'}
            </span>
            <button
              onClick={onEnterDashboard}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium rounded-md bg-blue-600 text-white hover:bg-blue-700 transition-colors cursor-pointer"
            >
              Open workspace
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-[1200px] w-full mx-auto px-5 sm:px-8 py-12 sm:py-16 view-enter">
        {/* Hero */}
        <div className="max-w-3xl">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-blue-700 mb-3">
            Retention BI V1.1 · Customer Revenue &amp; Churn Platform
          </div>
          <h1 className="font-display text-4xl sm:text-5xl font-semibold tracking-tight text-slate-900 leading-[1.08]">
            Know which customers are leaving, why, and how much revenue is at stake.
          </h1>
          <p className="text-base text-slate-600 mt-4 max-w-2xl leading-relaxed">
            End-to-end RFM segmentation, monthly cohort retention, statistical validation, and a
            leak-free 90-day forward churn model with per-customer TreeSHAP explanations.
          </p>

          <div className="mt-7 flex flex-wrap items-center gap-2.5">
            <button
              onClick={onEnterDashboard}
              className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium rounded-md bg-blue-600 text-white hover:bg-blue-700 shadow-sm transition-colors cursor-pointer"
            >
              Explore live dashboard
              <ArrowRight className="w-4 h-4" />
            </button>
            <button
              onClick={onOpenUpload}
              className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium rounded-md border border-slate-300 bg-white text-slate-800 hover:bg-slate-50 transition-colors cursor-pointer"
            >
              <UploadCloud className="w-4 h-4 text-slate-500" />
              Upload CSV / Excel
            </button>
            {dbReady && (
              <button
                onClick={onSwitchPostgres}
                className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium rounded-md border border-slate-300 bg-white text-slate-800 hover:bg-slate-50 transition-colors cursor-pointer"
              >
                <Database className="w-4 h-4 text-emerald-600" />
                Connect PostgreSQL
              </button>
            )}
          </div>
        </div>

        {/* Live embedded product preview frame */}
        <div className="mt-10 bg-white border border-slate-200 rounded-xl shadow-[0_12px_36px_rgba(15,23,42,0.06)] overflow-hidden">
          <div className="px-4 py-2.5 bg-slate-50 border-b border-slate-200 flex items-center justify-between text-[11px] text-slate-500">
            <div className="flex items-center gap-2">
              <span className="flex gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-slate-300" />
                <span className="w-2.5 h-2.5 rounded-full bg-slate-300" />
                <span className="w-2.5 h-2.5 rounded-full bg-slate-300" />
              </span>
              <span className="pl-2 font-medium text-slate-600">
                Live Preview · {meta?.source_label || 'Demo'}
              </span>
            </div>
            <span className="tabular-nums">Snapshot {meta?.snapshot_date || '2026-06-18'}</span>
          </div>

          <div className="p-5 sm:p-6 space-y-5">
            {/* Live KPI strip */}
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
              {[
                ['Gross Revenue', kpis ? fmtUsd(kpis.revenue) : '—', 'text-slate-900', `${fmtNum(summary?.filtered_orders || 0)} orders`],
                ['Active Accounts', kpis ? fmtNum(kpis.customers) : '—', 'text-slate-900', '7 canonical segments'],
                ['90d Inactivity Rate', kpis ? fmtPct(kpis.churn_rate) : '—', 'text-red-700', 'repeat buyers (F ≥ 2)'],
                ['Revenue at Risk', kpis ? fmtUsd(kpis.revenue_at_risk) : '—', 'text-amber-700', `${fmtNum(summary?.at_risk_count || 0)} flagged accounts`],
              ].map(([label, val, color, sub]) => (
                <div key={label} className="p-3.5 rounded-lg border border-slate-200 bg-slate-50/40">
                  <div className="text-[10.5px] font-medium uppercase tracking-wider text-slate-500">{label}</div>
                  <div className={`font-display tabular-nums text-xl font-semibold mt-1 ${color}`}>{val}</div>
                  <div className="text-[11px] text-slate-500 mt-0.5">{sub}</div>
                </div>
              ))}
            </div>

            {/* Chart + clickable preview rows */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
              <div className="lg:col-span-7 p-4 rounded-lg border border-slate-200">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-semibold text-slate-900">Monthly Revenue Trajectory</span>
                  <span className="text-[11px] text-slate-400">Live from API</span>
                </div>
                <div className="h-[190px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={monthly} margin={{ top: 6, right: 8, left: 8, bottom: 0 }}>
                      <defs>
                        <linearGradient id="homeBlueFill" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="0%" stopColor="#2563EB" stopOpacity={0.18} />
                          <stop offset="100%" stopColor="#2563EB" stopOpacity={0.0} />
                        </linearGradient>
                      </defs>
                      <XAxis
                        dataKey="month"
                        tick={{ fontSize: 10, fill: '#64748B' }}
                        axisLine={false}
                        tickLine={false}
                        minTickGap={24}
                      />
                      <Tooltip
                        formatter={(v) => [fmtUsd(v, 2), 'Revenue']}
                        contentStyle={{
                          borderRadius: '8px',
                          border: '1px solid #E2E8F0',
                          fontSize: '12px',
                        }}
                      />
                      <Area
                        type="monotone"
                        dataKey="revenue"
                        stroke="#2563EB"
                        strokeWidth={2}
                        fill="url(#homeBlueFill)"
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="lg:col-span-5 rounded-lg border border-slate-200 overflow-hidden flex flex-col">
                <div className="px-4 py-2.5 bg-slate-50 border-b border-slate-200 flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-900">Top At-Risk Accounts</span>
                  <button
                    onClick={onEnterDashboard}
                    className="text-[11px] font-medium text-blue-600 hover:text-blue-800 cursor-pointer"
                  >
                    View all →
                  </button>
                </div>
                <div className="divide-y divide-slate-100 flex-1">
                  {(highRiskPreview || []).slice(0, 4).map((r) => (
                    <button
                      key={r.customer_id}
                      onClick={() => onInspectCustomer(r.customer_id)}
                      className="w-full px-4 py-2.5 flex items-center justify-between hover:bg-blue-50/40 transition-colors text-left cursor-pointer group"
                    >
                      <div>
                        <div className="text-xs font-semibold text-slate-900 tabular-nums">
                          Account #{r.customer_id}{' '}
                          <span className={`ml-1 px-1.5 py-0.5 text-[9.5px] rounded border ${riskBadgeClass('High')}`}>
                            {fmtPct(r.churn_probability, 0)}
                          </span>
                        </div>
                        <div className="text-[11px] text-slate-500 mt-0.5">
                          {r.segment} · {r.recency}d ago
                        </div>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="tabular-nums text-xs font-semibold text-slate-900">
                          {fmtUsd(r.monetary, 0)}
                        </span>
                        <ChevronRight className="w-3.5 h-3.5 text-slate-300 group-hover:text-blue-600 transition-colors" />
                      </div>
                    </button>
                  ))}
                  {(!highRiskPreview || highRiskPreview.length === 0) && (
                    <div className="px-4 py-6 text-xs text-slate-400 text-center">
                      Loading priority accounts…
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* 3 capability pillars */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mt-10">
          {[
            {
              num: '01',
              title: 'Reconciled RFM & Cohorts',
              body: 'SQL ↔ Pandas triangulated to zero mismatches across all 7 canonical segments and 178 monthly cohort cells.',
            },
            {
              num: '02',
              title: 'Leak-Free Churn Model',
              body: 'Strict observation → future 90-day outcome split. XGBoost lifts ROC-AUC to 0.9621 over the 0.8641 Logistic Regression baseline.',
            },
            {
              num: '03',
              title: 'Per-Customer TreeSHAP',
              body: 'Click any account row anywhere in the workspace (or press Ctrl+K) to inspect exact local risk drivers and order history.',
            },
          ].map((step) => (
            <div key={step.num} className="bg-white border border-slate-200 rounded-lg p-5">
              <div className="text-[11px] font-semibold text-blue-600 tabular-nums mb-1">{step.num}</div>
              <div className="font-display text-sm font-semibold text-slate-900 mb-1">{step.title}</div>
              <p className="text-xs text-slate-600 leading-relaxed">{step.body}</p>
            </div>
          ))}
        </div>
      </main>

      <footer className="border-t border-slate-200 bg-white">
        <div className="max-w-[1200px] mx-auto px-5 sm:px-8 h-12 flex items-center justify-between text-xs text-slate-400">
          <span>Retention BI V1.1 · FastAPI + React + XGBoost</span>
          <span>Synthetic data is for demonstration only</span>
        </div>
      </footer>
    </div>
  )
}
