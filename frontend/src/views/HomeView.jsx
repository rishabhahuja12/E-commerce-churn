import { ArrowRight, BarChart3, Database, UploadCloud } from 'lucide-react'
import { fmtNum, fmtPct, fmtUsd } from '../lib/format'

export default function HomeView({ meta, summary, onEnterDashboard, onOpenUpload, onSwitchPostgres }) {
  const kpis = summary?.kpis
  const dbReady = Boolean(meta?.db_configured)

  return (
    <div className="min-h-screen bg-[#FAFAFA] flex flex-col">
      {/* Minimal top header */}
      <header className="w-full border-b border-zinc-200 bg-white">
        <div className="max-w-[1160px] mx-auto px-5 sm:px-8 h-14 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <div className="w-6 h-6 rounded-md bg-zinc-950 text-white flex items-center justify-center">
              <BarChart3 className="w-3.5 h-3.5" />
            </div>
            <span className="font-display text-base font-semibold tracking-tight text-zinc-950">
              RetentionOS
            </span>
            <span className="text-[11px] text-zinc-400 pl-2 border-l border-zinc-200 hidden sm:inline">
              V1.1
            </span>
          </div>

          <div className="flex items-center gap-3">
            <span className="text-xs text-zinc-500 hidden sm:inline">
              {meta?.source_label || 'Synthetic seed 42'}
            </span>
            <button
              onClick={onEnterDashboard}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md bg-zinc-950 text-white hover:bg-zinc-800 transition-colors cursor-pointer"
            >
              Open dashboard
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </header>

      {/* Main content */}
      <main className="flex-1 max-w-[1160px] w-full mx-auto px-5 sm:px-8 py-14 sm:py-20 view-enter">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-12 items-center">
          {/* Left hero */}
          <div className="lg:col-span-7">
            <div className="text-[11px] font-medium uppercase tracking-wider text-zinc-500 mb-3">
              E-Commerce Retention &amp; Churn Analytics
            </div>
            <h1 className="font-display text-4xl sm:text-5xl font-semibold tracking-tight text-zinc-950 leading-[1.08]">
              Understand customer retention and spot churn early.
            </h1>
            <p className="text-base text-zinc-600 mt-4 max-w-xl leading-relaxed">
              Canonical RFM segmentation, monthly cohort retention curves, statistical validation,
              and a leak-free 90-day forward churn model powered by XGBoost and native TreeSHAP.
            </p>

            <div className="mt-7 flex flex-wrap items-center gap-2.5">
              <button
                onClick={onEnterDashboard}
                className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium rounded-md bg-zinc-950 text-white hover:bg-zinc-800 transition-colors cursor-pointer"
              >
                Explore demo
                <ArrowRight className="w-4 h-4" />
              </button>
              <button
                onClick={onOpenUpload}
                className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium rounded-md border border-zinc-300 bg-white text-zinc-900 hover:bg-zinc-50 transition-colors cursor-pointer"
              >
                <UploadCloud className="w-4 h-4 text-zinc-600" />
                Upload CSV / Excel
              </button>
              {dbReady && (
                <button
                  onClick={onSwitchPostgres}
                  className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium rounded-md border border-zinc-300 bg-white text-zinc-900 hover:bg-zinc-50 transition-colors cursor-pointer"
                >
                  <Database className="w-4 h-4 text-emerald-700" />
                  Connect PostgreSQL
                </button>
              )}
            </div>
          </div>

          {/* Right live snapshot panel */}
          <div className="lg:col-span-5">
            <div className="bg-white border border-zinc-200 rounded-lg p-5">
              <div className="flex items-center justify-between pb-3 border-b border-zinc-200">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                  Live Portfolio Snapshot
                </span>
                <span className="text-[11px] text-zinc-400 tabular-nums">
                  {meta?.snapshot_date || '2026-06-18'}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-4 py-4 border-b border-zinc-100">
                <div>
                  <div className="text-[11px] text-zinc-500">Gross Revenue</div>
                  <div className="font-display tabular-nums text-xl font-semibold text-zinc-950 mt-0.5">
                    {kpis ? fmtUsd(kpis.revenue) : '—'}
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-zinc-500">Active Accounts</div>
                  <div className="font-display tabular-nums text-xl font-semibold text-zinc-950 mt-0.5">
                    {kpis ? fmtNum(kpis.customers) : '—'}
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-zinc-500">90d Inactivity Rate</div>
                  <div className="font-display tabular-nums text-xl font-semibold text-red-700 mt-0.5">
                    {kpis ? fmtPct(kpis.churn_rate) : '—'}
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-zinc-500">Revenue at Risk</div>
                  <div className="font-display tabular-nums text-xl font-semibold text-amber-700 mt-0.5">
                    {kpis ? fmtUsd(kpis.revenue_at_risk) : '—'}
                  </div>
                </div>
              </div>

              <div className="pt-3 space-y-2 text-xs">
                <div className="flex justify-between">
                  <span className="text-zinc-500">Predictive target</span>
                  <span className="font-medium text-zinc-900">90-day forward churn</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-zinc-500">Model benchmark</span>
                  <span className="font-medium text-zinc-900">LogReg vs. XGBoost</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-zinc-500">Explainability</span>
                  <span className="font-medium text-zinc-900">Native TreeSHAP (11 features)</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-zinc-500">Privacy</span>
                  <span className="font-medium text-zinc-900">Zero PII in ML or UI</span>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* 3-step workflow strip */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mt-14 pt-10 border-t border-zinc-200">
          {[
            {
              num: '01',
              title: 'Connect your ledger',
              body: 'Start instantly with the seed-42 synthetic dataset, upload a CSV/Excel export, or connect PostgreSQL via DATABASE_URL.',
            },
            {
              num: '02',
              title: 'Segment & forecast',
              body: 'Automatically computes 7 canonical RFM segments, monthly cohort decay, and a leak-free temporal 90-day churn model.',
            },
            {
              num: '03',
              title: 'Act & export cleanly',
              body: 'Filter across every chart, test customer profiles in the live simulator, and export PII-free Excel, CSV, and JSON reports.',
            },
          ].map((step) => (
            <div key={step.num} className="bg-white border border-zinc-200 rounded-lg p-5">
              <div className="text-[11px] font-semibold text-zinc-400 tabular-nums mb-1.5">
                {step.num}
              </div>
              <div className="font-display text-sm font-semibold text-zinc-950 mb-1">
                {step.title}
              </div>
              <p className="text-xs text-zinc-600 leading-relaxed">{step.body}</p>
            </div>
          ))}
        </div>
      </main>

      <footer className="border-t border-zinc-200 bg-white">
        <div className="max-w-[1160px] mx-auto px-5 sm:px-8 h-12 flex items-center justify-between text-xs text-zinc-400">
          <span>Retention BI V1.1 · FastAPI + React + XGBoost</span>
          <span>Synthetic data is for demonstration only</span>
        </div>
      </footer>
    </div>
  )
}
