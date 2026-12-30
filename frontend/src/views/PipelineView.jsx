import { useRef, useState } from 'react'
import { CheckCircle2, Database, Download, FileSpreadsheet, UploadCloud } from 'lucide-react'
import { api } from '../lib/api'
import { fmtNum } from '../lib/format'
import { Card, KpiCard, PageHeader } from '../components/ui'

export default function PipelineView({ meta, onReload }) {
  const fileRef = useRef(null)
  const [snapshot, setSnapshot] = useState(meta?.snapshot_date || '2026-06-18')
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState(null)

  const cleaning = meta?.cleaning || {}

  const handleUpload = async (file) => {
    if (!file) return
    setBusy(true)
    setNotice(null)
    try {
      const updated = await api.uploadLedger(file, snapshot)
      setNotice({ type: 'ok', text: `Loaded ${updated.source_label} successfully.` })
      onReload(updated)
    } catch (err) {
      setNotice({ type: 'error', text: err.message })
    } finally {
      setBusy(false)
      if (fileRef.current) fileRef.current.value = ''
    }
  }

  const handleSwitch = async (mode) => {
    setBusy(true)
    setNotice(null)
    try {
      const updated = await api.switchSource(mode, snapshot)
      setNotice({ type: 'ok', text: `Switched source to ${updated.source_label}.` })
      onReload(updated)
    } catch (err) {
      setNotice({ type: 'error', text: err.message })
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="view-enter space-y-5">
      <PageHeader
        eyebrow="Data Governance & Exports"
        title="Pipeline & Data Source"
        description={`Active origin: ${cleaning.origin || meta?.mode || 'demo'} · Snapshot ${meta?.snapshot_date || ''}`}
      />

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
        <KpiCard label="Rows Ingested" value={fmtNum(cleaning.rows_before || 0)} sub="raw records" />
        <KpiCard label="Duplicates Removed" value={fmtNum(cleaning.duplicate_ids_removed || 0)} sub="matched transaction_id" />
        <KpiCard label="Invalid Amounts" value={fmtNum(cleaning.invalid_amounts_removed || 0)} sub="≤ $0 or null" />
        <KpiCard label="Clean Fact Rows" value={fmtNum(cleaning.rows_after || 0)} sub="validated in memory" tone="positive" />
      </div>

      {notice && (
        <div
          className={`px-3.5 py-2.5 rounded-lg text-xs border ${
            notice.type === 'ok'
              ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
              : 'bg-red-50 border-red-200 text-red-800'
          }`}
        >
          {notice.text}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Card className="p-5 space-y-4">
          <div className="flex items-center gap-2">
            <UploadCloud className="w-4 h-4 text-zinc-700" />
            <h2 className="font-display text-sm font-semibold text-zinc-950">Upload CSV / Excel ledger</h2>
          </div>
          <p className="text-xs text-zinc-500 leading-relaxed">
            Max {meta?.max_upload_mb || 25} MB / {fmtNum(meta?.max_upload_rows || 250000)} rows. Required columns:
          </p>
          <code className="block text-[11px] bg-zinc-50 border border-zinc-200 rounded-md px-3 py-2 text-zinc-700 overflow-x-auto">
            {(meta?.required_columns || []).join(', ')}
          </code>
          <div className="flex flex-col sm:flex-row sm:items-center gap-2">
            <input
              type="date"
              value={snapshot}
              onChange={(e) => setSnapshot(e.target.value)}
              className="px-3 py-1.5 text-xs rounded-md border border-zinc-200 bg-white text-zinc-900"
            />
            <input
              ref={fileRef}
              type="file"
              accept=".csv,.xlsx,.xls"
              onChange={(e) => handleUpload(e.target.files?.[0])}
              className="hidden"
            />
            <button
              disabled={busy}
              onClick={() => fileRef.current?.click()}
              className="inline-flex items-center justify-center gap-1.5 px-3.5 py-1.5 text-xs font-medium rounded-md bg-zinc-950 text-white hover:bg-zinc-800 disabled:opacity-50 transition-colors cursor-pointer"
            >
              <UploadCloud className="w-3.5 h-3.5" />
              {busy ? 'Processing…' : 'Select file & run'}
            </button>
          </div>
        </Card>

        <Card className="p-5 space-y-4">
          <div className="flex items-center gap-2">
            <Database className="w-4 h-4 text-zinc-700" />
            <h2 className="font-display text-sm font-semibold text-zinc-950">Switch active source</h2>
          </div>
          <p className="text-xs text-zinc-500 leading-relaxed">
            PostgreSQL queries run with parameterized SQL, 5s connect timeout, and 15s statement timeout.
            No PII is ever used in ML training or surfaced in the UI.
          </p>
          <div className="flex flex-wrap gap-2">
            <button
              disabled={busy}
              onClick={() => handleSwitch('demo')}
              className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium rounded-md border transition-colors cursor-pointer ${
                meta?.mode === 'demo'
                  ? 'bg-zinc-950 text-white border-zinc-950'
                  : 'bg-white text-zinc-800 border-zinc-200 hover:bg-zinc-50'
              }`}
            >
              {meta?.mode === 'demo' && <CheckCircle2 className="w-3.5 h-3.5" />}
              Synthetic Demo (seed 42)
            </button>
            <button
              disabled={busy || !meta?.db_configured}
              onClick={() => handleSwitch('postgres')}
              title={meta?.db_configured ? 'Load live PostgreSQL tables' : 'Set DATABASE_URL to enable PostgreSQL'}
              className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium rounded-md border transition-colors disabled:opacity-45 disabled:cursor-not-allowed cursor-pointer ${
                meta?.mode === 'postgres'
                  ? 'bg-zinc-950 text-white border-zinc-950'
                  : 'bg-white text-zinc-800 border-zinc-200 hover:bg-zinc-50'
              }`}
            >
              <Database className="w-3.5 h-3.5" />
              {meta?.db_configured ? 'PostgreSQL Live' : 'PostgreSQL (not configured)'}
            </button>
          </div>
        </Card>
      </div>

      <Card className="p-5">
        <div className="flex items-center gap-2 mb-3">
          <FileSpreadsheet className="w-4 h-4 text-zinc-700" />
          <h2 className="font-display text-sm font-semibold text-zinc-950">Export validated artifacts</h2>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {[
            ['segments.xlsx', 'Customer Segments (.xlsx)', 'Canonical 6-column contract'],
            ['segments.csv', 'Customer Segments (.csv)', 'Full RFM + risk tier table'],
            ['eda.json', 'EDA & Statistics (.json)', 'Tests, Tukey HSD, Wilson CI'],
            ['model.json', 'Model Report (.json)', 'LogReg vs XGBoost + SHAP'],
          ].map(([endpoint, title, sub]) => (
            <a
              key={endpoint}
              href={api.exportUrl(endpoint)}
              className="flex flex-col justify-between p-3.5 rounded-lg border border-zinc-200 hover:border-zinc-400 hover:bg-zinc-50/70 transition-colors"
            >
              <div>
                <div className="text-xs font-semibold text-zinc-950">{title}</div>
                <div className="text-[11px] text-zinc-500 mt-0.5">{sub}</div>
              </div>
              <div className="inline-flex items-center gap-1 text-[11px] font-medium text-zinc-800 mt-3">
                <Download className="w-3 h-3" /> Download
              </div>
            </a>
          ))}
        </div>
      </Card>
    </div>
  )
}
