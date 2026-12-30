export const SEGMENT_ORDER = [
  'Champions',
  'Loyal Customers',
  'Promising / New',
  'Needs Attention',
  "Can't Lose Them",
  'At Risk',
  'Hibernating / Lost',
]

export const SEGMENT_COLORS = {
  Champions: '#059669',
  'Loyal Customers': '#0D9488',
  'Promising / New': '#2563EB',
  'Needs Attention': '#D97706',
  "Can't Lose Them": '#EA580C',
  'At Risk': '#DC2626',
  'Hibernating / Lost': '#71717A',
}

export const RISK_COLORS = {
  Low: '#059669',
  Medium: '#D97706',
  High: '#DC2626',
}

export function fmtUsd(v, digits = 0) {
  return new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(v ?? 0)
}

export function fmtNum(v) {
  return new Intl.NumberFormat('en-US').format(v ?? 0)
}

export function fmtPct(v, digits = 1) {
  return `${((v ?? 0) * 100).toFixed(digits)}%`
}

export function riskBadgeClass(tier) {
  if (tier === 'High') return 'bg-red-50 text-red-700 border-red-200'
  if (tier === 'Medium') return 'bg-amber-50 text-amber-800 border-amber-200'
  return 'bg-emerald-50 text-emerald-700 border-emerald-200'
}
