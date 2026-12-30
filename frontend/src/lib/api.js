function buildQuery(params = {}) {
  const sp = new URLSearchParams()
  Object.entries(params).forEach(([k, v]) => {
    if (v === undefined || v === null || v === '') return
    if (Array.isArray(v)) {
      if (v.length) sp.set(k, v.join(','))
    } else {
      sp.set(k, String(v))
    }
  })
  const qs = sp.toString()
  return qs ? `?${qs}` : ''
}

async function request(path, options = {}) {
  const res = await fetch(path, options)
  if (!res.ok) {
    let message = `Request failed (${res.status})`
    try {
      const body = await res.json()
      if (body.detail) message = body.detail
    } catch {
      // ignore non-json error body
    }
    throw new Error(message)
  }
  return res.json()
}

export const api = {
  meta: () => request('/api/meta'),
  summary: (filters) => request(`/api/summary${buildQuery(filters)}`),
  customers: (params) => request(`/api/customers${buildQuery(params)}`),
  customerDetail: (customerId) => request(`/api/customers/${customerId}`),
  churn: (filters) => request(`/api/churn${buildQuery(filters)}`),
  cohorts: (filters) => request(`/api/cohorts${buildQuery(filters)}`),
  simulate: (payload) =>
    request('/api/simulate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  switchSource: (mode, snapshot_date) =>
    request('/api/source', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode, snapshot_date }),
    }),
  uploadLedger: (file, snapshotDate) => {
    const fd = new FormData()
    fd.append('file', file)
    return request(`/api/upload${buildQuery({ snapshot_date: snapshotDate })}`, {
      method: 'POST',
      body: fd,
    })
  },
  exportUrl: (kind, filters) => `/api/export/${kind}${buildQuery(filters)}`,
}
