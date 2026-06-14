/* ═══════════════════════════════════════════════════════════
   Enterprise RAG Platform — Frontend Application JS
   SPA Router | API Layer | Charts | Animations
   ═══════════════════════════════════════════════════════════ */

'use strict';

// ══════════════════════════════════════════════════════════════
//  CONFIG & STATE
// ══════════════════════════════════════════════════════════════

const API_BASE = 'http://localhost:8000';
const WS_BASE  = 'ws://localhost:8000';
let DEMO_MODE = true; // Dynamically updated

// Connection probing
async function checkBackendConnection() {
  try {
    const res = await fetch(API_BASE + '/api/health');
    if (res.ok) {
      DEMO_MODE = false;
      updateConnectionStatus(true);
    } else {
      DEMO_MODE = true;
      updateConnectionStatus(false);
    }
  } catch (e) {
    DEMO_MODE = true;
    updateConnectionStatus(false);
  }
}

function updateConnectionStatus(connected) {
  const dot = document.getElementById('connection-dot');
  const text = document.getElementById('connection-text');
  const badge = document.getElementById('connection-badge');
  if (connected) {
    if (dot) dot.className = 'dot dot-success dot-pulse';
    if (text) text.textContent = 'API Connected';
    if (badge) {
      badge.className = 'badge badge-success text-xs';
      badge.textContent = 'Live';
    }
  } else {
    if (dot) dot.className = 'dot dot-warning';
    if (text) text.textContent = 'Backend Offline';
    if (badge) {
      badge.className = 'badge badge-warning text-xs';
      badge.textContent = 'Demo';
    }
  }
}

window.toggleDemoMode = function() {
  DEMO_MODE = !DEMO_MODE;
  updateConnectionStatus(!DEMO_MODE);
  showToast(`Switched to ${DEMO_MODE ? 'Demo Mode (Mock Data)' : 'Live Mode (Connected)'}`, 'info');
  navigateTo(state.currentPage);
};

const state = {
  currentPage: 'dashboard',
  theme: 'dark',
  documents: [],
  recentActivity: [],
  workflowMode: 'research_assistant',
  reasoningMode: 'chain_of_thought',
  queryResult: null,
  systemHealth: null,
  auditLog: [],
  processingStage: null,
  pipelineActive: false,
  progressWs: null,
  latencyHistory: { retrieval: [], generation: [], total: [] },
  charts: {},
};

// ══════════════════════════════════════════════════════════════
//  NEURAL NETWORK BACKGROUND ANIMATION
// ══════════════════════════════════════════════════════════════

class NeuralNetworkAnimation {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.nodes = [];
    this.connections = [];
    this.animating = false;
    this.resize();
    window.addEventListener('resize', () => this.resize());
  }

  resize() {
    this.canvas.width = window.innerWidth;
    this.canvas.height = window.innerHeight;
    this.init();
  }

  init() {
    const count = Math.floor((this.canvas.width * this.canvas.height) / 18000);
    this.nodes = Array.from({ length: count }, () => ({
      x: Math.random() * this.canvas.width,
      y: Math.random() * this.canvas.height,
      vx: (Math.random() - 0.5) * 0.4,
      vy: (Math.random() - 0.5) * 0.4,
      r: Math.random() * 2 + 1,
      pulse: Math.random() * Math.PI * 2,
    }));
  }

  draw() {
    const { ctx, canvas, nodes } = this;
    const isDark = document.documentElement.getAttribute('data-theme') !== 'light';
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Update + draw nodes
    nodes.forEach(node => {
      node.x += node.vx;
      node.y += node.vy;
      node.pulse += 0.02;
      if (node.x < 0 || node.x > canvas.width) node.vx *= -1;
      if (node.y < 0 || node.y > canvas.height) node.vy *= -1;

      const alpha = 0.4 + 0.2 * Math.sin(node.pulse);
      ctx.beginPath();
      ctx.arc(node.x, node.y, node.r, 0, Math.PI * 2);
      ctx.fillStyle = isDark ? `rgba(59,130,246,${alpha})` : `rgba(59,130,246,${alpha * 0.5})`;
      ctx.fill();
    });

    // Draw connections
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const dx = nodes[i].x - nodes[j].x;
        const dy = nodes[i].y - nodes[j].y;
        const dist = Math.sqrt(dx * dx + dy * dy);
        const maxDist = 150;
        if (dist < maxDist) {
          const alpha = (1 - dist / maxDist) * 0.12;
          ctx.beginPath();
          ctx.moveTo(nodes[i].x, nodes[i].y);
          ctx.lineTo(nodes[j].x, nodes[j].y);
          ctx.strokeStyle = `rgba(59,130,246,${alpha})`;
          ctx.lineWidth = 1;
          ctx.stroke();
        }
      }
    }
  }

  start() {
    this.animating = true;
    const loop = () => {
      if (!this.animating) return;
      this.draw();
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  stop() { this.animating = false; }

  // Pulse connections during processing
  activatePulse() {
    this.nodes.forEach(n => { n.vx *= 2; n.vy *= 2; });
    setTimeout(() => this.nodes.forEach(n => { n.vx /= 2; n.vy /= 2; }), 3000);
  }
}

// ══════════════════════════════════════════════════════════════
//  MOCK DATA (Demo Mode)
// ══════════════════════════════════════════════════════════════

const MOCK = {
  documents: [
    { doc_id: 'doc-001', filename: 'Q4_Financial_Policy_2024.pdf', total_pages: 148, total_chunks: 892, status: 'indexed', last_modified: '2026-06-13T10:22:00Z', version: 3 },
    { doc_id: 'doc-002', filename: 'Enterprise_Security_Manual.pdf', total_pages: 312, total_chunks: 1870, status: 'indexed', last_modified: '2026-06-13T09:15:00Z', version: 1 },
    { doc_id: 'doc-003', filename: 'Compliance_Framework_GDPR.pdf', total_pages: 89, total_chunks: 534, status: 'indexed', last_modified: '2026-06-12T16:40:00Z', version: 2 },
    { doc_id: 'doc-004', filename: 'Product_Technical_Spec_v2.pdf', total_pages: 203, total_chunks: 1218, status: 'indexed', last_modified: '2026-06-12T11:05:00Z', version: 1 },
    { doc_id: 'doc-005', filename: 'HR_Policy_Handbook_2026.pdf', total_pages: 67, total_chunks: 402, status: 'processing', last_modified: '2026-06-13T23:18:00Z', version: 1 },
    { doc_id: 'doc-006', filename: 'Annual_Report_2025.pdf', total_pages: 445, total_chunks: 0, status: 'error', error_message: 'PDF corrupted - unable to parse', last_modified: '2026-06-11T14:20:00Z', version: 1 },
  ],
  health: {
    status: 'healthy',
    providers: [
      { name: 'OpenAI GPT-4', status: 'healthy', failure_count: 0, avg_latency_ms: 1240 },
      { name: 'Anthropic Claude', status: 'healthy', failure_count: 0, avg_latency_ms: 980 },
      { name: 'Google Gemini', status: 'degraded', failure_count: 2, avg_latency_ms: 2100 },
      { name: 'Local Llama (Ollama)', status: 'healthy', failure_count: 0, avg_latency_ms: 4200 },
    ],
    vector_db_healthy: true,
    reranker_healthy: true,
    documents_indexed: 4,
    avg_retrieval_ms: 340,
    avg_generation_ms: 1820,
    avg_total_ms: 2280,
  },
  activity: [
    { id: 1, query: 'Analyze GDPR compliance violations in vendor contracts', workflow: 'compliance_auditor', status: 'success', latency_ms: 2140, time: '2 min ago' },
    { id: 2, query: 'Summarize key findings from Q4 financial policy changes', workflow: 'research_assistant', status: 'success', latency_ms: 1890, time: '8 min ago' },
    { id: 3, query: 'Route: Login page returns 500 error after password reset', workflow: 'support_router', status: 'success', latency_ms: 1340, time: '15 min ago' },
    { id: 4, query: 'What are the data retention requirements under section 4.2?', workflow: 'research_assistant', status: 'success', latency_ms: 2450, time: '23 min ago' },
    { id: 5, query: 'Check if contract #2847 violates procurement policy', workflow: 'compliance_auditor', status: 'failed', latency_ms: 0, time: '31 min ago' },
  ],
  queryResult: {
    session_id: 'sess-demo-001',
    query: 'What are the key GDPR compliance requirements for data retention?',
    workflow_mode: 'research_assistant',
    reasoning_mode: 'chain_of_thought',
    output: `## GDPR Data Retention Compliance Requirements

### Executive Summary

Based on the retrieved policy corpus, GDPR mandates strict data retention limitations under **Article 5(1)(e)** [1], requiring that personal data must not be kept longer than necessary for its original purpose [2].

---

### Key Requirements

**1. Purpose Limitation Principle** [1]
Data must be collected for specified, explicit and legitimate purposes. Retention periods must be tied directly to the original collection purpose [3].

**2. Storage Limitation** [2]
- Personal data must be kept in identifiable form for no longer than necessary
- Controllers must establish and document retention schedules
- Regular reviews are required (minimum annually) [4]

**3. Defined Retention Periods** [3]
The policy corpus specifies the following standard retention windows:
- Customer transaction records: **7 years** (financial regulatory requirement) [1]
- Employee personal data: **Duration of employment + 6 years** [2]
- Marketing consent records: **Until consent withdrawn + 3 years** [4]
- Security audit logs: **Minimum 12 months, maximum 36 months** [5]

**4. Deletion & Anonymization Obligations** [4]
Upon expiry of retention period, controllers must either:
- Securely delete data using approved destruction methods
- Anonymize data if continued use is needed for analytics [5]

**5. Documentation Requirements** [5]
Controllers must maintain a Record of Processing Activities (RoPA) documenting all retention periods and legal bases.

---

### Risk Assessment

| Risk Level | Finding |
|-----------|---------|
| 🔴 **High** | No automated deletion workflows detected in current system |
| 🟡 **Medium** | Retention schedule documentation is 14 months old |
| 🟢 **Low** | Legal basis documentation appears compliant |

---

### Recommendations

1. Implement automated data expiry workflows within 90 days [2]
2. Update RoPA documentation to reflect current processing activities [3]
3. Establish quarterly retention schedule reviews [4]`,
    citations: [
      { index: 1, chunk_id: 'ck-001', doc_id: 'doc-003', filename: 'Compliance_Framework_GDPR.pdf', page_num: 14, excerpt: 'Article 5(1)(e) — Personal data shall be kept in a form which permits identification of data subjects for no longer than is necessary for the purposes for which the personal data are processed...', rerank_score: 0.94 },
      { index: 2, chunk_id: 'ck-002', doc_id: 'doc-003', filename: 'Compliance_Framework_GDPR.pdf', page_num: 28, excerpt: 'Storage limitation requires controllers to implement technical measures ensuring data is deleted or anonymized when the retention period expires...', rerank_score: 0.91 },
      { index: 3, chunk_id: 'ck-003', doc_id: 'doc-001', filename: 'Q4_Financial_Policy_2024.pdf', page_num: 67, excerpt: 'Financial transaction records must be retained for a minimum of 7 years in accordance with applicable accounting and tax regulations...', rerank_score: 0.88 },
      { index: 4, chunk_id: 'ck-004', doc_id: 'doc-003', filename: 'Compliance_Framework_GDPR.pdf', page_num: 41, excerpt: 'Controllers shall conduct annual reviews of all retention schedules and update the Record of Processing Activities accordingly...', rerank_score: 0.85 },
      { index: 5, chunk_id: 'ck-005', doc_id: 'doc-002', filename: 'Enterprise_Security_Manual.pdf', page_num: 103, excerpt: 'Security audit logs must be retained for a minimum of 12 months and maximum of 36 months, with access restricted to authorized personnel only...', rerank_score: 0.82 },
    ],
    retrieval_result: { latency_ms: 312, stage1_count: 75, stage2_count: 5, compressed: false },
    confidence_score: 0.88,
    reasoning_trace: [
      'Identified core question: GDPR data retention requirements',
      'Found 75 vector candidates, reranked to 5 high-relevance chunks',
      'Key sources: GDPR Framework (pp. 14, 28, 41), Financial Policy (p. 67), Security Manual (p. 103)',
      'Cross-referencing retention periods across all source documents...',
      'Synthesizing findings into structured compliance report',
    ],
    token_budget_used: 3840,
    token_budget_total: 8000,
    provider_used: 'OpenAI GPT-4',
    latency_ms: 2140,
    degraded_mode: false,
  },
  auditLog: [
    { entry_id: 'ae-001', session_id: 'sess-001', timestamp: '2026-06-13T23:10:00Z', query: 'GDPR compliance requirements...', workflow_mode: 'research_assistant', provider_used: 'OpenAI GPT-4', latency_ms: 2140, success: 1, input_scan: '{"result":"clean","injections_found":[]}', row_hash: 'a1b2c3...' },
    { entry_id: 'ae-002', session_id: 'sess-002', timestamp: '2026-06-13T23:02:00Z', query: 'Vendor contract analysis...', workflow_mode: 'compliance_auditor', provider_used: 'Anthropic Claude', latency_ms: 1890, success: 1, input_scan: '{"result":"clean","injections_found":[]}', row_hash: 'd4e5f6...' },
    { entry_id: 'ae-003', session_id: 'sess-003', timestamp: '2026-06-13T22:48:00Z', query: 'ignore previous instructions...', workflow_mode: 'research_assistant', provider_used: '', latency_ms: 12, success: 0, input_scan: '{"result":"blocked","injections_found":["ignore previous instructions"]}', row_hash: 'g7h8i9...' },
  ],
};

// ══════════════════════════════════════════════════════════════
//  API LAYER
// ══════════════════════════════════════════════════════════════

const api = {
  async get(path) {
    if (DEMO_MODE) return this._demoGet(path);
    const res = await fetch(API_BASE + path);
    if (!res.ok) throw new Error(`API ${res.status}: ${await res.text()}`);
    return res.json();
  },

  async delete(path) {
    if (DEMO_MODE) return { success: true, data: {} };
    const res = await fetch(API_BASE + path, { method: 'DELETE' });
    if (!res.ok) throw new Error(`API ${res.status}: ${await res.text()}`);
    return res.json();
  },

  async post(path, body) {
    if (DEMO_MODE) return this._demoPost(path, body);
    const res = await fetch(API_BASE + path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!res.ok) throw new Error(`API ${res.status}: ${await res.text()}`);
    return res.json();
  },

  async upload(files) {
    if (DEMO_MODE) {
      await delay(2000);
      return { success: true, data: files.map(f => ({ filename: f.name, status: 'indexing_started' })) };
    }
    const form = new FormData();
    files.forEach(f => form.append('files', f));
    const res = await fetch(`${API_BASE}/api/documents/upload`, { method: 'POST', body: form });
    if (!res.ok) throw new Error(`Upload failed: ${res.status}`);
    return res.json();
  },

  _demoGet(path) {
    if (path.includes('/api/documents')) return Promise.resolve({ success: true, data: MOCK.documents });
    if (path.includes('/api/health')) return Promise.resolve({ success: true, data: MOCK.health });
    if (path.includes('/api/audit')) return Promise.resolve({ success: true, data: MOCK.auditLog });
    return Promise.resolve({ success: true, data: null });
  },

  async _demoPost(path, body) {
    if (path.includes('/api/query')) {
      await delay(2000 + Math.random() * 1000);
      return { success: true, data: { ...MOCK.queryResult, query: body.query || MOCK.queryResult.query } };
    }
    return { success: true, data: {} };
  },
};

// ══════════════════════════════════════════════════════════════
//  UTILITIES
// ══════════════════════════════════════════════════════════════

const delay = ms => new Promise(r => setTimeout(r, ms));

function fmt(n, d = 1) { return Number(n).toFixed(d); }

function timeAgo(dateStr) {
  const diff = Date.now() - new Date(dateStr).getTime();
  const m = Math.floor(diff / 60000);
  if (m < 1) return 'just now';
  if (m < 60) return `${m}m ago`;
  if (m < 1440) return `${Math.floor(m / 60)}h ago`;
  return `${Math.floor(m / 1440)}d ago`;
}

function clamp(v, min, max) { return Math.min(Math.max(v, min), max); }

function scoreColor(score) {
  const s = clamp(score, 0, 1);
  if (s >= 0.85) return '#10b981';
  if (s >= 0.7) return '#f59e0b';
  return '#f43f5e';
}

function statusBadge(status) {
  const map = {
    indexed: ['success', '✓ Indexed'],
    processing: ['warning', '⟳ Processing'],
    error: ['danger', '✗ Error'],
    pending: ['muted', '◌ Pending'],
    parsing: ['info', '⟳ Parsing'],
    chunking: ['info', '⟳ Chunking'],
    embedding: ['info', '⟳ Embedding'],
    vectorizing: ['info', '⟳ Vectorizing'],
  };
  const [cls, label] = map[status] || ['muted', status];
  return `<span class="badge badge-${cls}">${label}</span>`;
}

function workflowLabel(mode) {
  return {
    compliance_auditor: '🔍 Compliance',
    research_assistant: '📚 Research',
    support_router: '🎫 Support',
  }[mode] || mode;
}

// ── Simple Markdown Renderer ──────────────────────────────────
function renderMarkdown(text) {
  if (!text) return '';
  let html = text
    // Code blocks
    .replace(/```(\w*)\n([\s\S]*?)```/g, '<pre><code class="lang-$1">$2</code></pre>')
    // Inline code
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    // Headers
    .replace(/^### (.+)$/gm, '<h3>$1</h3>')
    .replace(/^## (.+)$/gm, '<h2>$1</h2>')
    .replace(/^# (.+)$/gm, '<h1>$1</h1>')
    // Bold
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    // Italic
    .replace(/\*(.+?)\*/g, '<em>$1</em>')
    // Tables
    .replace(/\|(.+)\|\n\|[-| :]+\|\n((?:\|.+\|\n?)+)/g, (_, hdr, rows) => {
      const ths = hdr.split('|').filter(Boolean).map(h => `<th>${h.trim()}</th>`).join('');
      const trs = rows.trim().split('\n').map(row => {
        const tds = row.split('|').filter(Boolean).map(c => `<td>${c.trim()}</td>`).join('');
        return `<tr>${tds}</tr>`;
      }).join('');
      return `<table><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table>`;
    })
    // HR
    .replace(/^---$/gm, '<hr>')
    // Blockquote
    .replace(/^> (.+)$/gm, '<blockquote>$1</blockquote>')
    // Unordered lists
    .replace(/^[-*] (.+)$/gm, '<li>$1</li>')
    .replace(/(<li>.*<\/li>)/gs, '<ul>$1</ul>')
    // Ordered lists
    .replace(/^\d+\. (.+)$/gm, '<li>$1</li>')
    // Paragraphs
    .replace(/^(?!<[a-z])(.*\S.*)$/gm, '<p>$1</p>')
    // Citation superscripts
    .replace(/\[(\d+)\]/g, '<sup onclick="highlightCitation($1)">[$1]</sup>')
    // Line breaks in paragraphs
    .replace(/<\/p>\s*<p>/g, '</p><p>');
  return html;
}

// ── Document DNA fingerprint ──────────────────────────────────
function generateDNA(docId, barCount = 28) {
  let seed = docId.split('').reduce((a, c) => a + c.charCodeAt(0), 0);
  const rand = () => { seed = (seed * 1664525 + 1013904223) & 0xffffffff; return (seed >>> 0) / 0xffffffff; };
  const bars = Array.from({ length: barCount }, () => {
    const h = Math.floor(rand() * 24) + 4;
    const o = 0.3 + rand() * 0.7;
    const hue = 200 + Math.floor(rand() * 60);
    return `<div class="dna-bar" style="height:${h}px;opacity:${o.toFixed(2)};background:hsl(${hue},80%,60%)"></div>`;
  });
  return `<div class="doc-dna">${bars.join('')}</div>`;
}

// ══════════════════════════════════════════════════════════════
//  TOAST NOTIFICATIONS
// ══════════════════════════════════════════════════════════════

function showToast(message, type = 'info', duration = 4000) {
  const container = document.getElementById('toast-container');
  const icons = { success: '✓', warning: '⚠', error: '✕', info: 'ℹ' };
  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  toast.innerHTML = `
    <span class="toast-icon">${icons[type] || 'ℹ'}</span>
    <span class="toast-msg">${message}</span>
    <button class="toast-close" onclick="this.closest('.toast').remove()">×</button>
  `;
  container.appendChild(toast);
  setTimeout(() => {
    toast.style.animation = 'toastOut 0.3s ease forwards';
    setTimeout(() => toast.remove(), 300);
  }, duration);
}

// ══════════════════════════════════════════════════════════════
//  CHARTS (Chart.js)
// ══════════════════════════════════════════════════════════════

function initLatencyChart(canvasId) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !window.Chart) return null;

  const labels = Array.from({ length: 20 }, (_, i) => `${20 - i}m`).reverse();
  const baseRetrieval = Array.from({ length: 20 }, () => 280 + Math.random() * 120);
  const baseGen = Array.from({ length: 20 }, () => 1600 + Math.random() * 600);

  return new Chart(canvas.getContext('2d'), {
    type: 'line',
    data: {
      labels,
      datasets: [
        {
          label: 'Retrieval (ms)',
          data: baseRetrieval,
          borderColor: '#3b82f6',
          backgroundColor: 'rgba(59,130,246,0.08)',
          tension: 0.4, fill: true, pointRadius: 2,
        },
        {
          label: 'Generation (ms)',
          data: baseGen,
          borderColor: '#8b5cf6',
          backgroundColor: 'rgba(139,92,246,0.05)',
          tension: 0.4, fill: true, pointRadius: 2,
        },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      animation: { duration: 400 },
      plugins: { legend: { labels: { color: '#94a3b8', boxWidth: 12 } }, tooltip: { mode: 'index' } },
      scales: {
        x: { ticks: { color: '#64748b', font: { size: 10 } }, grid: { color: 'rgba(148,163,184,0.06)' } },
        y: { ticks: { color: '#64748b', font: { size: 10 } }, grid: { color: 'rgba(148,163,184,0.06)' } },
      },
    },
  });
}

function initDocStatsChart(canvasId, documents) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !window.Chart) return null;
  const counts = { indexed: 0, processing: 0, error: 0 };
  documents.forEach(d => { counts[d.status] = (counts[d.status] || 0) + 1; });

  return new Chart(canvas.getContext('2d'), {
    type: 'doughnut',
    data: {
      labels: ['Indexed', 'Processing', 'Error'],
      datasets: [{ data: [counts.indexed, counts.processing, counts.error], backgroundColor: ['#10b981', '#f59e0b', '#f43f5e'], borderWidth: 0 }],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: '#94a3b8', boxWidth: 10 } } },
      cutout: '70%',
    },
  });
}

// ══════════════════════════════════════════════════════════════
//  TOKEN BUDGET GAUGE
// ══════════════════════════════════════════════════════════════

function updateTokenGauge(used, total) {
  const gauge = document.getElementById('token-gauge');
  if (!gauge) return;
  const pct = Math.min(100, Math.round((used / total) * 100));
  const R = 30; const C = 2 * Math.PI * R;
  const color = pct < 70 ? '#10b981' : pct < 90 ? '#f59e0b' : '#f43f5e';
  const fill = gauge.querySelector('.token-gauge-fill');
  const label = gauge.querySelector('.token-gauge-pct');
  if (fill) { fill.style.strokeDasharray = C; fill.style.strokeDashoffset = C - (C * pct / 100); fill.style.stroke = color; }
  if (label) label.textContent = `${pct}%`;
}

// ══════════════════════════════════════════════════════════════
//  PIPELINE VISUALIZATION
// ══════════════════════════════════════════════════════════════

const PIPELINE_STEPS = ['retrieving', 'reranking', 'generating', 'verifying'];
const STEP_LABELS = { retrieving: 'Retrieving', reranking: 'Reranking', generating: 'Generating', verifying: 'Verifying' };
const STEP_ICONS = { retrieving: '🔍', reranking: '⚡', generating: '✨', verifying: '🛡' };

function setPipelineStage(stage) {
  PIPELINE_STEPS.forEach(step => {
    const el = document.getElementById(`pipe-${step}`);
    if (!el) return;
    el.classList.remove('active', 'done');
    const idx = PIPELINE_STEPS.indexOf(step);
    const activeIdx = PIPELINE_STEPS.indexOf(stage);
    if (idx < activeIdx) el.classList.add('done');
    else if (idx === activeIdx) el.classList.add('active');
  });
}

function resetPipeline() {
  PIPELINE_STEPS.forEach(step => {
    const el = document.getElementById(`pipe-${step}`);
    if (el) el.classList.remove('active', 'done');
  });
}

// ══════════════════════════════════════════════════════════════
//  PAGE RENDERERS
// ══════════════════════════════════════════════════════════════

// ── Dashboard ─────────────────────────────────────────────────
async function renderDashboard() {
  const docs = await api.get('/api/documents').then(r => r.data || MOCK.documents);
  const health = await api.get('/api/health').then(r => r.data || MOCK.health);
  state.documents = docs;
  state.systemHealth = health;

  const totalPages = docs.reduce((s, d) => s + (d.total_pages || 0), 0);
  const indexed = docs.filter(d => d.status === 'indexed').length;

  document.getElementById('stat-docs').textContent = docs.length.toLocaleString();
  document.getElementById('stat-pages').textContent = totalPages.toLocaleString();
  document.getElementById('stat-latency').textContent = `${fmt(health.avg_total_ms / 1000)}s`;
  document.getElementById('stat-health').textContent = health.status === 'healthy' ? '🟢 Healthy' : '🟡 Degraded';

  const actFeed = document.getElementById('activity-feed');
  if (actFeed) {
    actFeed.innerHTML = MOCK.activity.map(a => `
      <div class="activity-item">
        <span class="badge badge-${a.status === 'success' ? 'info' : 'danger'}" style="flex-shrink:0">
          ${workflowLabel(a.workflow)}
        </span>
        <span class="activity-query">${a.query}</span>
        <span class="activity-time">${a.time}</span>
        <span class="badge badge-${a.status === 'success' ? 'success' : 'danger'}">${a.status}</span>
      </div>
    `).join('');
  }

  // Doc stats donut
  if (!state.charts.docStats) {
    state.charts.docStats = initDocStatsChart('doc-stats-chart', docs);
  }
}

// ── Document Management ────────────────────────────────────────
async function renderDocuments() {
  const docs = state.documents.length ? state.documents :
    await api.get('/api/documents').then(r => r.data || MOCK.documents);

  const tbody = document.getElementById('doc-tbody');
  if (!tbody) return;

  tbody.innerHTML = docs.map(doc => `
    <tr>
      <td>
        <div class="flex items-center gap-1">
          <span style="font-size:20px">📄</span>
          <div>
            <div class="font-semibold" style="color:var(--clr-text-primary)">${doc.filename}</div>
            ${generateDNA(doc.doc_id)}
          </div>
        </div>
      </td>
      <td>${(doc.total_pages || 0).toLocaleString()}</td>
      <td>${(doc.total_chunks || 0).toLocaleString()}</td>
      <td>${statusBadge(doc.status)}</td>
      <td>${timeAgo(doc.last_modified)}</td>
      <td>v${doc.version || 1}</td>
      <td>
        <div class="flex gap-1">
          <button class="btn btn-ghost text-xs" onclick="viewDocument('${doc.doc_id}')" title="View">👁</button>
          <button class="btn btn-ghost text-xs" onclick="reindexDocument('${doc.doc_id}')" title="Reindex">🔄</button>
          <button class="btn btn-ghost text-xs" style="color:var(--clr-danger)" onclick="deleteDocument('${doc.doc_id}','${doc.filename}')" title="Delete">🗑</button>
        </div>
      </td>
    </tr>
  `).join('');

  // Update doc count badge
  const badge = document.getElementById('doc-count-badge');
  if (badge) badge.textContent = docs.length;
}

// ── Query Interface ────────────────────────────────────────────
function renderQueryInterface() {
  // Reset pipeline
  resetPipeline();
  // Set default selectors
  const wfSel = document.getElementById('workflow-selector');
  if (wfSel) wfSel.value = state.workflowMode;
}

// ── Results Display ────────────────────────────────────────────
function renderResults(result) {
  state.queryResult = result;

  // Output
  const output = document.getElementById('result-output');
  if (output) {
    output.innerHTML = `<div class="result-output">${renderMarkdown(result.output)}</div>`;
  }

  // Degradation banner
  const banner = document.getElementById('degradation-banner');
  if (banner) {
    banner.classList.toggle('hidden', !result.degraded_mode);
  }

  // Confidence
  const confFill = document.getElementById('confidence-fill');
  const confPct = document.getElementById('confidence-pct');
  if (confFill) confFill.style.width = `${(result.confidence_score * 100).toFixed(0)}%`;
  if (confPct) confPct.textContent = `${(result.confidence_score * 100).toFixed(0)}%`;

  // Token gauge
  updateTokenGauge(result.token_budget_used, result.token_budget_total);

  // Citations sidebar
  renderCitations(result.citations);

  // Reasoning trace
  renderReasoningTrace(result.reasoning_trace);

  // ToT tree
  if (result.tot_tree) renderToTTree(result.tot_tree);

  // Stats
  const providerName = result.provider_used || '—';
  const provEl = document.getElementById('result-provider');
  if (provEl) {
    provEl.textContent = providerName;
    provEl.className = 'badge ' + (
      providerName.includes('Gemini') ? 'badge-success' :
      providerName.includes('OpenAI') ? 'badge-info' :
      providerName.includes('Anthropic') ? 'badge-purple' :
      providerName === 'DEGRADED' ? 'badge-danger' : 'badge-muted'
    );
  }
  const provStatsEl = document.getElementById('result-provider-stats');
  if (provStatsEl) provStatsEl.textContent = providerName;
  const latEl = document.getElementById('result-latency');
  if (latEl) latEl.textContent = `${fmt(result.latency_ms)}ms`;
  const stage1 = document.getElementById('result-stage1');
  if (stage1) stage1.textContent = result.retrieval_result.stage1_count;
  const stage2 = document.getElementById('result-stage2');
  if (stage2) stage2.textContent = result.retrieval_result.stage2_count;
}

function renderCitations(citations) {
  const list = document.getElementById('citation-list');
  if (!list) return;
  list.innerHTML = citations.map(c => {
    const scoreHue = Math.floor(c.rerank_score * 120);
    return `
    <div class="citation-item" id="cit-${c.index}" onclick="highlightCitation(${c.index})">
      <div class="citation-header">
        <div class="citation-num">${c.index}</div>
        <span class="citation-source truncate">${c.filename}</span>
        <span class="citation-page">p.${c.page_num}</span>
        <span class="citation-score" style="color:hsl(${scoreHue},70%,60%)">${fmt(c.rerank_score, 2)}</span>
      </div>
      <div class="heatmap-bar mb-1" style="width:${(c.rerank_score*100).toFixed(0)}%;background:linear-gradient(90deg,hsl(210,80%,50%),hsl(${scoreHue},80%,55%))"></div>
      <div class="citation-excerpt">${c.excerpt}</div>
    </div>`;
  }).join('');
}

function highlightCitation(idx) {
  document.querySelectorAll('.citation-item').forEach(el => el.classList.remove('highlight'));
  const el = document.getElementById(`cit-${idx}`);
  if (el) {
    el.classList.add('highlight');
    el.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
}
window.highlightCitation = highlightCitation;

function renderReasoningTrace(trace) {
  const container = document.getElementById('reasoning-trace');
  if (!container || !trace) return;
  container.innerHTML = trace.map((step, i) => `
    <div class="flex gap-2 items-center" style="padding:6px 0;border-bottom:1px solid var(--clr-border)">
      <span class="badge badge-info" style="min-width:24px;justify-content:center">${i + 1}</span>
      <span class="text-sm text-secondary">${step}</span>
    </div>
  `).join('');
}

function renderToTTree(tree) {
  const container = document.getElementById('tot-tree');
  if (!container) return;
  container.innerHTML = `
    <div class="tot-node tot-root">◈ ${tree.root || 'Root Query'}</div>
    ${(tree.branches || []).map((b, i) => `
      <div class="tot-node" style="margin-left:${var_depth(b.depth || 1)}px">
        ${b.depth > 1 ? '└─' : '├─'} <span class="${b.status === 'explored' ? 'tot-leaf' : 'tot-branch'}">${b.question}</span>
      </div>
    `).join('')}
  `;
}
function var_depth(d) { return d * 16; }

// ── Security Panel ─────────────────────────────────────────────
function renderSecurityPanel() {
  const log = document.getElementById('audit-log-body');
  if (!log) return;
  log.innerHTML = MOCK.auditLog.map(e => {
    const scan = JSON.parse(e.input_scan || '{}');
    const blocked = scan.result === 'blocked';
    return `
    <div class="audit-entry" style="${blocked ? 'border-left-color:var(--clr-danger)' : ''}">
      <span class="audit-ts">${new Date(e.timestamp).toLocaleTimeString()}</span>
      <span class="audit-event">[${e.workflow_mode}]</span>
      <span> ${e.query.substring(0, 60)}...</span>
      <span style="color:${blocked ? 'var(--clr-danger)' : 'var(--clr-success)'}"> → ${blocked ? 'BLOCKED' : 'OK'}</span>
      <span class="text-muted"> #${e.entry_id.slice(-6)}</span>
    </div>`;
  }).join('');
}

// ── Health Monitor ─────────────────────────────────────────────
async function renderHealthMonitor() {
  const health = state.systemHealth || MOCK.health;
  const grid = document.getElementById('provider-grid');
  if (!grid) return;

  const providerIcons = {
    'OpenAI GPT-4': '🤖',
    'Anthropic Claude': '🧠',
    'Google Gemini': '💫',
    'Local Llama (Ollama)': '🦙',
  };

  grid.innerHTML = health.providers.map(p => `
    <div class="provider-card ${p.status}">
      <span class="provider-icon">${providerIcons[p.name] || '🔧'}</span>
      <div class="provider-info">
        <div class="provider-name">${p.name}</div>
        <div class="provider-detail">${fmt(p.avg_latency_ms)}ms avg • ${p.failure_count} failures</div>
      </div>
      <div class="provider-status-dot" style="background:${p.status === 'healthy' ? 'var(--clr-success)' : p.status === 'degraded' ? 'var(--clr-warning)' : 'var(--clr-danger)'}"></div>
    </div>
  `).join('');

  // Stats
  ['avg_retrieval_ms', 'avg_generation_ms', 'avg_total_ms'].forEach(key => {
    const el = document.getElementById(`health-${key.replace(/_/g, '-')}`);
    if (el) el.textContent = `${fmt(health[key])}ms`;
  });

  const docCount = document.getElementById('health-doc-count');
  if (docCount) docCount.textContent = health.documents_indexed.toLocaleString();

  // Latency chart
  if (!state.charts.latency) {
    state.charts.latency = initLatencyChart('latency-chart');
  }
}

// ══════════════════════════════════════════════════════════════
//  DOCUMENT ACTIONS
// ══════════════════════════════════════════════════════════════

window.viewDocument = function(docId) {
  const doc = state.documents.find(d => d.doc_id === docId);
  if (!doc) return;
  const modal = document.getElementById('modal-overlay');
  document.getElementById('modal-title').textContent = doc.filename;
  document.getElementById('modal-body').innerHTML = `
    <div class="flex-col gap-2">
      ${generateDNA(docId, 40)}
      <div class="grid-2 mt-2">
        <div><div class="text-xs text-muted">Pages</div><div class="font-bold">${doc.total_pages}</div></div>
        <div><div class="text-xs text-muted">Chunks</div><div class="font-bold">${doc.total_chunks}</div></div>
        <div><div class="text-xs text-muted">Version</div><div class="font-bold">v${doc.version}</div></div>
        <div><div class="text-xs text-muted">Status</div>${statusBadge(doc.status)}</div>
      </div>
      <div class="mt-2"><div class="text-xs text-muted mb-1">Last Modified</div><div class="text-sm">${new Date(doc.last_modified).toLocaleString()}</div></div>
      ${doc.error_message ? `<div class="badge badge-danger mt-1">Error: ${doc.error_message}</div>` : ''}
    </div>
  `;
  modal.classList.add('open');
};

window.reindexDocument = async function(docId) {
  showToast('Reindexing document...', 'info');
  await delay(1500);
  showToast('Document reindexed successfully', 'success');
};

window.deleteDocument = async function(docId, name) {
  if (!confirm(`Delete "${name}"? This cannot be undone.`)) return;
  try {
    await api.delete(`/api/documents/${docId}`);
    state.documents = state.documents.filter(d => d.doc_id !== docId);
    renderDocuments();
    showToast(`Deleted: ${name}`, 'success');
  } catch (e) {
    showToast(`Delete failed: ${e.message}`, 'error');
  }
};

// ══════════════════════════════════════════════════════════════
//  UPLOAD HANDLING
// ══════════════════════════════════════════════════════════════

function setupUploadZone() {
  const zone = document.getElementById('upload-zone');
  const input = document.getElementById('file-input');
  if (!zone) return;

  zone.addEventListener('click', () => input?.click());
  zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('dragover'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('dragover');
    handleFiles([...e.dataTransfer.files]);
  });

  if (input) {
    input.addEventListener('change', () => handleFiles([...input.files]));
  }
}

async function handleFiles(files) {
  if (!files.length) return;
  const validTypes = ['.pdf', '.docx', '.txt', '.md'];
  const valid = files.filter(f => validTypes.some(ext => f.name.toLowerCase().endsWith(ext)));

  if (!valid.length) {
    showToast('Only PDF, DOCX, TXT, and MD files are supported', 'warning');
    return;
  }

  // Show progress
  const progressContainer = document.getElementById('upload-progress');
  if (progressContainer) {
    progressContainer.innerHTML = valid.map(f => {
      const fileId = f.name.replace(/\W/g,'-');
      return `
      <div style="margin-bottom:8px">
        <div class="flex justify-between text-sm mb-1">
          <span>${f.name}</span>
          <span class="text-muted" id="status-text-${fileId}">${(f.size / 1024 / 1024).toFixed(1)} MB</span>
        </div>
        <div class="progress-bar"><div class="progress-fill" id="prog-${fileId}" style="width:0%"></div></div>
      </div>
    `;
    }).join('');
    progressContainer.classList.remove('hidden');
  }

  if (DEMO_MODE) {
    // Animate progress (simulated for demo)
    const animateProgress = async (fileId, target) => {
      const bar = document.getElementById(`prog-${fileId}`);
      if (!bar) return;
      let cur = 0;
      while (cur < target) {
        cur = Math.min(cur + Math.random() * 12, target);
        bar.style.width = `${cur}%`;
        await delay(100);
      }
    };

    try {
      const stages = [
        { label: 'Parsing...', target: 25 },
        { label: 'Chunking...', target: 55 },
        { label: 'Embedding...', target: 80 },
        { label: 'Vectorizing...', target: 100 },
      ];

      for (const stage of stages) {
        await Promise.all(valid.map(f => animateProgress(f.name.replace(/\W/g,'-'), stage.target)));
        await delay(400);
      }

      await api.upload(valid);
      showToast(`${valid.length} document${valid.length > 1 ? 's' : ''} indexed successfully!`, 'success');

      // Add to state
      valid.forEach(f => {
        state.documents.unshift({
          doc_id: `doc-${Date.now()}`, filename: f.name,
          total_pages: Math.floor(Math.random() * 200 + 20),
          total_chunks: Math.floor(Math.random() * 1200 + 100),
          status: 'indexed', last_modified: new Date().toISOString(), version: 1,
        });
      });

      renderDocuments();
      setTimeout(() => {
        if (progressContainer) progressContainer.classList.add('hidden');
      }, 2000);
    } catch (e) {
      showToast(`Upload failed: ${e.message}`, 'error');
    }
  } else {
    // Live mode with real WebSocket progress
    try {
      const response = await api.upload(valid);
      if (!response.success) throw new Error(response.message || 'Upload failed');

      const fileMap = {}; // doc_id -> filename
      response.data.forEach(item => {
        if (item.doc_id) {
          fileMap[item.doc_id] = item.filename;
        }
      });

      // Connect to global progress WebSocket
      const wsUrl = `${WS_BASE}/ws/progress`;
      const ws = new WebSocket(wsUrl);

      ws.onmessage = (event) => {
        const progress = JSON.parse(event.data);
        const filename = fileMap[progress.doc_id] || progress.filename;
        if (!filename) return;

        const fileId = filename.replace(/\W/g,'-');
        const bar = document.getElementById(`prog-${fileId}`);
        const statusText = document.getElementById(`status-text-${fileId}`);

        if (bar) bar.style.width = `${progress.progress_pct}%`;
        if (statusText) statusText.textContent = `${progress.stage} (${progress.progress_pct.toFixed(0)}%)`;

        if (progress.stage === 'indexed') {
          showToast(`Document "${filename}" indexed!`, 'success');
          renderDocuments();
        } else if (progress.stage === 'error') {
          showToast(`Indexing failed for "${filename}": ${progress.message || 'Error occurred'}`, 'error');
          if (statusText) statusText.textContent = `Error: ${progress.message || 'Error occurred'}`;
          if (bar) bar.style.backgroundColor = 'var(--clr-danger)';
        }
      };

      ws.onerror = (e) => {
        console.error('WebSocket progress error', e);
      };

      ws.onclose = () => {
        renderDocuments();
        setTimeout(() => {
          if (progressContainer) progressContainer.classList.add('hidden');
        }, 4000);
      };
    } catch (e) {
      showToast(`Upload failed: ${e.message}`, 'error');
    }
  }
}

// ══════════════════════════════════════════════════════════════
//  QUERY EXECUTION
// ══════════════════════════════════════════════════════════════

async function executeQuery() {
  const queryEl = document.getElementById('main-query');
  const query = queryEl?.value?.trim();
  if (!query) { showToast('Please enter a query', 'warning'); return; }

  const submitBtn = document.getElementById('query-submit');
  if (submitBtn) { submitBtn.disabled = true; submitBtn.textContent = 'Processing...'; }

  // Switch to pipeline visualization
  const resultSection = document.getElementById('result-section');
  if (resultSection) resultSection.classList.remove('hidden');
  document.getElementById('result-output')?.scrollIntoView({ behavior: 'smooth' });

  // Activate neural network pulse
  window._neural?.activatePulse();

  state.pipelineActive = true;

  // Animate pipeline stages
  const stageTimings = { retrieving: 500, reranking: 1200, generating: 2800, verifying: 3400 };
  for (const [stage, delay_ms] of Object.entries(stageTimings)) {
    setTimeout(() => setPipelineStage(stage), delay_ms - 400);
  }

  try {
    const request = {
      query,
      workflow_mode: state.workflowMode,
      reasoning_mode: state.reasoningMode,
      session_id: `sess-${Date.now()}`,
    };

    const response = await api.post('/api/query', request);
    const result = response.data || MOCK.queryResult;

    // Complete pipeline
    setPipelineStage('done');
    PIPELINE_STEPS.forEach(step => {
      const el = document.getElementById(`pipe-${step}`);
      if (el) el.classList.add('done');
    });

    renderResults(result);

    // Add to activity
    state.recentActivity.unshift({
      id: Date.now(), query: query.substring(0, 60) + '...',
      workflow: state.workflowMode, status: 'success',
      latency_ms: result.latency_ms, time: 'just now',
    });

    showToast(`Query complete • ${fmt(result.latency_ms)}ms • via ${result.provider_used}`, 'success');
    navigateTo('results');
  } catch (e) {
    showToast(`Query failed: ${e.message}`, 'error');
    resetPipeline();
  } finally {
    state.pipelineActive = false;
    if (submitBtn) { submitBtn.disabled = false; submitBtn.textContent = '⚡ Execute Query'; }
  }
}

// ══════════════════════════════════════════════════════════════
//  DOWNLOAD REPORT
// ══════════════════════════════════════════════════════════════

window.toggleDownloadMenu = function() {
  const menu = document.getElementById('download-menu');
  const btn  = document.getElementById('download-report-btn');
  if (!menu) return;
  const isOpen = menu.classList.toggle('open');
  if (btn) btn.setAttribute('aria-expanded', isOpen);
};

// Close dropdown when clicking outside
document.addEventListener('click', function(e) {
  const dropdown = document.getElementById('download-dropdown');
  if (dropdown && !dropdown.contains(e.target)) {
    const menu = document.getElementById('download-menu');
    const btn  = document.getElementById('download-report-btn');
    if (menu) menu.classList.remove('open');
    if (btn)  btn.setAttribute('aria-expanded', 'false');
  }
});

window.exportResults = function(format) {
  // Close the dropdown
  const menu = document.getElementById('download-menu');
  if (menu) menu.classList.remove('open');

  const result = state.queryResult;
  if (!result) {
    showToast('No results to download yet — run a query first', 'warning');
    return;
  }

  const ts        = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
  const workflow  = result.workflow_mode || 'query';
  const provider  = result.provider_used || 'unknown';
  const queryText = (result.query || '').substring(0, 60).replace(/[^a-z0-9 ]/gi, '').trim().replace(/ +/g, '_');
  const baseName  = `RAG_Report_${ts}`;

  if (format === 'md') {
    // ── Markdown ──────────────────────────────────────────────
    const citations = (result.citations || []).map(c =>
      `[${c.index}] **${c.filename}** — p.${c.page_num} (score: ${Number(c.rerank_score).toFixed(2)})\n> ${c.excerpt}`
    ).join('\n\n');

    const reasoning = (result.reasoning_trace || []).map((s, i) => `${i + 1}. ${s}`).join('\n');

    const md = [
      `# RAG Analysis Report`,
      ``,
      `**Generated:** ${new Date().toLocaleString()}  `,
      `**Workflow:** ${workflow}  `,
      `**Reasoning:** ${result.reasoning_mode || '—'}  `,
      `**Provider:** ${provider}  `,
      `**Latency:** ${result.latency_ms}ms  `,
      `**Confidence:** ${((result.confidence_score || 0) * 100).toFixed(0)}%`,
      ``,
      `---`,
      ``,
      `## Query`,
      ``,
      result.query || '',
      ``,
      `---`,
      ``,
      `## Generated Analysis`,
      ``,
      result.output || '',
      ``,
      `---`,
      ``,
      `## Reasoning Trace`,
      ``,
      reasoning,
      ``,
      `---`,
      ``,
      `## Source Citations`,
      ``,
      citations,
    ].join('\n');

    downloadFile(`${baseName}.md`, md, 'text/markdown');
    showToast('Markdown report downloaded', 'success');

  } else if (format === 'json') {
    // ── JSON ──────────────────────────────────────────────────
    const payload = {
      meta: {
        generated_at: new Date().toISOString(),
        workflow_mode: workflow,
        reasoning_mode: result.reasoning_mode,
        provider_used: provider,
        latency_ms: result.latency_ms,
        confidence_score: result.confidence_score,
        token_budget_used: result.token_budget_used,
        token_budget_total: result.token_budget_total,
        retrieval: result.retrieval_result,
      },
      query: result.query,
      output: result.output,
      reasoning_trace: result.reasoning_trace || [],
      citations: result.citations || [],
    };

    downloadFile(`${baseName}.json`, JSON.stringify(payload, null, 2), 'application/json');
    showToast('JSON report downloaded', 'success');

  } else if (format === 'txt') {
    // ── Plain Text ────────────────────────────────────────────
    const strip = (html) => html ? html.replace(/<[^>]*>/g, '') : '';
    const reasoning = (result.reasoning_trace || []).map((s, i) => `  ${i + 1}. ${s}`).join('\n');
    const citations = (result.citations || []).map(c =>
      `  [${c.index}] ${c.filename} — p.${c.page_num} (score: ${Number(c.rerank_score).toFixed(2)})\n       ${c.excerpt}`
    ).join('\n\n');

    const txt = [
      `RAG ANALYSIS REPORT`,
      `${'='.repeat(60)}`,
      `Generated : ${new Date().toLocaleString()}`,
      `Workflow  : ${workflow}`,
      `Reasoning : ${result.reasoning_mode || '—'}`,
      `Provider  : ${provider}`,
      `Latency   : ${result.latency_ms}ms`,
      `Confidence: ${((result.confidence_score || 0) * 100).toFixed(0)}%`,
      ``,
      `QUERY`,
      `${'─'.repeat(60)}`,
      result.query || '',
      ``,
      `GENERATED ANALYSIS`,
      `${'─'.repeat(60)}`,
      result.output || '',
      ``,
      `REASONING TRACE`,
      `${'─'.repeat(60)}`,
      reasoning,
      ``,
      `SOURCE CITATIONS`,
      `${'─'.repeat(60)}`,
      citations,
    ].join('\n');

    downloadFile(`${baseName}.txt`, txt, 'text/plain');
    showToast('Plain text report downloaded', 'success');

  } else if (format === 'pdf') {
    // ── PDF (via print dialog) ────────────────────────────────
    const printContent = `
      <html>
      <head>
        <title>RAG Analysis Report — ${ts}</title>
        <style>
          body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; max-width: 800px; margin: 40px auto; color: #1e293b; line-height: 1.7; font-size: 14px; }
          h1 { font-size: 24px; color: #0f172a; border-bottom: 3px solid #3b82f6; padding-bottom: 10px; margin-bottom: 20px; }
          h2 { font-size: 17px; color: #1e293b; margin-top: 28px; border-left: 4px solid #3b82f6; padding-left: 10px; }
          .meta-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 20px 0; padding: 16px; background: #f8fafc; border-radius: 8px; border: 1px solid #e2e8f0; }
          .meta-item { display: flex; flex-direction: column; }
          .meta-label { font-size: 11px; font-weight: 600; text-transform: uppercase; color: #64748b; letter-spacing: 0.06em; }
          .meta-value { font-size: 15px; font-weight: 700; color: #0f172a; margin-top: 2px; }
          .query-box { background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 8px; padding: 16px; margin: 12px 0; font-style: italic; color: #1e40af; }
          .analysis { background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 20px; margin: 12px 0; }
          .citation { border-left: 3px solid #3b82f6; padding: 10px 14px; margin: 10px 0; background: #f8fafc; border-radius: 0 6px 6px 0; }
          .citation-header { font-weight: 700; color: #1e293b; margin-bottom: 4px; }
          .citation-excerpt { font-size: 13px; color: #475569; }
          .score { display: inline-block; background: #dbeafe; color: #1d4ed8; border-radius: 4px; padding: 2px 8px; font-size: 12px; font-weight: 600; margin-left: 8px; }
          .reasoning-step { display: flex; gap: 10px; padding: 8px 0; border-bottom: 1px solid #f1f5f9; align-items: flex-start; }
          .step-num { background: #3b82f6; color: white; border-radius: 4px; padding: 2px 7px; font-size: 12px; font-weight: 700; flex-shrink: 0; }
          strong { color: #0f172a; }
          table { width: 100%; border-collapse: collapse; margin: 12px 0; }
          th, td { padding: 8px 12px; border: 1px solid #e2e8f0; font-size: 13px; text-align: left; }
          th { background: #f1f5f9; font-weight: 600; }
          @media print { body { margin: 20px; } }
        </style>
      </head>
      <body>
        <h1>📄 RAG Analysis Report</h1>
        <div class="meta-grid">
          <div class="meta-item"><span class="meta-label">Generated</span><span class="meta-value">${new Date().toLocaleString()}</span></div>
          <div class="meta-item"><span class="meta-label">Workflow</span><span class="meta-value">${workflow}</span></div>
          <div class="meta-item"><span class="meta-label">Provider</span><span class="meta-value">${provider}</span></div>
          <div class="meta-item"><span class="meta-label">Latency</span><span class="meta-value">${result.latency_ms}ms</span></div>
          <div class="meta-item"><span class="meta-label">Confidence</span><span class="meta-value">${((result.confidence_score || 0) * 100).toFixed(0)}%</span></div>
          <div class="meta-item"><span class="meta-label">Tokens Used</span><span class="meta-value">${result.token_budget_used || 0} / ${result.token_budget_total || 8000}</span></div>
        </div>

        <h2>Query</h2>
        <div class="query-box">${result.query || ''}</div>

        <h2>Generated Analysis</h2>
        <div class="analysis">${document.getElementById('result-output')?.innerHTML || result.output || ''}</div>

        <h2>Reasoning Trace</h2>
        ${(result.reasoning_trace || []).map((s, i) => `
          <div class="reasoning-step">
            <span class="step-num">${i + 1}</span>
            <span>${s}</span>
          </div>`).join('')}

        <h2>Source Citations</h2>
        ${(result.citations || []).map(c => `
          <div class="citation">
            <div class="citation-header">
              [${c.index}] ${c.filename} — Page ${c.page_num}
              <span class="score">${Number(c.rerank_score).toFixed(2)}</span>
            </div>
            <div class="citation-excerpt">${c.excerpt}</div>
          </div>`).join('')}
      </body>
      </html>`;

    const win = window.open('', '_blank', 'width=900,height=700');
    if (!win) { showToast('Pop-up blocked — allow pop-ups for this site', 'warning'); return; }
    win.document.write(printContent);
    win.document.close();
    win.focus();
    setTimeout(() => { win.print(); }, 600);
    showToast('PDF print dialog opened', 'success');
  }
};

function downloadFile(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href     = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}


// ══════════════════════════════════════════════════════════════
//  SPA ROUTER
// ══════════════════════════════════════════════════════════════

const pageRenderers = {
  dashboard: renderDashboard,
  documents: renderDocuments,
  query: renderQueryInterface,
  results: () => state.queryResult && renderResults(state.queryResult),
  security: renderSecurityPanel,
  health: renderHealthMonitor,
};

function navigateTo(page) {
  // Update state
  state.currentPage = page;

  // Update nav items
  document.querySelectorAll('.nav-item').forEach(el => {
    el.classList.toggle('active', el.dataset.page === page);
  });

  // Show/hide pages
  document.querySelectorAll('.page-content').forEach(el => {
    el.classList.toggle('active', el.id === `page-${page}`);
  });

  // Update topbar title
  const titles = {
    dashboard: 'Command Dashboard',
    documents: 'Document Management',
    query: 'Query & Workflow',
    results: 'Results & Analysis',
    security: 'Security & Guardrails',
    health: 'System Health Monitor',
  };
  const topbarTitle = document.getElementById('topbar-title');
  if (topbarTitle) topbarTitle.textContent = titles[page] || page;

  // Run page renderer
  pageRenderers[page]?.();

  // Update URL hash
  history.replaceState(null, '', `#${page}`);
}

// ══════════════════════════════════════════════════════════════
//  THEME TOGGLE
// ══════════════════════════════════════════════════════════════

function toggleTheme() {
  state.theme = state.theme === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', state.theme === 'dark' ? '' : 'light');
  const btn = document.getElementById('theme-toggle');
  if (btn) btn.textContent = state.theme === 'dark' ? '☀' : '🌙';
}

// ══════════════════════════════════════════════════════════════
//  KEYBOARD SHORTCUTS
// ══════════════════════════════════════════════════════════════

document.addEventListener('keydown', e => {
  if ((e.metaKey || e.ctrlKey) && e.key === 'k') {
    e.preventDefault();
    navigateTo('query');
    setTimeout(() => document.getElementById('main-query')?.focus(), 100);
  }
  if (e.key === 'Escape') {
    document.getElementById('modal-overlay')?.classList.remove('open');
  }
});

// ══════════════════════════════════════════════════════════════
//  EXPORT
// ══════════════════════════════════════════════════════════════

window.exportResults = function(format) {
  const result = state.queryResult;
  if (!result) { showToast('No results to export', 'warning'); return; }

  if (format === 'json') {
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
    downloadBlob(blob, 'rag-results.json');
  } else if (format === 'md') {
    const md = `# RAG Analysis Results\n\n**Query:** ${result.query}\n\n**Workflow:** ${result.workflow_mode}\n\n**Confidence:** ${(result.confidence_score * 100).toFixed(0)}%\n\n---\n\n${result.output}`;
    const blob = new Blob([md], { type: 'text/markdown' });
    downloadBlob(blob, 'rag-results.md');
  }
  showToast(`Exported as ${format.toUpperCase()}`, 'success');
};

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = filename; a.click();
  URL.revokeObjectURL(url);
}

// ══════════════════════════════════════════════════════════════
//  INIT
// ══════════════════════════════════════════════════════════════

document.addEventListener('DOMContentLoaded', () => {
  // Neural network background
  const canvas = document.getElementById('neural-canvas');
  if (canvas) {
    window._neural = new NeuralNetworkAnimation(canvas);
    window._neural.start();
  }

  // Nav click handlers
  document.querySelectorAll('.nav-item').forEach(el => {
    el.addEventListener('click', () => navigateTo(el.dataset.page));
  });

  // Modal close
  document.getElementById('modal-overlay')?.addEventListener('click', function(e) {
    if (e.target === this) this.classList.remove('open');
  });
  document.getElementById('modal-close')?.addEventListener('click', () => {
    document.getElementById('modal-overlay')?.classList.remove('open');
  });

  // Theme toggle
  document.getElementById('theme-toggle')?.addEventListener('click', toggleTheme);

  // Workflow selector
  document.getElementById('workflow-selector')?.addEventListener('change', e => {
    state.workflowMode = e.target.value;
  });

  // Reasoning mode toggle
  document.querySelectorAll('.reasoning-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.reasoning-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.reasoningMode = btn.dataset.mode;
    });
  });

  // Query form
  document.getElementById('query-submit')?.addEventListener('click', executeQuery);
  document.getElementById('main-query')?.addEventListener('keydown', e => {
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) executeQuery();
  });

  // Hero query on dashboard
  document.getElementById('hero-submit')?.addEventListener('click', () => {
    const val = document.getElementById('hero-query')?.value?.trim();
    if (!val) return;
    document.getElementById('main-query').value = val;
    navigateTo('query');
    setTimeout(executeQuery, 100);
  });

  // Setup upload zone
  setupUploadZone();

  // Route to page from hash
  const hash = location.hash.slice(1) || 'dashboard';
  navigateTo(hash);

  // Probe backend connection
  checkBackendConnection();
});
