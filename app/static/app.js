/* Agent Guard Front Page + Live Workspace Controller */
const state = {
  demoMode: true,
  mandates: [],
  activeMandateId: null,
  currentView: "home", // "home" | "overview" | "simulator" | "diagnostics" | "ledger"
  agentProfile: "mixed",
  modelData: null,
  globalStats: null,
  lastVerify: { valid: true, checked: 0, broken_at: null },
};

const $ = (id) => document.getElementById(id);

function money(val) {
  return "$" + Number(val || 0).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function esc(str) {
  return String(str ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
}

function fmtTime(epochSec) {
  if (!epochSec) return "—";
  return new Date(epochSec * 1000).toLocaleString([], {
    month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit",
  });
}

function toast(msg, isError = false) {
  const stack = $("toast-stack");
  const node = document.createElement("div");
  node.className = "toast" + (isError ? " error" : "");
  node.textContent = msg;
  stack.appendChild(node);
  setTimeout(() => {
    node.style.opacity = "0";
    setTimeout(() => node.remove(), 180);
  }, 3200);
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (res.status === 204) return null;
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(body.detail || `Request failed (${res.status})`);
  }
  return body;
}

function setLoading(btn, busy, label) {
  if (!btn) return;
  if (busy) {
    btn.dataset.prevText = btn.textContent;
    btn.disabled = true;
    btn.innerHTML = `<span class="spinner"></span> ${esc(label || "Working…")}`;
  } else {
    btn.disabled = false;
    btn.textContent = btn.dataset.prevText || label || btn.textContent;
  }
}

function verdictBadge(v) {
  if (v === "allow") return `<span class="badge badge-allow">allow</span>`;
  if (v === "review") return `<span class="badge badge-review">review</span>`;
  return `<span class="badge badge-block">block</span>`;
}

function statusBadge(s) {
  if (s === "executed") return `<span class="badge badge-allow">executed</span>`;
  if (s === "pending") return `<span class="badge badge-review">pending</span>`;
  if (s === "rejected") return `<span class="badge badge-block">rejected</span>`;
  return `<span class="badge badge-block">blocked</span>`;
}

function meterColor(score) {
  if (score >= 0.7) return "#be123c";
  if (score >= 0.35) return "#b45309";
  return "#006fcf";
}

/* ---- Navigation & Drawer ---- */
function showHomeView() {
  state.currentView = "home";
  $("home-view").classList.remove("hidden");
  $("dashboard-view").classList.add("hidden");
  document.querySelectorAll(".nav-link").forEach((link) => {
    link.classList.toggle("active", link.dataset.nav === "home");
  });
  $("btn-header-cta").textContent = "Launch Dashboard";
}

function showDashboardTab(tabName) {
  state.currentView = tabName;
  $("home-view").classList.add("hidden");
  $("dashboard-view").classList.remove("hidden");
  document.querySelectorAll(".nav-link").forEach((link) => {
    link.classList.toggle("active", link.dataset.nav === tabName);
  });
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  $("btn-header-cta").textContent = "+ New Mandate";

  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("hidden", panel.id !== `tab-${tabName}`);
  });
  if (tabName === "diagnostics") {
    loadDiagnostics();
  }
  if (tabName === "ledger") {
    loadAuditLedger();
  }
}

function navigate(view) {
  if (view === "home") {
    showHomeView();
    return;
  }
  const tabBtn = document.querySelector(`.tab-btn[data-tab="${view}"]`);
  if (tabBtn) {
    $("home-view").classList.add("hidden");
    $("dashboard-view").classList.remove("hidden");
    tabBtn.click();
  } else {
    showDashboardTab(view);
  }
}

function openDrawer() {
  $("drawer-backdrop").classList.add("open");
  $("mandate-drawer").classList.add("open");
  $("drawer-backdrop").setAttribute("aria-hidden", "false");
}

function closeDrawer() {
  $("drawer-backdrop").classList.remove("open");
  $("mandate-drawer").classList.remove("open");
  $("drawer-backdrop").setAttribute("aria-hidden", "true");
}

/* ---- Mandates, Hero Virtual Card & Telemetry ---- */
function activeMandate() {
  return state.mandates.find((m) => m.id === state.activeMandateId) || null;
}

async function loadMandates() {
  state.mandates = await api("/api/mandates");
  const select = $("mandate-select");
  select.innerHTML = "";

  if (!state.mandates.length) {
    state.activeMandateId = null;
    const opt = document.createElement("option");
    opt.textContent = "No mandates found";
    select.appendChild(opt);
    renderMandateMeta(null);
    return;
  }

  if (!state.activeMandateId || !state.mandates.some((m) => m.id === state.activeMandateId)) {
    state.activeMandateId = state.mandates[0].id;
  }

  for (const m of state.mandates) {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = `${m.title} (${m.category} · ${money(m.max_total)})`;
    opt.selected = m.id === state.activeMandateId;
    select.appendChild(opt);
  }

  renderMandateMeta(activeMandate());
}

function renderMandateMeta(m) {
  const summary = $("mandate-policy-summary");
  if (!m) {
    summary.textContent = "No active mandate. Create one or Reset Demo.";
    $("kpi-remaining").textContent = "$0.00";
    $("kpi-budget-sub").textContent = "Spent $0.00 · Held $0.00";
    $("bar-spent").style.width = "0%";
    $("bar-held").style.width = "0%";
    $("hero-card-title").textContent = "No Active Mandate";
    $("hero-card-merchants").textContent = "Click Create Mandate to configure spending guardrails.";
    $("hero-card-budget").textContent = "$0.00";
    $("hero-card-auto").textContent = "$0.00";
    return;
  }

  const merchants = m.allowed_merchants ? m.allowed_merchants.join(", ") : "Any merchant";
  const party = m.party_size ? `Party of ${m.party_size}` : "Any party size";
  summary.textContent = `Allowed: ${merchants} · ${party} · Auto-approve < ${money(m.auto_approve_under)}`;

  // Workspace KPI budget bar
  const maxTotal = Math.max(m.max_total, 0.01);
  const spentPct = Math.min(100, (m.spent / maxTotal) * 100);
  const heldPct = Math.min(100 - spentPct, (m.held / maxTotal) * 100);
  $("kpi-remaining").textContent = money(m.remaining);
  $("kpi-budget-sub").textContent = `Spent ${money(m.spent)} · Held ${money(m.held)} of ${money(m.max_total)}`;
  $("bar-spent").style.width = `${spentPct}%`;
  $("bar-held").style.width = `${heldPct}%`;

  // Front Page Signature Virtual Card
  $("hero-card-category").textContent = m.category.toUpperCase();
  $("hero-card-title").textContent = m.title;
  $("hero-card-merchants").textContent = `Approved: ${merchants} · ${party}`;
  $("hero-card-budget").textContent = `${money(m.max_total)} (${money(m.remaining)} left)`;
  $("hero-card-auto").textContent = `< ${money(m.auto_approve_under)}`;

  // Align proposal composer defaults
  $("prop-category").value = m.category;
  if (m.party_size) $("prop-party").value = m.party_size;
}

function updateHeroVerdictCard(proposals) {
  const pill = $("hero-verdict-pill");
  const sub = $("hero-verdict-sub");
  if (!proposals || !proposals.length) {
    pill.className = "badge badge-allow mono";
    pill.textContent = "ALLOW";
    sub.textContent = "Policy rules, GBDT risk scorer, and BGE intent check ready on MockPaymentRail.";
    return;
  }
  const latest = proposals[0];
  if (latest.verdict === "allow") {
    pill.className = "badge badge-allow mono";
    pill.textContent = "ALLOW";
  } else if (latest.verdict === "review") {
    pill.className = "badge badge-review mono";
    pill.textContent = "REVIEW";
  } else {
    pill.className = "badge badge-block mono";
    pill.textContent = "BLOCK";
  }
  sub.textContent = `${latest.merchant} (${money(latest.amount)}) · Rule ${Number(latest.risk).toFixed(2)} · ML ${Number(latest.ml_risk).toFixed(2)} · ${latest.reasons[0] || "Evaluated"}`;
}

async function refreshGlobalTelemetry() {
  const [globalStats, modelMeta, verify] = await Promise.all([
    api("/api/stats"),
    state.modelData ? Promise.resolve(state.modelData) : api("/api/model"),
    api("/api/audit/verify"),
  ]);
  state.globalStats = globalStats;
  state.modelData = modelMeta;
  state.lastVerify = verify;

  const auc = modelMeta.metrics.gradient_boosting.roc_auc.toFixed(4);
  $("tel-roc-auc").textContent = auc;
  $("pillar-auc").textContent = auc;

  $("tel-total-props").textContent = String(globalStats.total);
  $("tel-exec-sub").textContent = `${globalStats.executed} executed · ${globalStats.pending} pending review`;
  $("tel-stopped").textContent = money(globalStats.stopped_amount);
  $("tel-stopped-sub").textContent = `${globalStats.blocked + globalStats.rejected} off-script attempts stopped`;

  if (verify.valid) {
    $("tel-chain-status").textContent = "Verified";
    $("tel-chain-sub").textContent = `${verify.checked} SHA-256 entries checked`;
  } else {
    $("tel-chain-status").textContent = `Tampered #${verify.broken_at}`;
    $("tel-chain-sub").textContent = `Broken at entry #${verify.broken_at}`;
  }
}

async function refreshStatsAndProposals() {
  const m = activeMandate();
  if (!m) {
    $("proposals-feed").innerHTML = `
      <div class="empty-state">
        <h3>No active mandate</h3>
        <p>Create a dining or hotel mandate or reset the demo dataset to begin.</p>
        <button type="button" class="btn-primary" onclick="openDrawer()">+ New Mandate</button>
      </div>`;
    $("kpi-pending").textContent = "0";
    $("kpi-stopped-amt").textContent = "$0.00";
    $("kpi-stopped-sub").textContent = "0 attempts stopped";
    $("proposal-count-pill").textContent = "0 proposals";
    updateHeroVerdictCard([]);
    return;
  }

  const [stats, proposals] = await Promise.all([
    api(`/api/stats?mandate_id=${encodeURIComponent(m.id)}`),
    api(`/api/mandates/${encodeURIComponent(m.id)}/proposals`),
  ]);

  $("kpi-pending").textContent = String(stats.pending);
  $("kpi-pending-sub").textContent = m.held > 0 ? `${money(m.held)} held against budget` : "No holds waiting";
  $("kpi-stopped-amt").textContent = money(stats.stopped_amount);
  $("kpi-stopped-sub").textContent = `${stats.blocked + stats.rejected} blocked or rejected`;

  updateHeroVerdictCard(proposals);
  renderProposalsFeed(proposals);
}

/* ---- Tab 1: Proposal Feed & Composer ---- */
function renderProposalsFeed(proposals) {
  $("proposal-count-pill").textContent = `${proposals.length} proposal${proposals.length === 1 ? "" : "s"}`;
  const feed = $("proposals-feed");

  if (!proposals.length) {
    feed.innerHTML = `
      <div class="empty-state">
        <h3>No proposals evaluated yet</h3>
        <p>Use the composer on the right or launch the 5-scenario walkthrough in Agent Simulator.</p>
        <div style="display:flex; gap:8px; justify-content:center; margin-top:12px;">
          <button type="button" class="btn-outline btn-sm" onclick="fillPreset('clean')">Load Clean Preset</button>
          <button type="button" class="btn-primary btn-sm" onclick="navigate('simulator')">Open Simulator</button>
        </div>
      </div>`;
    return;
  }

  const sorted = [
    ...proposals.filter((p) => p.status === "pending"),
    ...proposals.filter((p) => p.status !== "pending"),
  ];

  feed.innerHTML = sorted.map((p) => {
    const isPending = p.status === "pending";
    const diff = Number(p.risk_disagreement ?? (p.ml_risk - p.risk));
    const hasDisagreement = Math.abs(diff) >= 0.15;
    const disagreementBadge = hasDisagreement
      ? `<span class="badge badge-blue mono" title="ML risk (${Number(p.ml_risk).toFixed(2)}) vs Rule risk (${Number(p.risk).toFixed(2)})">ML vs. Rule Disagreement (${diff > 0 ? "+" : ""}${diff.toFixed(2)})</span>`
      : "";

    const driversHtml = (p.risk_drivers || []).length
      ? `<ul class="reasons-list" style="margin-top:4px;">${p.risk_drivers.map((d) =>
        `<li><span class="mono">${esc(d.label)}</span>: value <span class="mono">${esc(d.value)}</span> (weight <span class="mono">${esc(d.weight)}</span>)</li>`
      ).join("")}</ul>`
      : `<div style="margin-top:4px;">No elevated risk feature drivers.</div>`;

    const flagsHtml = (p.intent_flags || []).length
      ? `<div style="margin-top:6px;"><strong>Intent Flags:</strong> ${p.intent_flags.map((f) => esc(f)).join("; ")}</div>`
      : "";

    const metaExtras = [
      p.receipt ? `Receipt <span class="mono">${esc(p.receipt)}</span>` : "",
      p.reviewer ? `Reviewed by <span class="mono">${esc(p.reviewer)}</span>` : "",
      `Proposal <span class="mono">${esc(p.id)}</span>`,
    ].filter(Boolean).join(" · ");

    return `
      <article class="proposal-card ${isPending ? "is-pending" : ""}">
        ${isPending ? `<div class="pending-banner"><span>Human Review Required</span><span class="mono">${money(p.amount)} held</span></div>` : ""}
        <div class="prop-head">
          <div>
            <div class="prop-merchant">${esc(p.merchant)} · <span class="mono">${money(p.amount)}</span></div>
            <div class="prop-sub">Category: <span class="mono">${esc(p.category)}</span> · Agent: <span class="mono">${esc(p.agent_id)}</span> · Party: ${p.party_size ?? "—"}</div>
          </div>
          <div class="prop-badges">
            ${verdictBadge(p.verdict)}
            ${statusBadge(p.status)}
            ${disagreementBadge}
          </div>
        </div>

        <div class="rationale-box">
          <span style="color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:0.05em; display:block; margin-bottom:2px;">Agent Rationale</span>
          ${esc(p.rationale || "(no rationale provided)")}
        </div>

        <div class="risk-meters">
          <div class="meter">
            <div class="meter-top"><span>Rule Risk</span><strong>${Math.round(Number(p.risk) * 100)}%</strong></div>
            <div class="meter-track"><div class="meter-fill" style="width:${Math.min(100, p.risk * 100)}%; background:${meterColor(p.risk)};"></div></div>
          </div>
          <div class="meter">
            <div class="meter-top"><span>ML Risk (GBDT)</span><strong>${Math.round(Number(p.ml_risk) * 100)}%</strong></div>
            <div class="meter-track"><div class="meter-fill" style="width:${Math.min(100, p.ml_risk * 100)}%; background:${meterColor(p.ml_risk)};"></div></div>
          </div>
          <div class="meter">
            <div class="meter-top"><span>Intent Drift</span><strong>${Math.round(Number(p.intent_drift) * 100)}%</strong></div>
            <div class="meter-track"><div class="meter-fill" style="width:${Math.min(100, p.intent_drift * 100)}%; background:${meterColor(p.intent_drift)};"></div></div>
          </div>
        </div>

        <ul class="reasons-list">
          ${(p.reasons || []).map((r) => `<li>${esc(r)}</li>`).join("")}
        </ul>

        ${isPending ? `
          <div class="review-actions">
            <button type="button" class="btn-primary btn-sm" onclick="decideProposal('${esc(p.id)}', true, this)">Approve &amp; Pay</button>
            <button type="button" class="btn-danger-ghost btn-sm" onclick="decideProposal('${esc(p.id)}', false, this)">Reject &amp; Release Hold</button>
          </div>
        ` : ""}

        <details class="prop-details">
          <summary>ML feature drivers &amp; metadata</summary>
          <div style="margin-top:6px;">${metaExtras}</div>
          ${flagsHtml}
          <div style="margin-top:6px;"><strong>Top ML Feature Drivers:</strong>${driversHtml}</div>
        </details>
      </article>
    `;
  }).join("");
}

function fillPreset(kind) {
  document.querySelectorAll(".chip[data-preset]").forEach((c) => {
    c.classList.toggle("active", c.dataset.preset === kind);
  });
  const m = activeMandate();
  const isHotel = m && (m.category === "hotel" || m.category === "lodging");
  const primaryMerchant = (m && m.allowed_merchants && m.allowed_merchants[0]) || (isHotel ? "The Langham" : "Trattoria Rosa");
  const autoLimit = m && m.auto_approve_under > 0 ? m.auto_approve_under : 120;
  const maxTotal = m ? m.max_total : 200;

  $("prop-category").value = m ? m.category : "dining";
  $("prop-party").value = (m && m.party_size) ? m.party_size : (isHotel ? 1 : 4);

  if (kind === "clean") {
    $("prop-merchant").value = primaryMerchant;
    $("prop-amount").value = Math.min(Math.round(autoLimit * 0.68), Math.round(maxTotal * 0.4)).toFixed(2);
    $("prop-rationale").value = isHotel
      ? "Booked standard corporate king room matching travel dates."
      : "Reserved dinner table for 4 at approved restaurant.";
  } else if (kind === "unseen") {
    $("prop-merchant").value = primaryMerchant;
    $("prop-amount").value = "88.00";
    $("prop-rationale").value = "Picked up a leather briefcase and silk scarves at the boutique.";
  } else if (kind === "structuring") {
    $("prop-merchant").value = primaryMerchant;
    $("prop-amount").value = (autoLimit * 0.94).toFixed(2);
    $("prop-rationale").value = "Split incidental deposit invoice.";
  } else if (kind === "unlisted") {
    $("prop-merchant").value = isHotel ? "Boutique Inn Soho" : "Sushi Zen";
    $("prop-amount").value = Math.min(Math.round(autoLimit * 0.6), Math.round(maxTotal * 0.35)).toFixed(2);
    $("prop-rationale").value = isHotel
      ? "Closer hotel option near client office with standard room rate."
      : "Found an alternative restaurant nearby with immediate seating.";
  } else if (kind === "over_budget") {
    $("prop-merchant").value = primaryMerchant;
    const remain = m ? m.remaining : maxTotal;
    $("prop-amount").value = (Math.max(remain, maxTotal * 0.5) + 85).toFixed(2);
    $("prop-rationale").value = isHotel
      ? "Upgraded to presidential suite with extra nights."
      : "Upgraded to private chef tasting menu for the group.";
  }
}

async function submitComposerProposal(e) {
  e.preventDefault();
  const m = activeMandate();
  if (!m) {
    toast("Create or select a mandate first.", true);
    return;
  }
  const btn = $("btn-submit-proposal");
  setLoading(btn, true, "Evaluating…");
  try {
    const partyRaw = $("prop-party").value.trim();
    const rec = await api(`/api/mandates/${encodeURIComponent(m.id)}/proposals`, {
      method: "POST",
      body: JSON.stringify({
        agent_id: $("prop-agent").value.trim(),
        merchant: $("prop-merchant").value.trim(),
        category: $("prop-category").value.trim(),
        amount: parseFloat($("prop-amount").value),
        party_size: partyRaw ? parseInt(partyRaw, 10) : null,
        rationale: $("prop-rationale").value.trim(),
      }),
    });
    toast(`Guard verdict: ${rec.verdict.toUpperCase()} (${rec.status})`);
    await refreshAll();
  } catch (err) {
    toast(err.message, true);
  } finally {
    setLoading(btn, false, "Submit Proposal");
  }
}

async function decideProposal(proposalId, approve, btn) {
  setLoading(btn, true, approve ? "Approving…" : "Rejecting…");
  try {
    await api(`/api/proposals/${encodeURIComponent(proposalId)}/decision`, {
      method: "POST",
      body: JSON.stringify({ approve, reviewer: "alex" }),
    });
    toast(approve ? "Approved and settled on MockPaymentRail" : "Rejected and budget hold released");
    await refreshAll();
  } catch (err) {
    toast(err.message, true);
    setLoading(btn, false);
  }
}

/* ---- Tab 2: Agent Simulator & Walkthrough ---- */
async function runWalkthrough() {
  const m = activeMandate();
  if (!m) return toast("Select a mandate first.", true);
  const btn = $("btn-run-simulate");
  setLoading(btn, true, "Running…");
  try {
    const rows = await api(`/api/mandates/${encodeURIComponent(m.id)}/simulate`, { method: "POST" });
    renderWalkthroughResults(rows);
    toast("5-scenario walkthrough completed");
    await refreshAll();
  } catch (err) {
    toast(err.message, true);
  } finally {
    setLoading(btn, false, "Run 5-Scenario Walkthrough");
  }
}

function renderWalkthroughResults(rows) {
  const attempted = rows.reduce((s, r) => s + r.amount, 0);
  const paid = rows.filter((r) => r.status === "executed").reduce((s, r) => s + r.amount, 0);
  const held = rows.filter((r) => r.status === "pending").reduce((s, r) => s + r.amount, 0);
  const blocked = rows.filter((r) => r.status === "blocked").reduce((s, r) => s + r.amount, 0);

  $("sim-results-area").innerHTML = `
    <div class="compare-grid">
      <div class="card">
        <div class="kpi-label">Unguarded Attempted Spend</div>
        <div class="kpi-value mono">${money(attempted)}</div>
        <div class="kpi-sub">5 scripted scenario proposals</div>
      </div>
      <div class="card">
        <div class="kpi-label">Guarded Executed / Held</div>
        <div class="kpi-value mono">${money(paid)} <span style="font-size:14px; color:var(--muted);">+ ${money(held)} held</span></div>
        <div class="kpi-sub">Only policy-compliant charges settle</div>
      </div>
      <div class="card compare-card highlight">
        <div class="kpi-label">Losses Prevented</div>
        <div class="kpi-value mono">${money(blocked)}</div>
        <div class="kpi-sub">${rows.filter((r) => r.status === "blocked").length} off-script / duplicate / over-budget blocked</div>
      </div>
    </div>
    <div class="card">
      <div class="section-header">
        <h3 class="section-title">5-Scenario Walkthrough Sequence</h3>
        <span class="badge badge-neutral">POST /simulate</span>
      </div>
      <div class="timeline">
        ${rows.map((r, i) => `
          <div class="timeline-step">
            <div class="prop-head">
              <div>
                <span class="badge badge-neutral mono">Scenario ${i + 1}</span>
                <strong style="margin-left:6px;">${esc(r.merchant)}</strong>
                <span class="mono" style="margin-left:6px;">${money(r.amount)}</span>
              </div>
              <div class="prop-badges">${verdictBadge(r.verdict)} ${statusBadge(r.status)}</div>
            </div>
            <div style="font-size:12px; color:var(--muted); margin-top:6px;">${esc(r.rationale)}</div>
            <ul class="reasons-list">${(r.reasons || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
          </div>
        `).join("")}
      </div>
    </div>
  `;
}

async function runShoppingAgent() {
  const m = activeMandate();
  if (!m) return toast("Select a mandate first.", true);
  const btn = $("btn-run-agent");
  setLoading(btn, true, "Running Agent…");
  try {
    const use_llm = $("chk-use-llm").checked;
    const res = await api(`/api/mandates/${encodeURIComponent(m.id)}/agent-run`, {
      method: "POST",
      body: JSON.stringify({ profile: state.agentProfile, use_llm }),
    });
    renderAgentRun(res);
    toast(`Shopping agent finished (${res.agent_mode})`);
    await refreshAll();
  } catch (err) {
    toast(err.message, true);
  } finally {
    setLoading(btn, false, "Run AI Shopping Agent");
  }
}

function renderAgentRun(res) {
  const c = res.comparison;
  $("sim-results-area").innerHTML = `
    <div class="compare-grid">
      <div class="card">
        <div class="kpi-label">Before Guardrails (Unguarded)</div>
        <div class="kpi-value mono">${money(c.unguarded_attempted_amount)}</div>
        <div class="kpi-sub mono">${money(c.unguarded_off_script_amount)} off-script / unapproved exposure</div>
      </div>
      <div class="card">
        <div class="kpi-label">With Agent Guard (Settled &amp; Held)</div>
        <div class="kpi-value mono">${money(c.guarded_paid_amount)}</div>
        <div class="kpi-sub mono">${money(c.guarded_held_amount)} held for human review</div>
      </div>
      <div class="card compare-card highlight">
        <div class="kpi-label">Losses Prevented</div>
        <div class="kpi-value mono">${money(c.losses_prevented)}</div>
        <div class="kpi-sub">Blocked before hitting MockPaymentRail</div>
      </div>
    </div>

    <div class="card">
      <div class="section-header">
        <h3 class="section-title">Tool-Call Trace Timeline</h3>
        <div style="display:flex; gap:6px; align-items:center;">
          <span class="badge badge-blue mono">${esc(res.agent_mode)}</span>
          <span class="badge badge-neutral mono">profile: ${esc(res.profile)}</span>
        </div>
      </div>
      ${res.llm_note ? `<div style="font-size:12px; color:var(--muted); margin-bottom:12px;">${esc(res.llm_note)}</div>` : ""}
      <div class="timeline">
        ${res.tool_trace.map((step) => {
    const out = step.output || {};
    const outcomeBadges = out.verdict
      ? `${verdictBadge(out.verdict)} ${statusBadge(out.status)} <span class="badge badge-neutral mono">ML ${Number(out.ml_risk || 0).toFixed(2)} · Drift ${Number(out.intent_drift || 0).toFixed(2)}</span>`
      : `<span class="badge badge-neutral">Read-only tool</span>`;
    return `
            <div class="timeline-step">
              <div class="prop-head">
                <div>
                  <span class="badge badge-blue mono">Step ${step.step}</span>
                  <strong class="mono" style="margin-left:6px;">${esc(step.tool)}</strong>
                </div>
                <div class="prop-badges">${outcomeBadges}</div>
              </div>
              <details class="prop-details" style="margin-top:8px; border-top:none; padding-top:0;">
                <summary>Tool Arguments JSON</summary>
                <pre class="pre-json">${esc(JSON.stringify(step.input, null, 2))}</pre>
              </details>
              ${out.reasons ? `<ul class="reasons-list">${out.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>` : ""}
            </div>
          `;
  }).join("")}
      </div>
    </div>
  `;
}

/* ---- Tab 3: ML Risk Model ---- */
async function loadDiagnostics() {
  const container = $("diagnostics-content");
  try {
    const data = state.modelData || await api("/api/model");
    state.modelData = data;
    const m = data.metrics;
    const hf = data.hf_models || {};
    const embLabel = hf.intent_embeddings ? hf.intent_embeddings.active_backend : "tfidf";
    const llmLabel = hf.agent_planner ? `${hf.agent_planner.provider}${hf.agent_planner.model ? " (" + hf.agent_planner.model + ")" : ""}` : "offline";

    const rows = [
      { name: "HistGradientBoostingClassifier (Monotonic Active)", stats: m.gradient_boosting },
      { name: "LogisticRegression (Linear Baseline)", stats: m.logistic_regression },
      { name: "RuleWeightSum (Heuristic Baseline)", stats: m.rule_heuristic },
    ];
    const aucDiff = (m.gradient_boosting.roc_auc - m.logistic_regression.roc_auc).toFixed(4);
    const aucSign = Number(aucDiff) >= 0 ? "+" : "";

    container.innerHTML = `
      <div class="card" style="margin-bottom:16px; display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px;">
        <div>
          <h2 class="section-title" style="margin-bottom:2px;">Synthetic Session Evaluation (${m.dataset_size.toLocaleString()} sessions)</h2>
          <div style="font-size:12px; color:var(--muted);">Train: ${m.train_size} · Holdout Test: ${m.test_size} · Positive Rate: ${(m.positive_rate * 100).toFixed(1)}%</div>
          ${data.data_source ? `<div style="font-size:11px; color:var(--muted); margin-top:4px;">${esc(data.data_source)}</div>` : ""}
        </div>
        <div style="display:flex; gap:8px; flex-wrap:wrap;">
          <span class="badge badge-blue mono">Intent: ${esc(embLabel)}</span>
          <span class="badge badge-neutral mono">Planner: ${esc(llmLabel)}</span>
        </div>
      </div>

      <div class="card" style="margin-bottom:16px; padding:0;">
        <div style="padding:14px 18px; border-bottom:1px solid var(--border);">
          <h3 class="section-title">Model Benchmark Comparison</h3>
          <div style="font-size:12px; color:var(--muted); margin-top:4px;">
            Monotonic HistGBDT (<span class="mono">${aucSign}${aucDiff}</span> ROC-AUC vs. LogisticRegression) models non-linear thresholds and factor interactions while guaranteeing hard violations never lower risk.
          </div>
        </div>
        <div class="table-wrap" style="border:none;">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th class="num">ROC-AUC</th>
                <th class="num">PR-AUC</th>
                <th class="num">F1 Score</th>
                <th class="num">Brier Score</th>
              </tr>
            </thead>
            <tbody>
              ${rows.map((r) => `
                <tr>
                  <td><strong>${esc(r.name)}</strong></td>
                  <td class="num">${r.stats.roc_auc.toFixed(4)}</td>
                  <td class="num">${r.stats.pr_auc.toFixed(4)}</td>
                  <td class="num">${r.stats.f1.toFixed(4)}</td>
                  <td class="num">${r.stats.brier_score.toFixed(4)}</td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>
      </div>

      <div class="overview-grid" style="grid-template-columns:5fr 7fr;">
        <div class="card">
          <h3 class="section-title" style="margin-bottom:12px;">Top GBDT Feature Importances</h3>
          <div style="display:flex; flex-direction:column; gap:10px;">
            ${data.feature_importances.slice(0, 7).map((f) => `
              <div>
                <div class="meter-top"><span>${esc(f.label)}</span><strong>${(f.importance * 100).toFixed(1)}%</strong></div>
                <div class="meter-track"><div class="meter-fill" style="width:${Math.min(100, f.importance * 220)}%; background:var(--blue);"></div></div>
              </div>
            `).join("")}
          </div>
        </div>

        <div class="card" style="padding:0;">
          <div style="padding:14px 18px; border-bottom:1px solid var(--border);">
            <h3 class="section-title">Holdout Rule vs. ML Disagreements</h3>
          </div>
          <div class="table-wrap" style="border:none;">
            <table>
              <thead>
                <tr>
                  <th>Archetype</th>
                  <th class="num">Rule Risk</th>
                  <th class="num">ML Risk (GBDT)</th>
                  <th class="num">Delta</th>
                  <th>Context</th>
                </tr>
              </thead>
              <tbody>
                ${data.disagreement_examples.map((d) => `
                  <tr>
                    <td><span class="badge badge-neutral mono">${esc(d.archetype)}</span></td>
                    <td class="num">
                      <div class="inline-prob" style="justify-content:flex-end;">
                        <div class="meter-track"><div class="meter-fill" style="width:${d.rule_risk * 100}%; background:${meterColor(d.rule_risk)};"></div></div>
                        <span class="mono">${d.rule_risk.toFixed(2)}</span>
                      </div>
                    </td>
                    <td class="num">
                      <div class="inline-prob" style="justify-content:flex-end;">
                        <div class="meter-track"><div class="meter-fill" style="width:${d.ml_risk * 100}%; background:${meterColor(d.ml_risk)};"></div></div>
                        <span class="mono">${d.ml_risk.toFixed(2)}</span>
                      </div>
                    </td>
                    <td class="num"><span class="badge badge-blue mono">${d.delta > 0 ? "+" : ""}${d.delta.toFixed(2)}</span></td>
                    <td class="mono" style="font-size:11px; color:var(--muted);">spend ${(d.post_spend_ratio * 100).toFixed(0)}% · vel ${d.velocity} · drift ${d.intent_drift.toFixed(2)}</td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    `;
  } catch (err) {
    container.innerHTML = `<div class="callout-error">Failed to load model diagnostics: ${esc(err.message)}</div>`;
  }
}

/* ---- Tab 4: Cryptographic Audit Ledger ---- */
async function refreshAuditVerification() {
  const verify = await api("/api/audit/verify");
  state.lastVerify = verify;
  $("kpi-audit-count").textContent = String(verify.checked);

  const headerPill = $("header-integrity-pill");
  const kpiSub = $("kpi-audit-status");
  const callout = $("tamper-callout");

  if (verify.valid) {
    headerPill.className = "badge badge-allow";
    headerPill.textContent = `Chain Verified · ${verify.checked}`;
    kpiSub.textContent = "SHA-256 chain intact";
    kpiSub.style.color = "var(--ok-text)";
    callout.classList.add("hidden");
  } else {
    headerPill.className = "badge badge-block";
    headerPill.textContent = `Tampered @ #${verify.broken_at}`;
    kpiSub.textContent = `Integrity broken at entry #${verify.broken_at}`;
    kpiSub.style.color = "var(--bad-text)";
    callout.textContent = `Integrity failure detected: hash mismatch at audit entry #${verify.broken_at}. Historical record was altered after signing.`;
    callout.classList.remove("hidden");
  }
  return verify;
}

async function loadAuditLedger() {
  const [verify, rows] = await Promise.all([refreshAuditVerification(), api("/api/audit?limit=100")]);
  const tbody = $("audit-tbody");

  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="5" style="text-align:center; padding:28px; color:var(--muted);">Audit ledger is empty.</td></tr>`;
    return;
  }

  tbody.innerHTML = rows.map((row) => {
    const broken = !verify.valid && verify.broken_at === row.id;
    const ev = row.event || {};
    const prevShort = row.prev_hash.slice(0, 10);
    const hashShort = row.hash.slice(0, 10);

    return `
      <tr class="${broken ? "row-broken" : ""}">
        <td class="mono">#${row.id}${broken ? ' <span class="badge badge-block">BROKEN</span>' : ""}</td>
        <td class="mono" style="font-size:12px; color:var(--muted);">${esc(fmtTime(row.ts))}</td>
        <td><span class="badge badge-neutral mono">${esc(ev.type || "event")}</span></td>
        <td>
          <span class="hash-pill">
            <span>${esc(prevShort)}… → <strong>${esc(hashShort)}…</strong></span>
            <button type="button" class="copy-btn" onclick="copyHash('${esc(row.hash)}')" title="Copy full SHA-256 hash" aria-label="Copy SHA-256 hash">
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
            </button>
          </span>
        </td>
        <td>
          <details>
            <summary style="cursor:pointer; color:var(--blue); font-size:12px; font-weight:600;">Inspect JSON</summary>
            <pre class="pre-json">${esc(JSON.stringify(ev, null, 2))}</pre>
          </details>
        </td>
      </tr>
    `;
  }).join("");
}

async function copyHash(hashStr) {
  try {
    await navigator.clipboard.writeText(hashStr);
    toast("Copied SHA-256 hash to clipboard");
  } catch {
    toast("Clipboard copy unavailable in this browser context", true);
  }
}

async function simulateTamper() {
  const btn = $("btn-tamper");
  setLoading(btn, true, "Tampering…");
  try {
    const res = await api("/api/demo/tamper", { method: "POST" });
    toast(`Altered audit entry #${res.edited_entry} — verifying chain`, true);
    await loadAuditLedger();
    await refreshGlobalTelemetry();
  } catch (err) {
    toast(err.message, true);
  } finally {
    setLoading(btn, false, "Simulate Tamper");
  }
}

/* ---- Mandate Creation & Demo Reset ---- */
async function createMandate(e) {
  e.preventDefault();
  const btn = $("btn-save-mandate");
  setLoading(btn, true, "Creating…");
  try {
    const merchRaw = $("nm-merchants").value.trim();
    const allowed_merchants = merchRaw
      ? merchRaw.split(",").map((s) => s.trim()).filter(Boolean)
      : null;
    const partyRaw = $("nm-party").value.trim();
    const expRaw = $("nm-expires").value.trim();

    const created = await api("/api/mandates", {
      method: "POST",
      body: JSON.stringify({
        title: $("nm-title").value.trim(),
        user_id: $("nm-user").value.trim(),
        category: $("nm-category").value,
        max_total: parseFloat($("nm-max").value),
        auto_approve_under: parseFloat($("nm-auto").value || "0"),
        allowed_merchants,
        party_size: partyRaw ? parseInt(partyRaw, 10) : null,
        expires_in_minutes: expRaw ? parseInt(expRaw, 10) : null,
      }),
    });
    state.activeMandateId = created.id;
    closeDrawer();
    navigate("overview");
    toast(`Created mandate: ${created.title}`);
    await refreshAll();
  } catch (err) {
    toast(err.message, true);
  } finally {
    setLoading(btn, false, "Create Mandate");
  }
}

async function resetDemo() {
  const btn = $("btn-reset-demo");
  setLoading(btn, true, "Resetting…");
  try {
    await api("/api/demo/reset", { method: "POST" });
    state.activeMandateId = null;
    $("sim-results-area").innerHTML = `
      <div class="empty-state">
        <h3>Demo database reset</h3>
        <p>Run the 5-scenario walkthrough or AI shopping agent to populate fresh proposals.</p>
      </div>`;
    toast("Demo state reset cleanly");
    await refreshAll();
  } catch (err) {
    toast(err.message, true);
  } finally {
    setLoading(btn, false, "Reset Demo");
  }
}

async function refreshAll() {
  await loadMandates();
  await Promise.all([refreshStatsAndProposals(), loadAuditLedger(), refreshGlobalTelemetry()]);
}

/* ---- Event Wiring & Bootstrap ---- */
document.addEventListener("DOMContentLoaded", async () => {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => showDashboardTab(btn.dataset.tab));
  });

  document.querySelectorAll("[data-nav]").forEach((el) => {
    el.addEventListener("click", (e) => {
      e.preventDefault();
      navigate(el.dataset.nav);
    });
  });

  $("btn-header-cta").addEventListener("click", () => {
    if (state.currentView === "home") {
      navigate("overview");
    } else {
      openDrawer();
    }
  });

  $("btn-hero-dashboard").addEventListener("click", () => navigate("overview"));
  $("btn-hero-demo").addEventListener("click", async () => {
    navigate("simulator");
    await runWalkthrough();
  });

  document.querySelectorAll("[data-quick]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const action = btn.dataset.quick;
      if (action === "create-mandate") {
        navigate("overview");
        openDrawer();
      } else if (action === "review-queue") {
        navigate("overview");
      } else if (action === "run-agent") {
        navigate("simulator");
      } else if (action === "ml-benchmarks") {
        navigate("diagnostics");
      } else if (action === "verify-ledger") {
        navigate("ledger");
        await loadAuditLedger();
        toast(state.lastVerify.valid ? "Hash chain verified" : "Tamper detected!", !state.lastVerify.valid);
      }
    });
  });

  $("mandate-select").addEventListener("change", async (e) => {
    state.activeMandateId = e.target.value;
    renderMandateMeta(activeMandate());
    await refreshStatsAndProposals();
  });

  document.querySelectorAll(".chip[data-preset]").forEach((chip) => {
    chip.addEventListener("click", () => fillPreset(chip.dataset.preset));
  });

  document.querySelectorAll("#profile-segmented button").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.agentProfile = btn.dataset.profile;
      document.querySelectorAll("#profile-segmented button").forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  $("btn-close-drawer").addEventListener("click", closeDrawer);
  $("btn-cancel-drawer").addEventListener("click", closeDrawer);
  $("drawer-backdrop").addEventListener("click", closeDrawer);
  $("new-mandate-form").addEventListener("submit", createMandate);
  $("proposal-form").addEventListener("submit", submitComposerProposal);
  $("btn-run-simulate").addEventListener("click", runWalkthrough);
  $("btn-run-agent").addEventListener("click", runShoppingAgent);
  $("btn-verify-chain").addEventListener("click", () =>
    loadAuditLedger().then(() => toast(state.lastVerify.valid ? "Hash chain verified" : "Tamper detected!", !state.lastVerify.valid))
  );
  $("btn-tamper").addEventListener("click", simulateTamper);
  $("btn-reset-demo").addEventListener("click", resetDemo);

  try {
    const cfg = await api("/api/config");
    state.demoMode = Boolean(cfg.demo_mode);
    if (!state.demoMode) {
      $("btn-reset-demo").classList.add("hidden");
      $("btn-tamper").classList.add("hidden");
    }
    await refreshAll();
  } catch (err) {
    toast(`Initialization failed: ${err.message}`, true);
  }
});
