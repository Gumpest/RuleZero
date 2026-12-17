/* ==========================================================================
   RuleZero — Interactive Visualizations & UI Logic
   ========================================================================== */
(() => {
  const DATA = window.RULEZERO_DATA;
  if (!DATA) return;

  // ---------- Toast Utility ----------
  const toastEl = document.getElementById("toast");
  let toastTimer = null;
  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("show"), 2600);
  }

  // ---------- Mobile Menu ----------
  const navMenuBtn = document.getElementById("navMenuBtn");
  const mobileDrawer = document.getElementById("mobileDrawer");
  if (navMenuBtn && mobileDrawer) {
    navMenuBtn.addEventListener("click", () => {
      const isOpen = mobileDrawer.classList.toggle("open");
      navMenuBtn.setAttribute("aria-expanded", String(isOpen));
    });
    mobileDrawer.querySelectorAll("a").forEach((a) => {
      a.addEventListener("click", () => {
        mobileDrawer.classList.remove("open");
        navMenuBtn.setAttribute("aria-expanded", "false");
      });
    });
  }

  // ---------- Placeholder Link Notice ----------
  document.querySelectorAll("[data-placeholder-link]").forEach((el) => {
    el.addEventListener("click", (e) => {
      if (el.getAttribute("href") === "#") {
        e.preventDefault();
        const label = el.getAttribute("data-placeholder-link");
        showToast(`${label} link coming soon — update href in index.html before deploying.`);
      }
    });
  });

  // ---------- 1. Hero Iconic 3x3 Grid Animation (Matches Video 00:00 & 01:05) ----------
  const HERO_STATES = [
    {
      label: "Input Grid",
      formula: "s = sample(rule, seed)",
      cells: [0, 1, 0, 2, 1, 0, 2, 2, 0]
    },
    {
      label: "Step 1 · Flip Horizontally",
      formula: "s₁ = flip_horizontal(s)",
      cells: [0, 1, 0, 0, 1, 2, 0, 2, 2]
    },
    {
      label: "Step 2 · Swap Colors → Verified y*",
      formula: "y* = swap_colors(s₁, 1 ↔ 2)",
      cells: [0, 2, 0, 0, 2, 1, 0, 1, 1]
    }
  ];

  const heroGrid = document.getElementById("heroGrid");
  const heroStepLabel = document.getElementById("heroStepLabel");
  const heroStepFormula = document.getElementById("heroStepFormula");
  const heroStepPills = document.querySelectorAll("[data-hero-step]");
  const heroAutoBtn = document.getElementById("heroAutoBtn");

  let heroIdx = 0;
  let heroPlaying = true;
  let heroTimer = null;

  if (heroGrid) {
    for (let i = 0; i < 9; i++) {
      const cell = document.createElement("div");
      cell.className = "iconic-cell";
      heroGrid.appendChild(cell);
    }

    function renderHeroState(idx) {
      heroIdx = idx;
      const st = HERO_STATES[idx];
      heroStepLabel.textContent = st.label;
      heroStepFormula.textContent = st.formula;
      const cells = heroGrid.children;
      st.cells.forEach((v, i) => {
        cells[i].className = `iconic-cell c-${v}`;
      });
      heroStepPills.forEach((btn) => {
        btn.classList.toggle("active", Number(btn.dataset.heroStep) === idx);
      });
    }

    function startHeroLoop() {
      clearInterval(heroTimer);
      heroTimer = setInterval(() => {
        if (!heroPlaying) return;
        renderHeroState((heroIdx + 1) % HERO_STATES.length);
      }, 2400);
    }

    heroStepPills.forEach((btn) => {
      btn.addEventListener("click", () => {
        renderHeroState(Number(btn.dataset.heroStep));
        startHeroLoop();
      });
    });

    heroAutoBtn.addEventListener("click", () => {
      heroPlaying = !heroPlaying;
      heroAutoBtn.textContent = heroPlaying ? "Pause" : "Play";
      if (heroPlaying) startHeroLoop();
    });

    renderHeroState(0);
    startHeroLoop();
  }

  // ---------- 2. Video Chapter Controls ----------
  const mainVideo = document.getElementById("mainVideo");
  const chapterBtns = Array.from(document.querySelectorAll(".chapter-btn"));
  if (mainVideo && chapterBtns.length) {
    chapterBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const t = Number(btn.dataset.time || 0);
        mainVideo.currentTime = t;
        mainVideo.play().catch(() => {});
        chapterBtns.forEach((b) => b.classList.toggle("active", b === btn));
      });
    });

    mainVideo.addEventListener("timeupdate", () => {
      const cur = mainVideo.currentTime;
      let activeBtn = chapterBtns[0];
      for (const btn of chapterBtns) {
        if (cur >= Number(btn.dataset.time) - 0.5) activeBtn = btn;
      }
      chapterBtns.forEach((b) => b.classList.toggle("active", b === activeBtn));
    });
  }

  // ---------- 3. Interactive Three Co-Evolving Roles ----------
  const ROLES_INFO = {
    proposer: {
      title: "1. Proposer — Rule Planning",
      colorClass: "accent-lavender",
      desc: "Given a task-family specification F (Logical, Relational, or Geometric) and historical task memory Mₜ containing previously validated rules and their Solver success rates, the Proposer plans a novel, implementable rule ρ with parameter ranges and uniqueness constraints.",
      meta: [
        ["Input", "Family spec F + Task memory Mₜ"],
        ["Output", "Structured JSON rule plan ρ"],
        ["GRPO Reward", "rₚ(ρ) = mean of J child Synthesizer rewards"],
        ["Reliability (R1 → R3)", "94.2% → 96.6% valid plans"]
      ]
    },
    synthesizer: {
      title: "2. Synthesizer — Executable Program Synthesis",
      colorClass: "accent-blue",
      desc: "Conditioned on rule plan ρ, the Synthesizer writes a deterministic Python program p. Executing p with seed z samples a configuration s, computes the verified ground-truth label y* BEFORE rendering, and renders both the visual view xᵛ and its lossless textual mirror xᵗ.",
      meta: [
        ["Input", "Rule plan ρ + family DSL / API"],
        ["Validation", "v_prog · v_inst · v_nov = 1 (replay + novelty)"],
        ["GRPO Reward", "r_G(p) = r_VB(T) if valid, else −1"],
        ["Reliability (R1 → R3)", "93.8% → 96.3% valid code"]
      ]
    },
    solver: {
      title: "3. Solver — Multimodal Visual Reasoning",
      colorClass: "accent-mint",
      desc: "The Solver attempts K = 8 rollouts per view. Textual rollouts evaluate rule solvability (aᵗ) to guide task generation, while ONLY visual trajectories from learnable tasks (0 < aᵛ < 1, balanced across families) update the Solver via GRPO using exact execution-verified correctness.",
      meta: [
        ["Training Input", "Visual view xᵛ only (text excluded)"],
        ["Admissible Tasks", "1/8 ≤ aᵛ ≤ 6/8 (balanced 1:1:1)"],
        ["GRPO Reward", "r_S(ŷ) = ν(ŷ, y*) ∈ {0, 1}"],
        ["Macro-Avg (R0 → R3)", "54.3% → 58.4% (+4.1 pts)"]
      ]
    }
  };

  const roleNodes = document.querySelectorAll(".role-node");
  const roleDetailEl = document.getElementById("roleDetail");

  function renderRoleDetail(key) {
    const info = ROLES_INFO[key];
    if (!info || !roleDetailEl) return;
    roleDetailEl.innerHTML = `
      <div>
        <h4 class="${info.colorClass}">${info.title}</h4>
        <p>${info.desc}</p>
      </div>
      <div class="role-meta-list">
        ${info.meta
          .map(
            ([k, v]) => `
          <div class="role-meta-row">
            <span class="role-meta-key">${k}</span>
            <span class="mono">${v}</span>
          </div>`
          )
          .join("")}
      </div>
    `;
  }

  roleNodes.forEach((node) => {
    node.addEventListener("click", () => {
      const key = node.dataset.role;
      roleNodes.forEach((n) => {
        const active = n === node;
        n.classList.toggle("active", active);
        n.setAttribute("aria-selected", String(active));
      });
      renderRoleDetail(key);
    });
  });
  renderRoleDetail("proposer");

  // Toggle Architecture Fig 3 Drawer
  const toggleArchBtn = document.getElementById("toggleArchBtn");
  const archDrawer = document.getElementById("archDrawer");
  if (toggleArchBtn && archDrawer) {
    toggleArchBtn.addEventListener("click", () => {
      const hidden = archDrawer.hasAttribute("hidden");
      if (hidden) {
        archDrawer.removeAttribute("hidden");
        toggleArchBtn.textContent = "Hide Paper Fig. 3";
      } else {
        archDrawer.setAttribute("hidden", "");
        toggleArchBtn.textContent = "View Paper Fig. 3";
      }
    });
  }

  // ---------- 4. Interactive Modality Mirror Views + Visual Bridging Reward ----------
  const DEFAULT_MIRROR = [0, 1, 0, 2, 1, 0, 2, 2, 0];
  let mirrorCells = [...DEFAULT_MIRROR];

  const mirrorMatrixEl = document.getElementById("mirrorMatrix");
  const mirrorGridEl = document.getElementById("mirrorGrid");
  const resetMirrorBtn = document.getElementById("resetMirrorBtn");
  const sliderAt = document.getElementById("sliderAt");
  const sliderAv = document.getElementById("sliderAv");
  const valAtEl = document.getElementById("valAt");
  const valAvEl = document.getElementById("valAv");
  const mirrorTextPct = document.getElementById("mirrorTextPct");
  const mirrorVisPct = document.getElementById("mirrorVisPct");
  const rewardCurveWrap = document.getElementById("rewardCurveWrap");
  const rewardReadout = document.getElementById("rewardReadout");

  function renderMirror() {
    if (!mirrorMatrixEl || !mirrorGridEl) return;
    const rows = [
      mirrorCells.slice(0, 3),
      mirrorCells.slice(3, 6),
      mirrorCells.slice(6, 9)
    ];
    mirrorMatrixEl.textContent = rows.map((r) => `[ ${r.join("  ")} ]`).join("\n");

    mirrorGridEl.innerHTML = "";
    mirrorCells.forEach((v, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `mirror-cell c-${v}`;
      btn.title = `Cell (${Math.floor(idx / 3) + 1}, ${(idx % 3) + 1}) = ${v} — click to cycle`;
      btn.addEventListener("click", () => {
        mirrorCells[idx] = (mirrorCells[idx] + 1) % 3;
        renderMirror();
      });
      mirrorGridEl.appendChild(btn);
    });
  }

  if (resetMirrorBtn) {
    resetMirrorBtn.addEventListener("click", () => {
      mirrorCells = [...DEFAULT_MIRROR];
      renderMirror();
    });
  }
  renderMirror();

  function renderRewardCurve() {
    if (!sliderAt || !sliderAv || !rewardCurveWrap) return;
    const at = Number(sliderAt.value) / 100;
    const av = Number(sliderAv.value) / 100;
    const gap = Math.max(at - av, 0);
    const reward = 4 * av * gap;
    const peakAv = at / 2;
    const peakReward = at * at;

    valAtEl.textContent = at.toFixed(2);
    valAvEl.textContent = av.toFixed(2);
    if (mirrorTextPct) mirrorTextPct.textContent = `${Math.round(at * 100)}%`;
    if (mirrorVisPct) mirrorVisPct.textContent = `${Math.round(av * 100)}%`;

    // SVG layout matching Frame 02:10 of RuleZero.mp4
    const W = 440, H = 205;
    const padL = 44, padR = 18, padT = 20, padB = 34;
    const pw = W - padL - padR;
    const ph = H - padT - padB;
    const xOf = (v) => padL + v * pw;
    const yOf = (r) => padT + (1 - Math.min(r, 1)) * ph;

    // Build curve path for current at
    const pts = [];
    for (let i = 0; i <= 100; i++) {
      const v = i / 100;
      const r = 4 * v * Math.max(at - v, 0);
      pts.push(`${i === 0 ? "M" : "L"}${xOf(v).toFixed(1)},${yOf(r).toFixed(1)}`);
    }
    const curvePath = pts.join(" ");
    const fillPath = `${curvePath} L${xOf(1).toFixed(1)},${yOf(0).toFixed(1)} L${xOf(0).toFixed(1)},${yOf(0).toFixed(1)} Z`;

    const curX = xOf(av);
    const curY = yOf(reward);
    const pkX = xOf(peakAv);
    const pkY = yOf(peakReward);

    rewardCurveWrap.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" aria-label="Visual Bridging Reward curve">
        <defs>
          <linearGradient id="vbFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#BE6AEF" stop-opacity="0.22"/>
            <stop offset="100%" stop-color="#BE6AEF" stop-opacity="0.0"/>
          </linearGradient>
        </defs>
        <!-- Grid lines -->
        ${[0, 0.5, 1.0]
          .map(
            (tick) => `
          <line x1="${padL}" y1="${yOf(tick)}" x2="${W - padR}" y2="${yOf(tick)}" stroke="rgba(255,255,255,0.1)" stroke-width="1"/>
          <text x="${padL - 8}" y="${yOf(tick) + 4}" text-anchor="end" fill="#A9B3C8" font-size="11" font-family="JetBrains Mono, monospace">${tick.toFixed(1)}</text>
        `
          )
          .join("")}
        ${[0, 0.2, 0.4, 0.6, 0.8, 1.0]
          .map(
            (tick) => `
          <text x="${xOf(tick)}" y="${H - 14}" text-anchor="middle" fill="#A9B3C8" font-size="11" font-family="JetBrains Mono, monospace">${tick.toFixed(1)}</text>
        `
          )
          .join("")}
        <text x="${padL + pw / 2}" y="${H - 1}" text-anchor="middle" fill="#8A95AE" font-size="10.5" font-family="Inter, sans-serif">Visual success aᵛ</text>
        <text x="${padL}" y="12" fill="#A9B3C8" font-size="10.5" font-family="Inter, sans-serif">Reward r_VB</text>

        <!-- Shaded area + parabola -->
        <path d="${fillPath}" fill="url(#vbFill)"/>
        <path d="${curvePath}" fill="none" stroke="#BE6AEF" stroke-width="2.6" stroke-linecap="round"/>

        <!-- Peak marker -->
        ${
          at > 0.04
            ? `
          <line x1="${pkX}" y1="${pkY}" x2="${pkX}" y2="${yOf(0)}" stroke="#5DE4B8" stroke-width="1.2" stroke-dasharray="3 3" opacity="0.7"/>
          <text x="${pkX}" y="${Math.max(pkY - 9, 14)}" text-anchor="middle" fill="#5DE4B8" font-size="10.5" font-family="Inter, sans-serif">Peak aᵛ = ${peakAv.toFixed(2)}</text>
        `
            : ""
        }

        <!-- Current point -->
        <line x1="${curX}" y1="${curY}" x2="${curX}" y2="${yOf(0)}" stroke="#82ACEF" stroke-width="1" opacity="0.45"/>
        <circle cx="${curX}" cy="${curY}" r="6" fill="#5DE4B8" stroke="#05070D" stroke-width="2"/>
      </svg>
    `;

    let statusText = "";
    let statusClass = "accent-mint";
    if (av === 0) {
      statusText = "Zero reward — too hard visually (no successful trajectories for GRPO).";
      statusClass = "accent-coral";
    } else if (av >= at) {
      statusText = "Zero reward — no positive visual gap (aᵛ ≥ aᵗ).";
      statusClass = "muted";
    } else if (Math.abs(av - peakAv) <= 0.1) {
      statusText = "Sweet spot — strong modality gap & rich visual learning signal!";
      statusClass = "accent-mint";
    } else {
      statusText = "Positive visual gap — prioritized for Solver visual training.";
      statusClass = "accent-lavender";
    }

    rewardReadout.innerHTML = `
      <div>
        <span class="muted">Computed Reward</span>
        <div class="mono ${statusClass}" style="font-size:1.15rem; font-weight:500;">r<sub>VB</sub> = ${reward.toFixed(3)}</div>
      </div>
      <div style="text-align:right; max-width:250px; color: var(--text-secondary); font-size:0.78rem; line-height:1.4;">
        ${statusText}
      </div>
    `;
  }

  if (sliderAt && sliderAv) {
    sliderAt.addEventListener("input", renderRewardCurve);
    sliderAv.addEventListener("input", renderRewardCurve);
    renderRewardCurve();
  }

  // ---------- 5. Macro-Average Grouped Bar Chart (Matches Video 02:51) ----------
  function renderMacroBarChart() {
    const container = document.getElementById("macroBarChart");
    if (!container) return;

    const W = 860, H = 290;
    const padL = 48, padR = 24, padT = 36, padB = 46;
    const pw = W - padL - padR;
    const ph = H - padT - padB;
    const yMin = 48, yMax = 64;
    const yOf = (val) => padT + ((yMax - val) / (yMax - yMin)) * ph;

    const methods = [
      { key: "base", color: "#5A6580" },
      { key: "visplay", color: "#BE6AEF" },
      { key: "mmzero", color: "#58D8FB" },
      { key: "rulezero", color: "#5DE4B8" }
    ];

    const groups = DATA.macroAverage;
    const groupWidth = pw / groups.length;
    const barW = 34;
    const barGap = 8;
    const clusterW = methods.length * barW + (methods.length - 1) * barGap;

    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" aria-label="Macro average across Qwen3.5 4B, 9B, and 27B">`;

    // Horizontal grid lines
    for (let tick = 48; tick <= 64; tick += 4) {
      const y = yOf(tick);
      svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(255,255,255,0.1)" stroke-width="1"/>`;
      svg += `<text x="${padL - 10}" y="${y + 4}" text-anchor="end" fill="#A9B3C8" font-size="11.5" font-family="JetBrains Mono, monospace">${tick}</text>`;
    }

    groups.forEach((g, gi) => {
      const cx = padL + gi * groupWidth + groupWidth / 2;
      const startX = cx - clusterW / 2;

      // Gain callout above cluster
      svg += `<text x="${cx}" y="20" text-anchor="middle" fill="#5DE4B8" font-size="13.5" font-weight="500" font-family="JetBrains Mono, monospace">${g.gain} pts</text>`;

      methods.forEach((m, mi) => {
        const val = g[m.key];
        const x = startX + mi * (barW + barGap);
        const y = yOf(val);
        const h = Math.max(yOf(yMin) - y, 2);
        const isRZ = m.key === "rulezero";
        svg += `<rect x="${x}" y="${y}" width="${barW}" height="${h}" rx="4" fill="${m.color}" opacity="${isRZ ? 1 : 0.92}"/>`;
        svg += `<text x="${x + barW / 2}" y="${y - 7}" text-anchor="middle" fill="${isRZ ? "#84D2C0" : "#C2C0CE"}" font-size="11" font-weight="${isRZ ? 600 : 400}" font-family="JetBrains Mono, monospace">${val.toFixed(1)}</text>`;
      });

      svg += `<text x="${cx}" y="${H - 16}" text-anchor="middle" fill="#EEF2FB" font-size="13" font-weight="500" font-family="Inter, sans-serif">${g.scale}</text>`;
    });

    svg += `</svg>`;
    container.innerHTML = svg;
  }
  renderMacroBarChart();

  // ---------- 6. Interactive 17-Benchmark Table (Table 1) ----------
  const benchTable = document.getElementById("benchTable");
  const scaleTabs = document.querySelectorAll("#scaleTabs .seg-btn");
  const domainBtns = document.querySelectorAll("#domainFilters .pill");
  let currentScale = "s9";
  let currentDomain = "all";

  function renderBenchTable() {
    if (!benchTable) return;
    const filtered =
      currentDomain === "all"
        ? DATA.benchmarks
        : DATA.benchmarks.filter((b) => b.domain === currentDomain);

    let html = "";

    if (currentScale === "all") {
      html += `
        <thead>
          <tr>
            <th rowspan="2">Benchmark</th>
            <th colspan="4" style="text-align:center; border-left:1px solid rgba(255,255,255,0.1);">Qwen3.5 4B</th>
            <th colspan="4" style="text-align:center; border-left:1px solid rgba(255,255,255,0.1);">Qwen3.5 9B</th>
            <th colspan="4" style="text-align:center; border-left:1px solid rgba(255,255,255,0.1);">Qwen3.5 27B</th>
          </tr>
          <tr>
            <th style="border-left:1px solid rgba(255,255,255,0.1);">Base</th><th>VisPlay</th><th>MMZero</th><th class="accent-mint">RuleZero</th>
            <th style="border-left:1px solid rgba(255,255,255,0.1);">Base</th><th>VisPlay</th><th>MMZero</th><th class="accent-mint">RuleZero</th>
            <th style="border-left:1px solid rgba(255,255,255,0.1);">Base</th><th>VisPlay</th><th>MMZero</th><th class="accent-mint">RuleZero</th>
          </tr>
        </thead>
        <tbody>
      `;

      let lastDom = "";
      filtered.forEach((b) => {
        if (b.domain !== lastDom) {
          lastDom = b.domain;
          html += `<tr class="domain-sep"><td colspan="13">${b.domain}</td></tr>`;
        }
        const cells = ["s4", "s9", "s27"]
          .map((sk) => {
            const d = b[sk];
            const best = Math.max(d.base, d.visplay, d.mmzero, d.rulezero);
            return `
              <td style="border-left:1px solid rgba(56,55,68,0.65);">${d.base.toFixed(1)}</td>
              <td class="${d.visplay === best ? "best" : ""}">${d.visplay.toFixed(1)}</td>
              <td class="${d.mmzero === best ? "best" : ""}">${d.mmzero.toFixed(1)}</td>
              <td class="col-rz ${d.rulezero === best ? "best" : ""}">${d.rulezero.toFixed(1)}</td>
            `;
          })
          .join("");
        html += `<tr><td>${b.name}</td>${cells}</tr>`;
      });

      if (currentDomain === "all") {
        const [m4, m9, m27] = DATA.macroAverage;
        html += `
          <tr class="avg-row">
            <td>Macro-Average (6 domains)</td>
            <td style="border-left:1px solid rgba(56,55,68,0.65);">${m4.base}</td><td>${m4.visplay}</td><td>${m4.mmzero}</td><td class="col-rz">${m4.rulezero}</td>
            <td style="border-left:1px solid rgba(56,55,68,0.65);">${m9.base}</td><td>${m9.visplay}</td><td>${m9.mmzero}</td><td class="col-rz">${m9.rulezero}</td>
            <td style="border-left:1px solid rgba(56,55,68,0.65);">${m27.base}</td><td>${m27.visplay}</td><td>${m27.mmzero}</td><td class="col-rz">${m27.rulezero}</td>
          </tr>
        `;
      }
      html += `</tbody>`;
    } else {
      const scaleIdx = currentScale === "s4" ? 0 : currentScale === "s9" ? 1 : 2;
      const macro = DATA.macroAverage[scaleIdx];

      html += `
        <thead>
          <tr>
            <th>Benchmark</th>
            <th>Base</th>
            <th>VisPlay</th>
            <th>MMZero</th>
            <th class="accent-mint">RuleZero (Ours)</th>
            <th>Δ vs Base</th>
          </tr>
        </thead>
        <tbody>
      `;

      let lastDom = "";
      filtered.forEach((b) => {
        if (b.domain !== lastDom) {
          lastDom = b.domain;
          html += `<tr class="domain-sep"><td colspan="6">${b.domain}</td></tr>`;
        }
        const d = b[currentScale];
        const best = Math.max(d.base, d.visplay, d.mmzero, d.rulezero);
        const delta = d.rulezero - d.base;
        const deltaStr = `${delta >= 0 ? "+" : ""}${delta.toFixed(1)}`;
        html += `
          <tr>
            <td>${b.name}</td>
            <td class="${d.base === best ? "best" : ""}">${d.base.toFixed(1)}</td>
            <td class="${d.visplay === best ? "best" : ""}">${d.visplay.toFixed(1)}</td>
            <td class="${d.mmzero === best ? "best" : ""}">${d.mmzero.toFixed(1)}</td>
            <td class="col-rz ${d.rulezero === best ? "best" : ""}">${d.rulezero.toFixed(1)}</td>
            <td><span class="delta-pos">${deltaStr}</span></td>
          </tr>
        `;
      });

      if (currentDomain === "all") {
        html += `
          <tr class="avg-row">
            <td>Macro-Average (6 capability domains)</td>
            <td>${macro.base.toFixed(1)}</td>
            <td>${macro.visplay.toFixed(1)}</td>
            <td>${macro.mmzero.toFixed(1)}</td>
            <td class="col-rz">${macro.rulezero.toFixed(1)}</td>
            <td><span class="delta-pos">${macro.gain}</span></td>
          </tr>
        `;
      }
      html += `</tbody>`;
    }

    benchTable.innerHTML = html;
  }

  scaleTabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      currentScale = btn.dataset.scale;
      scaleTabs.forEach((b) => b.classList.toggle("active", b === btn));
      renderBenchTable();
    });
  });

  domainBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      currentDomain = btn.dataset.domain;
      domainBtns.forEach((b) => b.classList.toggle("active", b === btn));
      renderBenchTable();
    });
  });

  renderBenchTable();

  // ---------- 7. Analysis Tabs & Charts ----------
  const analysisTabs = document.querySelectorAll("#analysisTabs .analysis-tab");
  const analysisPanels = document.querySelectorAll(".analysis-panel");
  analysisTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const id = tab.dataset.tab;
      analysisTabs.forEach((t) => {
        const active = t === tab;
        t.classList.toggle("active", active);
        t.setAttribute("aria-selected", String(active));
      });
      analysisPanels.forEach((p) => {
        p.classList.toggle("active", p.id === `panel-${id}`);
      });
    });
  });

  // 7A. Label Error SVG Chart (Matches Video 03:35 & Fig. 6)
  function renderLabelErrorChart() {
    const el = document.getElementById("labelErrorChart");
    if (!el) return;
    const W = 460, H = 220;
    const padL = 42, padR = 22, padT = 22, padB = 38;
    const pw = W - padL - padR;
    const ph = H - padT - padB;
    const ks = DATA.labelError.ks;
    const mv = DATA.labelError.majorityVote;
    const re = DATA.labelError.ruleExecution;

    const xOf = (i) => padL + (i / (ks.length - 1)) * pw;
    const yOf = (v) => padT + ((80 - v) / 80) * ph;

    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" aria-label="Label error comparison">`;
    [0, 20, 40, 60, 80].forEach((t) => {
      const y = yOf(t);
      svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(255,255,255,0.1)" stroke-width="1"/>`;
      svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="#A9B3C8" font-size="11" font-family="JetBrains Mono, monospace">${t}%</text>`;
    });

    // Majority Vote line
    const mvPath = mv.map((v, i) => `${i === 0 ? "M" : "L"}${xOf(i)},${yOf(v)}`).join(" ");
    svg += `<path d="${mvPath}" fill="none" stroke="#FF7E72" stroke-width="2.5"/>`;

    // Rule Execution flat line at 3%
    svg += `<line x1="${xOf(0)}" y1="${yOf(re)}" x2="${xOf(ks.length - 1)}" y2="${yOf(re)}" stroke="#5DE4B8" stroke-width="2.5"/>`;
    svg += `<text x="${xOf(ks.length - 1) - 6}" y="${yOf(re) - 8}" text-anchor="end" fill="#5DE4B8" font-size="11" font-family="JetBrains Mono, monospace">Rule Execution: 3.0%</text>`;

    ks.forEach((k, i) => {
      const x = xOf(i);
      const y = yOf(mv[i]);
      svg += `<circle cx="${x}" cy="${y}" r="4.2" fill="#FF7E72" stroke="#05070D" stroke-width="1.5"/>`;
      svg += `<text x="${x}" y="${y - 9}" text-anchor="middle" fill="#FF7E72" font-size="10.5" font-family="JetBrains Mono, monospace">${mv[i].toFixed(0)}</text>`;
      svg += `<text x="${x}" y="${H - 15}" text-anchor="middle" fill="#A9B3C8" font-size="11" font-family="JetBrains Mono, monospace">${k}</text>`;
    });

    svg += `<text x="${padL + pw / 2}" y="${H - 1}" text-anchor="middle" fill="#8A95AE" font-size="10.5" font-family="Inter, sans-serif">Sampled answers (K)</text>`;
    svg += `</svg>`;
    el.innerHTML = svg;
  }
  renderLabelErrorChart();

  // 7B. Reward Ablation Chart & Mini Table (Matches Video 03:55 & Table 2)
  function renderRewardAblation() {
    const chartEl = document.getElementById("rewardAblationChart");
    const tableEl = document.getElementById("rewardAblationTable");

    if (chartEl) {
      const items = DATA.rewardAblation.slice(1); // Difficulty only, Intermediate, Visual Bridging
      const colors = ["#5A6580", "#BE6AEF", "#5DE4B8"];
      const W = 460, H = 230;
      const padL = 40, padR = 20, padT = 24, padB = 46;
      const pw = W - padL - padR;
      const ph = H - padT - padB;
      const yMin = 54, yMax = 60;
      const yOf = (v) => padT + ((yMax - v) / (yMax - yMin)) * ph;

      let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" aria-label="Reward ablation overall score">`;
      [54, 56, 58, 60].forEach((t) => {
        const y = yOf(t);
        svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(255,255,255,0.1)" stroke-width="1"/>`;
        svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="#A9B3C8" font-size="11" font-family="JetBrains Mono, monospace">${t}</text>`;
      });

      const slotW = pw / items.length;
      const barW = 74;
      items.forEach((it, idx) => {
        const cx = padL + idx * slotW + slotW / 2;
        const y = yOf(it.overall);
        const h = yOf(yMin) - y;
        svg += `<rect x="${cx - barW / 2}" y="${y}" width="${barW}" height="${h}" rx="6" fill="${colors[idx]}"/>`;
        svg += `<text x="${cx}" y="${y - 9}" text-anchor="middle" fill="${idx === 2 ? "#84D2C0" : "#ECEAF2"}" font-size="13" font-weight="500" font-family="JetBrains Mono, monospace">${it.overall.toFixed(1)}</text>`;
        svg += `<text x="${cx}" y="${H - 18}" text-anchor="middle" fill="#C8D2E5" font-size="11.5" font-family="Inter, sans-serif">${it.name.replace(" (Ours)", "")}</text>`;
      });

      svg += `</svg>`;
      chartEl.innerHTML = svg;
    }

    if (tableEl) {
      tableEl.innerHTML = `
        <thead>
          <tr>
            <th>Reward</th><th>Logic</th><th>Math</th><th>Gen.</th><th>Perc.</th><th>Spat.</th><th>Code</th><th>Avg</th>
          </tr>
        </thead>
        <tbody>
          ${DATA.rewardAblation
            .map(
              (r) => `
            <tr class="${r.highlight ? "row-highlight" : ""}">
              <td>${r.name}</td>
              <td>${r.logic.toFixed(1)}</td>
              <td>${r.math.toFixed(1)}</td>
              <td>${r.general.toFixed(1)}</td>
              <td>${r.perception.toFixed(1)}</td>
              <td>${r.spatial.toFixed(1)}</td>
              <td>${r.code.toFixed(1)}</td>
              <td>${r.overall.toFixed(1)}</td>
            </tr>
          `
            )
            .join("")}
        </tbody>
      `;
    }

    const toggleHeatmapBtn = document.getElementById("toggleHeatmapBtn");
    const heatmapDrawer = document.getElementById("heatmapDrawer");
    if (toggleHeatmapBtn && heatmapDrawer) {
      toggleHeatmapBtn.addEventListener("click", () => {
        const hidden = heatmapDrawer.hasAttribute("hidden");
        if (hidden) {
          heatmapDrawer.removeAttribute("hidden");
          toggleHeatmapBtn.textContent = "Hide Analytical Reward Heatmaps (Fig. 8)";
        } else {
          heatmapDrawer.setAttribute("hidden", "");
          toggleHeatmapBtn.textContent = "Show Analytical Reward Heatmaps (Fig. 8)";
        }
      });
    }
  }
  renderRewardAblation();

  // 7C. Iterative Loop Dynamics (Matches Video 04:08 & Fig. 5)
  function renderDynamics() {
    const lineEl = document.getElementById("dynamicsLineChart");
    const cardsEl = document.getElementById("dynamicsCards");

    if (lineEl) {
      const pts = DATA.dynamics.solverRounds;
      const W = 460, H = 225;
      const padL = 42, padR = 26, padT = 26, padB = 38;
      const pw = W - padL - padR;
      const ph = H - padT - padB;
      const yMin = 54, yMax = 60;
      const xOf = (i) => padL + (i / (pts.length - 1)) * pw;
      const yOf = (v) => padT + ((yMax - v) / (yMax - yMin)) * ph;

      let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" aria-label="Solver performance across training rounds">`;
      [54, 56, 58, 60].forEach((t) => {
        const y = yOf(t);
        svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(255,255,255,0.1)" stroke-width="1"/>`;
        svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="#A9B3C8" font-size="11" font-family="JetBrains Mono, monospace">${t}</text>`;
      });

      const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(i)},${yOf(p.score)}`).join(" ");
      svg += `<path d="${d}" fill="none" stroke="#5DE4B8" stroke-width="2.8" stroke-linecap="round"/>`;

      pts.forEach((p, i) => {
        const x = xOf(i), y = yOf(p.score);
        svg += `<circle cx="${x}" cy="${y}" r="5" fill="#5DE4B8" stroke="#05070D" stroke-width="2"/>`;
        svg += `<text x="${x}" y="${y - 11}" text-anchor="middle" fill="#EEF2FB" font-size="12" font-weight="500" font-family="JetBrains Mono, monospace">${p.score.toFixed(1)}</text>`;
        svg += `<text x="${x}" y="${H - 12}" text-anchor="middle" fill="#A9B3C8" font-size="11.5" font-family="Inter, sans-serif">${p.label}</text>`;
      });
      svg += `</svg>`;
      lineEl.innerHTML = svg;
    }

    if (cardsEl) {
      cardsEl.innerHTML = DATA.dynamics.reliability
        .map((r, i) => {
          const c = DATA.dynamics.curriculum[i];
          return `
            <div class="dyn-round-card">
              <div class="dyn-round-title">
                <span>${r.round}</span>
                <span class="mono muted">${r.wallHours}h</span>
              </div>
              <div class="dyn-metric"><span>Valid Plans</span><strong>${r.proposer}%</strong></div>
              <div class="dyn-metric"><span>Valid Code</span><strong>${r.synthesizer}%</strong></div>
              <div class="dyn-metric"><span>Verified Memory</span><strong>${c.memory.toLocaleString()}</strong></div>
              <div class="dyn-metric"><span>Balanced Tasks</span><strong>${c.selected.toLocaleString()}</strong></div>
              <div class="dyn-metric"><span>Task Difficulty</span><strong class="accent-mint">${c.difficulty}%</strong></div>
            </div>
          `;
        })
        .join("");
    }
  }
  renderDynamics();

  // 7D. Synthesizer Evolution Chart (Table 3 & Video 04:16)
  function renderSynthAblation() {
    const el = document.getElementById("synthAblationChart");
    if (!el) return;
    const W = 460, H = 225;
    const padL = 42, padR = 20, padT = 28, padB = 42;
    const pw = W - padL - padR;
    const ph = H - padT - padB;
    const yMin = 58, yMax = 76;
    const yOf = (v) => padT + ((yMax - v) / (yMax - yMin)) * ph;

    const groups = [
      { label: "Visual Math", vals: [61.0, 63.1, 65.0] },
      { label: "Code Generation", vals: [69.7, 70.6, 73.5] }
    ];
    const colors = ["#5A6580", "#BE6AEF", "#5DE4B8"];
    const names = ["Base", "Frozen πᴳ₀", "Co-evolved (Ours)"];

    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" aria-label="Synthesizer evolution ablation">`;
    [60, 65, 70, 75].forEach((t) => {
      const y = yOf(t);
      svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(255,255,255,0.1)" stroke-width="1"/>`;
      svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="#A9B3C8" font-size="11" font-family="JetBrains Mono, monospace">${t}</text>`;
    });

    // Mini legend top-right
    names.forEach((n, idx) => {
      const lx = padL + idx * 124;
      svg += `<rect x="${lx}" y="4" width="9" height="9" rx="2" fill="${colors[idx]}"/>`;
      svg += `<text x="${lx + 14}" y="12.5" fill="#C8D2E5" font-size="10.5" font-family="Inter, sans-serif">${n}</text>`;
    });

    const gW = pw / groups.length;
    const barW = 38;
    const gap = 10;
    const clusterW = 3 * barW + 2 * gap;

    groups.forEach((g, gi) => {
      const cx = padL + gi * gW + gW / 2;
      const sx = cx - clusterW / 2;
      g.vals.forEach((v, vi) => {
        const x = sx + vi * (barW + gap);
        const y = yOf(v);
        const h = yOf(yMin) - y;
        svg += `<rect x="${x}" y="${y}" width="${barW}" height="${h}" rx="5" fill="${colors[vi]}"/>`;
        svg += `<text x="${x + barW / 2}" y="${y - 7}" text-anchor="middle" fill="${vi === 2 ? "#84D2C0" : "#ECEAF2"}" font-size="11.5" font-family="JetBrains Mono, monospace">${v.toFixed(1)}</text>`;
      });
      svg += `<text x="${cx}" y="${H - 14}" text-anchor="middle" fill="#EEF2FB" font-size="12.5" font-weight="500" font-family="Inter, sans-serif">${g.label}</text>`;
    });

    svg += `</svg>`;
    el.innerHTML = svg;
  }
  renderSynthAblation();

  // ---------- 8. Self-Generated Task Gallery & Lightbox ----------
  const galleryGrid = document.getElementById("galleryGrid");
  const galleryFilterBtns = document.querySelectorAll("#galleryFilters .pill");
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightboxImg");
  const lightboxCaption = document.getElementById("lightboxCaption");
  const lightboxClose = document.getElementById("lightboxClose");

  function openLightbox(src, caption) {
    if (!lightbox) return;
    lightboxImg.src = src;
    lightboxImg.alt = caption || "";
    lightboxCaption.textContent = caption || "";
    lightbox.removeAttribute("hidden");
    document.body.style.overflow = "hidden";
  }

  function closeLightbox() {
    if (!lightbox) return;
    lightbox.setAttribute("hidden", "");
    document.body.style.overflow = "";
  }

  if (lightboxClose) lightboxClose.addEventListener("click", closeLightbox);
  if (lightbox) {
    lightbox.addEventListener("click", (e) => {
      if (e.target === lightbox) closeLightbox();
    });
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeLightbox();
  });

  // Bind static zoomable figures (Fig. 3, Fig. 7, Fig. 8)
  document.querySelectorAll(".zoomable-img").forEach((img) => {
    img.addEventListener("click", () => {
      openLightbox(img.src, img.dataset.caption || img.alt);
    });
  });

  function renderGallery(family = "all") {
    if (!galleryGrid) return;
    const list =
      family === "all" ? DATA.cases : DATA.cases.filter((c) => c.family === family);
    galleryGrid.innerHTML = list
      .map(
        (c) => `
      <article class="case-card">
        <div class="case-thumb" data-src="${c.image}" data-caption="${c.id} (${c.tag}) — ${c.title}. ${c.rule}">
          <img src="${c.image}" alt="${c.id}: ${c.title}" loading="lazy" />
        </div>
        <div class="case-body">
          <div class="case-top-row">
            <span class="case-tag tag-${c.family}">${c.id} · ${c.family[0].toUpperCase() + c.family.slice(1)}</span>
            <span class="case-answer mono">Answer: ${c.answer}</span>
          </div>
          <h3 class="case-title">${c.title}</h3>
          <p class="case-rule">${c.rule}</p>
        </div>
      </article>
    `
      )
      .join("");

    galleryGrid.querySelectorAll(".case-thumb").forEach((thumb) => {
      thumb.addEventListener("click", () => {
        openLightbox(thumb.dataset.src, thumb.dataset.caption);
      });
    });
  }

  galleryFilterBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      galleryFilterBtns.forEach((b) => b.classList.toggle("active", b === btn));
      renderGallery(btn.dataset.family);
    });
  });
  renderGallery("all");

  // ---------- 9. Copy BibTeX ----------
  const copyBibtexBtn = document.getElementById("copyBibtexBtn");
  const copyBibtexText = document.getElementById("copyBibtexText");
  const bibtexCode = document.getElementById("bibtexCode");
  if (copyBibtexBtn && bibtexCode) {
    copyBibtexBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(bibtexCode.textContent);
        copyBibtexText.textContent = "Copied ✓";
        showToast("BibTeX copied to clipboard.");
        setTimeout(() => (copyBibtexText.textContent = "Copy BibTeX"), 2000);
      } catch {
        showToast("Select and copy the BibTeX text manually.");
      }
    });
  }
  // ---------- 10. Scroll-Spy for Top Nav & Right Progress Rail ----------
  const spyIds = ["video", "overview", "method", "results", "analysis", "tasks", "bibtex"];
  const navMap = new Map();
  const railMap = new Map();
  spyIds.forEach((id) => {
    const na = document.querySelector(`.nav-links a[href="#${id}"]`);
    const ra = document.querySelector(`.rail a[href="#${id}"]`);
    if (na) navMap.set(id, na);
    if (ra) railMap.set(id, ra);
  });

  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          const id = entry.target.id;
          navMap.forEach((el, k) => el.classList.toggle("active", k === id));
          railMap.forEach((el, k) => el.classList.toggle("active", k === id));
        });
      },
      { rootMargin: "-35% 0px -55% 0px", threshold: 0 }
    );
    spyIds.forEach((id) => {
      const sec = document.getElementById(id);
      if (sec) io.observe(sec);
    });
  }
})();
