// RuleZero — Benchmark, Analysis, and Case Study Data
// All numbers transcribed directly from the paper (Tables 1–6 & Figures 5–17).

window.RULEZERO_DATA = {
  macroAverage: [
    { scale: "Qwen3.5 4B", base: 50.1, visplay: 52.1, mmzero: 51.4, rulezero: 53.3, gain: "+3.2" },
    { scale: "Qwen3.5 9B", base: 54.3, visplay: 55.6, mmzero: 55.9, rulezero: 58.4, gain: "+4.1" },
    { scale: "Qwen3.5 27B", base: 57.2, visplay: 57.4, mmzero: 58.7, rulezero: 60.9, gain: "+3.7" }
  ],

  benchmarks: [
    // Visual Logic Reasoning
    { domain: "Visual Logic Reasoning", name: "LogicVista",
      s4:  { base: 69.7, visplay: 72.0, mmzero: 70.2, rulezero: 70.9 },
      s9:  { base: 73.2, visplay: 75.0, mmzero: 75.5, rulezero: 77.2 },
      s27: { base: 61.6, visplay: 62.0, mmzero: 63.6, rulezero: 67.0 } },
    { domain: "Visual Logic Reasoning", name: "VisuLogic",
      s4:  { base: 25.9, visplay: 27.7, mmzero: 27.2, rulezero: 28.1 },
      s9:  { base: 28.0, visplay: 29.8, mmzero: 29.4, rulezero: 32.2 },
      s27: { base: 27.6, visplay: 28.2, mmzero: 28.9, rulezero: 30.8 } },
    { domain: "Visual Logic Reasoning", name: "MARVEL",
      s4:  { base: 39.5, visplay: 42.5, mmzero: 41.2, rulezero: 42.5 },
      s9:  { base: 46.0, visplay: 47.2, mmzero: 48.1, rulezero: 51.1 },
      s27: { base: 54.7, visplay: 54.6, mmzero: 56.5, rulezero: 57.9 } },

    // Visual Math
    { domain: "Visual Math", name: "WeMath",
      s4:  { base: 74.4, visplay: 76.0, mmzero: 77.2, rulezero: 77.4 },
      s9:  { base: 78.5, visplay: 80.3, mmzero: 81.0, rulezero: 82.4 },
      s27: { base: 77.8, visplay: 78.2, mmzero: 80.1, rulezero: 83.8 } },
    { domain: "Visual Math", name: "MathVerse",
      s4:  { base: 28.0, visplay: 29.6, mmzero: 30.5, rulezero: 31.9 },
      s9:  { base: 27.1, visplay: 30.2, mmzero: 32.1, rulezero: 33.6 },
      s27: { base: 33.3, visplay: 35.2, mmzero: 39.2, rulezero: 39.7 } },
    { domain: "Visual Math", name: "MathVista",
      s4:  { base: 72.2, visplay: 73.8, mmzero: 73.5, rulezero: 74.8 },
      s9:  { base: 77.3, visplay: 76.9, mmzero: 77.1, rulezero: 79.0 },
      s27: { base: 77.4, visplay: 75.8, mmzero: 77.0, rulezero: 79.6 } },

    // General Visual Understanding
    { domain: "General Visual Understanding", name: "MMMU",
      s4:  { base: 68.3, visplay: 70.1, mmzero: 69.4, rulezero: 71.1 },
      s9:  { base: 71.0, visplay: 73.2, mmzero: 73.8, rulezero: 76.3 },
      s27: { base: 76.1, visplay: 77.1, mmzero: 78.6, rulezero: 77.4 } },
    { domain: "General Visual Understanding", name: "MMMU-Pro",
      s4:  { base: 66.1, visplay: 67.3, mmzero: 65.6, rulezero: 67.6 },
      s9:  { base: 70.0, visplay: 71.8, mmzero: 72.3, rulezero: 74.1 },
      s27: { base: 76.4, visplay: 77.9, mmzero: 77.0, rulezero: 77.6 } },
    { domain: "General Visual Understanding", name: "HallusionBench",
      s4:  { base: 61.2, visplay: 64.5, mmzero: 63.0, rulezero: 64.8 },
      s9:  { base: 62.2, visplay: 63.2, mmzero: 64.5, rulezero: 65.6 },
      s27: { base: 63.9, visplay: 63.7, mmzero: 66.5, rulezero: 64.9 } },

    // Comprehensive Perception
    { domain: "Comprehensive Perception", name: "BabyVision",
      s4:  { base: 17.3, visplay: 19.6, mmzero: 18.0, rulezero: 20.9 },
      s9:  { base: 24.7, visplay: 26.2, mmzero: 24.1, rulezero: 28.4 },
      s27: { base: 33.8, visplay: 33.2, mmzero: 34.1, rulezero: 37.7 } },
    { domain: "Comprehensive Perception", name: "PerceptionBench",
      s4:  { base: 32.6, visplay: 35.6, mmzero: 33.8, rulezero: 35.3 },
      s9:  { base: 35.9, visplay: 37.6, mmzero: 36.5, rulezero: 40.3 },
      s27: { base: 44.8, visplay: 45.1, mmzero: 45.3, rulezero: 45.6 } },

    // Spatial Intelligence
    { domain: "Spatial Intelligence", name: "ERQA",
      s4:  { base: 33.8, visplay: 35.9, mmzero: 35.5, rulezero: 38.3 },
      s9:  { base: 42.5, visplay: 43.2, mmzero: 43.9, rulezero: 44.9 },
      s27: { base: 34.3, visplay: 33.8, mmzero: 35.6, rulezero: 38.5 } },
    { domain: "Spatial Intelligence", name: "DA-2K",
      s4:  { base: 71.6, visplay: 73.3, mmzero: 72.2, rulezero: 77.7 },
      s9:  { base: 70.5, visplay: 72.1, mmzero: 72.4, rulezero: 74.6 },
      s27: { base: 53.8, visplay: 54.2, mmzero: 55.6, rulezero: 64.1 } },
    { domain: "Spatial Intelligence", name: "MMSIBench",
      s4:  { base: 27.5, visplay: 29.6, mmzero: 27.9, rulezero: 32.2 },
      s9:  { base: 30.9, visplay: 32.3, mmzero: 32.5, rulezero: 36.9 },
      s27: { base: 35.1, visplay: 35.3, mmzero: 36.6, rulezero: 39.4 } },

    // Code Generation
    { domain: "Code Generation", name: "HumanEvalPlus",
      s4:  { base: 75.6, visplay: 76.1, mmzero: 76.3, rulezero: 77.4 },
      s9:  { base: 81.1, visplay: 81.7, mmzero: 82.3, rulezero: 83.5 },
      s27: { base: 91.5, visplay: 91.6, mmzero: 92.7, rulezero: 92.1 } },
    { domain: "Code Generation", name: "MBPPPlus",
      s4:  { base: 58.3, visplay: 59.8, mmzero: 61.7, rulezero: 63.5 },
      s9:  { base: 63.5, visplay: 64.8, mmzero: 65.2, rulezero: 66.2 },
      s27: { base: 73.0, visplay: 73.6, mmzero: 74.6, rulezero: 79.8 } },
    { domain: "Code Generation", name: "LiveCodeBench",
      s4:  { base: 55.4, visplay: 56.9, mmzero: 56.1, rulezero: 57.7 },
      s9:  { base: 64.7, visplay: 63.7, mmzero: 64.3, rulezero: 70.4 },
      s27: { base: 76.0, visplay: 74.3, mmzero: 75.5, rulezero: 78.6 } }
  ],

  dynamics: {
    solverRounds: [
      { label: "Base", score: 54.3 },
      { label: "Round 1", score: 56.2 },
      { label: "Round 2", score: 57.8 },
      { label: "Round 3", score: 58.4 }
    ],
    reliability: [
      { round: "Round 1", proposer: 94.2, synthesizer: 93.8, wallHours: 7.4 },
      { round: "Round 2", proposer: 96.0, synthesizer: 95.6, wallHours: 5.2 },
      { round: "Round 3", proposer: 96.6, synthesizer: 96.3, wallHours: 3.9 }
    ],
    curriculum: [
      { round: "Round 1", memory: 3422, selected: 1272, difficulty: 39.4 },
      { round: "Round 2", memory: 6364, selected: 1185, difficulty: 40.0 },
      { round: "Round 3", memory: 9065, selected: 741, difficulty: 41.7 }
    ]
  },

  labelError: {
    ks: [1, 2, 4, 8, 16, 32],
    majorityVote: [68.0, 68.0, 59.0, 62.0, 62.0, 65.0],
    ruleExecution: 3.0
  },

  rewardAblation: [
    { name: "Baseline", formula: "Base Qwen3.5-9B", logic: 49.1, math: 61.0, general: 67.7, perception: 30.3, spatial: 48.0, code: 69.7, overall: 54.3 },
    { name: "Difficulty only", formula: "1 − a (AbsoluteZero)", logic: 51.0, math: 63.7, general: 70.6, perception: 32.1, spatial: 49.7, code: 71.9, overall: 56.5 },
    { name: "Intermediate difficulty", formula: "4a[1 − a] (VisPlay)", logic: 52.1, math: 64.3, general: 70.8, perception: 32.9, spatial: 50.5, code: 72.2, overall: 57.1 },
    { name: "Visual Bridging (Ours)", formula: "4aᵛ[aᵗ − aᵛ]₊", logic: 53.5, math: 65.0, general: 72.0, perception: 34.4, spatial: 52.1, code: 73.5, overall: 58.4, highlight: true }
  ],

  synthesizerAblation: [
    { config: "Base model", math: 61.0, code: 69.7 },
    { config: "Frozen Synthesizer πᴳ₀", math: 63.1, code: 70.6 },
    { config: "Co-evolved Synthesizer πᴳₜ (Ours)", math: 65.0, code: 73.5, highlight: true }
  ],

  cases: [
    {
      id: "L1", family: "logical", title: "Reflect across the unique full-row axis",
      tag: "Logical · Grid Transform", answer: "9×5 grid",
      rule: "Identify the unique full-row axis and reflect all colored cells across it.",
      verification: "8/8 pairs change; 8 unique inputs and 8 unique outputs; 4 hidden validation pairs.",
      image: "assets/figures/case_L1.png"
    },
    {
      id: "L2", family: "logical", title: "Extend the four-cell border one step outward",
      tag: "Logical · Grid Transform", answer: "5×5 grid",
      rule: "Expand the four-cell colored border outward by one grid step while preserving inner structure.",
      verification: "8/8 pairs change; 8 unique inputs and 8 unique outputs; deterministic replay verified.",
      image: "assets/figures/case_L2.png"
    },
    {
      id: "L3", family: "logical", title: "Drop the movable cell until wall or boundary",
      tag: "Logical · Grid Transform", answer: "10×6 grid",
      rule: "Apply gravity to the movable cell until it collides with a wall segment or the grid boundary.",
      verification: "6/8 pairs change; 8 unique inputs and 8 unique outputs across seeded dimensions.",
      image: "assets/figures/case_L3.png"
    },
    {
      id: "R1", family: "relational", title: "Center-single matrix completion",
      tag: "Relational · 3×3 Matrix", answer: "Option H",
      rule: "Component type progresses (+1) and mesh count progresses (+1) across each row; size and color remain constant.",
      verification: "Unique unmodified candidate; 4 validation seeds produce distinct answers (H/B/H/C).",
      image: "assets/figures/case_R1.png"
    },
    {
      id: "R2", family: "relational", title: "Distribute-nine matrix completion",
      tag: "Relational · 3×3 Matrix", answer: "Option A",
      rule: "Size follows an arithmetic rule (−1) with mesh progression (−1); number, position, type, and color stay constant.",
      verification: "8 visually distinct candidates; independent rule checks recover unique index A.",
      image: "assets/figures/case_R2.png"
    },
    {
      id: "R3", family: "relational", title: "In-distribute-four / out-center-single",
      tag: "Relational · 3×3 Matrix", answer: "Option E",
      rule: "Dual components follow distribute-three in type with opposite size progressions (−1 / +1) and distribute-three mesh count.",
      verification: "Unique valid choice across 8 candidates; 4 validation seeds verified (E/B/H/C).",
      image: "assets/figures/case_R3.png"
    },
    {
      id: "G1", family: "geometric", title: "Rectangle area with hidden affine rule",
      tag: "Geometric · Diagram", answer: "23",
      rule: "Compute rectangle area m, then apply hidden affine mapping y = 3m − 7. Query: m = 10 → 23.",
      verification: "Style-invariance check (blue → green changes all images while answers stay fixed).",
      image: "assets/figures/case_G1.png"
    },
    {
      id: "G2", family: "geometric", title: "Sum of four bars with hidden affine rule",
      tag: "Geometric · Bar Chart", answer: "83",
      rule: "Sum the four bar heights m, then apply y = 3m + 8. Query: 6+7+7+5 = 25 → 83.",
      verification: "4 distinct seed bundles; style check (orange → purple) preserves exact integer label.",
      image: "assets/figures/case_G2.png"
    },
    {
      id: "G3", family: "geometric", title: "Line value at the marked point",
      tag: "Geometric · Coordinate Graph", answer: "6",
      rule: "Read coordinate line value m at marked point Q, then apply y = −3m + 9. Query: m = 1 → 6.",
      verification: "Deterministic specification and bundle hash across 4 validation seeds.",
      image: "assets/figures/case_G3.png"
    }
  ]
};
