import React, { useState, useRef, useEffect, useCallback } from 'react';

// ─── Types ───────────────────────────────────────────────────────────────────

interface IconProps {
  d: string | string[];
  size?: number;
  style?: React.CSSProperties;
  className?: string;
}

interface FormState {
  patientName: string;
  stepLength: string;
  strideLength: string;
  cadence: string;
  walkingSpeed: string;
  stancePhase: string;
  swingPhase: string;
  doubleSupport: string;
  hipFlexion: string;
  kneeFlexion: string;
  ankleDorsiflexion: string;
  pelvicTilt: string;
  trunkLean: string;
  stepWidth: string;
  footProgression: string;
  age: string;
  weight: string;
  height: string;
}

interface Deviation {
  label: string;
  value: string | number;
  normal_range: string;
  severity: 'critical' | 'moderate' | 'mild' | 'normal';
  status: 'above_normal' | 'below_normal';
  deviation_pct: string | number;
}

interface Recommendation {
  priority: 'urgent' | 'high' | 'moderate' | 'routine';
  category: string;
  finding: string;
  action: string;
}

interface DiagnosisResult {
  patient_info: {
    patient_name: string;
    patient_id: string;
    trial_number: string | number;
    analysis_date: string;
  };
  diagnosis: {
    classification: string;
    severity: string;
    confidence: string;
    ml_confidence_category: string;
    risk_level: string;
  };
  probabilities: Record<string, number>;
  parameter_analysis: {
    normal_parameters: number;
    abnormal_parameters: number;
    critical_deviations: number;
    deviations: Deviation[];
  };
  validation: {
    agreement: boolean;
    note: string;
  };
  gait_parameters: Record<string, Record<string, string | number | undefined>>;
  clinical_recommendations: Recommendation[];
}

interface BatchResultItem {
  sample_id: string | number;
  patient_name: string;
  diagnosis: string;
  risk_level: string;
  confidence: number;
}

interface BatchResult {
  summary: {
    total_samples: number;
    average_confidence: number;
  };
  results: BatchResultItem[];
}

type AnalysisResult = DiagnosisResult | BatchResult | null;

interface HistoryItem {
  id: string | number;
  patient_name: string;
  patient_id: string;
  trial_number: string | number;
  timestamp: string;
  diagnosis: string;
  severity: string;
  risk_level: string;
  confidence: string;
  full_result?: DiagnosisResult;
  form_inputs?: Record<string, string>;
}

interface ConfirmState {
  id: string | number;
  name: string;
}

interface FieldDef {
  name: keyof FormState;
  label: string;
  unit: string;
  key: string;
}

interface FieldGroup {
  label: string;
  color: string;
  fields: FieldDef[];
}

// ── NEW: Multi-Modal types ───────────────────────────────────────────────────
interface MultiModalData {
  patientName: string;
  brainScan?: File;
  bodyImage?: File;
  gaitVideo?: File;
}

interface MultiModalAnalysisResult {
  patient_info?: { patient_name: string; analysis_date: string };
  ensemble_prediction?: { classification: string; confidence: string; modalities_used?: string[] };
  modality_predictions?: {
    gait_parameters?: { class: string; confidence: number };
    brain_scan?: { class: string; confidence: number; affected_regions?: string[] };
    body_image?: { class: string; confidence: number; abnormalities?: string[] };
    video?: { class: string; confidence: number; temporal_analysis?: Record<string, string | number> };
  };
  clinical_recommendations?: Recommendation[];
}

type NavMode = 'single' | 'batch' | 'history' | 'multimodal';

// ─── Icon Component ──────────────────────────────────────────────────────────

const Icon: React.FC<IconProps> = ({ d, size = 20, style, className }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 24 24"
    fill="none"
    stroke="currentColor"
    strokeWidth={2}
    strokeLinecap="round"
    strokeLinejoin="round"
    style={style}
    className={className}
  >
    {Array.isArray(d)
      ? d.map((p, i) => <path key={i} d={p} />)
      : <path d={d} />}
  </svg>
);

// ─── Icons ───────────────────────────────────────────────────────────────────

const icons: Record<string, string | string[]> = {
  activity:   'M13 10V3L4 14h7v7l9-11h-7z',
  users:      ['M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2', 'M23 21v-2a4 4 0 0 0-3-3.87', 'M16 3.13a4 4 0 0 1 0 7.75', 'M9 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8z'],
  clock:      ['M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20z', 'M12 6v6l4 2'],
  alert:      ['M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z', 'M12 9v4', 'M12 17h.01'],
  info:       ['M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20z', 'M12 16v-4', 'M12 8h.01'],
  trending:   'M23 6l-9.5 9.5-5-5L1 18',
  upload:     ['M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4', 'M17 8l-5-5-5 5', 'M12 3v12'],
  file:       ['M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z', 'M14 2v6h6', 'M16 13H8m8 4H8m2-8H8'],
  trash:      ['M3 6h18', 'M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6', 'M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2'],
  eye:        ['M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z', 'M12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6z'],
  check:      'M20 6L9 17l-5-5',
  x:          'M18 6L6 18M6 6l12 12',
  chevron:    'M19 9l-7 7-7-7',
  warning:    ['M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z', 'M12 9v4', 'M12 17h.01'],
  arrowRight: ['M5 12h14', 'M12 5l7 7-7 7'],
  // NEW icon for multi-modal nav
  layers:     ['M12 2L2 7l10 5 10-5-10-5z', 'M2 17l10 5 10-5', 'M2 12l10 5 10-5'],
};

// ─── Styles ──────────────────────────────────────────────────────────────────

const styles = `
  @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=IBM+Plex+Mono:wght@400;500&family=Inter:wght@400;500;600&display=swap');

  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  :root {
    --bg:        #0a0e1a;
    --surface:   #111827;
    --surface2:  #1a2235;
    --border:    #1e2d45;
    --border2:   #243450;
    --accent:    #00d4ff;
    --accent2:   #0099cc;
    --green:     #00e676;
    --yellow:    #ffd600;
    --orange:    #ff9100;
    --red:       #ff1744;
    --violet:    #aa00ff;
    --text:      #e8edf5;
    --muted:     #6b7fa3;
    --card-bg:   rgba(17,24,39,0.8);
  }

  body { background: var(--bg); color: var(--text); font-family: 'Inter', sans-serif; min-height: 100vh; }

  .app { min-height: 100vh; background: var(--bg); }

  .header {
    background: linear-gradient(135deg, #0d1528 0%, #111827 50%, #0a1020 100%);
    border-bottom: 1px solid var(--border);
    padding: 24px 40px;
    display: flex; align-items: center; gap: 20px;
    position: sticky; top: 0; z-index: 100;
    backdrop-filter: blur(10px);
  }
  .header-logo {
    width: 48px; height: 48px;
    background: linear-gradient(135deg, var(--accent), var(--violet));
    border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    flex-shrink: 0;
  }
  .header-text h1 { font-family: 'Syne', sans-serif; font-size: 20px; font-weight: 800; letter-spacing: -0.3px; }
  .header-text p  { font-size: 12px; color: var(--muted); margin-top: 2px; font-family: 'IBM Plex Mono', monospace; }
  .header-badge {
    margin-left: auto; font-family: 'IBM Plex Mono', monospace;
    font-size: 11px; padding: 4px 12px;
    border: 1px solid var(--accent); color: var(--accent); border-radius: 20px;
  }

  .main { display: flex; height: calc(100vh - 89px); overflow: hidden; }

  .sidebar {
    width: 220px; flex-shrink: 0;
    background: var(--surface); border-right: 1px solid var(--border);
    padding: 24px 0; display: flex; flex-direction: column; gap: 4px;
  }
  .sidebar-label { font-size: 10px; font-weight: 600; color: var(--muted); letter-spacing: 1px; text-transform: uppercase; padding: 0 20px 8px; }
  .nav-item {
    display: flex; align-items: center; gap: 12px;
    padding: 11px 20px; cursor: pointer; font-size: 14px;
    color: var(--muted); border-left: 3px solid transparent; transition: all 0.15s;
  }
  .nav-item:hover { color: var(--text); background: var(--surface2); }
  .nav-item.active { color: var(--accent); background: rgba(0,212,255,0.07); border-left-color: var(--accent); }
  .nav-badge {
    margin-left: auto; background: var(--surface2); color: var(--muted);
    font-size: 11px; font-family: 'IBM Plex Mono', monospace;
    padding: 1px 7px; border-radius: 10px; border: 1px solid var(--border);
  }
  .nav-item.active .nav-badge { background: rgba(0,212,255,0.15); color: var(--accent); border-color: rgba(0,212,255,0.3); }

  .content { flex: 1; overflow-y: auto; padding: 32px 40px; }
  .content::-webkit-scrollbar { width: 6px; }
  .content::-webkit-scrollbar-track { background: var(--surface); }
  .content::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 3px; }

  .section-title { font-family: 'Syne', sans-serif; font-size: 22px; font-weight: 700; margin-bottom: 6px; }
  .section-sub   { font-size: 13px; color: var(--muted); margin-bottom: 28px; }

  .form-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 20px; margin-bottom: 28px; }
  .param-card { background: var(--card-bg); border: 1px solid var(--border); border-radius: 14px; padding: 20px; backdrop-filter: blur(4px); }
  .param-card-header { display: flex; align-items: center; gap: 10px; margin-bottom: 16px; }
  .param-card-icon { width: 34px; height: 34px; border-radius: 9px; display: flex; align-items: center; justify-content: center; flex-shrink: 0; }
  .icon-spatial   { background: rgba(0,212,255,0.12);  color: var(--accent); }
  .icon-temporal  { background: rgba(0,230,118,0.12);  color: var(--green); }
  .icon-kinematic { background: rgba(255,145,0,0.12);  color: var(--orange); }
  .icon-demo      { background: rgba(170,0,255,0.12);  color: var(--violet); }
  .param-card-title { font-family: 'Syne', sans-serif; font-size: 14px; font-weight: 700; }
  .param-card-count { font-family: 'IBM Plex Mono', monospace; font-size: 11px; color: var(--muted); margin-left: auto; }

  .field { margin-bottom: 14px; }
  .field:last-child { margin-bottom: 0; }
  .field label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 6px; font-weight: 500; }
  .field input {
    width: 100%; background: var(--surface2); border: 1px solid var(--border);
    border-radius: 8px; color: var(--text); font-size: 14px;
    font-family: 'IBM Plex Mono', monospace; padding: 8px 12px; outline: none;
    transition: border 0.15s, box-shadow 0.15s;
  }
  .field input:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(0,212,255,0.12); }
  .field input::placeholder { color: var(--border2); }

  .patient-field { margin-bottom: 24px; }
  .patient-field input {
    background: var(--surface2); border: 1px solid var(--border); border-radius: 10px;
    color: var(--text); font-size: 16px; padding: 12px 16px; width: 100%; max-width: 480px;
    outline: none; transition: border 0.15s, box-shadow 0.15s; font-family: 'Inter', sans-serif;
  }
  .patient-field input:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(0,212,255,0.12); }
  .patient-field label { font-size: 13px; color: var(--muted); margin-bottom: 8px; display: block; font-weight: 500; }
  .patient-field small { display: block; margin-top: 6px; font-size: 11px; color: var(--muted); font-family: 'IBM Plex Mono', monospace; }

  .btn {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 10px 20px; border-radius: 10px; border: none;
    font-size: 14px; font-weight: 600; cursor: pointer; transition: all 0.15s;
  }
  .btn-primary { background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #000; box-shadow: 0 4px 20px rgba(0,212,255,0.3); }
  .btn-primary:hover:not(:disabled) { transform: translateY(-1px); box-shadow: 0 6px 28px rgba(0,212,255,0.4); }
  .btn-primary:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }
  .btn-secondary { background: var(--surface2); color: var(--text); border: 1px solid var(--border); }
  .btn-secondary:hover { border-color: var(--border2); background: var(--border); }
  .btn-ghost { background: transparent; color: var(--muted); padding: 6px 10px; }
  .btn-ghost:hover { color: var(--text); background: var(--surface2); }
  .btn-danger { background: rgba(255,23,68,0.15); color: var(--red); border: 1px solid rgba(255,23,68,0.3); }
  .btn-danger:hover { background: rgba(255,23,68,0.25); }

  .analyze-row { display: flex; gap: 12px; align-items: center; padding: 24px 0 4px; border-top: 1px solid var(--border); flex-wrap: wrap; }
  .sample-note { font-size: 12px; color: var(--muted); font-family: 'IBM Plex Mono', monospace; }

  .results-wrap { animation: fadeUp 0.3s ease; }
  @keyframes fadeUp { from { opacity:0; transform:translateY(16px); } to { opacity:1; transform:translateY(0); } }

  .diagnosis-hero {
    border-radius: 16px; padding: 28px; margin-bottom: 24px;
    position: relative; overflow: hidden; border: 1px solid var(--border);
  }
  .diagnosis-hero::before {
    content: ''; position: absolute; inset: 0; opacity: 0.06;
    background: radial-gradient(ellipse at 0% 0%, currentColor 0%, transparent 70%);
    pointer-events: none;
  }
  .dh-normal   { background: linear-gradient(135deg,rgba(0,230,118,.08),rgba(0,230,118,.02)); border-color: rgba(0,230,118,.3); color: var(--green); }
  .dh-mild     { background: linear-gradient(135deg,rgba(255,214,0,.08),rgba(255,214,0,.02));  border-color: rgba(255,214,0,.3);  color: var(--yellow); }
  .dh-moderate { background: linear-gradient(135deg,rgba(255,145,0,.08),rgba(255,145,0,.02)); border-color: rgba(255,145,0,.3); color: var(--orange); }
  .dh-severe   { background: linear-gradient(135deg,rgba(255,23,68,.08),rgba(255,23,68,.02));  border-color: rgba(255,23,68,.3);  color: var(--red); }

  .dh-top { display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 20px; gap: 16px; }
  .dh-label { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 1.2px; opacity: 0.8; margin-bottom: 6px; }
  .dh-title { font-family: 'Syne', sans-serif; font-size: 28px; font-weight: 800; color: var(--text); }
  .dh-meta { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px; }
  .dh-badge { font-family: 'IBM Plex Mono', monospace; font-size: 12px; padding: 5px 12px; border-radius: 20px; border: 1px solid currentColor; opacity: 0.9; }
  .dh-risk-pill {
    font-size: 13px; font-weight: 700; padding: 8px 18px; border-radius: 24px;
    background: rgba(0,0,0,0.3); border: 1px solid currentColor;
    text-align: center; min-width: 130px; flex-shrink: 0;
  }
  .dh-risk-sub { font-size: 10px; opacity: 0.7; font-family: 'IBM Plex Mono', monospace; margin-top: 2px; }

  .prob-grid { display: grid; grid-template-columns: repeat(2,1fr); gap: 14px; }
  .prob-header { display: flex; justify-content: space-between; margin-bottom: 6px; }
  .prob-name { font-size: 12px; font-weight: 600; }
  .prob-val  { font-family: 'IBM Plex Mono', monospace; font-size: 12px; color: var(--muted); }
  .prob-track { height: 6px; background: var(--surface2); border-radius: 3px; overflow: hidden; }
  .prob-fill  { height: 100%; border-radius: 3px; transition: width 0.8s cubic-bezier(.4,0,.2,1); }
  .pf-normal   { background: var(--green); }
  .pf-mild     { background: var(--yellow); }
  .pf-moderate { background: var(--orange); }
  .pf-severe   { background: var(--red); }

  .results-cols { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 20px; }
  @media(max-width:900px) { .results-cols { grid-template-columns: 1fr; } }

  .rcard { background: var(--card-bg); border: 1px solid var(--border); border-radius: 14px; padding: 22px; }
  .rcard-title {
    font-family: 'Syne', sans-serif; font-size: 14px; font-weight: 700;
    margin-bottom: 16px; display: flex; align-items: center; gap: 8px;
    padding-bottom: 12px; border-bottom: 1px solid var(--border);
  }

  .deviation-list { display: flex; flex-direction: column; gap: 10px; }
  .deviation-item { display: flex; align-items: center; gap: 12px; padding: 10px 14px; border-radius: 9px; background: var(--surface2); border: 1px solid var(--border); }
  .dev-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
  .dev-critical { background: var(--red);    box-shadow: 0 0 8px rgba(255,23,68,0.6); }
  .dev-moderate { background: var(--orange); box-shadow: 0 0 8px rgba(255,145,0,0.5); }
  .dev-mild     { background: var(--yellow); box-shadow: 0 0 8px rgba(255,214,0,0.4); }
  .dev-normal   { background: var(--green); }
  .dev-info { flex: 1; min-width: 0; }
  .dev-name  { font-size: 13px; font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .dev-range { font-size: 11px; color: var(--muted); font-family: 'IBM Plex Mono', monospace; margin-top: 2px; }
  .dev-value { font-family: 'IBM Plex Mono', monospace; font-size: 13px; font-weight: 500; text-align: right; flex-shrink: 0; }
  .dev-pct   { font-size: 10px; color: var(--muted); text-align: right; }
  .dev-above { color: var(--red); }
  .dev-below { color: var(--orange); }

  .rec-list { display: flex; flex-direction: column; gap: 12px; }
  .rec-item { border-radius: 11px; padding: 14px 16px; border-left: 3px solid; }
  .rec-urgent   { background: rgba(255,23,68,0.07);  border-color: var(--red); }
  .rec-high     { background: rgba(255,145,0,0.07);  border-color: var(--orange); }
  .rec-moderate { background: rgba(255,214,0,0.07);  border-color: var(--yellow); }
  .rec-routine  { background: rgba(0,230,118,0.07);  border-color: var(--green); }
  .rec-header { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; }
  .rec-priority { font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.8px; padding: 2px 8px; border-radius: 10px; font-family: 'IBM Plex Mono', monospace; }
  .rp-urgent   { background: rgba(255,23,68,0.2);  color: var(--red); }
  .rp-high     { background: rgba(255,145,0,0.2);  color: var(--orange); }
  .rp-moderate { background: rgba(255,214,0,0.2);  color: var(--yellow); }
  .rp-routine  { background: rgba(0,230,118,0.2);  color: var(--green); }
  .rec-category { font-size: 12px; font-weight: 600; color: var(--text); }
  .rec-finding  { font-size: 12px; color: var(--muted); margin-bottom: 8px; font-style: italic; }
  .rec-action   { font-size: 13px; color: var(--text); line-height: 1.5; }
  .rec-action-inner { display: flex; align-items: flex-start; gap: 6px; }
  .rec-action-inner svg { flex-shrink: 0; margin-top: 3px; color: var(--accent); }

  .params-table { display: flex; flex-direction: column; gap: 6px; }
  .param-row { display: flex; justify-content: space-between; align-items: center; padding: 7px 0; border-bottom: 1px solid var(--border); }
  .param-row:last-child { border-bottom: none; }
  .param-name { font-size: 12px; color: var(--muted); }
  .param-val  { font-family: 'IBM Plex Mono', monospace; font-size: 13px; font-weight: 500; }

  .validation-notice { padding: 12px 16px; border-radius: 10px; display: flex; align-items: flex-start; gap: 10px; font-size: 13px; margin-bottom: 20px; }
  .vn-agree    { background: rgba(0,230,118,0.08); border: 1px solid rgba(0,230,118,0.25); color: var(--green); }
  .vn-disagree { background: rgba(255,214,0,0.08); border: 1px solid rgba(255,214,0,0.25); color: var(--yellow); }

  .history-grid { display: flex; flex-direction: column; gap: 12px; }
  .history-card {
    background: var(--card-bg); border: 1px solid var(--border);
    border-radius: 12px; padding: 18px 20px;
    display: flex; align-items: center; gap: 16px; transition: border-color 0.15s;
  }
  .history-card:hover { border-color: var(--border2); }
  .hc-severity { width: 42px; height: 42px; border-radius: 10px; display: flex; align-items: center; justify-content: center; flex-shrink: 0; font-size: 18px; }
  .hcs-normal   { background: rgba(0,230,118,0.15); }
  .hcs-mild     { background: rgba(255,214,0,0.15); }
  .hcs-moderate { background: rgba(255,145,0,0.15); }
  .hcs-severe   { background: rgba(255,23,68,0.15); }
  .hc-info { flex: 1; min-width: 0; }
  .hc-name { font-weight: 600; font-size: 15px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .hc-meta { font-size: 12px; color: var(--muted); font-family: 'IBM Plex Mono', monospace; margin-top: 3px; }
  .hc-diag { font-size: 13px; font-weight: 500; margin-top: 4px; }
  .hc-right { display: flex; flex-direction: column; align-items: flex-end; gap: 8px; flex-shrink: 0; }
  .hc-actions { display: flex; gap: 6px; }

  .risk-chip { font-size: 11px; font-weight: 700; padding: 3px 10px; border-radius: 12px; font-family: 'IBM Plex Mono', monospace; text-transform: uppercase; letter-spacing: 0.5px; }
  .rc-Low         { background: rgba(0,230,118,0.15);  color: var(--green); }
  .rc-Low-Medium  { background: rgba(120,210,150,0.15); color: #7ec8a0; }
  .rc-Medium      { background: rgba(255,214,0,0.15);  color: var(--yellow); }
  .rc-Medium-High { background: rgba(255,145,0,0.15);  color: var(--orange); }
  .rc-High        { background: rgba(255,23,68,0.15);   color: var(--red); }
  .rc-Very-High   { background: rgba(255,23,68,0.25);   color: #ff6688; }
  .rc-Unknown     { background: rgba(107,127,163,0.15); color: var(--muted); }

  .drop-zone {
    border: 2px dashed var(--border2); border-radius: 16px; padding: 60px 40px;
    text-align: center; cursor: pointer; transition: all 0.2s; background: var(--surface);
  }
  .drop-zone:hover, .drop-zone.dragging { border-color: var(--accent); background: rgba(0,212,255,0.04); }
  .dz-icon  { color: var(--accent); opacity: 0.6; margin-bottom: 16px; display: flex; justify-content: center; }
  .dz-title { font-family: 'Syne', sans-serif; font-size: 18px; font-weight: 700; margin-bottom: 6px; }
  .dz-sub   { font-size: 13px; color: var(--muted); }
  .dz-hint  { font-size: 12px; color: var(--border2); margin-top: 12px; font-family: 'IBM Plex Mono', monospace; }

  .file-preview { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px 20px; display: flex; align-items: center; gap: 14px; margin-top: 16px; flex-wrap: wrap; }
  .fp-icon { color: var(--accent); flex-shrink: 0; }
  .fp-info { flex: 1; min-width: 0; }
  .fp-name { font-weight: 600; font-size: 14px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .fp-size { font-size: 12px; color: var(--muted); font-family: 'IBM Plex Mono', monospace; margin-top: 3px; }

  .error-bar { background: rgba(255,23,68,0.1); border: 1px solid rgba(255,23,68,0.3); border-radius: 10px; padding: 12px 16px; display: flex; align-items: center; gap: 10px; color: var(--red); font-size: 13px; margin-bottom: 20px; }
  .error-bar-msg { flex: 1; }

  .spinner { width: 36px; height: 36px; border: 3px solid var(--border); border-top-color: var(--accent); border-radius: 50%; animation: spin 0.8s linear infinite; margin: 0 auto 16px; }
  @keyframes spin { to { transform: rotate(360deg); } }
  .loading-state { text-align: center; padding: 60px 40px; color: var(--muted); }

  .empty-state { text-align: center; padding: 60px 40px; color: var(--muted); }
  .empty-icon  { opacity: 0.3; margin-bottom: 16px; display: flex; justify-content: center; }
  .empty-title { font-family: 'Syne', sans-serif; font-size: 18px; color: var(--text); margin-bottom: 6px; }

  .modal-overlay { position: fixed; inset: 0; background: rgba(0,0,0,0.7); backdrop-filter: blur(4px); z-index: 999; display: flex; align-items: center; justify-content: center; padding: 24px; }
  .modal { background: var(--surface); border: 1px solid var(--border); border-radius: 16px; width: 100%; max-width: 800px; height: auto; max-height: 85vh; display: flex; flex-direction: column; overflow: hidden; }
  .modal-header { display: flex; align-items: center; justify-content: space-between; padding: 20px 24px; border-bottom: 1px solid var(--border); flex-shrink: 0; }
  .modal-title { font-family: 'Syne', sans-serif; font-size: 18px; font-weight: 700; }
  .modal-body { padding: 24px; overflow-y: auto; flex: 1; }
  .modal-body::-webkit-scrollbar { width: 6px; }
  .modal-body::-webkit-scrollbar-track { background: var(--surface); }
  .modal-body::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 3px; }

  .stats-row { display: grid; grid-template-columns: repeat(4,1fr); gap: 12px; margin-bottom: 20px; }
  @media(max-width:700px) { .stats-row { grid-template-columns: repeat(2,1fr); } }
  .stat-item { background: var(--card-bg); border: 1px solid var(--border); border-radius: 12px; padding: 16px; text-align: center; }
  .stat-val  { font-family: 'Syne', sans-serif; font-size: 24px; font-weight: 800; margin-bottom: 4px; }
  .stat-label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.8px; }
  .sv-normal     { color: var(--green); }
  .sv-abnormal   { color: var(--orange); }
  .sv-critical   { color: var(--red); }
  .sv-confidence { color: var(--accent); }

  .disclaimer { margin-top: 32px; background: rgba(0,212,255,0.04); border: 1px solid rgba(0,212,255,0.15); border-radius: 12px; padding: 16px 20px; display: flex; gap: 12px; font-size: 12px; color: var(--muted); line-height: 1.6; }
  .disclaimer strong { color: var(--text); }

  .results-top { display: flex; align-items: center; gap: 12px; margin-bottom: 24px; flex-wrap: wrap; }
  .results-patient { font-family: 'IBM Plex Mono', monospace; font-size: 13px; color: var(--muted); }
  .rcard-full { margin-bottom: 20px; }

  .confirm-overlay { position: fixed; inset: 0; background: rgba(0,0,0,0.6); backdrop-filter: blur(3px); z-index: 1000; display: flex; align-items: center; justify-content: center; padding: 24px; }
  .confirm-box { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 28px; max-width: 380px; width: 100%; text-align: center; }
  .confirm-box h3 { font-family: 'Syne', sans-serif; font-size: 18px; font-weight: 700; margin-bottom: 10px; }
  .confirm-box p  { font-size: 13px; color: var(--muted); margin-bottom: 24px; line-height: 1.6; }
  .confirm-actions { display: flex; gap: 10px; justify-content: center; }

  /* ── Multi-Modal specific styles ── */
  .mm-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 20px; margin-bottom: 28px; }
  .mm-upload-zone {
    border: 2px dashed var(--border2); border-radius: 12px;
    padding: 28px 20px; text-align: center; cursor: pointer;
    transition: all 0.2s; background: var(--surface2);
  }
  .mm-upload-zone:hover { border-color: var(--accent); background: rgba(0,212,255,0.04); }
  .mm-emoji { font-size: 36px; margin-bottom: 10px; }
  .mm-upload-label { font-size: 13px; font-weight: 600; color: var(--text); margin-bottom: 4px; }
  .mm-upload-hint  { font-size: 11px; color: var(--muted); }
  .mm-preview-img  { max-width: 100%; max-height: 130px; border-radius: 8px; margin-bottom: 10px; object-fit: cover; }
  .mm-file-name    { font-size: 12px; color: var(--muted); margin-bottom: 8px; word-break: break-all; }
  .mm-file-size    { font-size: 11px; color: var(--green); margin-bottom: 10px; }
  .mm-enabled-banner {
    padding: 14px 18px; background: rgba(0,212,255,0.06);
    border: 1px solid rgba(0,212,255,0.25); border-radius: 12px;
    display: flex; align-items: center; gap: 12px; margin-bottom: 24px;
  }
  .mm-modality-chip {
    display: inline-block; font-size: 11px; font-weight: 600; padding: 3px 10px;
    border-radius: 10px; background: rgba(0,212,255,0.12); color: var(--accent);
    border: 1px solid rgba(0,212,255,0.3); margin-right: 6px;
  }
  .mm-result-bar { height: 6px; background: var(--surface2); border-radius: 3px; overflow: hidden; margin-top: 8px; }
  .mm-result-fill { height: 100%; border-radius: 3px; transition: width 0.8s cubic-bezier(.4,0,.2,1); }
`;

// ─── Helpers ─────────────────────────────────────────────────────────────────

const severityClass = (s: string): string =>
  ({ Normal: 'normal', Mild_CP: 'mild', Moderate_CP: 'moderate', Severe_CP: 'severe' } as Record<string, string>)[s] ?? 'mild';

const severityEmoji = (s: string): string =>
  ({ Normal: '✓', Mild_CP: '⚠', Moderate_CP: '⚡', Severe_CP: '🔴' } as Record<string, string>)[s] ?? '?';

const riskClass = (r: string): string => 'rc-' + ((r || 'Unknown').replace(/\s+/g, '-'));

const probClass = (key: string): string =>
  ({ Normal: 'pf-normal', Mild_CP: 'pf-mild', Moderate_CP: 'pf-moderate', Severe_CP: 'pf-severe' } as Record<string, string>)[key] ?? 'pf-normal';

const probName = (key: string): string =>
  ({ Normal: 'Normal', Mild_CP: 'Mild CP', Moderate_CP: 'Moderate CP', Severe_CP: 'Severe CP' } as Record<string, string>)[key] ?? key;

const formatFileSize = (bytes: number): string => {
  const b = Number(bytes);
  if (b < 1024) return b + ' B';
  if (b < 1_048_576) return (b / 1024).toFixed(1) + ' KB';
  return (b / 1_048_576).toFixed(1) + ' MB';
};

// ─── Field Definitions ────────────────────────────────────────────────────────

const FIELDS: Record<string, FieldGroup> = {
  spatial: {
    label: 'Spatial Parameters', color: 'icon-spatial',
    fields: [
      { name: 'stepLength',   label: 'Step Length',   unit: 'cm',  key: 'step_length_cm' },
      { name: 'strideLength', label: 'Stride Length',  unit: 'cm',  key: 'stride_length_cm' },
      { name: 'stepWidth',    label: 'Step Width',     unit: 'cm',  key: 'step_width_cm' },
    ],
  },
  temporal: {
    label: 'Temporal Parameters', color: 'icon-temporal',
    fields: [
      { name: 'cadence',       label: 'Cadence',        unit: 'spm', key: 'cadence_steps_min' },
      { name: 'walkingSpeed',  label: 'Walking Speed',   unit: 'm/s', key: 'walking_speed_m_s' },
      { name: 'stancePhase',   label: 'Stance Phase',   unit: '%',   key: 'stance_phase_pct' },
      { name: 'swingPhase',    label: 'Swing Phase',    unit: '%',   key: 'swing_phase_pct' },
      { name: 'doubleSupport', label: 'Double Support', unit: '%',   key: 'double_support_pct' },
    ],
  },
  kinematic: {
    label: 'Kinematic Parameters', color: 'icon-kinematic',
    fields: [
      { name: 'hipFlexion',        label: 'Hip Flexion Max',    unit: '°', key: 'hip_flexion_max_deg' },
      { name: 'kneeFlexion',       label: 'Knee Flexion Max',   unit: '°', key: 'knee_flexion_max_deg' },
      { name: 'ankleDorsiflexion', label: 'Ankle Dorsiflexion', unit: '°', key: 'ankle_dorsiflexion_deg' },
      { name: 'pelvicTilt',        label: 'Pelvic Tilt',        unit: '°', key: 'pelvic_tilt_deg' },
      { name: 'trunkLean',         label: 'Trunk Lean',         unit: '°', key: 'trunk_lean_deg' },
      { name: 'footProgression',   label: 'Foot Progression',   unit: '°', key: 'foot_progression_angle_deg' },
    ],
  },
  demographics: {
    label: 'Patient Demographics', color: 'icon-demo',
    fields: [
      { name: 'age',    label: 'Age',    unit: 'years', key: 'age_years' },
      { name: 'weight', label: 'Weight', unit: 'kg',    key: 'weight_kg' },
      { name: 'height', label: 'Height', unit: 'cm',    key: 'height_cm' },
    ],
  },
};

const GROUP_ICONS: Record<string, string> = {
  spatial: 'trending', temporal: 'clock', kinematic: 'activity', demographics: 'users',
};

const SAMPLE_DATA: FormState = {
  patientName: '', stepLength: '42', strideLength: '84', cadence: '105', walkingSpeed: '0.75',
  stancePhase: '64', swingPhase: '36', doubleSupport: '26', hipFlexion: '36', kneeFlexion: '68',
  ankleDorsiflexion: '8', pelvicTilt: '14', trunkLean: '6', stepWidth: '13', footProgression: '10',
  age: '10', weight: '38', height: '135',
};

// ─── Confirm Dialog ───────────────────────────────────────────────────────────

interface ConfirmDialogProps {
  message: string;
  onConfirm: () => void;
  onCancel: () => void;
}

const ConfirmDialog: React.FC<ConfirmDialogProps> = ({ message, onConfirm, onCancel }) => (
  <div className="confirm-overlay" onClick={onCancel}>
    <div className="confirm-box" onClick={(e) => e.stopPropagation()}>
      <h3>Confirm Delete</h3>
      <p>{message}</p>
      <div className="confirm-actions">
        <button className="btn btn-secondary" onClick={onCancel}>Cancel</button>
        <button className="btn btn-danger" onClick={onConfirm}>Delete</button>
      </div>
    </div>
  </div>
);

// ─── Type guards ──────────────────────────────────────────────────────────────

const isDiagnosisResult = (r: AnalysisResult): r is DiagnosisResult =>
  r !== null && 'patient_info' in r;

const isBatchResult = (r: AnalysisResult): r is BatchResult =>
  r !== null && 'summary' in r;

// ─── Multi-Modal Upload Panel ─────────────────────────────────────────────────

interface MultiModalPanelProps {
  onAnalyze: (data: MultiModalData) => void;
  loading: boolean;
  patientName: string;
}

const MultiModalPanel: React.FC<MultiModalPanelProps> = ({ onAnalyze, loading, patientName }) => {
  const [brainScan,   setBrainScan]   = useState<File | null>(null);
  const [bodyImage,   setBodyImage]   = useState<File | null>(null);
  const [gaitVideo,   setGaitVideo]   = useState<File | null>(null);
  const [brainPreview, setBrainPreview] = useState<string | null>(null);
  const [bodyPreview,  setBodyPreview]  = useState<string | null>(null);

  const readPreview = (file: File, setter: (s: string) => void) => {
    const r = new FileReader();
    r.onload = () => setter(r.result as string);
    r.readAsDataURL(file);
  };

  const handleImage = (e: React.ChangeEvent<HTMLInputElement>, type: 'brain' | 'body') => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (type === 'brain') { setBrainScan(file); readPreview(file, setBrainPreview); }
    else                  { setBodyImage(file); readPreview(file, setBodyPreview);  }
    e.target.value = '';
  };

  const handleVideo = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) setGaitVideo(file);
    e.target.value = '';
  };

  const handleSubmit = () => {
    const data: MultiModalData = { patientName };
    if (brainScan) data.brainScan = brainScan;
    if (bodyImage) data.bodyImage = bodyImage;
    if (gaitVideo) data.gaitVideo = gaitVideo;
    onAnalyze(data);
  };

  const hasAny = brainScan || bodyImage || gaitVideo;
  const activeLabels = [brainScan && 'Brain Scan', bodyImage && 'Body Image', gaitVideo && 'Gait Video'].filter(Boolean) as string[];

  return (
    <div>
      <div className="mm-grid">

        {/* ── Brain Scan card ── */}
        <div className="param-card">
          <div className="param-card-header">
            <div className="param-card-icon icon-demo">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <circle cx="12" cy="12" r="10"/><path d="M12 2a10 10 0 0 0 0 20"/>
              </svg>
            </div>
            <span className="param-card-title">Brain Scan</span>
          </div>

          <div style={{ textAlign: 'center', padding: '12px 0' }}>
            {brainPreview ? (
              <>
                <img src={brainPreview} alt="Brain scan" className="mm-preview-img" />
                <div className="mm-file-name">{brainScan?.name}</div>
                <button className="btn btn-secondary" style={{ fontSize: 12, padding: '5px 12px' }}
                  onClick={() => { setBrainScan(null); setBrainPreview(null); }}>
                  Remove
                </button>
              </>
            ) : (
              <label style={{ cursor: 'pointer', display: 'block' }}>
                <div className="mm-upload-zone">
                  <div className="mm-emoji">🧠</div>
                  <div className="mm-upload-label">Upload MRI / CT Scan</div>
                  <div className="mm-upload-hint">PNG, JPG, DICOM</div>
                </div>
                <input type="file" accept=".png,.jpg,.jpeg,.dcm" style={{ display: 'none' }}
                  onChange={(e) => handleImage(e, 'brain')} />
              </label>
            )}
          </div>
          <div style={{ fontSize: 11, color: 'var(--muted)', padding: '10px 12px', background: 'var(--surface2)', borderRadius: 6, marginTop: 12 }}>
            💡 Detects structural abnormalities in motor cortex and white matter
          </div>
        </div>

        {/* ── Body Image card ── */}
        <div className="param-card">
          <div className="param-card-header">
            <div className="param-card-icon icon-kinematic">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M12 2v20M2 12h20"/>
              </svg>
            </div>
            <span className="param-card-title">Body Posture</span>
          </div>

          <div style={{ textAlign: 'center', padding: '12px 0' }}>
            {bodyPreview ? (
              <>
                <img src={bodyPreview} alt="Body posture" className="mm-preview-img" />
                <div className="mm-file-name">{bodyImage?.name}</div>
                <button className="btn btn-secondary" style={{ fontSize: 12, padding: '5px 12px' }}
                  onClick={() => { setBodyImage(null); setBodyPreview(null); }}>
                  Remove
                </button>
              </>
            ) : (
              <label style={{ cursor: 'pointer', display: 'block' }}>
                <div className="mm-upload-zone">
                  <div className="mm-emoji">🚶</div>
                  <div className="mm-upload-label">Upload Body Photo</div>
                  <div className="mm-upload-hint">PNG, JPG</div>
                </div>
                <input type="file" accept=".png,.jpg,.jpeg" style={{ display: 'none' }}
                  onChange={(e) => handleImage(e, 'body')} />
              </label>
            )}
          </div>
          <div style={{ fontSize: 11, color: 'var(--muted)', padding: '10px 12px', background: 'var(--surface2)', borderRadius: 6, marginTop: 12 }}>
            💡 Analyses joint angles and postural abnormalities
          </div>
        </div>

        {/* ── Gait Video card ── */}
        <div className="param-card">
          <div className="param-card-header">
            <div className="param-card-icon icon-temporal">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <rect x="2" y="2" width="20" height="20" rx="2.18" ry="2.18"/>
                <line x1="7" y1="2" x2="7" y2="22"/><line x1="17" y1="2" x2="17" y2="22"/>
                <line x1="2" y1="12" x2="22" y2="12"/>
              </svg>
            </div>
            <span className="param-card-title">Gait Video</span>
          </div>

          <div style={{ textAlign: 'center', padding: '12px 0' }}>
            {gaitVideo ? (
              <>
                <div style={{ fontSize: 36, marginBottom: 10, padding: 16, background: 'var(--surface2)', borderRadius: 8 }}>🎥</div>
                <div className="mm-file-name">{gaitVideo.name}</div>
                <div className="mm-file-size">{formatFileSize(gaitVideo.size)}</div>
                <button className="btn btn-secondary" style={{ fontSize: 12, padding: '5px 12px' }}
                  onClick={() => setGaitVideo(null)}>
                  Remove
                </button>
              </>
            ) : (
              <label style={{ cursor: 'pointer', display: 'block' }}>
                <div className="mm-upload-zone">
                  <div className="mm-emoji">🎬</div>
                  <div className="mm-upload-label">Upload Gait Video</div>
                  <div className="mm-upload-hint">MP4, AVI, MOV</div>
                </div>
                <input type="file" accept=".mp4,.avi,.mov" style={{ display: 'none' }} onChange={handleVideo} />
              </label>
            )}
          </div>
          <div style={{ fontSize: 11, color: 'var(--muted)', padding: '10px 12px', background: 'var(--surface2)', borderRadius: 6, marginTop: 12 }}>
            💡 Captures temporal gait patterns and asymmetries
          </div>
        </div>
      </div>

      {/* Active banner */}
      {hasAny && (
        <div className="mm-enabled-banner">
          <Icon d={icons.info} size={18} style={{ color: 'var(--accent)', flexShrink: 0 }} />
          <div style={{ flex: 1 }}>
            <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 4 }}>Multi-Modal Analysis Enabled</div>
            <div style={{ fontSize: 12, color: 'var(--muted)' }}>
              {activeLabels.map((l) => <span key={l} className="mm-modality-chip">{l}</span>)}
              will be sent for comprehensive assessment
            </div>
          </div>
        </div>
      )}

      {/* Action buttons */}
      <div className="analyze-row">
        <button className="btn btn-primary" onClick={handleSubmit} disabled={loading || !hasAny}>
          <Icon d={icons.activity} size={16} />
          Analyse Multi-Modal Data
        </button>
        {hasAny && (
          <button className="btn btn-secondary" onClick={() => {
            setBrainScan(null); setBodyImage(null); setGaitVideo(null);
            setBrainPreview(null); setBodyPreview(null);
          }}>
            Clear All
          </button>
        )}
        {!hasAny && (
          <span className="sample-note">Upload at least one file to begin</span>
        )}
      </div>
    </div>
  );
};

// ─── Multi-Modal Results Panel ────────────────────────────────────────────────

interface MultiModalResultsPanelProps {
  results: MultiModalAnalysisResult;
  onClose: () => void;
}

const MultiModalResultsPanel: React.FC<MultiModalResultsPanelProps> = ({ results, onClose }) => {
  const ensemble   = results.ensemble_prediction;
  const modalities = results.modality_predictions ?? {};

  const barColor = (hex: string, pct: number) => (
    <div className="mm-result-bar">
      <div className="mm-result-fill" style={{ width: `${pct}%`, background: hex }} />
    </div>
  );

  return (
    <div className="results-wrap">
      <div className="results-top">
        <button className="btn btn-secondary" onClick={onClose}>← New Analysis</button>
        <span className="results-patient">
          {results.patient_info?.patient_name} · {results.patient_info?.analysis_date}
        </span>
      </div>

      {/* Ensemble hero */}
      {ensemble && (
        <div className={`diagnosis-hero dh-${(ensemble.classification ?? '').toLowerCase().replace('_cp','')}`}>
          <div className="dh-top">
            <div>
              <div className="dh-label">🎯 Ensemble Prediction</div>
              <div className="dh-title">{ensemble.classification}</div>
              <div className="dh-meta">
                <span className="dh-badge">Confidence: {ensemble.confidence}</span>
                <span className="dh-badge">{ensemble.modalities_used?.length ?? 0} Modalities</span>
              </div>
            </div>
            <div className="dh-risk-pill">
              Multi-Modal<br/><span className="dh-risk-sub">Analysis</span>
            </div>
          </div>
        </div>
      )}

      {/* Per-modality cards */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: 20, marginBottom: 20 }}>

        {modalities.gait_parameters && (
          <div className="rcard">
            <div className="rcard-title">
              <Icon d={icons.activity} size={14} style={{ color: 'var(--accent)' }} />
              Gait Parameters
            </div>
            <div style={{ fontSize: 22, fontWeight: 800, marginBottom: 4 }}>{modalities.gait_parameters.class}</div>
            <div style={{ fontSize: 12, color: 'var(--muted)' }}>Confidence: {(modalities.gait_parameters.confidence * 100).toFixed(1)}%</div>
            {barColor('var(--accent)', modalities.gait_parameters.confidence * 100)}
          </div>
        )}

        {modalities.brain_scan && (
          <div className="rcard">
            <div className="rcard-title">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="var(--violet)" strokeWidth="2"><circle cx="12" cy="12" r="10"/></svg>
              Brain Scan Analysis
            </div>
            <div style={{ fontSize: 22, fontWeight: 800, marginBottom: 4 }}>{modalities.brain_scan.class}</div>
            <div style={{ fontSize: 12, color: 'var(--muted)' }}>Confidence: {(modalities.brain_scan.confidence * 100).toFixed(1)}%</div>
            {barColor('var(--violet)', modalities.brain_scan.confidence * 100)}
            {modalities.brain_scan.affected_regions && modalities.brain_scan.affected_regions.length > 0 && (
              <div style={{ marginTop: 14 }}>
                <div style={{ fontSize: 11, fontWeight: 600, color: 'var(--muted)', textTransform: 'uppercase', letterSpacing: '0.8px', marginBottom: 8 }}>Affected Regions</div>
                {modalities.brain_scan.affected_regions.slice(0, 3).map((r, i) => (
                  <div key={i} style={{ fontSize: 12, padding: '6px 10px', background: 'var(--surface2)', borderRadius: 6, marginBottom: 4, borderLeft: '2px solid var(--violet)' }}>{r}</div>
                ))}
              </div>
            )}
          </div>
        )}

        {modalities.body_image && (
          <div className="rcard">
            <div className="rcard-title">
              <Icon d={icons.trending} size={14} style={{ color: 'var(--orange)' }} />
              Body Posture Analysis
            </div>
            <div style={{ fontSize: 22, fontWeight: 800, marginBottom: 4 }}>{modalities.body_image.class}</div>
            <div style={{ fontSize: 12, color: 'var(--muted)' }}>Confidence: {(modalities.body_image.confidence * 100).toFixed(1)}%</div>
            {barColor('var(--orange)', modalities.body_image.confidence * 100)}
            {modalities.body_image.abnormalities && modalities.body_image.abnormalities.length > 0 && (
              <div style={{ marginTop: 14 }}>
                <div style={{ fontSize: 11, fontWeight: 600, color: 'var(--muted)', textTransform: 'uppercase', letterSpacing: '0.8px', marginBottom: 8 }}>Detected Abnormalities</div>
                {modalities.body_image.abnormalities.slice(0, 3).map((a, i) => (
                  <div key={i} style={{ fontSize: 12, padding: '6px 10px', background: 'var(--surface2)', borderRadius: 6, marginBottom: 4, borderLeft: '2px solid var(--orange)' }}>{a}</div>
                ))}
              </div>
            )}
          </div>
        )}

        {modalities.video && (
          <div className="rcard">
            <div className="rcard-title">
              <Icon d={icons.clock} size={14} style={{ color: 'var(--green)' }} />
              Gait Video Analysis
            </div>
            <div style={{ fontSize: 22, fontWeight: 800, marginBottom: 4 }}>{modalities.video.class}</div>
            <div style={{ fontSize: 12, color: 'var(--muted)' }}>Confidence: {(modalities.video.confidence * 100).toFixed(1)}%</div>
            {barColor('var(--green)', modalities.video.confidence * 100)}
            {modalities.video.temporal_analysis && (
              <div style={{ marginTop: 14, display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                {Object.entries(modalities.video.temporal_analysis).map(([k, v]) => (
                  <div key={k} style={{ fontSize: 11, padding: 6, background: 'var(--surface2)', borderRadius: 4 }}>
                    <div style={{ color: 'var(--muted)', marginBottom: 2 }}>{k.replace(/_/g, ' ')}</div>
                    <div style={{ fontWeight: 600, fontFamily: 'IBM Plex Mono' }}>{String(v)}</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Recommendations */}
      {(results.clinical_recommendations ?? []).length > 0 && (
        <div className="rcard rcard-full">
          <div className="rcard-title">
            <Icon d={icons.check} size={14} style={{ color: 'var(--green)' }} />
            Clinical Recommendations ({results.clinical_recommendations!.length})
          </div>
          <div className="rec-list">
            {results.clinical_recommendations!.map((rec, i) => (
              <div key={i} className={`rec-item rec-${rec.priority}`}>
                <div className="rec-header">
                  <span className={`rec-priority rp-${rec.priority}`}>{rec.priority}</span>
                  <span className="rec-category">{rec.category}</span>
                </div>
                <div className="rec-finding">{rec.finding}</div>
                <div className="rec-action">
                  <div className="rec-action-inner">
                    <Icon d={icons.arrowRight} size={13} />
                    <span>{rec.action}</span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};

// ─── Main Component ───────────────────────────────────────────────────────────

export default function GaitAnalysisSystem() {
  const [mode, setMode]                             = useState<NavMode>('single');
  const [showResults, setShowResults]               = useState(false);
  const [loading, setLoading]                       = useState(false);
  const [error, setError]                           = useState<string | null>(null);
  const [results, setResults]                       = useState<AnalysisResult>(null);
  const [uploadedFile, setUploadedFile]             = useState<File | null>(null);
  const [isDragging, setIsDragging]                 = useState(false);
  const [history, setHistory]                       = useState<HistoryItem[]>([]);
  const [selectedHistory, setSelectedHistory]       = useState<HistoryItem | null>(null);
  const [confirmDelete, setConfirmDelete]           = useState<ConfirmState | null>(null);
  // Multi-modal state
  const [mmResults, setMmResults]                   = useState<MultiModalAnalysisResult | null>(null);
  const [showMmResults, setShowMmResults]           = useState(false);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const [form, setForm] = useState<FormState>({ ...SAMPLE_DATA, patientName: '' });

  const fetchHistory = useCallback(async () => {
    try {
      const r = await fetch('http://localhost:5000/history');
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const d = await r.json();
      if (d.success && Array.isArray(d.history) && d.history.length > 0) {
        setHistory((prev) => {
          const serverIds = new Set((d.history as HistoryItem[]).map((h) => String(h.id)));
          const localOnly = prev.filter((h) => !serverIds.has(String(h.id)));
          return [...localOnly, ...(d.history as HistoryItem[])];
        });
      }
    } catch { /* silently ignore */ }
  }, []);

  useEffect(() => {
    if (mode === 'history') void fetchHistory();
  }, [mode, fetchHistory]);

  const handleInput = (e: React.ChangeEvent<HTMLInputElement>) =>
    setForm((f) => ({ ...f, [e.target.name]: e.target.value }));

  const handleAnalyze = async () => {
    if (!form.patientName.trim()) { setError('Please enter patient name'); return; }
    setLoading(true); setError(null); setShowResults(false);
    try {
      const body: Record<string, string | number> = { patient_name: form.patientName };
      Object.values(FIELDS).forEach((group) => {
        group.fields.forEach((f) => {
          const val = parseFloat(form[f.name]);
          if (isNaN(val)) throw new Error(`"${f.label}" must be a valid number`);
          body[f.key] = val;
        });
      });
      const res = await fetch('http://localhost:5000/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const e = await res.json().catch(() => ({})) as { error?: string };
        throw new Error(e?.error ?? `Server error ${res.status}`);
      }
      const data = await res.json() as DiagnosisResult;

      const builtGaitParams: Record<string, Record<string, string>> = {
        Spatial: {
          'Step Length':   `${form.stepLength} cm`,
          'Stride Length': `${form.strideLength} cm`,
          'Step Width':    `${form.stepWidth} cm`,
        },
        Temporal: {
          'Cadence':        `${form.cadence} spm`,
          'Walking Speed':  `${form.walkingSpeed} m/s`,
          'Stance Phase':   `${form.stancePhase} %`,
          'Swing Phase':    `${form.swingPhase} %`,
          'Double Support': `${form.doubleSupport} %`,
        },
        Kinematic: {
          'Hip Flexion Max':    `${form.hipFlexion}°`,
          'Knee Flexion Max':   `${form.kneeFlexion}°`,
          'Ankle Dorsiflexion': `${form.ankleDorsiflexion}°`,
          'Pelvic Tilt':        `${form.pelvicTilt}°`,
          'Trunk Lean':         `${form.trunkLean}°`,
          'Foot Progression':   `${form.footProgression}°`,
        },
        Demographics: {
          'Age':    `${form.age} years`,
          'Height': `${form.height} cm`,
          'Weight': `${form.weight} kg`,
        },
      };

      const enrichedData: DiagnosisResult = { ...data, gait_parameters: builtGaitParams };
      setResults(enrichedData);
      setShowResults(true);

      const historyEntry: HistoryItem = {
        id:            Date.now(),
        patient_name:  form.patientName,
        patient_id:    enrichedData.patient_info?.patient_id ?? '—',
        trial_number:  enrichedData.patient_info?.trial_number ?? '—',
        timestamp:     new Date().toISOString(),
        diagnosis:     enrichedData.diagnosis?.classification ?? '—',
        severity:      enrichedData.diagnosis?.severity ?? '',
        risk_level:    enrichedData.diagnosis?.risk_level ?? '—',
        confidence:    enrichedData.diagnosis?.confidence ?? '—',
        full_result:   enrichedData,
        form_inputs:   { ...form } as Record<string, string>,
      };
      setHistory((prev) => [historyEntry, ...prev]);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to analyse. Check your connection.');
    } finally {
      setLoading(false);
    }
  };

  const handleBatchAnalyze = async () => {
    if (!uploadedFile) { setError('Please upload a CSV file first'); return; }
    setLoading(true); setError(null); setShowResults(false);
    try {
      const fd = new FormData();
      fd.append('file', uploadedFile);
      const res = await fetch('http://localhost:5000/predict/batch', { method: 'POST', body: fd });
      if (!res.ok) {
        const e = await res.json().catch(() => ({})) as { error?: string };
        throw new Error(e?.error ?? `Server error ${res.status}`);
      }
      const batchData = await res.json() as BatchResult;
      setResults(batchData);
      setShowResults(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to analyse batch data.');
    } finally {
      setLoading(false);
    }
  };

  // ── NEW: Multi-Modal submit ──────────────────────────────────────────────
  const handleMultiModalAnalyze = async (data: MultiModalData) => {
    if (!data.patientName.trim()) { setError('Please enter patient name before multi-modal analysis'); return; }
    setLoading(true); setError(null); setShowMmResults(false);
    try {
      const fd = new FormData();
      fd.append('patient_name', data.patientName);
      if (data.brainScan) fd.append('brain_scan',  data.brainScan);
      if (data.bodyImage) fd.append('body_image',  data.bodyImage);
      if (data.gaitVideo) fd.append('gait_video',  data.gaitVideo);

      const res = await fetch('http://localhost:5000/api/analyze/multimodal', { method: 'POST', body: fd });
      if (!res.ok) {
        const e = await res.json().catch(() => ({})) as { error?: string };
        throw new Error(e?.error ?? `Server error ${res.status}`);
      }
      const mmData = await res.json() as MultiModalAnalysisResult;
      setMmResults(mmData);
      setShowMmResults(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Multi-modal analysis failed. Check your connection.');
    } finally {
      setLoading(false);
    }
  };

  const requestDelete = (item: HistoryItem) => setConfirmDelete({ id: item.id, name: item.patient_name });

  const handleDelete = async () => {
    if (!confirmDelete) return;
    const { id } = confirmDelete;
    setConfirmDelete(null);
    try {
      const res = await fetch(`http://localhost:5000/history/${id}`, { method: 'DELETE' });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      void fetchHistory();
    } catch (e) {
      setError('Could not delete record: ' + (e instanceof Error ? e.message : 'Unknown error'));
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files[0];
    if (file && (file.type === 'text/csv' || file.name.endsWith('.csv'))) {
      setUploadedFile(file); setError(null);
    } else {
      setError('Please upload a CSV file');
    }
  };

  const navTo = (m: NavMode) => { setMode(m); setShowResults(false); setShowMmResults(false); setError(null); };
  const resetSingle = () => { setShowResults(false); setResults(null); };

  const diagResult  = isDiagnosisResult(results) ? results : null;
  const batchResult = isBatchResult(results)      ? results : null;

  return (
    <>
      <style>{styles}</style>
      <div className="app">

        {/* Header */}
        <header className="header">
          <div className="header-logo"><Icon d={icons.activity} size={24} /></div>
          <div className="header-text">
            <h1>CP Gait Analysis System</h1>
            <p>AI-Powered Clinical Decision Support</p>
          </div>
          <span className="header-badge">CP</span>
        </header>

        <div className="main">
          {/* Sidebar */}
          <nav className="sidebar">
            <div className="sidebar-label">Navigation</div>
            {([
              { id: 'single'     as NavMode, label: 'Single Analysis',     icon: icons.activity },
              { id: 'batch'      as NavMode, label: 'Batch Analysis',       icon: icons.users },
              { id: 'multimodal' as NavMode, label: 'Multi-Modal',          icon: icons.layers },
              { id: 'history'    as NavMode, label: 'History',              icon: icons.clock, badge: history.length },
            ]).map((item) => (
              <div
                key={item.id}
                className={`nav-item ${mode === item.id ? 'active' : ''}`}
                onClick={() => navTo(item.id)}
              >
                <Icon d={item.icon} size={16} />
                {item.label}
                {item.badge !== undefined && <span className="nav-badge">{item.badge}</span>}
              </div>
            ))}
          </nav>

          {/* Content */}
          <div className="content">

            {error && (
              <div className="error-bar">
                <Icon d={icons.alert} size={16} style={{ flexShrink: 0 }} />
                <span className="error-bar-msg">{error}</span>
                <button onClick={() => setError(null)} className="btn btn-ghost" style={{ marginLeft: 'auto', padding: '2px 6px' }}>
                  <Icon d={icons.x} size={14} />
                </button>
              </div>
            )}

            {loading && (
              <div className="loading-state">
                <div className="spinner" />
                <p>Analysing{mode === 'multimodal' ? ' multi-modal data' : ' gait pattern'}…</p>
              </div>
            )}

            {/* ── SINGLE ANALYSIS FORM ── */}
            {mode === 'single' && !showResults && !loading && (
              <>
                <div className="section-title">Single Patient Analysis</div>
                <div className="section-sub">Enter gait parameters measured from the patient assessment</div>

                <div className="patient-field">
                  <label>Patient Full Name *</label>
                  <input type="text" name="patientName" value={form.patientName} onChange={handleInput} placeholder="e.g. John Smith" />
                  <small>Patient ID and Trial Number are generated automatically</small>
                </div>

                <div className="form-grid">
                  {Object.entries(FIELDS).map(([groupKey, group]) => (
                    <div key={groupKey} className="param-card">
                      <div className="param-card-header">
                        <div className={`param-card-icon ${group.color}`}>
                          <Icon d={icons[GROUP_ICONS[groupKey]]} size={16} />
                        </div>
                        <span className="param-card-title">{group.label}</span>
                        <span className="param-card-count">{group.fields.length} params</span>
                      </div>
                      {group.fields.map((f) => (
                        <div key={f.name} className="field">
                          <label>{f.label} ({f.unit})</label>
                          <input
                            type="number"
                            name={f.name}
                            value={(form as unknown as Record<string, string>)[f.name]}
                            onChange={handleInput}
                            step="0.1"
                            placeholder="0"
                          />
                        </div>
                      ))}
                    </div>
                  ))}
                </div>

                <div className="analyze-row">
                  <button className="btn btn-primary" onClick={handleAnalyze} disabled={loading}>
                    <Icon d={icons.trending} size={16} />
                    Analyse Gait Pattern
                  </button>
                  <button className="btn btn-secondary" onClick={() => setForm({ ...SAMPLE_DATA, patientName: form.patientName })}>
                    Load Sample Data
                  </button>
                  <span className="sample-note">Sample: 10yr child with mild CP indicators</span>
                </div>

                <div className="disclaimer">
                  <Icon d={icons.info} size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                  <span>
                    <strong>Clinical Disclaimer:</strong> This tool provides AI-powered analysis for clinical
                    decision support only. All results must be interpreted by qualified healthcare professionals
                    and should not replace comprehensive clinical assessment.
                  </span>
                </div>
              </>
            )}

            {/* ── SINGLE RESULTS ── */}
            {mode === 'single' && showResults && diagResult && !loading && (
              <div className="results-wrap">
                <div className="results-top">
                  <button className="btn btn-secondary" onClick={resetSingle}>← New Analysis</button>
                  <span className="results-patient">
                    {diagResult.patient_info?.patient_name}
                    &nbsp;·&nbsp;{diagResult.patient_info?.patient_id}
                    &nbsp;·&nbsp;Trial #{diagResult.patient_info?.trial_number}
                    &nbsp;·&nbsp;{diagResult.patient_info?.analysis_date}
                  </span>
                </div>

                <div className={`diagnosis-hero dh-${severityClass(diagResult.diagnosis?.severity ?? '')}`}>
                  <div className="dh-top">
                    <div>
                      <div className="dh-label">Primary Diagnosis</div>
                      <div className="dh-title">{diagResult.diagnosis?.classification}</div>
                      <div className="dh-meta">
                        <span className="dh-badge">Confidence: {diagResult.diagnosis?.confidence}</span>
                        <span className="dh-badge">{diagResult.diagnosis?.ml_confidence_category}</span>
                        {!diagResult.validation?.agreement && (
                          <span className="dh-badge" style={{ borderColor: 'var(--yellow)', color: 'var(--yellow)' }}>
                            ⚠ Rule check differs
                          </span>
                        )}
                      </div>
                    </div>
                    <div className="dh-risk-pill">
                      {diagResult.diagnosis?.risk_level}
                      <br />
                      <span className="dh-risk-sub">Risk Level</span>
                    </div>
                  </div>

                  {diagResult.probabilities && (
                    <div className="prob-grid">
                      {Object.entries(diagResult.probabilities).map(([key, val]) => (
                        <div key={key}>
                          <div className="prob-header">
                            <span className="prob-name">{probName(key)}</span>
                            <span className="prob-val">{((val as number) * 100).toFixed(1)}%</span>
                          </div>
                          <div className="prob-track">
                            <div className={`prob-fill ${probClass(key)}`} style={{ width: `${(val as number) * 100}%` }} />
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div className="stats-row">
                  <div className="stat-item">
                    <div className="stat-val sv-confidence">{diagResult.diagnosis?.confidence}</div>
                    <div className="stat-label">ML Confidence</div>
                  </div>
                  <div className="stat-item">
                    <div className="stat-val sv-normal">{diagResult.parameter_analysis?.normal_parameters ?? 0}</div>
                    <div className="stat-label">Normal Params</div>
                  </div>
                  <div className="stat-item">
                    <div className="stat-val sv-abnormal">{diagResult.parameter_analysis?.abnormal_parameters ?? 0}</div>
                    <div className="stat-label">Abnormal Params</div>
                  </div>
                  <div className="stat-item">
                    <div className="stat-val sv-critical">{diagResult.parameter_analysis?.critical_deviations ?? 0}</div>
                    <div className="stat-label">Critical Flags</div>
                  </div>
                </div>

                {diagResult.validation && (
                  <div className={`validation-notice ${diagResult.validation.agreement ? 'vn-agree' : 'vn-disagree'}`}>
                    <Icon
                      d={diagResult.validation.agreement ? icons.check : icons.warning}
                      size={16}
                      style={{ flexShrink: 0, marginTop: 2 }}
                    />
                    <span>{diagResult.validation.note}</span>
                  </div>
                )}

                <div className="results-cols">
                  <div className="rcard">
                    <div className="rcard-title">
                      <Icon d={icons.alert} size={14} style={{ color: 'var(--orange)' }} />
                      Parameter Deviations
                    </div>
                    <div className="deviation-list">
                      {(diagResult.parameter_analysis?.deviations?.length ?? 0) > 0 ? (
                        diagResult.parameter_analysis.deviations.map((dev: Deviation, i: number) => (
                          <div key={i} className="deviation-item">
                            <div className={`dev-dot dev-${dev.severity}`} />
                            <div className="dev-info">
                              <div className="dev-name">{dev.label}</div>
                              <div className="dev-range">Normal: {dev.normal_range}</div>
                            </div>
                            <div>
                              <div className="dev-value">{dev.value}</div>
                              <div className={`dev-pct ${dev.status === 'above_normal' ? 'dev-above' : 'dev-below'}`}>
                                {dev.status === 'above_normal' ? '↑' : '↓'} {dev.deviation_pct}%
                              </div>
                            </div>
                          </div>
                        ))
                      ) : (
                        <div style={{ color: 'var(--green)', fontSize: 13, textAlign: 'center', padding: '20px 0' }}>
                          ✓ All parameters within normal limits
                        </div>
                      )}
                    </div>
                  </div>

                  <div className="rcard">
                    <div className="rcard-title">
                      <Icon d={icons.file} size={14} style={{ color: 'var(--accent)' }} />
                      Gait Parameter Summary
                    </div>
                    {diagResult.gait_parameters && Object.entries(diagResult.gait_parameters).map(([section, params]) => (
                      <div key={section} style={{ marginBottom: 14 }}>
                        <div style={{ fontSize: 11, fontWeight: 600, color: 'var(--muted)', textTransform: 'uppercase', letterSpacing: '0.8px', marginBottom: 6 }}>
                          {section}
                        </div>
                        <div className="params-table">
                          {Object.entries(params as Record<string, string | number>).map(([k, v]) => (
                            <div key={k} className="param-row">
                              <span className="param-name">{k.replace(/_/g, ' ')}</span>
                              <span className="param-val">{String(v)}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="rcard rcard-full">
                  <div className="rcard-title">
                    <Icon d={icons.check} size={14} style={{ color: 'var(--green)' }} />
                    Clinical Recommendations ({diagResult.clinical_recommendations?.length ?? 0})
                  </div>
                  <div className="rec-list">
                    {(diagResult.clinical_recommendations?.length ?? 0) > 0 ? (
                      diagResult.clinical_recommendations.map((rec: Recommendation, i: number) => (
                        <div key={i} className={`rec-item rec-${rec.priority}`}>
                          <div className="rec-header">
                            <span className={`rec-priority rp-${rec.priority}`}>{rec.priority}</span>
                            <span className="rec-category">{rec.category}</span>
                          </div>
                          <div className="rec-finding">{rec.finding}</div>
                          <div className="rec-action">
                            <div className="rec-action-inner">
                              <Icon d={icons.arrowRight} size={13} />
                              <span>{rec.action}</span>
                            </div>
                          </div>
                        </div>
                      ))
                    ) : (
                      <p style={{ color: 'var(--muted)', fontSize: 13 }}>No specific recommendations generated.</p>
                    )}
                  </div>
                </div>

                <div style={{ display: 'flex', gap: 12, marginTop: 8 }}>
                  <button className="btn btn-secondary" onClick={resetSingle}>← New Analysis</button>
                  <button className="btn btn-primary" onClick={() => navTo('history')}>View History</button>
                </div>

                <div className="disclaimer" style={{ marginTop: 24 }}>
                  <Icon d={icons.info} size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                  <span>
                    <strong>Disclaimer:</strong> Results are AI-assisted and must be verified by a qualified
                    clinician. The rule-based validation provides a secondary check, but neither system
                    replaces professional clinical judgement.
                  </span>
                </div>
              </div>
            )}

            {/* ── BATCH UPLOAD ── */}
            {mode === 'batch' && !loading && (
              <>
                <div className="section-title">Batch Analysis</div>
                <div className="section-sub">Upload a CSV file to analyse multiple patients at once</div>

                {!showResults ? (
                  <>
                    <div
                      className={`drop-zone ${isDragging ? 'dragging' : ''}`}
                      onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
                      onDragLeave={() => setIsDragging(false)}
                      onDrop={handleDrop}
                      onClick={() => fileInputRef.current?.click()}
                    >
                      <div className="dz-icon"><Icon d={icons.upload} size={48} /></div>
                      <div className="dz-title">Drag &amp; drop your CSV file</div>
                      <div className="dz-sub">or click to browse</div>
                      <div className="dz-hint">Accepted: .csv — columns should match model features</div>
                      <input
                        ref={fileInputRef}
                        type="file"
                        accept=".csv"
                        style={{ display: 'none' }}
                        onChange={(e) => {
                          const f = e.target.files?.[0];
                          if (f && (f.type === 'text/csv' || f.name.endsWith('.csv'))) {
                            setUploadedFile(f); setError(null);
                          } else {
                            setError('Please upload a CSV file');
                          }
                          e.target.value = '';
                        }}
                      />
                    </div>

                    {uploadedFile && (
                      <div className="file-preview">
                        <span className="fp-icon"><Icon d={icons.file} size={22} /></span>
                        <div className="fp-info">
                          <div className="fp-name">{uploadedFile.name}</div>
                          <div className="fp-size">{formatFileSize(uploadedFile.size)}</div>
                        </div>
                        <button className="btn btn-danger" onClick={() => setUploadedFile(null)}>Remove</button>
                        <button className="btn btn-primary" onClick={handleBatchAnalyze}>
                          <Icon d={icons.trending} size={16} />
                          Analyse Batch
                        </button>
                      </div>
                    )}
                  </>
                ) : (
                  batchResult && (
                    <div className="results-wrap">
                      <div className="rcard">
                        <div className="rcard-title">
                          <Icon d={icons.check} size={14} style={{ color: 'var(--green)' }} />
                          Batch Results
                        </div>
                        <div style={{ marginBottom: 16, fontSize: 13, color: 'var(--muted)' }}>
                          {batchResult.summary?.total_samples} patients analysed &nbsp;·&nbsp;
                          Avg confidence: {((batchResult.summary?.average_confidence ?? 0) * 100).toFixed(1)}%
                        </div>
                        {batchResult.results?.map((r: BatchResultItem, idx: number) => (
                          <div key={r.sample_id ?? idx} style={{ display: 'flex', alignItems: 'center', gap: 14, padding: '10px 0', borderBottom: '1px solid var(--border)' }}>
                            <span style={{ fontFamily: 'IBM Plex Mono', fontSize: 12, color: 'var(--muted)', minWidth: 28 }}>#{r.sample_id}</span>
                            <span style={{ flex: 1, fontSize: 13 }}>
                              {r.patient_name && r.patient_name !== 'N/A' ? r.patient_name : `Patient ${r.sample_id}`}
                            </span>
                            <span style={{ fontSize: 13, fontWeight: 500 }}>{r.diagnosis}</span>
                            <span className={`risk-chip ${riskClass(r.risk_level)}`}>{r.risk_level}</span>
                            <span style={{ fontFamily: 'IBM Plex Mono', fontSize: 12, color: 'var(--muted)' }}>
                              {(r.confidence * 100).toFixed(0)}%
                            </span>
                          </div>
                        ))}
                        <button className="btn btn-secondary" style={{ marginTop: 16 }} onClick={() => { setShowResults(false); setResults(null); }}>
                          Upload New File
                        </button>
                      </div>
                    </div>
                  )
                )}
              </>
            )}

            {/* ── MULTI-MODAL ── */}
            {mode === 'multimodal' && !loading && (
              <>
                {!showMmResults ? (
                  <>
                    <div className="section-title">Multi-Modal Analysis</div>
                    <div className="section-sub">Upload brain scans, body posture images, or gait videos for comprehensive AI assessment</div>

                    <div className="patient-field">
                      <label>Patient Full Name *</label>
                      <input
                        type="text"
                        name="patientName"
                        value={form.patientName}
                        onChange={handleInput}
                        placeholder="e.g. John Smith"
                      />
                      <small>Used to link this scan to the patient record</small>
                    </div>

                    <MultiModalPanel
                      onAnalyze={handleMultiModalAnalyze}
                      loading={loading}
                      patientName={form.patientName}
                    />

                    <div className="disclaimer">
                      <Icon d={icons.info} size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                      <span>
                        <strong>Clinical Disclaimer:</strong> Image and video analysis models require
                        training data to produce meaningful results. Ensure your backend models are
                        trained before running multi-modal analysis in a clinical context.
                      </span>
                    </div>
                  </>
                ) : (
                  mmResults && (
                    <MultiModalResultsPanel
                      results={mmResults}
                      onClose={() => { setShowMmResults(false); setMmResults(null); }}
                    />
                  )
                )}
              </>
            )}

            {/* ── HISTORY ── */}
            {mode === 'history' && !loading && (
              <>
                <div className="section-title">Analysis History</div>
                <div className="section-sub">{history.length} analyses stored in this session</div>
                {history.length === 0 ? (
                  <div className="empty-state">
                    <div className="empty-icon"><Icon d={icons.clock} size={48} /></div>
                    <div className="empty-title">No history yet</div>
                    <p>Perform a single analysis to see records here</p>
                  </div>
                ) : (
                  <div className="history-grid">
                    {history.map((item: HistoryItem) => (
                      <div
                        key={item.id}
                        className="history-card"
                        onClick={() => setSelectedHistory(item)}
                        style={{ cursor: 'pointer' }}
                      >
                        <div className={`hc-severity hcs-${severityClass(item.severity)}`}>
                          {severityEmoji(item.severity)}
                        </div>
                        <div className="hc-info">
                          <div className="hc-name">{item.patient_name}</div>
                          <div className="hc-meta">
                            {item.patient_id} · Trial #{item.trial_number} · {new Date(item.timestamp).toLocaleString()}
                          </div>
                          <div className="hc-diag">{item.diagnosis}</div>
                        </div>
                        <div className="hc-right">
                          <span className={`risk-chip ${riskClass(item.risk_level)}`}>{item.risk_level}</span>
                          <span style={{ fontFamily: 'IBM Plex Mono', fontSize: 12, color: 'var(--muted)' }}>{item.confidence}</span>
                          <div className="hc-actions" onClick={(e) => e.stopPropagation()}>
                            <button className="btn btn-ghost" onClick={() => setSelectedHistory(item)} title="View details">
                              <Icon d={icons.eye} size={15} />
                            </button>
                            <button className="btn btn-danger" style={{ padding: '5px 8px' }} onClick={() => requestDelete(item)} title="Delete">
                              <Icon d={icons.trash} size={14} />
                            </button>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </>
            )}
          </div>
        </div>

        {/* History Detail Modal */}
        {selectedHistory && (
          <div className="modal-overlay" onClick={() => setSelectedHistory(null)}>
            <div className="modal" onClick={(e) => e.stopPropagation()}>
              <div className="modal-header">
                <div>
                  <div className="modal-title">{selectedHistory.patient_name}</div>
                  <div style={{ fontSize: 12, color: 'var(--muted)', fontFamily: 'IBM Plex Mono', marginTop: 4 }}>
                    {selectedHistory.patient_id} · Trial #{selectedHistory.trial_number} · {new Date(selectedHistory.timestamp).toLocaleString()}
                  </div>
                </div>
                <button className="btn btn-ghost" onClick={() => setSelectedHistory(null)}>
                  <Icon d={icons.x} size={18} />
                </button>
              </div>
              <div className="modal-body">
                {selectedHistory.full_result ? (() => {
                  const r = selectedHistory.full_result;
                  return (
                    <>
                      <div className={`diagnosis-hero dh-${severityClass(r.diagnosis?.severity ?? '')}`} style={{ marginBottom: 20 }}>
                        <div className="dh-top">
                          <div>
                            <div className="dh-label">Primary Diagnosis</div>
                            <div className="dh-title">{r.diagnosis?.classification}</div>
                            <div className="dh-meta">
                              <span className="dh-badge">Confidence: {r.diagnosis?.confidence}</span>
                              <span className="dh-badge">{r.diagnosis?.ml_confidence_category}</span>
                            </div>
                          </div>
                          <div className="dh-risk-pill">
                            {r.diagnosis?.risk_level}
                            <br /><span className="dh-risk-sub">Risk Level</span>
                          </div>
                        </div>
                        {r.probabilities && (
                          <div className="prob-grid">
                            {Object.entries(r.probabilities).map(([key, val]) => (
                              <div key={key}>
                                <div className="prob-header">
                                  <span className="prob-name">{probName(key)}</span>
                                  <span className="prob-val">{((val as number) * 100).toFixed(1)}%</span>
                                </div>
                                <div className="prob-track">
                                  <div className={`prob-fill ${probClass(key)}`} style={{ width: `${(val as number) * 100}%` }} />
                                </div>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>

                      <div className="stats-row" style={{ marginBottom: 20 }}>
                        <div className="stat-item">
                          <div className="stat-val sv-confidence">{r.diagnosis?.confidence}</div>
                          <div className="stat-label">ML Confidence</div>
                        </div>
                        <div className="stat-item">
                          <div className="stat-val sv-normal">{r.parameter_analysis?.normal_parameters ?? 0}</div>
                          <div className="stat-label">Normal Params</div>
                        </div>
                        <div className="stat-item">
                          <div className="stat-val sv-abnormal">{r.parameter_analysis?.abnormal_parameters ?? 0}</div>
                          <div className="stat-label">Abnormal Params</div>
                        </div>
                        <div className="stat-item">
                          <div className="stat-val sv-critical">{r.parameter_analysis?.critical_deviations ?? 0}</div>
                          <div className="stat-label">Critical Flags</div>
                        </div>
                      </div>

                      {r.validation && (
                        <div className={`validation-notice ${r.validation.agreement ? 'vn-agree' : 'vn-disagree'}`} style={{ marginBottom: 20 }}>
                          <Icon d={r.validation.agreement ? icons.check : icons.warning} size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                          <span>{r.validation.note}</span>
                        </div>
                      )}

                      <div className="results-cols" style={{ marginBottom: 20 }}>
                        <div className="rcard">
                          <div className="rcard-title">
                            <Icon d={icons.alert} size={14} style={{ color: 'var(--orange)' }} />
                            Parameter Deviations
                          </div>
                          <div className="deviation-list">
                            {(r.parameter_analysis?.deviations?.length ?? 0) > 0 ? (
                              r.parameter_analysis.deviations.map((dev: Deviation, i: number) => (
                                <div key={i} className="deviation-item">
                                  <div className={`dev-dot dev-${dev.severity}`} />
                                  <div className="dev-info">
                                    <div className="dev-name">{dev.label}</div>
                                    <div className="dev-range">Normal: {dev.normal_range}</div>
                                  </div>
                                  <div>
                                    <div className="dev-value">{dev.value}</div>
                                    <div className={`dev-pct ${dev.status === 'above_normal' ? 'dev-above' : 'dev-below'}`}>
                                      {dev.status === 'above_normal' ? '↑' : '↓'} {dev.deviation_pct}%
                                    </div>
                                  </div>
                                </div>
                              ))
                            ) : (
                              <div style={{ color: 'var(--green)', fontSize: 13, textAlign: 'center', padding: '20px 0' }}>
                                ✓ All parameters within normal limits
                              </div>
                            )}
                          </div>
                        </div>

                        <div className="rcard">
                          <div className="rcard-title">
                            <Icon d={icons.file} size={14} style={{ color: 'var(--accent)' }} />
                            Gait Parameter Summary
                          </div>
                          {r.gait_parameters && Object.entries(r.gait_parameters).map(([section, params]) => (
                            <div key={section} style={{ marginBottom: 14 }}>
                              <div style={{ fontSize: 11, fontWeight: 600, color: 'var(--muted)', textTransform: 'uppercase', letterSpacing: '0.8px', marginBottom: 6 }}>
                                {section}
                              </div>
                              <div className="params-table">
                                {Object.entries(params as Record<string, string | number>).map(([k, v]) => (
                                  <div key={k} className="param-row">
                                    <span className="param-name">{k.replace(/_/g, ' ')}</span>
                                    <span className="param-val">{String(v)}</span>
                                  </div>
                                ))}
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>

                      {(r.clinical_recommendations?.length ?? 0) > 0 && (
                        <div className="rcard">
                          <div className="rcard-title">
                            <Icon d={icons.check} size={14} style={{ color: 'var(--green)' }} />
                            Clinical Recommendations ({r.clinical_recommendations.length})
                          </div>
                          <div className="rec-list">
                            {r.clinical_recommendations.map((rec: Recommendation, i: number) => (
                              <div key={i} className={`rec-item rec-${rec.priority}`}>
                                <div className="rec-header">
                                  <span className={`rec-priority rp-${rec.priority}`}>{rec.priority}</span>
                                  <span className="rec-category">{rec.category}</span>
                                </div>
                                <div className="rec-finding">{rec.finding}</div>
                                <div className="rec-action">
                                  <div className="rec-action-inner">
                                    <Icon d={icons.arrowRight} size={13} />
                                    <span>{rec.action}</span>
                                  </div>
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </>
                  );
                })() : (
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                    {([
                      ['Patient ID',  selectedHistory.patient_id],
                      ['Trial',       `#${selectedHistory.trial_number}`],
                      ['Diagnosis',   selectedHistory.diagnosis],
                      ['Confidence',  selectedHistory.confidence],
                      ['Date',        new Date(selectedHistory.timestamp).toLocaleString()],
                    ] as [string, string][]).map(([k, v]) => (
                      <div key={k} style={{ background: 'var(--surface2)', borderRadius: 8, padding: '10px 14px', border: '1px solid var(--border)' }}>
                        <div style={{ fontSize: 11, color: 'var(--muted)', marginBottom: 3 }}>{k}</div>
                        <div style={{ fontSize: 14, fontWeight: 500 }}>{v}</div>
                      </div>
                    ))}
                    <div style={{ background: 'var(--surface2)', borderRadius: 8, padding: '10px 14px', border: '1px solid var(--border)' }}>
                      <div style={{ fontSize: 11, color: 'var(--muted)', marginBottom: 3 }}>Risk Level</div>
                      <span className={`risk-chip ${riskClass(selectedHistory.risk_level)}`}>{selectedHistory.risk_level}</span>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* Confirm Dialog */}
        {confirmDelete && (
          <ConfirmDialog
            message={`Delete analysis for "${confirmDelete.name}"? This cannot be undone.`}
            onConfirm={handleDelete}
            onCancel={() => setConfirmDelete(null)}
          />
        )}
      </div>
    </>
  );
}