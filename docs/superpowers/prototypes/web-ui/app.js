'use strict';
/* ALPR prototype — mock data only, no backend.
   Structure: data → state → helpers → views → live simulation → events. */
(function () {
  // ------------------------------------------------------------------
  // Utilities
  // ------------------------------------------------------------------
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const esc = (v) => String(v == null ? '' : v).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const FPS = 30;
  const PROC_FPS = 28.4;
  const MB = 1024 * 1024;
  const pct = (c) => (c * 100).toFixed(1) + '%';
  const int = (n) => Math.round(n).toLocaleString('en-US');
  const pad = (n) => String(n).padStart(2, '0');
  const tStamp = (s) => { s = Math.max(0, s); const m = Math.floor(s / 60); const r = s - m * 60; return pad(m) + ':' + r.toFixed(1).padStart(4, '0'); };
  const clock = (s) => { s = Math.max(0, Math.round(s)); return pad(Math.floor(s / 60)) + ':' + pad(s % 60); };
  const hms = (sec) => { sec = Math.floor(sec) % 86400; return pad(Math.floor(sec / 3600)) + ':' + pad(Math.floor(sec / 60) % 60) + ':' + pad(sec % 60); };
  const sizeMB = (b) => (b / MB).toFixed(1) + ' MB';
  const baseName = (n) => n.replace(/\.[^.]+$/, '');

  // ------------------------------------------------------------------
  // Icons (Lucide-style line icons, one family)
  // ------------------------------------------------------------------
  const ICONS = {
    plus: '<path d="M5 12h14"/><path d="M12 5v14"/>',
    history: '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/><path d="M12 7v5l4 2"/>',
    image: '<rect width="18" height="18" x="3" y="3" rx="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/>',
    upload: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" x2="12" y1="3" y2="15"/>',
    download: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" x2="12" y1="15" y2="3"/>',
    play: '<polygon points="6 3 20 12 6 21 6 3"/>',
    pause: '<rect x="14" y="4" width="4" height="16" rx="1"/><rect x="6" y="4" width="4" height="16" rx="1"/>',
    'chevron-down': '<path d="m6 9 6 6 6-6"/>',
    'chevron-right': '<path d="m9 18 6-6-6-6"/>',
    x: '<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
    check: '<path d="M20 6 9 17l-5-5"/>',
    'alert-triangle': '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    'alert-circle': '<circle cx="12" cy="12" r="10"/><line x1="12" x2="12" y1="8" y2="12"/><line x1="12" x2="12.01" y1="16" y2="16"/>',
    info: '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    cpu: '<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>',
    sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/>',
    moon: '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>',
    trash: '<path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/>',
    'arrow-right': '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>',
    'arrow-up': '<path d="m5 12 7-7 7 7"/><path d="M12 19V5"/>',
    loader: '<path d="M21 12a9 9 0 1 1-6.219-8.56"/>',
    film: '<rect width="18" height="18" x="3" y="3" rx="2"/><path d="M7 3v18"/><path d="M3 7.5h4"/><path d="M3 12h18"/><path d="M3 16.5h4"/><path d="M17 3v18"/><path d="M17 7.5h4"/><path d="M17 16.5h4"/>',
    'film-off': '<path d="M3 3l18 18"/><path d="M21 15V5a2 2 0 0 0-2-2H9"/><path d="M3 7v12a2 2 0 0 0 2 2h12"/><path d="M7 3v4"/><path d="M17 17v4"/>',
    terminal: '<polyline points="4 17 10 11 4 5"/><line x1="12" x2="20" y1="19" y2="19"/>',
    scan: '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><path d="M7 12h10"/>',
    'rotate-ccw': '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/>',
    ban: '<circle cx="12" cy="12" r="10"/><path d="m4.9 4.9 14.2 14.2"/>',
    clock: '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    sliders: '<line x1="21" x2="14" y1="4" y2="4"/><line x1="10" x2="3" y1="4" y2="4"/><line x1="21" x2="12" y1="12" y2="12"/><line x1="8" x2="3" y1="12" y2="12"/><line x1="21" x2="16" y1="20" y2="20"/><line x1="12" x2="3" y1="20" y2="20"/><line x1="14" x2="14" y1="2" y2="6"/><line x1="8" x2="8" y1="10" y2="14"/><line x1="16" x2="16" y1="18" y2="22"/>',
    'check-circle': '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><path d="m9 11 3 3L22 4"/>',
    'x-circle': '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/>',
    monitor: '<rect x="2" y="3" width="20" height="14" rx="2"/><path d="M12 17v4"/><path d="M8 21h8"/><path d="M10 7.75v4.5l3.75-2.25z"/>',
    copy: '<rect width="14" height="14" x="8" y="8" rx="2" ry="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/>',
    layers: '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>',
    'file-json': '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="M10 12a1 1 0 0 0-1 1v1a1 1 0 0 1-1 1 1 1 0 0 1 1 1v1a1 1 0 0 0 1 1"/><path d="M14 18a1 1 0 0 0 1-1v-1a1 1 0 0 1 1-1 1 1 0 0 1-1-1v-1a1 1 0 0 0-1-1"/>',
    'file-table': '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="M8 13h2"/><path d="M14 13h2"/><path d="M8 17h2"/><path d="M14 17h2"/>',
    'file-video': '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="m10 11 5 3-5 3v-6Z"/>',
  };
  function icon(name, cls = '') {
    return `<svg class="od-icon ${cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">${ICONS[name] || ''}</svg>`;
  }
  const BRAND = `<svg class="brand-mark" width="32" height="32" viewBox="0 0 32 32" aria-hidden="true" focusable="false"><rect x="0.5" y="0.5" width="31" height="31" rx="7" fill="currentColor" opacity=".08" stroke="currentColor" stroke-opacity=".2"/><rect x="6" y="11" width="20" height="10" rx="2" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M9.5 16h2.5M14 16h3.5M19.5 16h3" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><path d="M4 8V6a2 2 0 0 1 2-2h2M24 4h2a2 2 0 0 1 2 2v2M28 24v2a2 2 0 0 1-2 2h-2M8 28H6a2 2 0 0 1-2-2v-2" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>`;

  // ------------------------------------------------------------------
  // Mock data
  // ------------------------------------------------------------------
  // box: plate position in a 1280x720 frame, w = plate width, dx = drift px/s
  const MAIN_TRACKS = [
    { id: 3, plate: '48KTR219', conf: 0.978, start: 2.1, best: 3.4, end: 6.0, box: { x: 250, y: 520, w: 92, dx: -8 } },
    { id: 7, plate: '12ABC345', conf: 0.962, start: 5.0, best: 6.8, end: 9.6, box: { x: 820, y: 470, w: 80, dx: 6 } },
    { id: 9, plate: '07HZD881', conf: 0.885, start: 9.3, best: 11.0, end: 13.8, box: { x: 520, y: 545, w: 100, dx: -5 } },
    { id: 12, plate: '63MPL054', early: '63MPI054', conf: 0.714, start: 14.6, best: 15.2, end: 17.4, box: { x: 930, y: 448, w: 62, dx: 4 } },
    { id: 15, plate: '29QWE760', conf: 0.930, start: 21.7, best: 24.1, end: 26.8, box: { x: 330, y: 500, w: 88, dx: -6 } },
    { id: 19, plate: '12ABC345', conf: 0.917, start: 40.2, best: 41.9, end: 44.4, box: { x: 610, y: 520, w: 96, dx: 5 } },
    { id: 22, plate: '85LNS302', early: '85LMS302', conf: 0.623, start: 52.4, best: 53.0, end: 54.8, box: { x: 980, y: 440, w: 58, dx: 3 } },
    { id: 26, plate: '34VBR617', early: '34VBP617', conf: 0.849, start: 67.5, best: 69.2, end: 72.0, box: { x: 410, y: 530, w: 90, dx: -4 } },
    { id: 31, plate: '90GTA148', conf: 0.981, start: 91.8, best: 93.6, end: 96.2, box: { x: 690, y: 500, w: 104, dx: 6 } },
    { id: 34, plate: '16RXN455', conf: 0.776, start: 101.3, best: 102.8, end: 105.0, box: { x: 270, y: 470, w: 72, dx: -3 } },
    { id: 38, plate: '52EJT930', conf: 0.903, start: 110.6, best: 112.4, end: 115.2, box: { x: 860, y: 510, w: 92, dx: 4 } },
  ];
  const DEMO = {
    clear: {
      label: 'Clear day', file: 'sample_clear_day.mp4', duration: 12, scene: 'day',
      tracks: [
        { id: 2, plate: '41DFK903', conf: 0.974, start: 0.8, best: 2.1, end: 3.6, box: { x: 300, y: 520, w: 96, dx: -6 } },
        { id: 4, plate: '12ABC345', conf: 0.938, start: 3.0, best: 4.4, end: 6.0, box: { x: 780, y: 490, w: 86, dx: 5 } },
        { id: 5, plate: '76RRT512', conf: 0.812, start: 5.6, best: 6.3, end: 7.8, box: { x: 500, y: 550, w: 100, dx: -4 } },
        { id: 8, plate: '58NXC027', conf: 0.689, start: 8.1, best: 8.9, end: 10.0, box: { x: 950, y: 450, w: 62, dx: 3 } },
        { id: 11, plate: '03PLM774', conf: 0.955, start: 9.7, best: 10.6, end: 11.9, box: { x: 360, y: 500, w: 90, dx: -5 } },
      ],
    },
    rainy: {
      label: 'Rainy night', file: 'sample_rainy_night.mp4', duration: 14, scene: 'rain',
      tracks: [
        { id: 1, plate: '22HJK618', conf: 0.881, start: 1.2, best: 3.0, end: 4.4, box: { x: 620, y: 520, w: 94, dx: 4 } },
        { id: 3, plate: '95TQA340', conf: 0.746, start: 4.4, best: 5.9, end: 7.2, box: { x: 300, y: 490, w: 84, dx: -5 } },
        { id: 6, plate: '47BZW281', conf: 0.624, start: 7.5, best: 8.2, end: 9.6, box: { x: 920, y: 455, w: 60, dx: 3 } },
        { id: 10, plate: '22HJK618', conf: 0.903, start: 10.4, best: 12.0, end: 13.6, box: { x: 480, y: 540, w: 100, dx: -4 } },
      ],
    },
  };
  const IMAGE_PLATES = [
    { plate: '31KLV506', conf: 0.953, box: { x: 250, y: 520, w: 96 } },
    { plate: '12ABC345', conf: 0.887, box: { x: 820, y: 470, w: 80 } },
    { plate: '70SRD129', conf: 0.662, box: { x: 575, y: 428, w: 54 } },
  ];

  const DEFAULTS = {
    detConf: 0.25, iou: 0.45, ocrInterval: 30, minOcrConf: 0.3,
    regex: '^\\d{2}[A-Z]{3}\\d{3}$', ocrThresh: 0.7, trackMaxAge: 30, minPlateWidth: 200,
    enhance: true, clahe: true, claheClip: 2.0, claheTile: '8x8',
    sharpen: true, sharpenStrength: 1.0, blur: false, blurKernel: '3',
  };

  let seq = 142;
  const jobs = [
    { id: 'j_0142', file: 'vinewood_night_patrol.mp4', bytes: 348.2 * MB, submitted: 'Today 14:32', clock0: 52330, status: 'running', frame: 1240, totalFrames: 3600, variant: 'normal', scene: 'night', live: true, log: [] },
    { id: 'j_0141', file: 'sandy_shores_highway.mov', bytes: 296.0 * MB, submitted: 'Today 14:28', clock0: 52090, status: 'done', frame: 3240, totalFrames: 3240, variant: 'normal', scene: 'night', trackN: 7, runTime: '01:58' },
    { id: 'j_0140', file: 'paleto_bay_convoy.mp4', bytes: 402.7 * MB, submitted: 'Today 14:05', clock0: 50700, status: 'done', frame: 3600, totalFrames: 3600, variant: 'normal', scene: 'night', trackN: 9, runTime: '02:11' },
    { id: 'j_0139', file: 'del_perro_pier_chase.mkv', bytes: 254.9 * MB, submitted: 'Today 13:40', clock0: 49200, status: 'warning', frame: 3600, totalFrames: 3600, variant: 'novideo', scene: 'night', trackN: 5, runTime: '01:47' },
    { id: 'j_0138', file: 'mirror_park_rain.mov', bytes: 118.3 * MB, submitted: 'Today 12:58', clock0: 46680, status: 'done', frame: 1800, totalFrames: 1800, variant: 'empty', scene: 'rain', trackN: 0, runTime: '00:52' },
    { id: 'j_0137', file: 'lsia_tunnel_test.avi', bytes: 187.5 * MB, submitted: 'Yesterday 22:14', clock0: 80040, status: 'failed', frame: 1812, totalFrames: 3600, variant: 'normal', scene: 'night', runTime: '01:04', error: 'Server restarted while this job was running' },
    { id: 'j_0136', file: 'chumash_coast_drive.mp4', bytes: 331.0 * MB, submitted: 'Yesterday 21:30', clock0: 77400, status: 'cancelled', frame: 2160, totalFrames: 3600, variant: 'normal', scene: 'night', runTime: '01:16' },
    { id: 'j_0135', file: 'vespucci_canals_loop.mp4', bytes: 372.4 * MB, submitted: 'Dec 10, 19:02', clock0: 68520, status: 'done', frame: 3600, totalFrames: 3600, variant: 'ffmpeg', scene: 'night', trackN: 8, runTime: '02:03' },
  ];
  let live = jobs[0];
  let ahead = null; // job shown as "running" ahead of a queued live job

  // ------------------------------------------------------------------
  // State
  // ------------------------------------------------------------------
  const S = {
    page: 'new',
    jobId: live.id,
    ocrCpu: false,
    auto: true,
    upload: { file: null, error: null },
    settings: Object.assign({}, DEFAULTS),
    advancedOpen: false,
    regexChecked: false,
    startErrors: [],
    logOpen: false,
    image: { state: 'idle', file: null, error: null },
    demoSample: 'clear',
  };
  // Player state for the shared Results view
  const P = { key: null, ctx: null, t: 0, playing: false, timer: null, selected: null, ffmpegAck: false };

  const STATUS = {
    queued: { label: 'Queued', cls: 'badge-muted', icon: 'clock' },
    running: { label: 'Running', cls: 'badge-info', icon: 'loader', spin: true },
    finalizing: { label: 'Finalizing', cls: 'badge-info', icon: 'loader', spin: true },
    done: { label: 'Done', cls: 'badge-ok', icon: 'check' },
    warning: { label: 'Done with warning', cls: 'badge-warn', icon: 'alert-triangle' },
    failed: { label: 'Failed', cls: 'badge-danger', icon: 'x-circle' },
    cancelled: { label: 'Cancelled', cls: 'badge-muted', icon: 'ban' },
  };
  const ACTIVE = ['queued', 'running', 'finalizing'];
  const badge = (status, label) => { const m = STATUS[status]; return `<span class="badge ${m.cls}">${icon(m.icon, m.spin ? 'spin' : '')}${esc(label || m.label)}</span>`; };

  // ------------------------------------------------------------------
  // Derived data helpers
  // ------------------------------------------------------------------
  function jobTracks(job) {
    if (job.variant === 'empty') return [];
    return MAIN_TRACKS.slice(0, job.trackN == null ? MAIN_TRACKS.length : job.trackN);
  }
  function readings(t) {
    const s = Math.round(t.start * FPS), b = Math.round(t.best * FPS), m = Math.round((s + b) / 2);
    return [
      { f: s, plate: t.early || t.plate, conf: +(t.conf * 0.82).toFixed(3) },
      { f: m, plate: t.plate, conf: +(t.conf * 0.93).toFixed(3) },
      { f: b, plate: t.plate, conf: t.conf },
    ];
  }
  function liveReading(t, frame) {
    const rs = readings(t);
    let last = null, idx = 0;
    rs.forEach((r, i) => { if (r.f <= frame) { last = r; idx = i + 1; } });
    return last ? Object.assign({ idx }, last) : null;
  }
  function liveRows(job) {
    return jobTracks(job).map((t) => ({ t, r: liveReading(t, job.frame) })).filter((x) => x.r);
  }
  const busyJob = () => jobs.find((j) => j.status === 'running' || j.status === 'finalizing') || null;
  const jobPct = (j) => j.frame / j.totalFrames;
  const queuePos = () => (ahead ? 2 : 1);
  const devText = () => `Detection: CUDA · OCR: ${S.ocrCpu ? 'CPU' : 'CUDA'}`;
  function dupMap(tracks) {
    const m = {};
    tracks.forEach((t) => { (m[t.plate] = m[t.plate] || []).push(t.id); });
    return m;
  }

  // ------------------------------------------------------------------
  // Scene drawing (placeholder footage, drawn in code)
  // ------------------------------------------------------------------
  const BUILDINGS = [[0, 92, 210], [92, 70, 150], [162, 108, 250], [270, 80, 176], [350, 130, 284], [480, 60, 138], [540, 100, 232], [640, 90, 190], [730, 120, 300], [850, 70, 160], [920, 110, 244], [1030, 90, 198], [1120, 160, 270]];
  function sceneSVG(kind, uid, inner, label) {
    const day = kind === 'day', rain = kind === 'rain';
    const id = 'sc' + uid.replace(/[^a-z0-9]/gi, '');
    const skyA = day ? '#93a8bc' : '#03050a', skyB = day ? '#d5dde4' : rain ? '#101827' : '#121a2b';
    const bld = day ? '#5a6572' : '#090d16', bld2 = day ? '#4a5460' : '#0c111d';
    const road = day ? '#4d535a' : '#0c0f15', ground = day ? '#69707a' : '#07090e';
    const lane = day ? '#ece6cf' : '#b9a978';
    let s = `<svg viewBox="0 0 1280 720" preserveAspectRatio="xMidYMid meet" role="img" aria-label="${esc(label)}" xmlns="http://www.w3.org/2000/svg">
<defs>
<linearGradient id="${id}-sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${skyA}"/><stop offset="1" stop-color="${skyB}"/></linearGradient>
<radialGradient id="${id}-lamp"><stop offset="0" stop-color="#ffd58a" stop-opacity=".5"/><stop offset="1" stop-color="#ffd58a" stop-opacity="0"/></radialGradient>
${rain ? `<pattern id="${id}-rain" width="40" height="64" patternUnits="userSpaceOnUse" patternTransform="rotate(14)"><line x1="10" y1="0" x2="10" y2="20" stroke="#a9bfdc" stroke-opacity=".3" stroke-width="1.2"/><line x1="30" y1="32" x2="30" y2="46" stroke="#a9bfdc" stroke-opacity=".22" stroke-width="1"/></pattern>` : ''}
</defs>
<rect width="1280" height="720" fill="url(#${id}-sky)"/>`;
    BUILDINGS.forEach(([x, w, h], i) => {
      const y = 372 - h;
      s += `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${i % 2 ? bld : bld2}"/>`;
      if (!day) {
        for (let r = 0; r < Math.floor((h - 20) / 26); r++) {
          for (let c = 0; c < Math.floor((w - 12) / 18); c++) {
            if ((r * 7 + c * 3 + i) % 5 === 0) s += `<rect x="${x + 10 + c * 18}" y="${y + 14 + r * 26}" width="8" height="12" fill="#f2c46d" opacity=".55"/>`;
          }
        }
      }
    });
    s += `<polygon points="0,372 480,372 0,720" fill="${ground}"/><polygon points="800,372 1280,372 1280,720" fill="${ground}"/>`;
    s += `<polygon points="0,720 1280,720 800,372 480,372" fill="${road}"/>`;
    for (let i = 0; i < 8; i++) {
      const t = i / 7, y = 380 + Math.pow(t, 1.6) * 330, w = 3 + t * 10, h = 8 + t * 36;
      s += `<rect x="${640 - w / 2}" y="${y}" width="${w}" height="${h}" fill="${lane}" opacity="${day ? 0.9 : 0.55}"/>`;
    }
    if (!day) {
      [150, 1130].forEach((x) => {
        s += `<line x1="${x}" y1="380" x2="${x}" y2="160" stroke="#1d2230" stroke-width="6"/><circle cx="${x}" cy="160" r="130" fill="url(#${id}-lamp)"/><circle cx="${x}" cy="160" r="6" fill="#ffe2a8"/>`;
        if (rain) s += `<rect x="${x - 18}" y="560" width="36" height="150" fill="#ffd58a" opacity=".08"/>`;
      });
    }
    s += `<g id="${inner === null ? 'pl-ov' : id + '-ov'}">${inner || ''}</g>`;
    if (rain) s += `<rect width="1280" height="720" fill="url(#${id}-rain)" pointer-events="none"/>`;
    s += '</svg>';
    return s;
  }
  function carSVG(b, x, plate, kind) {
    const w = b.w, h = w * 0.28, cx = x + w / 2, cw = w * 3.5, ch = w * 1.75;
    const top = b.y - ch * 0.72, left = cx - cw / 2;
    const day = kind === 'day';
    const body = day ? '#2f3a46' : '#1a1f2b', glass = day ? '#1b2129' : '#06080d';
    return `<g>
<rect x="${left + cw * 0.08}" y="${top + ch * 0.96}" width="${cw * 0.14}" height="${ch * 0.14}" rx="3" fill="#040507"/>
<rect x="${left + cw * 0.78}" y="${top + ch * 0.96}" width="${cw * 0.14}" height="${ch * 0.14}" rx="3" fill="#040507"/>
<rect x="${left + cw * 0.16}" y="${top - ch * 0.06}" width="${cw * 0.68}" height="${ch * 0.44}" rx="${w * 0.16}" fill="${body}"/>
<rect x="${left}" y="${top + ch * 0.2}" width="${cw}" height="${ch * 0.86}" rx="${w * 0.2}" fill="${body}"/>
<rect x="${left + cw * 0.21}" y="${top + ch * 0.0}" width="${cw * 0.58}" height="${ch * 0.28}" rx="${w * 0.08}" fill="${glass}"/>
<rect x="${left + cw * 0.04}" y="${top + ch * 0.4}" width="${cw * 0.2}" height="${ch * 0.12}" rx="4" fill="#d3283a"/>
<rect x="${left + cw * 0.76}" y="${top + ch * 0.4}" width="${cw * 0.2}" height="${ch * 0.12}" rx="4" fill="#d3283a"/>
${day ? '' : `<circle cx="${left + cw * 0.14}" cy="${top + ch * 0.46}" r="${w * 0.5}" fill="#ff3b4a" opacity=".12"/><circle cx="${left + cw * 0.86}" cy="${top + ch * 0.46}" r="${w * 0.5}" fill="#ff3b4a" opacity=".12"/>`}
<rect x="${x}" y="${b.y}" width="${w}" height="${h}" rx="3" fill="#ecebe4" stroke="#8d939b" stroke-width="1"/>
<text x="${cx}" y="${b.y + h * 0.76}" text-anchor="middle" font-family="Geist Mono, ui-monospace, monospace" font-weight="700" font-size="${(h * 0.64).toFixed(1)}" fill="#1d2f6f">${esc(plate)}</text>
</g>`;
  }
  function boxSVG(b, x, label, selected) {
    const w = b.w, h = w * 0.28, pad6 = 6;
    const color = selected ? '#facc15' : '#22c55e';
    const fs = 15, tw = label.length * fs * 0.62 + 14;
    const lx = x - pad6, ly = b.y - pad6;
    return `<g><rect x="${lx}" y="${ly}" width="${w + pad6 * 2}" height="${h + pad6 * 2}" fill="none" stroke="${color}" stroke-width="${selected ? 4 : 2.5}" rx="2"/>
<rect x="${lx}" y="${ly - 26}" width="${tw}" height="23" rx="2" fill="${color}"/>
<text x="${lx + 7}" y="${ly - 9}" font-family="Geist Mono, ui-monospace, monospace" font-size="${fs}" font-weight="600" fill="#0a0a0a">${esc(label)}</text></g>`;
  }
  function overlayAt(ctx, t) {
    let s = '';
    const active = ctx.tracks.filter((tr) => t >= tr.start - 0.001 && t <= tr.end);
    active.sort((a, b) => (a.id === P.selected) - (b.id === P.selected));
    active.forEach((tr) => {
      const x = tr.box.x + (t - tr.start) * tr.box.dx;
      const mid = (tr.start + tr.best) / 2;
      const conf = t >= tr.best ? tr.conf : t >= mid ? tr.conf * 0.93 : tr.conf * 0.82;
      const plate = t < mid && tr.early ? tr.early : tr.plate;
      s += carSVG(tr.box, x, tr.plate, ctx.scene) + boxSVG(tr.box, x, `#${tr.id} ${plate} ${pct(conf)}`, P.selected === tr.id);
    });
    s += `<text x="24" y="40" font-family="Geist Mono, ui-monospace, monospace" font-size="18" fill="#e5e7eb" opacity=".85">F ${int(t * FPS)}  ${tStamp(t)}  tracks:${active.length}</text>`;
    return s;
  }

  // ------------------------------------------------------------------
  // Shared fragments
  // ------------------------------------------------------------------
  function confHTML(c) {
    const tier = c >= 0.9 ? '' : c >= 0.75 ? 'is-mid' : 'is-low';
    return `<div class="conf ${tier}"><span class="conf-val">${pct(c)}</span><span class="conf-bar" aria-hidden="true"><span style="--v:${c}"></span></span>${c < 0.7 ? '<span class="conf-low">Low</span>' : ''}</div>`;
  }
  function tip(inner, text, id, extra = '') {
    return `<span class="tip ${extra}">${inner}<span class="tip-content" role="tooltip" id="${id}">${text}</span></span>`;
  }
  function disabledWithTip(btnHTML, text, id, extra = '') {
    return tip(`<span class="tip-target" tabindex="0" aria-describedby="${id}">${btnHTML}</span>`, text, id, extra);
  }
  function alertBox(tone, ic, title, body, actions = '', attrs = '') {
    return `<div class="alert alert-${tone}" ${attrs}>${icon(ic)}<div class="alert-body"><p class="alert-title">${title}</p>${body ? `<div class="alert-text">${body}</div>` : ''}${actions ? `<div class="alert-actions">${actions}</div>` : ''}</div></div>`;
  }

  // ------------------------------------------------------------------
  // Shell: sidebar + header
  // ------------------------------------------------------------------
  function renderSidebar() {
    const cur = S.page === 'job' ? 'history' : S.page;
    const activeCount = jobs.filter((j) => ACTIVE.includes(j.status)).length;
    const item = (page, ic, label, extra = '') =>
      `<li><button type="button" class="nav-item" id="nav-${page}" data-action="nav" data-page="${page}" ${cur === page ? 'aria-current="page"' : ''}>${icon(ic)}<span>${label}</span>${extra}</button></li>`;
    $('#sidebar').innerHTML = `
      <div class="brand">${BRAND}<div class="brand-text"><span class="brand-name">ALPR</span><span class="brand-sub">Local plate recognition</span></div></div>
      <nav aria-label="Main"><ul class="nav">
        ${item('new', 'plus', 'New job')}
        ${item('history', 'history', 'History', activeCount ? `<span class="nav-count" aria-label="${activeCount} active">${activeCount} active</span>` : '')}
        ${item('image', 'image', 'Image')}
      </ul></nav>
      <div class="sidebar-foot">
        <ul class="nav">${item('demo', 'monitor', 'Demo build')}</ul>
        <div class="server-card"><span class="server-line"><span class="dot" aria-hidden="true"></span>Connected</span><span class="server-sub mono">localhost:8000</span></div>
      </div>`;
  }

  function themeBtn() {
    const dark = document.documentElement.classList.contains('dark');
    return `<button type="button" class="btn btn-ghost btn-icon btn-sm" id="theme-toggle" data-action="theme" aria-label="Switch to ${dark ? 'light' : 'dark'} theme">${icon(dark ? 'sun' : 'moon')}</button>`;
  }

  function renderHeader() {
    const top = $('#topbar');
    if (S.page === 'demo') {
      top.innerHTML = `<div class="demo-brand">${BRAND}<div class="brand-text"><span class="brand-name">ALPR</span><span class="brand-sub">Demo · sample results</span></div></div><div class="topbar-right">${themeBtn()}</div>`;
      return;
    }
    let crumbs = '';
    if (S.page === 'job') {
      const j = jobs.find((x) => x.id === S.jobId);
      crumbs = `<button type="button" class="crumb-link" id="crumb-history" data-action="nav" data-page="history">History</button>${icon('chevron-right')}<span class="crumb-current od-truncate">${esc(j ? j.file : 'Job')}</span>`;
    } else {
      crumbs = `<span class="crumb-current">${{ new: 'New job', history: 'History', image: 'Image' }[S.page]}</span>`;
    }
    const bj = busyJob();
    const busy = bj ? `<button type="button" class="pill pill-busy" id="busy-pill" data-action="open-job" data-id="${bj.id}" aria-label="Models busy: a video job is running, ${Math.round(jobPct(bj) * 100)}% done. Open job."><span class="pulse" aria-hidden="true"></span><span>Models busy</span><span class="sep" aria-hidden="true">·</span><span class="mono" id="busy-pct">${bj.status === 'finalizing' ? 'finalizing' : Math.round(jobPct(bj) * 100) + '%'}</span></button>` : '';
    const warn = S.ocrCpu;
    const pill = tip(
      `<span class="pill ${warn ? 'pill-warn' : ''}" tabindex="0" role="status" aria-label="Server devices. ${devText()}${warn ? ', slower recognition' : ''}" aria-describedby="dev-tip">${icon(warn ? 'alert-triangle' : 'cpu')}<span>Detection: CUDA</span><span class="sep" aria-hidden="true">·</span><span>OCR: ${warn ? 'CPU' : 'CUDA'}</span>${warn ? '<span>(slower recognition)</span>' : ''}</span>`,
      warn ? 'The server is running OCR on the CPU, so plate reading is slower than usual. Detection is still on the GPU. Reported by the server, read-only.' : 'Devices the server is actually using for each stage. Reported by the server at localhost:8000, read-only.',
      'dev-tip', 'tip-end tip-below');
    top.innerHTML = `<nav class="crumbs" aria-label="Breadcrumb">${crumbs}</nav><div class="topbar-right">${busy}${pill}${themeBtn()}</div>`;
  }

  // ------------------------------------------------------------------
  // View: New job
  // ------------------------------------------------------------------
  function sliderField(id, key, label, help, min = 0, max = 1, step = 0.01, disabled = false) {
    const v = S.settings[key];
    return `<div class="field">
      <div class="field-head"><label class="label" for="${id}">${label}</label><output class="value-out" id="${id}-out" for="${id}">${(+v).toFixed(2)}</output></div>
      <input type="range" class="slider" id="${id}" data-setting="${key}" min="${min}" max="${max}" step="${step}" value="${v}" style="--pct:${(v - min) / (max - min)}" aria-describedby="${id}-help" ${disabled ? 'disabled' : ''}>
      <p class="helper" id="${id}-help">${help}</p>
    </div>`;
  }
  function numberField(id, key, label, help, unit, min, max, step = 1, disabled = false) {
    return `<div class="field">
      <label class="label" for="${id}">${label}</label>
      <div class="input-group"><input type="number" class="input mono" id="${id}" data-setting="${key}" min="${min}" max="${max}" step="${step}" value="${S.settings[key]}" aria-describedby="${id}-help" ${disabled ? 'disabled' : ''}><span class="input-suffix">${unit}</span></div>
      <p class="helper" id="${id}-help">${help}</p>
    </div>`;
  }
  function switchRow(id, key, label, help, disabled = false) {
    const on = !!S.settings[key];
    return `<div class="setting-row">
      <button type="button" class="switch" role="switch" id="${id}" data-action="switch" data-key="${key}" aria-checked="${on}" aria-labelledby="${id}-l" aria-describedby="${id}-h" ${disabled ? 'disabled' : ''}></button>
      <div class="setting-text"><span class="setting-label" id="${id}-l">${label}</span><span class="helper" id="${id}-h">${help}</span></div>
    </div>`;
  }
  function selectField(id, key, label, opts, disabled = false) {
    return `<div class="field"><label class="label" for="${id}">${label}</label>
      <select class="select" id="${id}" data-setting="${key}" ${disabled ? 'disabled' : ''}>${opts.map(([v, l]) => `<option value="${v}" ${String(S.settings[key]) === v ? 'selected' : ''}>${l}</option>`).join('')}</select></div>`;
  }
  function checkRegex(src) {
    try { const r = new RegExp(src); return { ok: true, matches: r.test('12ABC345') }; }
    catch (e) { const msg = String(e.message || e); return { ok: false, error: msg.slice(msg.lastIndexOf(': ') + 2) || msg }; }
  }
  function regexFeedback() {
    if (!S.regexChecked) return `<p class="helper" id="f-regex-help">Readings that don't match are rejected. Default <code class="mono">^\\d{2}[A-Z]{3}\\d{3}$</code> matches plates like 12ABC345.</p>`;
    const r = checkRegex(S.settings.regex);
    if (!r.ok) return `<p class="field-error" id="f-regex-help">${icon('alert-circle')}<span>Not a valid regular expression: ${esc(r.error)}. Fix the pattern or <button type="button" class="link-btn" data-action="regex-reset">reset to default</button>.</span></p>`;
    if (!r.matches) return `<p class="field-warn" id="f-regex-help">${icon('alert-triangle')}<span>Valid, but it doesn't match the example plate 12ABC345, so plates in that format would be rejected.</span></p>`;
    return `<p class="field-ok" id="f-regex-help">${icon('check')}<span>Valid pattern · matches the example plate 12ABC345.</span></p>`;
  }

  function viewNew() {
    const u = S.upload, s = S.settings;
    const bj = busyJob();
    const activeJobs = jobs.filter((j) => ACTIVE.includes(j.status));
    const position = activeJobs.length + 1;

    let upload;
    if (u.file) {
      const meta = u.file.mock ? `${sizeMB(u.file.size)} · ${u.file.ext.toUpperCase()} · 02:00 · 1920×1080 · 30 fps` : `${sizeMB(u.file.size)} · ${u.file.ext.toUpperCase()} · resolution and frame count are read when the job starts`;
      upload = `<div class="file-card">
        <span class="file-icon">${icon('film')}</span>
        <div class="file-text"><span class="file-name od-truncate" title="${esc(u.file.name)}">${esc(u.file.name)}</span><span class="file-meta">${meta}</span></div>
        <button type="button" class="btn btn-outline btn-sm" id="btn-browse" data-action="browse-video">Replace</button>
        <button type="button" class="btn btn-ghost btn-icon btn-sm" id="btn-remove-file" data-action="remove-file" aria-label="Remove ${esc(u.file.name)}">${icon('x')}</button>
      </div>`;
    } else {
      upload = `<div class="dropzone" id="dropzone" data-drop="video">
        <span class="dz-icon">${icon('upload')}</span>
        <p class="dz-title">Drag a video here</p>
        <p class="dz-sub">MP4, AVI, MOV or MKV · max 500 MB</p>
        <div class="dz-row"><button type="button" class="btn btn-outline btn-sm" id="btn-browse" data-action="browse-video">Browse files</button></div>
      </div>`;
    }
    let err = '';
    if (u.error) {
      const e = u.error;
      const map = {
        type: ['Unsupported file type', `<code>${esc(e.name)}</code> is a .${esc(e.ext)} file. Choose an MP4, AVI, MOV or MKV video.`],
        size: ['File is too large', `<code>${esc(e.name)}</code> is ${sizeMB(e.size)}. The limit is 500 MB. Trim the clip or re-encode it at a lower bitrate.`],
        unreadable: ['Couldn\'t read this video', `<code>${esc(e.name)}</code> has no readable video stream. It may be corrupted or still being written. Re-export it and try again.`],
      };
      err = alertBox('danger', 'alert-circle', map[e.kind][0], map[e.kind][1], '', 'role="alert" id="upload-error"');
    }

    const summary = S.startErrors.length ? `<div class="alert alert-danger" id="start-summary" tabindex="-1" role="alert" style="margin-bottom:16px">${icon('alert-circle')}<div class="alert-body"><p class="alert-title">Fix ${S.startErrors.length === 1 ? 'this issue' : S.startErrors.length + ' issues'} before starting</p><ul>${S.startErrors.map((e) => `<li><button type="button" class="link-btn" data-action="focus" data-target="${e.target}">${e.text}</button></li>`).join('')}</ul></div></div>` : '';

    const enh = s.enhance;
    const adv = `
      <section class="card" aria-labelledby="adv-btn">
        <button type="button" class="disclosure" id="adv-btn" data-action="toggle-adv" aria-expanded="${S.advancedOpen}" aria-controls="adv-panel">
          <span class="card-titles"><span class="card-title">Advanced</span><span class="card-desc">Plate format, tracking and preprocessing</span></span>
          ${icon('chevron-down', 'chev')}
        </button>
        <div id="adv-panel" class="card-content" ${S.advancedOpen ? '' : 'hidden'} style="border-top:1px solid var(--border);padding-top:20px">
          <div class="settings-grid">
            <div class="field span-2">
              <label class="label" for="f-regex">Plate regex</label>
              <input type="text" class="input mono" id="f-regex" data-setting="regex" value="${esc(s.regex)}" spellcheck="false" autocomplete="off" aria-describedby="f-regex-help" aria-invalid="${S.regexChecked && !checkRegex(s.regex).ok}">
              <div id="regex-feedback">${regexFeedback()}</div>
            </div>
            ${sliderField('f-ocrth', 'ocrThresh', 'OCR confidence threshold', 'While a track\'s reading is below this, OCR is retried on every frame. Default 0.70.')}
            ${numberField('f-age', 'trackMaxAge', 'Track max age', 'A track is dropped after this many consecutive frames without a detection. Default 30.', 'frames', 1, 300)}
            ${numberField('f-minw', 'minPlateWidth', 'Minimum plate width', 'Smaller detections are skipped before OCR. Default 200 px.', 'px', 8, 1920)}
            <div class="field">${switchRow('t-enh', 'enhance', 'Enable plate enhancement', 'Apply the preprocessing below to plate crops before OCR.')}</div>
            <div class="span-2 subgroup ${enh ? '' : 'is-disabled'}" role="group" aria-labelledby="pp-title">
              <div class="od-stack" style="--od-gap:2px"><p class="group-title" id="pp-title">Preprocessing</p>${enh ? '' : '<p class="helper">Skipped while plate enhancement is off.</p>'}</div>
              ${switchRow('t-clahe', 'clahe', 'CLAHE', 'Local contrast equalisation. Helps with night and shadowed plates.', !enh)}
              ${s.clahe ? `<div class="sub-params">${numberField('f-clip', 'claheClip', 'Clip limit', 'Higher values boost contrast more.', '×', 0.5, 10, 0.1, !enh)}${selectField('f-tile', 'claheTile', 'Tile grid', [['4x4', '4 × 4'], ['8x8', '8 × 8'], ['16x16', '16 × 16']], !enh)}</div>` : ''}
              <hr class="divider">
              ${switchRow('t-sharp', 'sharpen', 'Sharpening', 'Unsharp mask on the plate crop.', !enh)}
              ${s.sharpen ? `<div class="sub-params">${sliderField('f-sharp', 'sharpenStrength', 'Strength', 'Amount of sharpening applied.', 0, 3, 0.1, !enh)}</div>` : ''}
              <hr class="divider">
              ${switchRow('t-blur', 'blur', 'Gaussian blur', 'Smooths compression noise before thresholding.', !enh)}
              ${s.blur ? `<div class="sub-params">${selectField('f-kernel', 'blurKernel', 'Kernel size', [['3', '3 × 3'], ['5', '5 × 5'], ['7', '7 × 7']], !enh)}</div>` : ''}
            </div>
          </div>
        </div>
        ${S.advancedOpen ? `<div class="card-foot"><button type="button" class="btn btn-ghost btn-sm" id="btn-reset-adv" data-action="reset-adv">${icon('rotate-ccw')}Reset advanced to defaults</button></div>` : ''}
      </section>`;

    const queueList = activeJobs.length
      ? `<ol class="queue-list">${activeJobs.slice().reverse().map((j, i) => `<li class="queue-item"><span class="queue-num">${i + 1}</span><span class="qi-name od-truncate" title="${esc(j.file)}">${esc(j.file)}</span>${badge(j.status)}</li>`).join('')}<li class="queue-item"><span class="queue-num">${position}</span><span class="qi-name muted">Your new job</span></li></ol>`
      : '<p class="helper">The queue is empty, so a new job starts right away.</p>';

    return `
      <div class="page-head"><div><h1 class="h1">New job</h1><p class="lead">Upload a gameplay recording and run plate recognition on this machine.</p></div></div>
      ${summary}
      <div class="two-col">
        <div class="od-stack" style="--od-gap:16px">
          <section class="card" aria-labelledby="up-title">
            <div class="card-header"><div class="card-titles"><h2 class="card-title" id="up-title">Source video</h2><p class="card-desc">One video per job. The file stays on this machine.</p></div></div>
            <div class="card-content od-stack" style="--od-gap:12px">${upload}${err}<input type="file" id="file-video" accept=".mp4,.avi,.mov,.mkv,video/*" hidden></div>
          </section>
          <section class="card" aria-labelledby="basic-title">
            <div class="card-header"><div class="card-titles"><h2 class="card-title" id="basic-title">Settings</h2><p class="card-desc">Defaults work for most 1080p gameplay footage.</p></div></div>
            <div class="card-content"><div class="settings-grid">
              ${sliderField('f-det', 'detConf', 'Detection confidence threshold', 'Minimum detector score for a plate box. Default 0.25.')}
              ${sliderField('f-iou', 'iou', 'Detection IOU threshold', 'Overlap above which duplicate boxes are merged. Default 0.45.')}
              ${numberField('f-ocrint', 'ocrInterval', 'OCR interval', 'Re-run OCR on a track after this many frames since its last attempt. Lower is more thorough but slower. Default 30.', 'frames', 1, 120)}
              ${sliderField('f-minocr', 'minOcrConf', 'Minimum OCR confidence', 'OCR readings below this confidence are discarded. Default 0.30.')}
            </div></div>
          </section>
          ${adv}
          <section class="card start-bar">
            <p class="helper">${icon('info')} Jobs run one at a time, first in, first out. ${activeJobs.length ? `This job will be <strong>#${position}</strong> in the queue.` : 'Nothing is running, so it starts immediately.'}</p>
            <button type="button" class="btn btn-primary btn-lg" id="btn-start" data-action="start">${icon('play')}Start job</button>
          </section>
        </div>
        <aside class="aside-stack" aria-label="Queue">
          <section class="card">
            <div class="card-header"><div class="card-titles"><h2 class="card-title">Queue</h2><p class="card-desc">FIFO, one job at a time</p></div></div>
            <div class="card-content od-stack" style="--od-gap:12px">${queueList}
              ${bj ? `<p class="helper">The models are in use until <strong>${esc(bj.file)}</strong> finishes. Image analysis is unavailable until it finishes.</p>` : ''}
            </div>
          </section>
          <section class="card">
            <div class="card-header"><div class="card-titles"><h2 class="card-title">Server</h2></div></div>
            <div class="card-content"><dl class="kv"><dt>Address</dt><dd>localhost:8000</dd><dt>Detection</dt><dd>CUDA</dd><dt>OCR</dt><dd>${S.ocrCpu ? 'CPU' : 'CUDA'}</dd><dt>Upload limit</dt><dd>500 MB</dd></dl>
            ${S.ocrCpu ? `<p class="field-warn" style="margin-top:12px">${icon('alert-triangle')}<span>OCR is on the CPU. Jobs will take longer than usual.</span></p>` : ''}</div>
          </section>
        </aside>
      </div>`;
  }

  // ------------------------------------------------------------------
  // View: Job
  // ------------------------------------------------------------------
  function jobHeader(job, label, actions) {
    return `<div class="job-head">
      <div class="job-title-block">
        <div class="job-title-row"><h1 class="h1">${esc(job.file)}</h1>${badge(job.status, label)}</div>
        <p class="meta mono">${job.id} · submitted ${esc(job.submitted)} · ${sizeMB(job.bytes)}</p>
      </div>
      <div class="job-actions">${actions || ''}</div>
    </div>`;
  }
  function detailsCard(job) {
    const s = job.settings || S.settings;
    return `<section class="card" aria-labelledby="det-title">
      <div class="card-header"><div class="card-titles"><h2 class="card-title" id="det-title">Job details</h2></div></div>
      <div class="card-content od-stack" style="--od-gap:16px">
        <dl class="kv"><dt>Resolution</dt><dd>1920×1080</dd><dt>Frame rate</dt><dd>30 fps</dd><dt>Frames</dt><dd>${int(job.totalFrames)}</dd><dt>Length</dt><dd>${clock(job.totalFrames / FPS)}</dd></dl>
        <hr class="divider">
        <dl class="kv"><dt>Detection conf.</dt><dd>${(+s.detConf).toFixed(2)}</dd><dt>IOU</dt><dd>${(+s.iou).toFixed(2)}</dd><dt>OCR interval</dt><dd>${s.ocrInterval} frames</dd><dt>Min OCR conf.</dt><dd>${(+s.minOcrConf).toFixed(2)}</dd><dt>Plate regex</dt><dd>${esc(s.regex)}</dd></dl>
        <hr class="divider">
        <dl class="kv"><dt>Detection</dt><dd>CUDA</dd><dt>OCR</dt><dd>${S.ocrCpu ? 'CPU' : 'CUDA'}</dd></dl>
      </div>
    </section>`;
  }
  function logCard(job) {
    return `<section class="card">
      <button type="button" class="disclosure" id="log-btn" data-action="toggle-log" aria-expanded="${S.logOpen}" aria-controls="lv-log">
        ${icon('terminal')}<span class="card-titles"><span class="card-title">Log</span><span class="card-desc" id="lv-logcount">${job.log.length} lines</span></span>${icon('chevron-down', 'chev')}
      </button>
      <pre class="log" id="lv-log" role="log" tabindex="0" aria-label="Job log" data-count="${job.log.length}" ${S.logOpen ? '' : 'hidden'}>${job.log.map(logLineHTML).join('')}</pre>
    </section>`;
  }
  function liveRowHTML(t, r, isNew) {
    return `<tr class="live-row ${isNew ? 'is-new' : ''}" data-live-track="${t.id}" data-idx="${r.idx}">
      <td class="mono">#${t.id}</td>
      <td><div class="plate-cell"><span class="plate" data-cell="plate">${esc(r.plate)}</span><span class="improved">${icon('arrow-up')}Improved</span></div></td>
      <td data-cell="conf">${confHTML(r.conf)}</td>
      <td class="mono">${tStamp(t.start)}</td>
    </tr>`;
  }
  function viewJob() {
    const job = jobs.find((j) => j.id === S.jobId);
    if (!job) {
      return `<div class="card"><div class="empty"><span class="empty-icon">${icon('alert-circle')}</span><p class="empty-title">Job not found</p><p class="empty-text">It may have been deleted.</p><button type="button" class="btn btn-outline" id="btn-nf-history" data-action="nav" data-page="history">Back to history</button></div></div>`;
    }
    const st = job.status;
    if (st === 'queued') return viewQueued(job);
    if (st === 'running' || st === 'finalizing') return viewRunning(job);
    if (st === 'failed') return viewFailed(job);
    if (st === 'cancelled') return viewCancelled(job);
    return viewDone(job);
  }
  function viewQueued(job) {
    const a = ahead;
    const actions = `<button type="button" class="btn btn-danger-outline" id="btn-cancel" data-action="cancel-job" data-id="${job.id}">${icon('x')}Cancel job</button>`;
    return `${jobHeader(job, `Queued (position ${queuePos()})`, actions)}
      <div class="job-grid">
        <div class="od-stack" style="--od-gap:16px">
          <section class="card"><div class="card-content queue-hero" style="padding-top:20px">
            <div class="queue-big" aria-hidden="true"><div><span class="queue-big-num">${queuePos()}</span><span class="queue-big-cap">in queue</span></div></div>
            <div class="queue-copy">
              <h2 class="card-title">${a ? 'Waiting for the job ahead to finish' : 'Starting next'}</h2>
              <p class="helper">Jobs run one at a time in the order they were submitted. This job starts automatically. You can leave this page; it keeps its place in the queue.</p>
              <ol class="queue-list" style="margin-top:8px">
                ${a ? `<li class="queue-item"><span class="queue-num">1</span><span class="qi-name od-truncate">${esc(a.file)}</span>${badge('running', 'Running · ' + Math.round(jobPct(a) * 100) + '%')}</li>` : ''}
                <li class="queue-item"><span class="queue-num">${queuePos()}</span><span class="qi-name od-truncate">${esc(job.file)}</span>${badge('queued', 'This job')}</li>
              </ol>
            </div>
          </div></section>
          ${logCard(job)}
        </div>
        <aside class="aside-stack">${detailsCard(job)}</aside>
      </div>`;
  }
  function viewRunning(job) {
    const fin = job.status === 'finalizing';
    const p = jobPct(job);
    const rows = liveRows(job);
    const cancel = fin
      ? disabledWithTip(`<button type="button" class="btn btn-danger-outline" disabled>${icon('x')}Cancel job</button>`, 'Cancel isn\'t available while finalizing. All frames are processed and the server is writing the annotated video and exports. This usually takes under a minute.', 'cancel-tip', 'tip-end tip-below')
      : `<button type="button" class="btn btn-danger-outline" id="btn-cancel" data-action="cancel-job" data-id="${job.id}">${icon('x')}Cancel job</button>`;
    const elapsed = job.frame / PROC_FPS;
    const fps = (PROC_FPS + Math.sin(job.frame / 90) * 0.9).toFixed(1);
    const progress = fin ? `
      <div class="phase-row"><div class="phase-text"><p class="phase-label">Finalizing video and exports</p><p class="phase-sub">All ${int(job.totalFrames)} frames processed. Writing output files.</p></div><span class="phase-pct">100%</span></div>
      <div class="progress progress-lg is-indeterminate" role="progressbar" aria-label="Finalizing outputs" aria-valuetext="Finalizing"><span class="bar" style="--p:1"></span></div>
      <ul class="steps" id="fin-steps">${finSteps(job)}</ul>
      <div style="margin-top:16px">${alertBox('info', 'info', 'Downloads aren\'t ready yet', 'The results table, annotated video and exports appear here as soon as finalizing completes.')}</div>`
      : `
      <div class="phase-row"><div class="phase-text"><p class="phase-label">Processing frames</p><p class="phase-sub">Detecting, tracking and reading plates</p></div><span class="phase-pct" id="lv-pct">${(p * 100).toFixed(1)}%</span></div>
      <div class="progress progress-lg" role="progressbar" id="lv-progress" aria-label="Frames processed" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(p * 100)}"><span class="bar" id="lv-bar" style="--p:${p}"></span></div>
      <dl class="stats" style="--cols:4;margin-top:16px">
        <div class="stat"><dt>Frames</dt><dd><span id="lv-frames">${int(job.frame)}</span> <span class="of">/ ${int(job.totalFrames)}</span></dd></div>
        <div class="stat"><dt>Processing speed</dt><dd><span id="lv-fps">${fps}</span> <span class="of">fps</span></dd></div>
        <div class="stat"><dt>Elapsed</dt><dd id="lv-elapsed">${clock(elapsed)}</dd></div>
        <div class="stat"><dt>ETA</dt><dd id="lv-eta">${clock((job.totalFrames - job.frame) / PROC_FPS)}</dd></div>
      </dl>
      <p class="live-note">${icon('info')}<span>No video preview while processing. The annotated video and exports are created after the last frame.</span></p>`;

    return `${jobHeader(job, fin ? 'Finalizing' : 'Running · Processing', cancel)}
      <div class="job-grid">
        <div class="od-stack" style="--od-gap:16px">
          <section class="card" aria-label="Progress"><div class="card-content" style="padding-top:20px">${progress}</div></section>
          <section class="card" aria-labelledby="lt-title">
            <div class="card-header with-border"><div class="card-titles"><h2 class="card-title" id="lt-title">Recognized tracks <span class="badge badge-muted" id="lv-count" style="margin-left:6px">${rows.length}</span></h2><p class="card-desc">Best reading per track so far. Rows update in place when a better reading arrives.</p></div></div>
            <div class="table-wrap tracks-scroll" style="border-top:0">
              <table class="table live-table">
                <caption class="sr-only">Recognized tracks so far</caption>
                <thead><tr><th scope="col">Track</th><th scope="col">Best plate</th><th scope="col">Best confidence</th><th scope="col">Sighting start</th></tr></thead>
                <tbody id="lv-tbody">${rows.length ? rows.map((x) => liveRowHTML(x.t, x.r, false)).join('') : `<tr id="lv-empty"><td colspan="4"><div class="empty" style="padding:32px 16px"><span class="empty-icon">${icon('scan')}</span><p class="empty-title">No plates recognized yet</p><p class="empty-text">Tracks appear here as soon as a plate is read.</p></div></td></tr>`}</tbody>
              </table>
            </div>
          </section>
          ${logCard(job)}
        </div>
        <aside class="aside-stack">${detailsCard(job)}</aside>
      </div>`;
  }
  const FIN_STEPS = ['Encoding annotated video', 'Writing per-frame JSON and CSV', 'Writing summary CSV'];
  function finSteps(job) {
    const cur = job.finStep || 0;
    return FIN_STEPS.map((label, i) => {
      const cls = i < cur ? 'is-done' : i === cur ? 'is-active' : 'is-pending';
      const ic = i < cur ? icon('check') : i === cur ? icon('loader', 'spin') : '';
      const state = i < cur ? 'Done' : i === cur ? 'In progress' : 'Waiting';
      return `<li class="step ${cls}"><span class="step-icon" aria-hidden="true">${ic}</span><span>${label}</span><span class="step-state">${state}</span></li>`;
    }).join('');
  }
  function viewFailed(job) {
    const p = jobPct(job);
    return `${jobHeader(job, 'Failed', '')}
      <section class="card terminal"><div class="card-content od-stack" style="--od-gap:16px;padding-top:20px">
        <div class="terminal-head"><span class="terminal-icon danger">${icon('x-circle')}</span><div class="od-stack" style="--od-gap:4px"><h2 class="card-title">This job failed</h2><p class="helper">The server stored this error:</p></div></div>
        <pre class="error-box">${esc(job.error || 'Unknown error')}</pre>
        <dl class="kv" style="max-width:420px"><dt>Stopped at</dt><dd>frame ${int(job.frame)} / ${int(job.totalFrames)} (${Math.round(p * 100)}%)</dd><dt>Ran for</dt><dd>${job.runTime || '—'}</dd></dl>
        <p class="helper">No results or downloads were saved for this job.</p>
        <div class="od-cluster"><button type="button" class="btn btn-primary" id="btn-rerun" data-action="rerun" data-id="${job.id}">${icon('rotate-ccw')}Run again</button><button type="button" class="btn btn-outline" id="btn-job-back" data-action="nav" data-page="history">Back to history</button></div>
      </div></section>`;
  }
  function viewCancelled(job) {
    const p = Math.round(jobPct(job) * 100);
    return `${jobHeader(job, 'Cancelled', '')}
      <section class="card terminal"><div class="card-content od-stack" style="--od-gap:16px;padding-top:20px">
        <div class="terminal-head"><span class="terminal-icon muted">${icon('ban')}</span><div class="od-stack" style="--od-gap:4px"><h2 class="card-title">Cancelled at ${p}%</h2><p class="helper">${p === 0 ? 'Removed from the queue before processing started.' : `${int(job.frame)} of ${int(job.totalFrames)} frames were processed before cancellation.`}</p></div></div>
        <div class="progress is-muted" role="progressbar" aria-label="Progress when cancelled" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${p}"><span class="bar" style="--p:${p / 100}"></span></div>
        <p class="helper">Partial results were discarded, so there is no results table and nothing to download.</p>
        <div class="od-cluster"><button type="button" class="btn btn-primary" id="btn-rerun" data-action="rerun" data-id="${job.id}">${icon('rotate-ccw')}Run again</button><button type="button" class="btn btn-outline" id="btn-job-back" data-action="nav" data-page="history">Back to history</button></div>
      </div></section>`;
  }
  function viewDone(job) {
    const tracks = jobTracks(job);
    const ctx = { key: job.id + '-' + job.variant, tracks, duration: job.totalFrames / FPS, variant: job.variant, scene: job.scene || 'night', base: baseName(job.file), frames: job.totalFrames, emptyAction: true };
    return `${jobHeader(job, job.status === 'warning' ? 'Done with warning' : 'Done', `<button type="button" class="btn btn-outline" id="btn-rerun" data-action="rerun" data-id="${job.id}">${icon('rotate-ccw')}Run again</button>`)}
      <dl class="stats" style="--cols:5;margin-bottom:16px">
        <div class="stat"><dt>Tracks recognized</dt><dd>${tracks.length}</dd></div>
        <div class="stat"><dt>Frames processed</dt><dd>${int(job.totalFrames)}</dd></div>
        <div class="stat"><dt>Video length</dt><dd>${clock(job.totalFrames / FPS)}</dd></div>
        <div class="stat"><dt>Processing time</dt><dd>${job.runTime || '—'}</dd></div>
        <div class="stat"><dt>Devices</dt><dd style="font-size:var(--t-sm)">Det CUDA · OCR ${S.ocrCpu ? 'CPU' : 'CUDA'}</dd></div>
      </dl>
      ${resultsView(ctx)}`;
  }

  // ------------------------------------------------------------------
  // Shared Results view (job page + demo)
  // ------------------------------------------------------------------
  function resultsView(ctx) {
    if (P.key !== ctx.key) { stopPlay(); P.key = ctx.key; P.t = 0; P.selected = null; P.ffmpegAck = false; }
    P.ctx = ctx;
    const noVideo = ctx.variant === 'novideo', ffm = ctx.variant === 'ffmpeg';
    const tracks = ctx.tracks;
    const dups = dupMap(tracks);
    const f = ctx.frames;
    const files = [
      { k: 'summary', group: 'Summary', ic: 'file-table', title: 'Summary CSV', sub: tracks.length ? `Matches the table · ${tracks.length} rows` : 'Matches the table · headers only', size: `${(0.2 + tracks.length * 0.06).toFixed(1)} KB`, name: `${ctx.base}_summary.csv` },
      { k: 'json', group: 'Detailed', ic: 'file-json', title: 'Detailed per-frame JSON', sub: 'Every detection and reading, per frame', size: `${(f * 0.0021).toFixed(1)} MB`, name: `${ctx.base}_frames.json` },
      { k: 'csv', group: 'Detailed', ic: 'file-table', title: 'Detailed per-frame CSV', sub: 'Same data as the JSON, flat', size: `${(f * 0.0009).toFixed(1)} MB`, name: `${ctx.base}_frames.csv` },
      { k: 'video', group: 'Video', ic: 'file-video', title: 'Annotated video', sub: noVideo ? 'Unavailable: the video couldn\'t be created' : ffm ? 'May not play in browsers; use a desktop player' : 'MP4 with plate boxes and labels', size: noVideo ? '—' : `${Math.round(f * 0.087)} MB`, name: `${ctx.base}_annotated.mp4`, disabled: noVideo, warn: ffm },
    ];
    let lastGroup = '';
    const menuItems = files.map((x, i) => {
      let head = '';
      if (x.group !== lastGroup) { head = (i ? '<div class="menu-sep" role="separator"></div>' : '') + `<p class="menu-label" aria-hidden="true">${x.group}</p>`; lastGroup = x.group; }
      return `${head}<button type="button" class="menu-item" role="menuitem" data-action="dl" data-name="${esc(x.name)}" ${x.disabled ? 'aria-disabled="true"' : ''}>${icon(x.ic)}<span class="menu-item-text"><span class="menu-item-title">${x.title}</span><span class="menu-item-sub ${x.warn || x.disabled ? 'warn' : ''}">${x.sub}</span></span><span class="menu-item-size">${x.size}</span></button>`;
    }).join('');
    const mid = 'dl-' + ctx.key.replace(/[^a-z0-9]/gi, '');
    const dlMenu = `<div class="menu-wrap"><button type="button" class="btn btn-outline" id="${mid}-btn" data-menu="${mid}" aria-haspopup="menu" aria-expanded="false">${icon('download')}Download${icon('chevron-down')}</button><div class="menu" id="${mid}" role="menu" aria-labelledby="${mid}-btn" hidden>${menuItems}</div></div>`;

    const banner = noVideo
      ? alertBox('warn', 'alert-triangle', 'Done with warning: annotated video could not be created', 'Recognition finished and the data exports are complete, but the server couldn\'t encode the annotated video. Playback, seeking and the video download are unavailable. Summary and per-frame exports still work.')
      : ffm ? alertBox('warn', 'alert-triangle', 'Video may not play in your browser (FFmpeg missing)', 'FFmpeg wasn\'t found on the server, so the annotated video was saved with a fallback codec that most browsers can\'t decode. The video download still works; open it in a desktop player such as VLC. Data exports are unaffected.') : '';

    const frame = noVideo
      ? `<div class="player-empty">${icon('film-off')}<p class="pe-title">Annotated video unavailable</p><p class="pe-text">The video couldn't be created for this job. The tracks table and data exports are complete.</p></div>`
      : sceneSVG(ctx.scene, ctx.key, null, 'Annotated video frame (placeholder footage) with plate boxes') + `<span class="player-tag">Mock frame</span>` +
        (ffm && !P.ffmpegAck ? `<div class="player-veil" id="ffm-veil">${icon('alert-triangle')}<p class="pe-title">This video may not play in your browser</p><p class="pe-text">It was encoded without FFmpeg. Download it to watch in a desktop player, or try playing it here.</p><div class="pe-actions"><button type="button" class="btn btn-primary btn-sm" id="btn-ffm-try" data-action="ffmpeg-try">${icon('play')}Try playing anyway</button><button type="button" class="btn btn-outline btn-sm" data-action="dl" data-name="${esc(ctx.base)}_annotated.mp4">${icon('download')}Download video</button></div></div>` : '');
    const dis = noVideo ? 'disabled' : '';
    const marks = tracks.map((t) => `<span class="scrub-mark ${P.selected === t.id ? 'is-sel' : ''}" data-mark="${t.id}" style="left:${(t.best / ctx.duration) * 100}%"></span>`).join('');

    const table = tracks.length ? `
      <div class="table-wrap tracks-scroll">
        <table class="table results-table ${noVideo ? 'is-locked' : ''}" id="tracks-table">
          <caption class="sr-only">Recognized tracks. ${noVideo ? 'Seeking is unavailable for this job.' : 'Select a row to seek the video to that track\'s best reading.'}</caption>
          <thead><tr><th scope="col">Track ID</th><th scope="col">Plate</th><th scope="col">Confidence</th><th scope="col">Sighting start</th><th scope="col">Best reading at</th></tr></thead>
          <tbody>${tracks.map((t) => {
            const others = dups[t.plate].filter((id) => id !== t.id);
            return `<tr class="sel-row" tabindex="0" id="row-${t.id}" data-track="${t.id}" ${P.selected === t.id ? 'aria-current="true"' : ''}>
              <td class="mono">#${t.id}</td>
              <td><div class="plate-cell"><span class="plate">${t.plate}</span>${others.length ? `<span class="dup">also track ${others.map((o) => '#' + o).join(', ')}</span>` : ''}</div></td>
              <td>${confHTML(t.conf)}</td>
              <td class="mono">${tStamp(t.start)}</td>
              <td><div class="od-stat"><span class="mono">${tStamp(t.best)}</span><span class="sub mono">frame ${int(t.best * FPS)}</span></div></td>
            </tr>`;
          }).join('')}</tbody>
        </table>
      </div>`
      : `<div class="empty" style="border-top:1px solid var(--border)"><span class="empty-icon">${icon('scan')}</span><p class="empty-title">No plates recognized</p><p class="empty-text">The job finished normally, but no reading passed the confidence thresholds and plate format. Try a lower detection or minimum OCR confidence, or check the plate regex.</p>${ctx.emptyAction ? `<button type="button" class="btn btn-outline" id="btn-empty-new" data-action="nav" data-page="new">${icon('sliders')}Adjust settings in a new job</button>` : ''}</div>`;

    return `<section class="results" aria-labelledby="res-title">
      <div class="results-bar"><h2 class="h2" id="res-title">Results</h2><span class="badge badge-muted">${tracks.length} ${tracks.length === 1 ? 'track' : 'tracks'}</span><span class="od-fill"></span>${dlMenu}</div>
      ${banner}
      <div class="results-grid">
        <section class="card player" aria-label="Annotated video">
          <div class="player-frame">${frame}</div>
          <div class="player-controls">
            <button type="button" class="btn btn-ghost btn-icon btn-sm" id="pl-play" data-action="play" aria-label="Play" ${dis}>${icon('play')}</button>
            <span class="pl-time" id="pl-time">${tStamp(P.t)} / ${tStamp(ctx.duration)}</span>
            <div class="scrub"><input type="range" class="slider" id="pl-scrub" min="0" max="${ctx.duration}" step="0.1" value="${P.t}" style="--pct:${P.t / ctx.duration}" aria-label="Seek" aria-valuetext="${tStamp(P.t)}" ${dis}><div class="scrub-marks" aria-hidden="true">${marks}</div></div>
            <span class="pl-frame" id="pl-frame">frame ${int(P.t * FPS)}</span>
          </div>
          <p class="player-hint">${icon(noVideo ? 'ban' : 'info')}<span>${noVideo ? 'Playback and seeking are disabled because the annotated video couldn\'t be created.' : 'Ticks on the timeline mark each track\'s best reading.'}</span></p>
        </section>
        <section class="card" aria-labelledby="rt-title">
          <div class="card-header" style="padding-bottom:12px"><div class="card-titles"><h3 class="card-title" id="rt-title">Recognized tracks</h3><p class="card-desc">${tracks.length ? (noVideo ? 'Seeking is unavailable for this job.' : 'Select a row to jump to its best reading. Use ↑ ↓ to move.') : 'One row per tracked vehicle.'}</p></div></div>
          ${table}
        </section>
      </div>
    </section>`;
  }

  function updatePlayer() {
    const c = P.ctx;
    const time = $('#pl-time');
    if (!c || !time) return;
    time.textContent = `${tStamp(P.t)} / ${tStamp(c.duration)}`;
    const sc = $('#pl-scrub');
    sc.value = P.t; sc.style.setProperty('--pct', P.t / c.duration); sc.setAttribute('aria-valuetext', tStamp(P.t));
    $('#pl-frame').textContent = 'frame ' + int(P.t * FPS);
    const pb = $('#pl-play');
    pb.innerHTML = icon(P.playing ? 'pause' : 'play');
    pb.setAttribute('aria-label', P.playing ? 'Pause' : 'Play');
    const ov = $('#pl-ov');
    if (ov) ov.innerHTML = overlayAt(c, P.t);
    $$('[data-mark]').forEach((m) => m.classList.toggle('is-sel', +m.dataset.mark === P.selected));
  }
  function stopPlay() { if (P.timer) clearInterval(P.timer); P.timer = null; P.playing = false; }
  function togglePlay() {
    const c = P.ctx; if (!c || c.variant === 'novideo') return;
    if (P.playing) { stopPlay(); updatePlayer(); return; }
    if (c.variant === 'ffmpeg' && !P.ffmpegAck) dismissVeil();
    if (P.t >= c.duration - 0.05) P.t = 0;
    P.playing = true;
    P.timer = setInterval(() => {
      P.t = Math.min(c.duration, +(P.t + 0.1).toFixed(2));
      if (P.t >= c.duration) stopPlay();
      updatePlayer();
    }, 100);
    updatePlayer();
  }
  function dismissVeil() { P.ffmpegAck = true; const v = $('#ffm-veil'); if (v) v.remove(); }
  function selectTrack(id, focusRow) {
    const c = P.ctx; if (!c) return;
    const t = c.tracks.find((x) => x.id === id); if (!t) return;
    P.selected = id;
    $$('#tracks-table tr[data-track]').forEach((r) => { if (+r.dataset.track === id) r.setAttribute('aria-current', 'true'); else r.removeAttribute('aria-current'); });
    if (c.variant !== 'novideo') {
      stopPlay();
      if (c.variant === 'ffmpeg' && !P.ffmpegAck) dismissVeil();
      P.t = t.best;
      updatePlayer();
    }
    if (focusRow) { const r = $('#row-' + id); if (r) r.focus(); }
  }

  // ------------------------------------------------------------------
  // View: History
  // ------------------------------------------------------------------
  function viewHistory() {
    if (!jobs.length) {
      return `<div class="page-head"><div><h1 class="h1">History</h1></div></div><section class="card"><div class="empty"><span class="empty-icon">${icon('history')}</span><p class="empty-title">No jobs yet</p><p class="empty-text">Jobs you start appear here, newest first.</p><button type="button" class="btn btn-primary" id="btn-hist-new" data-action="nav" data-page="new">${icon('plus')}New job</button></div></section>`;
    }
    const rows = jobs.map((j) => {
      const st = j.status;
      let extra = '';
      if (st === 'running') extra = `<span class="sub mono" data-live-pct="${j.id}">${Math.round(jobPct(j) * 100)}%</span>`;
      if (st === 'finalizing') extra = '<span class="sub">exports</span>';
      if (st === 'queued') extra = `<span class="sub">position ${queuePos()}</span>`;
      const dur = st === 'queued' ? '—' : st === 'running' || st === 'finalizing' ? `<span data-live-dur="${j.id}">${clock(j.frame / PROC_FPS)}</span>` : (j.runTime || '—');
      const count = st === 'done' || st === 'warning' ? jobTracks(j).length : st === 'running' || st === 'finalizing' ? `<span data-live-count="${j.id}">${liveRows(j).length}</span>` : '—';
      const canDelete = !(st === 'queued' || st === 'running' || st === 'finalizing');
      const del = canDelete
        ? `<button type="button" class="btn btn-ghost btn-icon btn-sm" id="del-${j.id}" data-action="delete-job" data-id="${j.id}" aria-label="Delete ${esc(j.file)}">${icon('trash')}</button>`
        : disabledWithTip(`<button type="button" class="btn btn-ghost btn-icon btn-sm" disabled aria-label="Delete ${esc(j.file)} (unavailable)">${icon('trash')}</button>`, st === 'queued' ? 'Queued jobs can\'t be deleted. Open the job and cancel it first.' : 'Running jobs can\'t be deleted. Cancel the job first, or wait for it to finish.', 'deltip-' + j.id, 'tip-left');
      return `<tr>
        <td><div class="od-stat" style="--od-gap:2px"><span class="od-truncate" style="font-weight:500;max-width:340px" title="${esc(j.file)}">${esc(j.file)}</span><span class="sub mono">${j.id}</span></div></td>
        <td class="mono" style="white-space:nowrap">${esc(j.submitted)}</td>
        <td><div class="od-cluster" style="--od-gap:6px">${badge(st)}${extra}</div></td>
        <td class="mono">${dur}</td>
        <td class="mono right">${count}</td>
        <td class="right"><div class="od-row" style="justify-content:flex-end;--od-gap:4px"><button type="button" class="btn btn-outline btn-sm" id="open-${j.id}" data-action="open-job" data-id="${j.id}" aria-label="Open ${esc(j.file)}">Open</button>${del}</div></td>
      </tr>`;
    }).join('');
    return `<div class="page-head"><div><h1 class="h1">History</h1><p class="lead">All jobs on this machine, newest first. Results and exports stay until you delete a job.</p></div><button type="button" class="btn btn-primary" id="btn-hist-new" data-action="nav" data-page="new">${icon('plus')}New job</button></div>
      <section class="card"><div class="table-wrap">
        <table class="table">
          <caption class="sr-only">Job history, newest first</caption>
          <thead><tr><th scope="col">Source file</th><th scope="col">Submitted</th><th scope="col">Status</th><th scope="col">Duration</th><th scope="col" class="right">Tracks</th><th scope="col" class="right">Actions</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div></section>`;
  }

  // ------------------------------------------------------------------
  // View: Image
  // ------------------------------------------------------------------
  function imageScene(annotated, empty) {
    let inner = '';
    if (!empty) {
      IMAGE_PLATES.forEach((p) => { inner += carSVG(p.box, p.box.x, p.plate, 'night'); });
      if (annotated) IMAGE_PLATES.forEach((p) => { inner += boxSVG(p.box, p.box.x, `${p.plate} ${pct(p.conf)}`, false); });
    }
    return sceneSVG(empty ? 'rain' : 'night', empty ? 'imgempty' : 'img', inner, annotated ? 'Annotated screenshot with plate boxes (placeholder)' : 'Selected screenshot (placeholder)');
  }
  function viewImage() {
    const im = S.image, st = im.state;
    const bj = busyJob();
    let left;
    if (!im.file) {
      left = `<div class="dropzone" id="img-drop" data-drop="image"><span class="dz-icon">${icon('image')}</span><p class="dz-title">Drag a screenshot here</p><p class="dz-sub">PNG, JPG or WEBP · one image at a time</p><div class="dz-row"><button type="button" class="btn btn-outline btn-sm" id="btn-img-browse" data-action="img-browse">Browse files</button></div></div>
        ${im.error ? alertBox('danger', 'alert-circle', 'Unsupported file type', `<code>${esc(im.error)}</code> isn't an image. Choose a PNG, JPG or WEBP file.`, '', 'role="alert"') : ''}`;
    } else {
      const annotated = st === 'result' || st === 'empty';
      const empty = st === 'empty';
      left = `<div class="file-card"><span class="file-icon">${icon('image')}</span><div class="file-text"><span class="file-name od-truncate" title="${esc(im.file.name)}">${esc(im.file.name)}</span><span class="file-meta">${sizeMB(im.file.size)} · 1920×1080</span></div>
          <button type="button" class="btn btn-outline btn-sm" id="btn-img-browse" data-action="img-browse">Replace</button>
          <button type="button" class="btn btn-ghost btn-icon btn-sm" id="btn-img-remove" data-action="img-remove" aria-label="Remove image">${icon('x')}</button></div>
        ${st === 'busy' ? alertBox('warn', 'alert-triangle', 'Models busy, a video job is running', `Image analysis is unavailable while a video job runs. Image requests don't wait or queue behind videos, so this one was refused. Your image is still selected; retry once ${bj ? `<strong>${esc(bj.file)}</strong> finishes (${bj.status === 'finalizing' ? 'finalizing' : Math.round(jobPct(bj) * 100) + '%'})` : 'the video job finishes'}.`, `<button type="button" class="btn btn-primary btn-sm" id="btn-img-retry" data-action="img-run">${icon('rotate-ccw')}Retry</button>${bj ? `<button type="button" class="btn btn-outline btn-sm" id="btn-img-job" data-action="open-job" data-id="${bj.id}">View job</button>` : ''}`, 'role="alert"') : ''}
        <div class="img-frame">${imageScene(annotated, empty)}<span class="player-tag">${annotated ? 'Annotated · mock' : 'Preview · mock'}</span>${st === 'loading' ? `<div class="img-loading">${icon('loader', 'spin')}<span>Recognizing plates…</span></div>` : ''}</div>
        ${st === 'ready' ? `<div class="od-row"><button type="button" class="btn btn-primary" id="btn-img-run" data-action="img-run">${icon('scan')}Recognize plates</button><span class="helper">Uses the current default settings.</span></div>` : ''}
        ${st === 'loading' ? `<div class="od-row"><button type="button" class="btn btn-primary" disabled>${icon('loader', 'spin')}Recognizing…</button></div>` : ''}
        ${annotated ? `<div class="od-row"><button type="button" class="btn btn-outline" id="btn-img-run" data-action="img-run">${icon('rotate-ccw')}Run again</button></div>` : ''}`;
    }

    let right;
    if (st === 'result') {
      right = `<div class="table-wrap" style="border-top:1px solid var(--border)"><table class="table"><caption class="sr-only">Recognized plates in this image</caption>
        <thead><tr><th scope="col">Plate</th><th scope="col">Confidence</th><th scope="col" class="right">Copy</th></tr></thead>
        <tbody>${IMAGE_PLATES.map((p, i) => `<tr><td><span class="plate">${p.plate}</span></td><td>${confHTML(p.conf)}</td><td class="right"><button type="button" class="btn btn-ghost btn-icon btn-sm" id="copy-${i}" data-action="copy" data-plate="${p.plate}" aria-label="Copy ${p.plate}">${icon('copy')}</button></td></tr>`).join('')}</tbody></table></div>`;
    } else if (st === 'empty') {
      right = `<div class="empty" style="border-top:1px solid var(--border)"><span class="empty-icon">${icon('scan')}</span><p class="empty-title">No plates recognized</p><p class="empty-text">No plate in this image passed the detection and OCR thresholds. Try a closer or sharper screenshot.</p></div>`;
    } else if (st === 'loading') {
      right = `<div class="card-content od-stack" style="--od-gap:12px;border-top:1px solid var(--border)" aria-busy="true"><span class="skeleton" style="width:70%"></span><span class="skeleton" style="width:55%"></span><span class="skeleton" style="width:62%"></span></div>`;
    } else if (st === 'busy') {
      right = `<div class="empty" style="border-top:1px solid var(--border)"><span class="empty-icon">${icon('clock')}</span><p class="empty-title">Not analyzed: models busy</p><p class="empty-text">Image analysis is unavailable until the video job finishes. Your image is kept, so you can retry.</p></div>`;
    } else {
      right = `<div class="empty" style="border-top:1px solid var(--border)"><span class="empty-icon">${icon('scan')}</span><p class="empty-title">No results yet</p><p class="empty-text">${im.file ? 'Select Recognize plates to read the plates in this image.' : 'Choose a screenshot to see recognized plates here.'}</p></div>`;
    }

    return `<div class="page-head"><div><h1 class="h1">Image</h1><p class="lead">Recognize plates in a single screenshot. Uses the same models as video jobs.</p></div></div>
      <div class="image-grid">
        <section class="card" aria-labelledby="img-title"><div class="card-header"><div class="card-titles"><h2 class="card-title" id="img-title">Image</h2><p class="card-desc">PNG, JPG or WEBP</p></div></div>
          <div class="card-content od-stack" style="--od-gap:12px">${left}<input type="file" id="file-image" accept="image/png,image/jpeg,image/webp" hidden></div></section>
        <section class="card" aria-labelledby="ip-title"><div class="card-header" style="padding-bottom:12px"><div class="card-titles"><h2 class="card-title" id="ip-title">Recognized plates ${st === 'result' ? `<span class="badge badge-muted" style="margin-left:6px">${IMAGE_PLATES.length}</span>` : ''}</h2><p class="card-desc">Plate text and confidence per detection</p></div></div>${right}</section>
      </div>`;
  }

  // ------------------------------------------------------------------
  // View: Demo
  // ------------------------------------------------------------------
  function viewDemo() {
    const d = DEMO[S.demoSample];
    const ctx = { key: 'demo-' + S.demoSample, tracks: d.tracks, duration: d.duration, variant: 'normal', scene: d.scene, base: baseName(d.file), frames: d.duration * FPS, emptyAction: false };
    const seg = Object.keys(DEMO).map((k) => `<button type="button" class="segment" role="radio" id="seg-${k}" data-action="sample" data-sample="${k}" aria-checked="${S.demoSample === k}" tabindex="${S.demoSample === k ? 0 : -1}"><span>${DEMO[k].label}</span><span class="segment-sub">${DEMO[k].duration} s</span></button>`).join('');
    return `<div class="demo-intro">
        <div><h1 class="h1">Plate recognition on GTA V footage</h1><p class="lead">Completed results for two short sample clips, processed ahead of time. Select a track to jump to its best reading.</p></div>
        <div class="od-cluster" style="--od-gap:12px">
          <div class="segmented" role="radiogroup" aria-label="Sample clip">${seg}</div>
          ${tip(`<span class="tip-target" tabindex="0" aria-describedby="pre-tip"><span class="badge badge-info">${icon('check-circle')}Preprocessed</span></span>`, 'These clips were processed ahead of time with the default settings. Nothing runs in this demo; results load instantly.', 'pre-tip', 'tip-end tip-below')}
        </div>
      </div>
      ${resultsView(ctx)}`;
  }

  // ------------------------------------------------------------------
  // Render
  // ------------------------------------------------------------------
  const VIEWS = { new: viewNew, job: viewJob, history: viewHistory, image: viewImage, demo: viewDemo };
  let lastPage = null;
  function render(opts = {}) {
    const a = document.activeElement;
    const fid = a && a !== document.body && a.id ? a.id : null;
    if (lastPage !== S.page) { stopPlay(); closeMenus(); }
    document.body.classList.toggle('is-demo', S.page === 'demo');
    renderSidebar();
    renderHeader();
    if (!['job', 'demo'].includes(S.page)) P.ctx = null;
    $('#view').innerHTML = VIEWS[S.page]();
    if (!$('#pl-time')) P.ctx = null;
    updatePlayer();
    const log = $('#lv-log'); if (log) log.scrollTop = log.scrollHeight;
    if (lastPage !== S.page || opts.top) window.scrollTo(0, 0);
    lastPage = S.page;
    syncSwitcher();
    if (opts.focus) { const el = typeof opts.focus === 'string' ? document.getElementById(opts.focus) : opts.focus; if (el) { el.focus({ preventScroll: true }); return; } }
    if (fid) { const el = document.getElementById(fid); if (el && !el.disabled) el.focus({ preventScroll: true }); }
  }
  function go(page, extra = {}) {
    Object.assign(S, extra);
    S.page = page;
    render({ focus: extra.focus || null, top: true });
  }
  function rerenderIf(page) { if (S.page === page) render(); }

  // ------------------------------------------------------------------
  // Live job simulation
  // ------------------------------------------------------------------
  function logLine(job, f, text, cls = '') {
    return { ts: hms(job.clock0 + 4 + f / PROC_FPS), text, cls };
  }
  function logLineHTML(l) {
    const lvl = l.cls === 'lv-warn' ? 'WARN ' : 'INFO ';
    return `<span class="lv-ts">[${l.ts}]</span> <span class="${l.cls}">${lvl} ${esc(l.text)}</span>\n`;
  }
  function jobEvents(job) {
    const ev = [];
    jobTracks(job).forEach((t) => readings(t).forEach((r, i) => ev.push({ f: r.f, i, t, r })));
    for (let f = 600; f < job.totalFrames; f += 600) ev.push({ f, prog: true });
    ev.sort((a, b) => a.f - b.f || (a.prog ? 1 : 0) - (b.prog ? 1 : 0));
    return ev;
  }
  function eventLine(job, e) {
    if (e.prog) return logLine(job, e.f, `progress ${int(e.f)}/${int(job.totalFrames)} frames · ${(PROC_FPS + Math.sin(e.f / 90) * 0.9).toFixed(1)} fps`);
    if (e.i === 0) return logLine(job, e.f, `track #${e.t.id} opened · first reading ${e.r.plate} (${pct(e.r.conf)}) @ frame ${e.f}`);
    return logLine(job, e.f, `track #${e.t.id} best reading improved → ${e.r.plate} (${pct(e.r.conf)}) @ frame ${e.f}`, 'lv-ok');
  }
  function startLines(job) {
    const s = job.settings || S.settings;
    const l = [
      logLine(job, 0, `job ${job.id} started · ${job.file}`),
      logLine(job, 0, `video 1920x1080 @ 30.00 fps · ${int(job.totalFrames)} frames`),
      logLine(job, 0, 'detection model loaded on cuda:0'),
      S.ocrCpu ? logLine(job, 0, 'OCR model running on cpu · recognition will be slower', 'lv-warn') : logLine(job, 0, 'OCR model loaded on cuda:0'),
      logLine(job, 0, `settings det_conf=${(+s.detConf).toFixed(2)} iou=${(+s.iou).toFixed(2)} ocr_interval=${s.ocrInterval} min_ocr_conf=${(+s.minOcrConf).toFixed(2)}`),
    ];
    return l;
  }
  function buildLog(job, upto) {
    return startLines(job).concat(jobEvents(job).filter((e) => e.f <= upto).map((e) => eventLine(job, e)));
  }
  function finalLines(job, step) {
    const l = [logLine(job, job.totalFrames, `all ${int(job.totalFrames)} frames processed · finalizing outputs`)];
    for (let i = 0; i <= step && i < FIN_STEPS.length; i++) l.push(logLine(job, job.totalFrames + (i + 1) * 40, FIN_STEPS[i].toLowerCase() + '…'));
    return l;
  }

  function setAhead() {
    clearAhead();
    const idx = jobs.indexOf(live);
    const a = jobs[idx + 1];
    if (!a) return;
    a.prev = ACTIVE.includes(a.status) ? { status: 'done', variant: 'normal', frame: a.totalFrames } : { status: a.status, variant: a.variant, frame: a.frame };
    a.status = 'running';
    a.frame = Math.round(a.totalFrames * 0.88);
    a.log = buildLog(a, a.frame);
    ahead = a;
  }
  function clearAhead(override) {
    if (!ahead) return;
    const p = Object.assign({}, ahead.prev, override || {});
    ahead.status = p.status; ahead.variant = p.variant; ahead.frame = p.frame;
    if (p.status === 'done' && !ahead.runTime) ahead.runTime = clock(ahead.totalFrames / PROC_FPS);
    if (p.status === 'cancelled') ahead.runTime = clock(ahead.frame / PROC_FPS);
    ahead = null;
  }
  function startRunning(frame) {
    clearAhead();
    live.status = 'running';
    live.frame = frame;
    live.wait = 0;
    live.log = buildLog(live, frame);
  }
  function ensureLiveListed() { if (!jobs.includes(live)) jobs.unshift(live); }
  function setLive(kind) {
    ensureLiveListed();
    const j = live;
    if (kind !== 'queued') clearAhead();
    j.wait = 0;
    if (kind === 'queued') { j.status = 'queued'; j.frame = 0; j.log = [logLine(j, 0, `job ${j.id} queued · ${j.file}`)]; setAhead(); }
    else if (kind === 'running') startRunning(1240);
    else if (kind === 'finalizing') { j.status = 'finalizing'; j.frame = j.totalFrames; j.finStep = 0; j.finTicks = 0; j.log = buildLog(j, j.totalFrames).concat(finalLines(j, 0)); }
    else if (['done', 'empty', 'novideo', 'ffmpeg'].includes(kind)) {
      j.variant = kind === 'done' ? 'normal' : kind;
      j.status = kind === 'novideo' ? 'warning' : 'done';
      j.frame = j.totalFrames; j.runTime = clock(j.totalFrames / PROC_FPS);
      j.log = buildLog(j, j.totalFrames).concat(finalLines(j, 2));
    } else if (kind === 'failed') { j.status = 'failed'; j.frame = 1812; j.runTime = clock(1812 / PROC_FPS); j.error = 'Server restarted while this job was running'; }
    else if (kind === 'cancelled') { j.status = 'cancelled'; j.frame = 2160; j.runTime = clock(2160 / PROC_FPS); }
  }

  function tick() {
    if (!S.auto) return;
    const j = live;
    if (!jobs.includes(j)) return;
    if (j.status === 'queued') {
      j.wait = (j.wait || 0) + 1;
      if (j.wait >= 20) {
        const a = ahead;
        startRunning(0);
        if (a) toast('Job started', `${a.file} finished. ${j.file} is now processing.`, 'ok');
        statusChanged();
      }
    } else if (j.status === 'running') {
      const prev = j.frame;
      j.frame = Math.min(j.totalFrames, j.frame + 36);
      jobEvents(j).filter((e) => e.f > prev && e.f <= j.frame).forEach((e) => j.log.push(eventLine(j, e)));
      if (j.frame >= j.totalFrames) {
        j.status = 'finalizing'; j.finStep = 0; j.finTicks = 0;
        j.log = j.log.concat(finalLines(j, 0));
        statusChanged();
      } else patchLive();
    } else if (j.status === 'finalizing') {
      j.finTicks = (j.finTicks || 0) + 1;
      if (j.finTicks % 10 === 0) {
        j.finStep++;
        if (j.finStep >= FIN_STEPS.length) {
          j.status = 'done'; j.variant = 'normal'; j.runTime = clock(j.totalFrames / PROC_FPS);
          j.log.push(logLine(j, j.totalFrames + 200, `job finished · ${jobTracks(j).length} tracks recognized`, 'lv-ok'));
          toast('Job finished', `${j.file} · ${jobTracks(j).length} tracks recognized. Downloads are ready.`, 'ok');
          statusChanged();
        } else {
          j.log.push(logLine(j, j.totalFrames + (j.finStep + 1) * 40, FIN_STEPS[j.finStep].toLowerCase() + '…'));
          const steps = $('#fin-steps');
          if (steps && S.page === 'job' && S.jobId === j.id) steps.innerHTML = finSteps(j);
          patchLog(j);
        }
      }
    }
  }
  function statusChanged() {
    if (S.page === 'job' || S.page === 'history') render();
    else { renderSidebar(); renderHeader(); syncSwitcher(); }
  }
  function patchLog(j) {
    const log = $('#lv-log');
    if (!log || S.jobId !== j.id) return;
    const have = +log.dataset.count;
    if (j.log.length > have) {
      const nearBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
      log.insertAdjacentHTML('beforeend', j.log.slice(have).map(logLineHTML).join(''));
      log.dataset.count = j.log.length;
      const c = $('#lv-logcount'); if (c) c.textContent = j.log.length + ' lines';
      if (nearBottom) log.scrollTop = log.scrollHeight;
    }
  }
  function patchLive() {
    const j = live;
    const p = jobPct(j);
    const bp = $('#busy-pct'); if (bp) bp.textContent = Math.round(p * 100) + '%';
    const bpill = $('#busy-pill'); if (bpill) bpill.setAttribute('aria-label', `Models busy: a video job is running, ${Math.round(p * 100)}% done. Open job.`);
    const hp = $(`[data-live-pct="${j.id}"]`); if (hp) hp.textContent = Math.round(p * 100) + '%';
    const hd = $(`[data-live-dur="${j.id}"]`); if (hd) hd.textContent = clock(j.frame / PROC_FPS);
    const hc = $(`[data-live-count="${j.id}"]`); if (hc) hc.textContent = liveRows(j).length;
    if (!(S.page === 'job' && S.jobId === j.id)) return;
    const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    set('lv-pct', (p * 100).toFixed(1) + '%');
    const bar = $('#lv-bar'); if (bar) bar.style.setProperty('--p', p);
    const pr = $('#lv-progress'); if (pr) pr.setAttribute('aria-valuenow', Math.round(p * 100));
    set('lv-frames', int(j.frame));
    set('lv-fps', (PROC_FPS + Math.sin(j.frame / 90) * 0.9).toFixed(1));
    set('lv-elapsed', clock(j.frame / PROC_FPS));
    set('lv-eta', clock((j.totalFrames - j.frame) / PROC_FPS));
    const tbody = $('#lv-tbody');
    if (tbody) {
      const rows = liveRows(j);
      rows.forEach(({ t, r }) => {
        const el = tbody.querySelector(`[data-live-track="${t.id}"]`);
        if (!el) {
          const empty = $('#lv-empty'); if (empty) empty.remove();
          tbody.insertAdjacentHTML('beforeend', liveRowHTML(t, r, true));
        } else if (+el.dataset.idx !== r.idx) {
          el.dataset.idx = r.idx;
          el.querySelector('[data-cell="plate"]').textContent = r.plate;
          el.querySelector('[data-cell="conf"]').innerHTML = confHTML(r.conf);
          el.classList.remove('is-flash-out');
          el.classList.add('is-flash');
          setTimeout(() => { el.classList.add('is-flash-out'); el.classList.remove('is-flash'); }, 900);
          setTimeout(() => el.classList.remove('is-flash-out'), 2300);
        }
      });
      set('lv-count', rows.length);
    }
    patchLog(j);
  }

  // ------------------------------------------------------------------
  // Toasts, dialogs, menus
  // ------------------------------------------------------------------
  function toast(title, desc = '', tone = '') {
    const el = document.createElement('div');
    el.className = 'toast' + (tone ? ' toast-' + tone : '');
    const ic = tone === 'ok' ? 'check-circle' : tone === 'warn' ? 'alert-triangle' : tone === 'danger' ? 'x-circle' : 'info';
    el.innerHTML = `${icon(ic)}<div class="toast-body"><p class="toast-title">${esc(title)}</p>${desc ? `<p class="toast-desc">${esc(desc)}</p>` : ''}</div><button type="button" class="btn btn-ghost btn-icon btn-xs" aria-label="Dismiss notification">${icon('x')}</button>`;
    const kill = () => { if (!el.isConnected) return; el.classList.add('is-leaving'); setTimeout(() => el.remove(), 170); };
    el.querySelector('button').addEventListener('click', kill);
    $('#toasts').appendChild(el);
    const all = $$('#toasts .toast'); if (all.length > 3) all[0].remove();
    setTimeout(kill, 5000);
  }

  let confirmCb = null, confirmReturn = null;
  function confirmDialog(o) {
    const d = $('#confirm');
    $('#confirm-title').textContent = o.title;
    $('#confirm-body').innerHTML = o.body;
    $('#confirm-ok').textContent = o.ok;
    $('#confirm-cancel').textContent = o.cancel || 'Cancel';
    $('#confirm-icon').innerHTML = icon(o.icon || 'alert-triangle');
    confirmCb = o.onOk; confirmReturn = o.returnFocus || null;
    d.showModal();
    requestAnimationFrame(() => $('#confirm-cancel').focus());
  }
  $('#confirm-ok').addEventListener('click', () => { const cb = confirmCb; confirmCb = null; $('#confirm').close('ok'); if (cb) cb(); });
  $('#confirm-cancel').addEventListener('click', () => $('#confirm').close('cancel'));
  $('#confirm').addEventListener('close', () => {
    const rf = confirmReturn; confirmReturn = null; confirmCb = null;
    setTimeout(() => {
      let el = typeof rf === 'function' ? rf() : null;
      if (!el || !document.contains(el)) el = $('#view');
      el.focus();
    }, 0);
  });

  let openMenu = null;
  function showMenu(btn) {
    closeMenus();
    const m = document.getElementById(btn.dataset.menu); if (!m) return;
    m.hidden = false; btn.setAttribute('aria-expanded', 'true');
    openMenu = { btn, m };
    const first = m.querySelector('[role="menuitem"]:not([aria-disabled="true"])');
    if (first) first.focus();
  }
  function closeMenus(focusBtn) {
    if (!openMenu) return;
    const { btn, m } = openMenu; openMenu = null;
    if (m.isConnected) m.hidden = true;
    if (btn.isConnected) { btn.setAttribute('aria-expanded', 'false'); if (focusBtn) btn.focus(); }
  }

  // ------------------------------------------------------------------
  // Actions
  // ------------------------------------------------------------------
  function takeVideo(file) {
    const name = file.name, size = file.size;
    const ext = (name.includes('.') ? name.split('.').pop() : '').toLowerCase();
    S.startErrors = [];
    if (!['mp4', 'avi', 'mov', 'mkv'].includes(ext)) S.upload = { file: null, error: { kind: 'type', name, size, ext: ext || 'unknown' } };
    else if (size > 500 * MB) S.upload = { file: null, error: { kind: 'size', name, size } };
    else if (size === 0 || /corrupt|broken/i.test(name)) S.upload = { file: null, error: { kind: 'unreadable', name, size } };
    else S.upload = { file: { name, size, ext, mock: !!file.mock }, error: null };
    render({ focus: S.upload.error ? 'btn-browse' : 'btn-browse' });
  }
  function takeImage(file) {
    if (!/\.(png|jpe?g|webp)$/i.test(file.name)) { S.image = { state: 'idle', file: null, error: file.name }; render({ focus: 'btn-img-browse' }); return; }
    S.image = { state: 'ready', file: { name: file.name, size: file.size || 2.4 * MB }, error: null };
    render({ focus: 'btn-img-run' });
  }
  function runImage() {
    const bj = busyJob();
    if (bj) {
      const was = S.image.state;
      S.image.state = 'busy';
      if (was === 'busy') toast('Models are still busy', `Image analysis is unavailable until ${bj.file} finishes (${bj.status === 'finalizing' ? 'finalizing' : Math.round(jobPct(bj) * 100) + '%'}).`, 'warn');
      render({ focus: 'btn-img-retry' });
      return;
    }
    S.image.state = 'loading';
    render();
    setTimeout(() => {
      if (S.image.state !== 'loading') return;
      S.image.state = /empty/i.test(S.image.file.name) ? 'empty' : 'result';
      if (S.page === 'image') render({ focus: 'btn-img-run' });
    }, 900);
  }
  function doStart() {
    const errs = [];
    if (!S.upload.file) errs.push({ target: 'btn-browse', text: S.upload.error ? 'Choose a supported video. The selected file can\'t be used.' : 'Choose a video file to process.' });
    const rx = checkRegex(S.settings.regex);
    if (!rx.ok) { errs.push({ target: 'f-regex', text: 'Plate regex isn\'t a valid regular expression.' }); S.advancedOpen = true; S.regexChecked = true; }
    const oi = +S.settings.ocrInterval;
    if (!(oi >= 1 && oi <= 120)) errs.push({ target: 'f-ocrint', text: 'OCR interval must be between 1 and 120 frames.' });
    if (errs.length) { S.startErrors = errs; render({ focus: 'start-summary' }); return; }
    S.startErrors = [];
    const now = new Date();
    const job = {
      id: 'j_' + String(++seq).padStart(4, '0'), file: S.upload.file.name, bytes: S.upload.file.size,
      submitted: `Today ${pad(now.getHours())}:${pad(now.getMinutes())}`, clock0: now.getHours() * 3600 + now.getMinutes() * 60 + now.getSeconds(),
      status: 'queued', frame: 0, totalFrames: 3600, variant: 'normal', scene: 'night', live: true, log: [], settings: Object.assign({}, S.settings),
    };
    clearAhead();
    const hadActive = jobs.some((j) => ACTIVE.includes(j.status));
    live.live = false;
    jobs.unshift(job);
    live = job;
    if (hadActive) { setLive('queued'); toast('Job queued', `${job.file} is #${queuePos()} in the queue.`); }
    else { startRunning(0); toast('Job started', `${job.file} is processing.`, 'ok'); }
    S.upload = { file: null, error: null };
    go('job', { jobId: job.id, focus: 'view' });
  }
  function cancelJob(job) {
    if (job === ahead) {
      clearAhead({ status: 'cancelled', frame: job.frame });
      if (live.status === 'queued') startRunning(0);
    } else if (job.status === 'queued') {
      clearAhead(); job.status = 'cancelled'; job.frame = 0; job.runTime = '00:00';
    } else {
      job.status = 'cancelled'; job.runTime = clock(job.frame / PROC_FPS);
    }
    toast('Job cancelled', `${job.file} stopped at ${Math.round(jobPct(job) * 100)}%. Partial results were discarded.`);
    statusChanged();
  }
  function setTheme(t) {
    document.documentElement.classList.toggle('dark', t === 'dark');
    try { localStorage.setItem('alpr-theme', t); } catch (e) { /* storage unavailable in sandbox */ }
    renderHeader(); syncSwitcher();
  }
  function setUpload(kind) {
    S.startErrors = []; S.regexChecked = false; S.settings.regex = DEFAULTS.regex;
    const mk = (name, mb) => ({ name, size: mb * MB, mock: true });
    if (kind === 'none') S.upload = { file: null, error: null };
    else if (kind === 'valid') takeVideo(mk('vinewood_night_patrol.mp4', 348.2));
    else if (kind === 'type') takeVideo(mk('capture_2026-12-11.webm', 41.6));
    else if (kind === 'size') takeVideo(mk('full_session_raw.mkv', 812.4));
    else if (kind === 'unreadable') takeVideo(mk('corrupted_capture.mp4', 128.0));
    else if (kind === 'regex') { takeVideo(mk('vinewood_night_patrol.mp4', 348.2)); S.settings.regex = '^\\d{2}[A-Z{3}\\d{3}$'; S.advancedOpen = true; S.regexChecked = true; }
  }

  // ------------------------------------------------------------------
  // Event wiring (delegated from stable ancestors)
  // ------------------------------------------------------------------
  document.addEventListener('click', (e) => {
    if (openMenu && !e.target.closest('.menu-wrap')) closeMenus();
    const menuBtn = e.target.closest('[data-menu]');
    if (menuBtn) { if (openMenu && openMenu.btn === menuBtn) closeMenus(); else showMenu(menuBtn); return; }

    const row = e.target.closest('#tracks-table tr[data-track]');
    if (row) { selectTrack(+row.dataset.track); return; }

    const a = e.target.closest('[data-action]');
    if (!a || a.disabled) return;
    const act = a.dataset.action;
    switch (act) {
      case 'nav': {
        const page = a.dataset.page;
        if (page === 'job') S.jobId = live.id;
        const fromView = !!a.closest('#view');
        go(page, fromView ? { focus: 'view' } : {});
        break;
      }
      case 'open-job': go('job', { jobId: a.dataset.id, focus: 'view' }); break;
      case 'browse-video': $('#file-video').click(); break;
      case 'remove-file': S.upload = { file: null, error: null }; render({ focus: 'btn-browse' }); break;
      case 'start': doStart(); break;
      case 'toggle-adv': S.advancedOpen = !S.advancedOpen; render(); break;
      case 'switch': S.settings[a.dataset.key] = !S.settings[a.dataset.key]; render(); break;
      case 'reset-adv': ['regex', 'ocrThresh', 'trackMaxAge', 'minPlateWidth', 'enhance', 'clahe', 'claheClip', 'claheTile', 'sharpen', 'sharpenStrength', 'blur', 'blurKernel'].forEach((k) => { S.settings[k] = DEFAULTS[k]; }); S.regexChecked = false; S.startErrors = S.startErrors.filter((x) => x.target !== 'f-regex'); render(); toast('Advanced settings reset', 'Defaults restored.'); break;
      case 'regex-reset': S.settings.regex = DEFAULTS.regex; S.regexChecked = true; S.startErrors = S.startErrors.filter((x) => x.target !== 'f-regex'); render({ focus: 'f-regex' }); break;
      case 'focus': { const t = document.getElementById(a.dataset.target); if (t) { t.scrollIntoView({ block: 'center' }); t.focus(); } break; }
      case 'toggle-log': {
        S.logOpen = !S.logOpen;
        a.setAttribute('aria-expanded', S.logOpen);
        const log = $('#lv-log'); if (log) { log.hidden = !S.logOpen; log.scrollTop = log.scrollHeight; }
        break;
      }
      case 'cancel-job': {
        const job = jobs.find((j) => j.id === a.dataset.id); if (!job) return;
        const queued = job.status === 'queued';
        confirmDialog({
          title: queued ? 'Remove this job from the queue?' : 'Cancel this job?',
          body: queued
            ? `<p><strong>${esc(job.file)}</strong> hasn't started yet. It will be removed from the queue.</p>`
            : `<p>Processing of <strong>${esc(job.file)}</strong> stops at frame ${int(job.frame)} of ${int(job.totalFrames)} (${Math.round(jobPct(job) * 100)}%).</p><p>Partial results, including the tracks recognized so far, will be discarded. This can't be undone.</p>`,
          ok: queued ? 'Remove from queue' : 'Cancel job', cancel: queued ? 'Keep in queue' : 'Keep running', icon: 'alert-triangle',
          onOk: () => cancelJob(job),
          returnFocus: () => $('#btn-rerun') || $('#btn-cancel'),
        });
        break;
      }
      case 'delete-job': {
        const job = jobs.find((j) => j.id === a.dataset.id); if (!job) return;
        const idx = jobs.indexOf(job);
        const hasOutputs = job.status === 'done' || job.status === 'warning';
        confirmDialog({
          title: 'Delete this job?',
          body: `<p><strong>${esc(job.file)}</strong> ${hasOutputs ? 'and its outputs (results, annotated video, summary and per-frame exports) will be removed from this machine.' : 'and its log will be removed from the history.'}</p><p>The source video isn't affected. This can't be undone.</p>`,
          ok: 'Delete job', icon: 'trash',
          onOk: () => { jobs.splice(jobs.indexOf(job), 1); toast('Job deleted', job.file); render(); },
          returnFocus: () => { const next = jobs[Math.min(idx, jobs.length - 1)]; return next ? document.getElementById('open-' + next.id) : $('#btn-hist-new'); },
        });
        break;
      }
      case 'rerun': {
        const job = jobs.find((j) => j.id === a.dataset.id);
        if (job) { S.upload = { file: { name: job.file, size: job.bytes, ext: job.file.split('.').pop(), mock: true }, error: null }; if (job.settings) S.settings = Object.assign({}, job.settings); }
        go('new', { focus: 'btn-start' });
        toast('Settings loaded', 'Same source video and settings. Review, then start the job.');
        break;
      }
      case 'play': togglePlay(); break;
      case 'ffmpeg-try': dismissVeil(); togglePlay(); { const pb = $('#pl-play'); if (pb) pb.focus(); } break;
      case 'dl': {
        if (a.getAttribute('aria-disabled') === 'true') return;
        closeMenus(true);
        toast('Download started', a.dataset.name, 'ok');
        break;
      }
      case 'img-browse': $('#file-image').click(); break;
      case 'img-remove': S.image = { state: 'idle', file: null, error: null }; render({ focus: 'btn-img-browse' }); break;
      case 'img-run': runImage(); break;
      case 'copy': {
        const p = a.dataset.plate;
        const ok = () => toast('Copied', p, 'ok');
        try { navigator.clipboard.writeText(p).then(ok, () => toast('Couldn\'t copy', 'Clipboard access is blocked in this preview.', 'warn')); }
        catch (err) { toast('Couldn\'t copy', 'Clipboard access is blocked in this preview.', 'warn'); }
        break;
      }
      case 'sample': if (S.demoSample !== a.dataset.sample) { S.demoSample = a.dataset.sample; render({ focus: 'seg-' + S.demoSample }); } break;
      case 'theme': setTheme(document.documentElement.classList.contains('dark') ? 'light' : 'dark'); { const t = $('#theme-toggle'); if (t) t.focus(); } break;
      case 'switcher-toggle': toggleSwitcher(); break;
      case 'switcher-close': toggleSwitcher(false); break;
      default: break;
    }
  });

  document.addEventListener('input', (e) => {
    const el = e.target;
    if (el.id === 'pl-scrub') { stopPlay(); P.t = +el.value; if (P.ctx && P.ctx.variant === 'ffmpeg') dismissVeil(); updatePlayer(); return; }
    const key = el.dataset && el.dataset.setting;
    if (!key) return;
    if (el.type === 'range') {
      S.settings[key] = +el.value;
      const min = +el.min, max = +el.max;
      el.style.setProperty('--pct', (el.value - min) / (max - min));
      const out = document.getElementById(el.id + '-out'); if (out) out.textContent = (+el.value).toFixed(2);
    } else if (el.type === 'number') {
      S.settings[key] = el.value === '' ? '' : +el.value;
    } else if (el.type === 'text') {
      S.settings[key] = el.value;
      if (key === 'regex' && S.regexChecked && checkRegex(el.value).ok) patchRegex();
    }
  });
  document.addEventListener('change', (e) => {
    const el = e.target;
    if (el.id === 'file-video' && el.files && el.files[0]) { takeVideo(el.files[0]); el.value = ''; return; }
    if (el.id === 'file-image' && el.files && el.files[0]) { takeImage(el.files[0]); el.value = ''; return; }
    if (el.tagName === 'SELECT' && el.dataset.setting) { S.settings[el.dataset.setting] = el.value; return; }
    if (el.dataset && el.dataset.sw) onSwitcher(el);
  });
  document.addEventListener('focusout', (e) => {
    const el = e.target;
    if (el.id === 'f-regex' && !(e.relatedTarget && e.relatedTarget.closest && e.relatedTarget.closest('#regex-feedback'))) { S.regexChecked = true; patchRegex(); }
    if (el.type === 'number' && el.dataset.setting) {
      const min = +el.min, max = +el.max;
      let v = +el.value;
      if (el.value === '' || isNaN(v)) v = DEFAULTS[el.dataset.setting];
      v = Math.min(max, Math.max(min, v));
      if (String(v) !== el.value) { el.value = v; S.settings[el.dataset.setting] = v; }
    }
  });
  function patchRegex() {
    const fb = $('#regex-feedback'); const inp = $('#f-regex');
    if (!fb || !inp) return;
    const html = regexFeedback();
    if (fb.dataset.html !== html) { fb.innerHTML = html; fb.dataset.html = html; }
    inp.setAttribute('aria-invalid', String(!checkRegex(S.settings.regex).ok));
    if (checkRegex(S.settings.regex).ok && S.startErrors.some((x) => x.target === 'f-regex')) {
      S.startErrors = S.startErrors.filter((x) => x.target !== 'f-regex');
      const sum = $('#start-summary'); if (sum && !S.startErrors.length) sum.remove();
    }
  }

  document.addEventListener('keydown', (e) => {
    // Menus
    if (openMenu && openMenu.m.contains(e.target)) {
      const items = $$('[role="menuitem"]', openMenu.m);
      const i = items.indexOf(document.activeElement);
      if (e.key === 'ArrowDown') { e.preventDefault(); items[(i + 1) % items.length].focus(); }
      else if (e.key === 'ArrowUp') { e.preventDefault(); items[(i - 1 + items.length) % items.length].focus(); }
      else if (e.key === 'Home') { e.preventDefault(); items[0].focus(); }
      else if (e.key === 'End') { e.preventDefault(); items[items.length - 1].focus(); }
      else if (e.key === 'Escape') { e.preventDefault(); closeMenus(true); }
      else if (e.key === 'Tab') closeMenus();
      return;
    }
    if (e.key === 'Escape' && openMenu) { closeMenus(true); return; }
    if (e.key === 'Escape' && !$('#switcher-panel').hidden && !$('#confirm').open) { toggleSwitcher(false); return; }
    // Track rows
    const row = e.target.closest && e.target.closest('#tracks-table tr[data-track]');
    if (row && e.target === row) {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); selectTrack(+row.dataset.track); }
      else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        const sib = e.key === 'ArrowDown' ? row.nextElementSibling : row.previousElementSibling;
        if (sib) sib.focus();
      }
      return;
    }
    // Segmented radio group
    const seg = e.target.closest && e.target.closest('.segment');
    if (seg && ['ArrowRight', 'ArrowLeft', 'ArrowDown', 'ArrowUp'].includes(e.key)) {
      e.preventDefault();
      const keys = Object.keys(DEMO);
      const i = keys.indexOf(seg.dataset.sample);
      const n = keys[(i + (e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : -1) + keys.length) % keys.length];
      S.demoSample = n; render({ focus: 'seg-' + n });
    }
  });

  // Drag and drop (delegated)
  ['dragenter', 'dragover'].forEach((t) => document.addEventListener(t, (e) => {
    const dz = e.target.closest && e.target.closest('[data-drop]');
    if (!dz) return;
    e.preventDefault();
    dz.classList.add('is-over');
  }));
  document.addEventListener('dragleave', (e) => {
    const dz = e.target.closest && e.target.closest('[data-drop]');
    if (dz && !dz.contains(e.relatedTarget)) dz.classList.remove('is-over');
  });
  document.addEventListener('drop', (e) => {
    const dz = e.target.closest && e.target.closest('[data-drop]');
    if (!dz) return;
    e.preventDefault();
    dz.classList.remove('is-over');
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (!f) return;
    if (dz.dataset.drop === 'video') takeVideo(f); else takeImage(f);
  });
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', (e) => e.preventDefault());

  // ------------------------------------------------------------------
  // Reviewer state switcher
  // ------------------------------------------------------------------
  function toggleSwitcher(force) {
    const panel = $('#switcher-panel'), btn = $('#switcher-btn');
    const open = typeof force === 'boolean' ? force : panel.hidden;
    panel.hidden = !open;
    btn.setAttribute('aria-expanded', String(open));
    if (open) $('#sw-page').focus(); else btn.focus();
  }
  function liveKind() {
    const j = live;
    if (j.status === 'done') return j.variant === 'normal' ? 'done' : j.variant;
    if (j.status === 'warning') return 'novideo';
    return j.status;
  }
  function syncSwitcher() {
    $('#sw-page').value = S.page === 'job' ? 'job' : S.page;
    $('#sw-job').value = liveKind();
    const u = S.upload;
    $('#sw-upload').value = S.regexChecked && !checkRegex(S.settings.regex).ok ? 'regex' : u.error ? u.error.kind : u.file ? 'valid' : 'none';
    $('#sw-image').value = S.image.state === 'loading' ? 'ready' : S.image.state;
    $('#sw-devices').value = S.ocrCpu ? 'cpu' : 'cuda';
    $('#sw-sample').value = S.demoSample;
    $('#sw-theme').value = document.documentElement.classList.contains('dark') ? 'dark' : 'light';
    $('#sw-auto').checked = S.auto;
  }
  function onSwitcher(el) {
    const v = el.value;
    switch (el.dataset.sw) {
      case 'page': if (v === 'job') S.jobId = live.id; S.page = v; render({ top: true, focus: el.id }); break;
      case 'job': setLive(v); S.jobId = live.id; S.page = 'job'; render({ top: true, focus: el.id }); break;
      case 'upload': setUpload(v); S.page = 'new'; render({ top: true, focus: el.id }); break;
      case 'image':
        S.image.error = null;
        if (v === 'idle') S.image = { state: 'idle', file: null, error: null };
        else {
          const name = v === 'empty' ? 'screenshot_empty_road.png' : 'screenshot_vinewood_2214.png';
          if (!S.image.file || v === 'empty' || /empty/.test(S.image.file.name)) S.image.file = { name, size: 2.4 * MB };
          S.image.state = v;
        }
        S.page = 'image'; render({ top: true, focus: el.id }); break;
      case 'devices': S.ocrCpu = v === 'cpu'; render({ focus: el.id }); break;
      case 'sample': S.demoSample = v; S.page = 'demo'; render({ focus: el.id }); break;
      case 'theme': setTheme(v); el.focus(); break;
      case 'auto': S.auto = el.checked; break;
      default: break;
    }
  }

  // ------------------------------------------------------------------
  // Init
  // ------------------------------------------------------------------
  $('#switcher-btn').innerHTML = `${icon('layers')}<span>State</span>`;
  $('#sw-close').innerHTML = icon('x');
  live.log = buildLog(live, live.frame);
  try { if (/[?&]demo\b/.test(location.search) || location.hash === '#demo') S.page = 'demo'; } catch (e) { /* ignore */ }
  render();
  setInterval(tick, 250);
})();
