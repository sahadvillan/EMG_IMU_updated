img = 'C:/Users/sahad/.gemini/antigravity/brain/0747306b-a466-4311-8e05-7216f9f6be1e/'

css = """
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:Inter,sans-serif;background:#0a0a0f;color:#e8e8f0;overflow:hidden;height:100vh}
.deck{width:100%;height:100vh;position:relative}
.slide{position:absolute;inset:0;display:none;flex-direction:column;justify-content:center;align-items:center;padding:60px 80px;background:#0a0a0f;animation:fadeIn .4s ease}
.slide.active{display:flex}
@keyframes fadeIn{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:translateY(0)}}
.progress{position:fixed;bottom:0;left:0;height:3px;background:linear-gradient(90deg,#7c3aed,#06b6d4);transition:width .4s ease}
.slide-num{position:fixed;bottom:26px;right:40px;font-size:13px;color:#555;font-family:monospace}
.controls{position:fixed;bottom:20px;left:50%;transform:translateX(-50%);display:flex;gap:12px}
.btn{background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.12);color:#ccc;padding:8px 22px;border-radius:8px;cursor:pointer;font-size:14px;font-family:Inter,sans-serif;transition:all .2s}
.btn:hover{background:rgba(124,58,237,.3);border-color:#7c3aed;color:#fff}
.badge{display:inline-block;background:rgba(124,58,237,.15);border:1px solid rgba(124,58,237,.4);color:#a78bfa;padding:6px 18px;border-radius:20px;font-size:13px;margin-bottom:24px}
h1.main{font-size:clamp(28px,3.5vw,52px);font-weight:800;line-height:1.15;text-align:center;background:linear-gradient(135deg,#fff 30%,#a78bfa 70%,#06b6d4);-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:16px}
.subtitle{font-size:18px;color:#9ca3af;text-align:center;max-width:700px}
.author-row{display:flex;gap:32px;margin-top:36px;font-size:14px;color:#6b7280}
.two-col{display:grid;grid-template-columns:1fr 1fr;gap:24px;width:100%;max-width:1100px}
.text-col{display:flex;flex-direction:column;gap:16px;justify-content:center}
.card{background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);border-radius:12px;padding:20px}
.tag{display:inline-block;background:rgba(124,58,237,.15);border:1px solid rgba(124,58,237,.35);color:#a78bfa;padding:3px 10px;border-radius:6px;font-size:12px;margin-bottom:10px}
h3.ch{font-size:19px;font-weight:700;color:#e2e8f0;margin-bottom:10px}
p.cp{font-size:14px;color:#94a3b8;line-height:1.7}
ul.cl{list-style:none;display:flex;flex-direction:column;gap:8px}
ul.cl li{font-size:14px;color:#94a3b8;padding-left:18px;position:relative;line-height:1.6}
ul.cl li::before{content:"▸";position:absolute;left:0;color:#7c3aed}
table.dt{width:100%;border-collapse:collapse;font-size:13px}
table.dt th{background:rgba(124,58,237,.2);color:#a78bfa;padding:8px 12px;text-align:left;font-weight:600}
table.dt td{padding:8px 12px;border-bottom:1px solid rgba(255,255,255,.06);color:#cbd5e1}
.fig img{width:100%;object-fit:contain;background:#0f0f1a;display:block;max-height:340px;border-radius:10px;border:1px solid rgba(255,255,255,.08)}
.accent-box{background:linear-gradient(135deg,rgba(124,58,237,.15),rgba(6,182,212,.1));border:1px solid rgba(124,58,237,.4);border-radius:12px;padding:16px 20px}
.accent-box p{font-size:14px;color:#c4b5fd;line-height:1.7}
.stat-row{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;width:100%;max-width:1100px;margin-bottom:20px}
.stat{background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);border-radius:10px;padding:16px;text-align:center}
.stat-val{font-size:28px;font-weight:800;background:linear-gradient(135deg,#a78bfa,#06b6d4);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.stat-lbl{font-size:12px;color:#6b7280;margin-top:4px}
.stitle{width:100%;max-width:1100px;margin-bottom:22px;border-left:3px solid #7c3aed;padding-left:14px}
.stitle h2{font-size:clamp(16px,2vw,26px);font-weight:700;color:#e2e8f0}
.result-card{border-radius:12px;padding:20px;text-align:center;border:1px solid}
.rf-card{background:rgba(6,182,212,.08);border-color:rgba(6,182,212,.3)}
.cnn-card{background:rgba(124,58,237,.08);border-color:rgba(124,58,237,.3)}
.big-num{font-size:48px;font-weight:800}
.rf-num{color:#06b6d4}
.cnn-num{color:#a78bfa}
.arch{font-family:monospace;font-size:12px;color:#94a3b8;background:#0f0f1a;border:1px solid rgba(255,255,255,.08);border-radius:10px;padding:20px;line-height:1.9;white-space:pre;width:100%}
"""

js = """
const slides = document.querySelectorAll('.slide');
let cur = 0;
function show(n){
  slides[cur].classList.remove('active');
  cur = (n + slides.length) % slides.length;
  slides[cur].classList.add('active');
  document.getElementById('snum').textContent = (cur+1) + ' / ' + slides.length;
  document.getElementById('prog').style.width = ((cur+1)/slides.length*100) + '%';
}
function go(d){show(cur+d)}
document.addEventListener('keydown', e => {
  if(['ArrowRight','PageDown',' '].includes(e.key)) go(1);
  if(['ArrowLeft','PageUp'].includes(e.key)) go(-1);
});
show(0);
"""

def i(name):
    return f'<img src="{img}{name}" alt="{name}">'

slides_html = f"""
<!-- SLIDE 1: TITLE -->
<div class="slide active" style="background:radial-gradient(ellipse at 30% 40%,#1a0a3e,#0a0a0f 65%)">
  <div class="badge">🧠 University of Bern &nbsp;|&nbsp; ECHO Project Alignment</div>
  <h1 class="main">Multimodal EMG + IMU<br>Signal Analysis</h1>
  <p class="subtitle">Real-Time Biological Signal Monitoring &amp; State Prediction<br>as a Proof-of-Concept for the ECHO Cochlear Implant System</p>
  <div class="author-row">
    <span>📡 Italian Sign Language Dataset</span>
    <span>🤖 CNN + LSTM + Random Forest</span>
    <span>🏥 ECHO-Ready Pipeline</span>
  </div>
</div>

<!-- SLIDE 2: ECHO CONTEXT -->
<div class="slide">
  <div class="stitle"><h2>The ECHO Project — Why This Matters</h2></div>
  <div class="two-col">
    <div class="text-col">
      <div class="card">
        <div class="tag">Clinical Context</div>
        <h3 class="ch">Cochlear Implant Surgery Risk</h3>
        <p class="cp">During electrode insertion, cochlear damage is <strong style="color:#f87171">irreversible</strong>. The ECHO system monitors ECochG + Impedance Telemetry in real-time to trigger alarms before damage occurs.</p>
      </div>
      <div class="accent-box">
        <p>Every pipeline component was chosen because it maps <strong>directly to an ECHO requirement</strong>. This is a proof-of-concept for the exact signal processing challenges ECHO faces.</p>
      </div>
    </div>
    <div class="card">
      <table class="dt">
        <tr><th>This Project</th><th>ECHO Project</th></tr>
        <tr><td>8-ch surface EMG</td><td>8-ch intracochlear ECochG</td></tr>
        <tr><td>IMU accel + gyro</td><td>Impedance Telemetry</td></tr>
        <tr><td>Notch + bandpass filter</td><td>Stimulus artifact rejection</td></tr>
        <tr><td>Median Frequency (MDF)</td><td>Cochlear Microphonic amplitude</td></tr>
        <tr><td>PELT change point detect</td><td>Intraoperative trauma alarm</td></tr>
        <tr><td>CNN + LSTM fusion</td><td>Predictive cochlear health model</td></tr>
        <tr><td>Sliding window monitor</td><td>Intraoperative dashboard</td></tr>
      </table>
    </div>
  </div>
</div>

<!-- SLIDE 3: DATASET -->
<div class="slide">
  <div class="stitle"><h2>Dataset — Italian Sign Language EMG + IMU</h2></div>
  <div class="stat-row">
    <div class="stat"><div class="stat-val">780</div><div class="stat-lbl">Total Recordings</div></div>
    <div class="stat"><div class="stat-val">26</div><div class="stat-lbl">Gesture Classes (A–Z)</div></div>
    <div class="stat"><div class="stat-val">8 + 9</div><div class="stat-lbl">EMG + IMU Channels</div></div>
    <div class="stat"><div class="stat-val">200 Hz</div><div class="stat-lbl">Sampling Rate</div></div>
  </div>
  <div class="two-col">
    <div class="fig">{i('myo_armband.png')}</div>
    <div class="text-col">
      <div class="card">
        <div class="tag">Why Ideal for ECHO Preparation</div>
        <ul class="cl">
          <li>Same sensor count — 8 EMG ↔ 8 intracochlear electrodes</li>
          <li>Same noise problems — 50 Hz powerline, motion artifacts</li>
          <li>Same signal type — biological electrical activity</li>
          <li>Same goal — classify physiological state from multimodal time-series</li>
          <li>Myo Armband: 8 EMG + 3-axis accel + gyro + orientation</li>
        </ul>
      </div>
    </div>
  </div>
</div>

<!-- SLIDE 4: EDA -->
<div class="slide">
  <div class="stitle"><h2>Exploratory Data Analysis</h2></div>
  <div class="two-col">
    <div class="fig">{i('01_eda.png')}</div>
    <div class="text-col">
      <div class="card">
        <div class="tag">Raw Signal Observations</div>
        <ul class="cl">
          <li>Channels 1–4: strong bursts during gesture window (0.5–1.5 s)</li>
          <li>Channels 5–8: lower amplitude — different forearm muscles</li>
          <li>IMU accelerometer: smooth curves as hand moves into position</li>
          <li>Gyroscope: sharp peaks at ~0.5 s during rotation then settles</li>
        </ul>
      </div>
      <div class="accent-box">
        <p>PSD reveals a clear <strong>50 Hz powerline spike</strong> — identical to the interference problem in European operating rooms. Class distribution: perfectly balanced (30 × 26 classes).</p>
      </div>
    </div>
  </div>
</div>

<!-- SLIDE 5: EMG PREPROCESSING -->
<div class="slide">
  <div class="stitle"><h2>EMG Preprocessing — 4-Stage Pipeline</h2></div>
  <div class="two-col">
    <div class="text-col">
      <table class="dt">
        <tr><th>Step</th><th>Method</th><th>Purpose</th></tr>
        <tr><td>1. Raw</td><td>—</td><td>Noisy baseline</td></tr>
        <tr><td>2. Filter</td><td>Notch 50 Hz + Bandpass 20–90 Hz</td><td>Remove powerline + isolate EMG band</td></tr>
        <tr><td>3. Rectify</td><td>abs(signal)</td><td>Bipolar → unipolar</td></tr>
        <tr><td>4. Envelope</td><td>Low-pass 5 Hz</td><td>Reveals muscle activation profile</td></tr>
      </table>
      <div class="accent-box">
        <p><strong>ECHO analogy:</strong> The smoothed envelope is what appears on the surgeon's monitor — showing cochlear nerve response strength over time.</p>
      </div>
    </div>
    <div class="fig">{i('02_emg_preprocessing.png')}</div>
  </div>
</div>

<!-- SLIDE 6: PSD + IMU -->
<div class="slide">
  <div class="stitle"><h2>Frequency Domain Validation + IMU Preprocessing</h2></div>
  <div class="two-col">
    <div class="fig">{i('03_psd_comparison.png')}</div>
    <div class="fig">{i('04_imu_preprocessing.png')}</div>
  </div>
  <div class="accent-box" style="max-width:1100px;width:100%;margin-top:16px">
    <p>Left: PSD before/after filtering — 50 Hz spike removed, energy concentrated in 20–90 Hz band. &nbsp;|&nbsp; Right: IMU low-pass filtered then Z-score normalised — all axes have zero mean and unit variance, making multimodal fusion possible.</p>
  </div>
</div>

<!-- SLIDE 7: BIOMARKERS -->
<div class="slide">
  <div class="stitle"><h2>Biomarker Extraction — 83 Features</h2></div>
  <div class="two-col">
    <div class="text-col">
      <div class="card">
        <div class="tag">EMG Features — 8 × 8 channels = 64</div>
        <table class="dt" style="margin-top:8px">
          <tr><th>Feature</th><th>Clinical Meaning</th></tr>
          <tr><td>RMS</td><td>Signal power — how hard muscle works</td></tr>
          <tr><td>MDF ⭐</td><td>Median freq — early warning, drops before amplitude</td></tr>
          <tr><td>MNF</td><td>Mean frequency — complements MDF</td></tr>
          <tr><td>ZCR, WL, Variance</td><td>Frequency content, complexity, variability</td></tr>
        </table>
      </div>
      <div class="accent-box">
        <p><strong>Key:</strong> MDF drops <em>before</em> RMS during cochlear trauma — giving the surgeon advance warning before signal collapse.</p>
      </div>
    </div>
    <div class="fig">{i('05_biomarkers.png')}</div>
  </div>
</div>

<!-- SLIDE 8: CHANGE POINT DETECTION -->
<div class="slide">
  <div class="stitle"><h2>Change Point Detection — PELT Algorithm</h2></div>
  <div class="two-col">
    <div class="fig">{i('06_change_point_detection.png')}</div>
    <div class="text-col">
      <div class="card">
        <div class="tag">Most ECHO-Relevant Component</div>
        <ul class="cl">
          <li>PELT complexity: O(n log n) — real-time capable</li>
          <li>RBF kernel detects mean AND variance shifts</li>
          <li>Detects 3–5 state transitions per recording</li>
          <li>Typical pattern: rest → gesture onset → hold → release</li>
        </ul>
      </div>
      <div class="card">
        <div class="tag">ECHO Mapping</div>
        <ul class="cl">
          <li>Gesture onset detection → electrode insertion start</li>
          <li>Sudden RMS drop → cochlear trauma alarm trigger</li>
          <li>Surgeon pauses → irreversible damage prevented</li>
        </ul>
      </div>
    </div>
  </div>
</div>

<!-- SLIDE 9: GESTURE FINGERPRINTS -->
<div class="slide">
  <div class="stitle"><h2>Gesture → Signal Fingerprints</h2></div>
  <div class="fig" style="max-width:1100px;width:100%">{i('14_gesture_signal_comparison.png')}</div>
  <div class="accent-box" style="max-width:1100px;width:100%;margin-top:14px">
    <p>Each gesture produces a unique EMG + IMU signature. Gesture A (closed fist): sustained moderate EMG, minimal IMU. Gesture E (open hand): distributed strong EMG, sharp rotation. The model learns to distinguish these 83-dimensional fingerprints.</p>
  </div>
</div>

<!-- SLIDE 10: FEATURE IMPORTANCE + RF RESULT -->
<div class="slide">
  <div class="stitle"><h2>Random Forest — 93.6% Accuracy</h2></div>
  <div class="two-col">
    <div class="text-col">
      <div class="result-card rf-card">
        <div class="big-num rf-num">93.6%</div>
        <p style="color:#94a3b8;font-size:14px;margin-top:6px">Test Accuracy · 200 trees · 83 handcrafted features</p>
      </div>
      <div class="card" style="margin-top:4px">
        <div class="tag">Critical Finding: IMU Dominates</div>
        <ul class="cl">
          <li>Top 6 features are ALL IMU (gyro_z_std, acc_z_std, ...)</li>
          <li>17 / 26 gestures: 100% precision and recall</li>
          <li>Errors only on visually similar gestures (F↔K, I↔U↔V)</li>
        </ul>
      </div>
    </div>
    <div class="fig">{i('09_feature_importance.png')}</div>
  </div>
</div>

<!-- SLIDE 11: CNN+LSTM -->
<div class="slide">
  <div class="stitle"><h2>Model 2 — Dual-Branch CNN + LSTM</h2></div>
  <div class="two-col">
    <pre class="arch">EMG Input (400,8)        IMU Input (400,6)
      |                         |
Conv1D(64,k=5) -> BN     Conv1D(32,k=5) -> BN
Conv1D(128,k=5) -> BN    Conv1D(64,k=5) -> BN
MaxPool1D -> Dropout      MaxPool1D -> Dropout
      |                         |
      +------- Concatenate ------+
                   |
             LSTM(128, dropout=0.3)
                   |
             Dense(64, ReLU)
             Dense(26, Softmax)

Total params: 292,090  (~1.1 MB)</pre>
    <div class="text-col">
      <div class="result-card cnn-card">
        <div class="big-num cnn-num">87.8%</div>
        <p style="color:#94a3b8;font-size:14px;margin-top:6px">Test Accuracy · Raw signal · Early stopping ep. 47</p>
      </div>
      <div class="accent-box">
        <p>Dual branches let each sensor specialise before fusion. LSTM captures the temporal trajectory — gestures are dynamic sequences, not static snapshots.</p>
      </div>
    </div>
  </div>
</div>

<!-- SLIDE 12: MODEL COMPARISON -->
<div class="slide">
  <div class="stitle"><h2>Model Comparison &amp; Key Insight</h2></div>
  <div class="two-col">
    <div style="display:flex;flex-direction:column;gap:16px">
      <div class="result-card rf-card"><div class="big-num rf-num">93.6%</div><p style="color:#94a3b8">Random Forest — 83 handcrafted features</p></div>
      <div class="result-card cnn-card"><div class="big-num cnn-num">87.8%</div><p style="color:#94a3b8">CNN + LSTM — raw signal end-to-end</p></div>
    </div>
    <div class="text-col">
      <div class="card">
        <div class="tag">Why RF Wins — And Why That's Good News for ECHO</div>
        <ul class="cl">
          <li>Small dataset (780 samples) favours explicit feature engineering</li>
          <li>83 biomarkers encode decades of EMG research knowledge</li>
          <li>In ECHO, each surgery = one recording — data is extremely scarce</li>
          <li>Validates: domain expertise + ML &gt; pure deep learning with limited data</li>
          <li>Directly applicable to ECHO's clinical data constraints</li>
        </ul>
      </div>
    </div>
  </div>
</div>

<!-- SLIDE 13: REAL-TIME MONITORING -->
<div class="slide">
  <div class="stitle"><h2>Real-Time Intraoperative Monitoring Simulation</h2></div>
  <div class="two-col">
    <div class="fig">{i('13_realtime_monitoring.png')}</div>
    <div class="text-col">
      <div class="card">
        <div class="tag">Dashboard Panels</div>
        <table class="dt">
          <tr><th>Panel</th><th>Biomarker</th><th>What It Shows</th></tr>
          <tr><td>Top</td><td>RMS</td><td>Signal power — drops = loss of activation</td></tr>
          <tr><td>Middle</td><td>MDF</td><td>Early warning — drops before RMS</td></tr>
          <tr><td>Bottom</td><td>IMU Jerk</td><td>Motion spikes = sudden movements</td></tr>
        </table>
      </div>
      <div class="accent-box">
        <p>🔴 Red dashed lines = PELT change points.<br><br>ECHO scenario: MDF drops → alarm triggers → surgeon pauses → <strong>cochlear damage prevented</strong>.</p>
      </div>
    </div>
  </div>
</div>

<!-- SLIDE 14: KEY ACHIEVEMENTS -->
<div class="slide">
  <div class="stitle"><h2>Key Achievements</h2></div>
  <div class="two-col">
    <div class="card">
      <div class="tag">Technical</div>
      <ul class="cl" style="margin-top:8px">
        <li>End-to-end biosignal pipeline: raw sensor data → classification</li>
        <li>4-stage EMG preprocessing: notch → bandpass → rectify → envelope</li>
        <li>83 biomarkers: time-domain, frequency-domain, IMU statistics</li>
        <li>PELT change point detection — O(n log n) real-time ready</li>
        <li>Dual-branch CNN+LSTM architecture (292k parameters, 1.1 MB)</li>
        <li><strong style="color:#06b6d4">93.6% accuracy across 26 gesture classes</strong></li>
      </ul>
    </div>
    <div class="card">
      <div class="tag">ECHO-Relevant Demonstrations</div>
      <ul class="cl" style="margin-top:8px">
        <li>Signal denoising — same 50 Hz challenge as OR</li>
        <li>MDF as early-warning biomarker — drops before amplitude</li>
        <li>Real-time trauma alarm via PELT abrupt change detection</li>
        <li>Multimodal fusion — EMG+IMU outperforms either modality alone</li>
        <li>Small-data ML — expert features beat deep learning with limited data</li>
        <li>Intraoperative monitoring dashboard prototype</li>
      </ul>
    </div>
  </div>
</div>

<!-- SLIDE 15: STACK + REPO -->
<div class="slide">
  <div class="stitle"><h2>Technical Stack &amp; Repository</h2></div>
  <div style="max-width:900px;width:100%">
    <table class="dt" style="margin-bottom:24px">
      <tr><th>Component</th><th>Technology</th></tr>
      <tr><td>Language</td><td>Python 3.8</td></tr>
      <tr><td>Signal Processing</td><td>SciPy — butter, filtfilt, iirnotch, welch</td></tr>
      <tr><td>Feature Engineering</td><td>NumPy, Pandas</td></tr>
      <tr><td>Change Point Detection</td><td>Ruptures — PELT algorithm</td></tr>
      <tr><td>Classical ML</td><td>scikit-learn — RandomForestClassifier</td></tr>
      <tr><td>Deep Learning</td><td>TensorFlow 2.12 / Keras</td></tr>
      <tr><td>Visualization</td><td>Matplotlib, Seaborn</td></tr>
    </table>
    <div class="accent-box" style="text-align:center">
      <p style="font-size:16px">&#128279; <strong>GitHub:</strong> <span style="color:#a78bfa">github.com/sahadvillan/EMG_IMU_updated</span></p>
    </div>
  </div>
</div>
"""

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Multimodal EMG+IMU — ECHO Project | University of Bern</title>
<meta name="description" content="Real-Time Biosignal Processing Pipeline aligned with the ECHO Cochlear Implant Project">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap" rel="stylesheet">
<style>{css}</style>
</head>
<body>
<div class="deck" id="deck">
{slides_html}
</div>
<div class="progress" id="prog"></div>
<div class="slide-num" id="snum"></div>
<div class="controls">
  <button class="btn" onclick="go(-1)">&#8592; Prev</button>
  <button class="btn" onclick="go(1)">Next &#8594;</button>
</div>
<script>{js}</script>
</body>
</html>"""

with open('presentation.html', 'w', encoding='utf-8') as f:
    f.write(html)
print('Done — presentation.html created')
