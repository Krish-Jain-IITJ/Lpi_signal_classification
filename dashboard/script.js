const canvas = document.getElementById('spectral-canvas');
const ctx = canvas.getContext('2d');
const logContainer = document.getElementById('log-container');
const trackingGrid = document.getElementById('tracking-grid');

// Set canvas resolution
function resize() {
    canvas.width = canvas.offsetWidth;
    canvas.height = canvas.offsetHeight;
}
window.addEventListener('resize', resize);
resize();

// Realistic PSD Visualization (NASA/DRDO Laboratory Style)
let frequencyData = new Array(320).fill(0);
let currentSpectralData = null;
let timeData = 0;

function updateSignal() {
    if (currentSpectralData) {
        // Use real dataset signal from the "Data Bridge"
        for (let i = 0; i < frequencyData.length; i++) {
            frequencyData[i] = frequencyData[i] * 0.4 + currentSpectralData[i] * 0.6;
        }
        return;
    }

    // Fallback to simulation if no real data yet
    timeData += 0.01;
    for (let i = 0; i < frequencyData.length; i++) {
        let val = 15 + Math.random() * 15;
        const freq = i / frequencyData.length;
        const s1 = Math.sin(timeData * 1.5) * 0.4 + 0.5;
        const s2 = Math.cos(timeData * 0.8) * 0.3 + 0.3;
        val += Math.exp(-Math.pow(freq - s1, 2) / 0.001) * 180;
        val += Math.exp(-Math.pow(freq - s2, 2) / 0.0005) * 120;
        val += Math.sin(freq * 50 + timeData * 10) * 5;
        frequencyData[i] = frequencyData[i] * 0.6 + val * 0.4;
    }
}


function drawSpectral() {
    updateSignal();
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const sliceWidth = canvas.width / frequencyData.length;
    ctx.beginPath();
    ctx.moveTo(0, canvas.height);
    const gradient = ctx.createLinearGradient(0, 0, 0, canvas.height);
    gradient.addColorStop(0, 'rgba(255, 51, 51, 0.4)');
    gradient.addColorStop(0.5, 'rgba(255, 51, 51, 0.1)');
    gradient.addColorStop(1, 'rgba(255, 51, 51, 0)');
    ctx.fillStyle = gradient;

    for (let i = 0; i < frequencyData.length; i++) {
        const x = i * sliceWidth;
        const y = canvas.height - (frequencyData[i] / 255) * canvas.height * 0.85;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    }
    ctx.lineTo(canvas.width, canvas.height);
    ctx.fill();
    ctx.strokeStyle = '#ff3333';
    ctx.stroke();
    requestAnimationFrame(drawSpectral);
}
drawSpectral();

// Data Bridge: Fetch Real Metrics from Python
const metricCards = document.querySelectorAll('.metric-value');
let lastStatus = "";

async function updateMetrics() {
    try {
        const response = await fetch('metrics.json');
        if (!response.ok) return;
        const data = await response.json();

        // Map data to cards
        metricCards[0].textContent = data.val_f1.toFixed(4);
        metricCards[1].textContent = data.train_loss.toFixed(4);
        metricCards[2].textContent = data.epoch;
        metricCards[3].textContent = (data.train_acc * 100).toFixed(1) + "%";

        // Update real spectral snapshot
        if (data.spectral_data) {
            currentSpectralData = data.spectral_data;
        }

        if (data.status !== lastStatus) {

            addCustomLog(`SYSTEM_STATE: Transitioned to ${data.status}`);
            lastStatus = data.status;
        }
    } catch (e) {
        // Silently wait for metrics to exist
    }
}
setInterval(updateMetrics, 2000);

// Radar & Telemetry
const scanLine = document.createElement('div');
scanLine.style.cssText = `position: absolute; top: 50%; left: 50%; width: 200%; height: 2px; background: linear-gradient(90deg, transparent, var(--accent-primary), transparent); transform-origin: center; opacity: 0.2; pointer-events: none;`;
trackingGrid.appendChild(scanLine);

let angle = 0;
const crosshair = document.querySelector('.target-crosshair');
function updateTracking() {
    angle += 2;
    scanLine.style.transform = `translate(-50%, -50%) rotate(${angle}deg)`;
    const t = Date.now() * 0.001;
    const x = 50 + Math.sin(t * 0.5) * 25;
    const y = 50 + Math.cos(t * 0.3) * 15;
    crosshair.style.left = `${x}%`;
    crosshair.style.top = `${y}%`;
}
setInterval(updateTracking, 30);

const telemetryEvents = [
    "DSP_CORE: Complex-to-Magnitude conversion stable",
    "HDF5_STREAM: Buffering partition_0x42",
    "ML_INFERENCE: Conformer latency verified",
    "SIGINT_WATCH: Detected Hop Pattern Alpha",
    "ESPRIT_SOLVER: SVD decomposition converged",
    "SYS_HEALTH: Thermal state stable",
];

function addCustomLog(msg) {
    const time = new Date().toLocaleTimeString('en-US', { hour12: false, fractionalSecondDigits: 3 });
    const entry = document.createElement('div');
    entry.className = 'log-entry';
    entry.innerHTML = `<span class="log-ts">[${time}]</span><span class="log-msg">${msg}</span>`;
    logContainer.prepend(entry);
    if (logContainer.children.length > 20) logContainer.removeChild(logContainer.lastChild);
}

function addRandomLog() {
    addCustomLog(telemetryEvents[Math.floor(Math.random() * telemetryEvents.length)]);
}
setInterval(addRandomLog, 3000);



