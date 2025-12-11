// HGT-Detector Frontend Logic

// Configuration
const CONFIG = {
    apiBaseUrl: '/api/v1'
};

// DOM Elements
const tabs = document.querySelectorAll('.tab-btn');
const tabPanes = document.querySelectorAll('.tab-pane');
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const fileNameDisplay = document.getElementById('file-name');
const analyzeBtn = document.getElementById('analyze-btn');
const dashboard = document.getElementById('dashboard');

// Pagination Elements
const prevBtn = document.getElementById('prev-btn');
const nextBtn = document.getElementById('next-btn');
const pageInfo = document.getElementById('page-info');
const paginationControls = document.getElementById('pagination-controls');

// State
let selectedFile = null;
let currentCandidates = [];
let currentPage = 1;
const ITEMS_PER_PAGE = 20;

// --- Event Listeners ---

// Pagination
prevBtn.addEventListener('click', () => {
    if (currentPage > 1) {
        currentPage--;
        renderCandidatePage(currentPage);
    }
});

nextBtn.addEventListener('click', () => {
    const maxPage = Math.ceil(currentCandidates.length / ITEMS_PER_PAGE);
    if (currentPage < maxPage) {
        currentPage++;
        renderCandidatePage(currentPage);
    }
});

// Tab Switching
tabs.forEach(tab => {
    tab.addEventListener('click', () => {
        tabs.forEach(t => t.classList.remove('active'));
        tabPanes.forEach(p => p.classList.remove('active'));

        tab.classList.add('active');
        document.getElementById(tab.dataset.tab).classList.add('active');
    });
});

// File Upload (Drag & Drop)
dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length) {
        handleFile(e.dataTransfer.files[0]);
    }
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length) {
        handleFile(e.target.files[0]);
    }
});

function handleFile(file) {
    if (file.name.endsWith('.fasta') || file.name.endsWith('.fa')) {
        selectedFile = file;
        fileNameDisplay.textContent = `Selected: ${file.name}`;
    } else {
        alert('Please upload a valid .fasta or .fa file.');
    }
}

// Analyze Button
analyzeBtn.addEventListener('click', runAnalysis);

// --- Analysis Logic ---

async function runAnalysis() {
    const activeTab = document.querySelector('.tab-btn.active').dataset.tab;

    analyzeBtn.textContent = 'Analyzing...';
    analyzeBtn.disabled = true;

    try {
        const formData = new FormData();
        formData.append('foreign_threshold', '0.5');

        if (activeTab === 'upload-tab') {
            if (!selectedFile) {
                alert('Please select a file first.');
                analyzeBtn.textContent = 'Run Analysis';
                analyzeBtn.disabled = false;
                return;
            }
            formData.append('file', selectedFile);
        } else {
            const fastaText = document.getElementById('sequence-input').value;
            if (!fastaText.trim()) {
                alert('Please paste a sequence.');
                analyzeBtn.textContent = 'Run Analysis';
                analyzeBtn.disabled = false;
                return;
            }
            formData.append('fasta', fastaText);
        }

        const resp = await fetch(`${CONFIG.apiBaseUrl}/predict`, {
            method: 'POST',
            body: formData
        });
        const data = await resp.json();
        if (!resp.ok) {
            throw new Error(data.error || 'Prediction failed');
        }
        displayResults(data);
        dashboard.classList.remove('hidden');
        dashboard.scrollIntoView({ behavior: 'smooth' });
    } catch (err) {
        alert(err.message || 'Error during analysis');
        console.error(err);
    } finally {
        analyzeBtn.textContent = 'Run Analysis';
        analyzeBtn.disabled = false;
    }
}

function displayResults(data) {
    // Display counts
    document.getElementById('result-total').textContent = data.totalGenes;
    document.getElementById('result-host').textContent = `${data.hostCount} (${data.hostPercent}%)`;
    document.getElementById('result-foreign').textContent = `${data.foreignCount} (${data.foreignPercent}%)`;

    // Display candidate list with pagination
    currentCandidates = data.candidates || [];
    currentPage = 1;
    renderCandidatePage(currentPage);

    // Render Charts
    renderPCA(data.pcaData);
    // renderHeatmap(data.heatmapData); // Removed
    renderBarChart(data.barData);
}

function renderCandidatePage(page) {
    const container = document.getElementById('candidate-list');

    if (!currentCandidates || currentCandidates.length === 0) {
        container.innerHTML = '<p class="helper-text">No foreign gene candidates detected (P ≥ 0.5).</p>';
        paginationControls.classList.add('hidden');
        return;
    }

    // Slice data
    const start = (page - 1) * ITEMS_PER_PAGE;
    const end = start + ITEMS_PER_PAGE;
    const items = currentCandidates.slice(start, end);
    const totalPages = Math.ceil(currentCandidates.length / ITEMS_PER_PAGE);

    // Create table
    let html = `
        <table class="candidate-table">
            <thead>
                <tr>
                    <th>Rank</th>
                    <th>Gene ID</th>
                    <th>P(Foreign)</th>
                    <th>Origin</th>
                </tr>
            </thead>
            <tbody>
    `;

    items.forEach((c, i) => {
        const prob = (c.Prob_Foreign * 100).toFixed(1);
        const origin = c.BestDistance || 'unknown';
        const globalRank = start + i + 1;
        html += `
            <tr>
                <td>${globalRank}</td>
                <td>${c.GeneID}</td>
                <td><span class="prob-badge">${prob}%</span></td>
                <td><span class="origin-badge ${origin}">${origin}</span></td>
            </tr>
        `;
    });

    html += '</tbody></table>';
    container.innerHTML = html;

    // Update controls
    if (totalPages > 1) {
        paginationControls.classList.remove('hidden');
        pageInfo.textContent = `Page ${page} of ${totalPages}`;
        prevBtn.disabled = page === 1;
        nextBtn.disabled = page === totalPages;
    } else {
        paginationControls.classList.add('hidden');
    }
}

// --- Chart Rendering (Chart.js) ---

let pcaChartInstance = null;
let barChartInstance = null;

function renderPCA(data) {
    const ctx = document.getElementById('pcaChart').getContext('2d');

    if (pcaChartInstance) pcaChartInstance.destroy();

    pcaChartInstance = new Chart(ctx, {
        type: 'scatter',
        data: {
            datasets: [
                {
                    label: 'Host Reference',
                    data: data.host,
                    backgroundColor: 'rgba(0, 128, 128, 0.4)',
                    pointRadius: 3
                },
                {
                    label: 'Foreign Reference',
                    data: data.donor,
                    backgroundColor: 'rgba(231, 76, 60, 0.4)',
                    pointRadius: 3
                },
                {
                    label: 'Input (Pred. Host)',
                    data: data.inputHost || [],
                    backgroundColor: '#27ae60',
                    pointRadius: 6,
                    pointStyle: 'triangle'
                },
                {
                    label: 'Input (Pred. Foreign)',
                    data: data.inputForeign || [],
                    backgroundColor: '#8e44ad',
                    pointRadius: 6,
                    pointStyle: 'triangle'
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: {
                        usePointStyle: true
                    }
                }
            },
            scales: {
                x: { title: { display: true, text: 'PC1' } },
                y: { title: { display: true, text: 'PC2' } }
            }
        }
    });
}

function renderBarChart(data) {
    const ctx = document.getElementById('barChart').getContext('2d');

    if (barChartInstance) barChartInstance.destroy();

    // Split data for legend purposes
    const foreignData = data.map(d => d.prob >= 0.5 ? d.prob : null);
    const hostData = data.map(d => d.prob < 0.5 ? d.prob : null);

    barChartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: data.map(d => d.gene),
            datasets: [
                {
                    label: 'Likely Foreign (P ≥ 0.5)',
                    data: foreignData,
                    backgroundColor: '#e74c3c', // Red
                    barPercentage: 1.0,
                    categoryPercentage: 1.0,
                    skipNull: true
                },
                {
                    label: 'Likely Host (P < 0.5)',
                    data: hostData,
                    backgroundColor: '#008080', // Teal
                    barPercentage: 1.0,
                    categoryPercentage: 1.0,
                    skipNull: true
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 1,
                    title: { display: true, text: 'Probability' }
                },
                x: {
                    ticks: { display: false },
                    title: { display: true, text: 'Genes' },
                    stacked: true
                }
            },
            plugins: {
                legend: {
                    display: true,
                    position: 'top'
                },
                tooltip: {
                    callbacks: {
                        title: function (tooltipItems) {
                            return tooltipItems[0].label;
                        }
                    }
                }
            }
        }
    });
}
