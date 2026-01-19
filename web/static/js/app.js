// Main JavaScript for the web application

const API_BASE = '/api';

// Utility functions
async function apiCall(endpoint, method = 'GET', body = null) {
    const options = {
        method,
        headers: {
            'Content-Type': 'application/json',
        },
    };
    
    if (body) {
        options.body = JSON.stringify(body);
    }
    
    try {
        const response = await fetch(`${API_BASE}${endpoint}`, options);
        const data = await response.json();
        
        if (!response.ok) {
            throw new Error(data.detail || 'API request failed');
        }
        
        return data;
    } catch (error) {
        console.error('API call error:', error);
        throw error;
    }
}

// Data Management Functions
async function fetchData() {
    const symbol = document.getElementById('data-symbol').value;
    const startDate = document.getElementById('data-start-date').value;
    const endDate = document.getElementById('data-end-date').value;
    
    const statusDiv = document.getElementById('data-status-display');
    statusDiv.innerHTML = '<p class="loading">Creating data ingestion job...</p>';
    
    try {
        const response = await apiCall('/data/ingest', 'POST', {
            symbol,
            start_date: startDate,
            end_date: endDate,
            force_refresh: false
        });
        
        statusDiv.innerHTML = `
            <div class="success">
                <p><strong>Job created successfully</strong></p>
                <p>Job ID: ${response.job_id}</p>
                <p>Status: ${response.status}</p>
                <p>This may take several minutes due to API rate limits...</p>
            </div>
        `;
        
        // Poll for job completion with longer timeout for data ingestion
        pollJobStatus(response.job_id, statusDiv, 600, 'data_ingestion');
    } catch (error) {
        statusDiv.innerHTML = `<div class="error">Error: ${error.message}</div>`;
    }
}

async function checkDataStatus() {
    const symbol = document.getElementById('data-symbol').value;
    const startDate = document.getElementById('data-start-date').value;
    const endDate = document.getElementById('data-end-date').value;
    
    const statusDiv = document.getElementById('data-status-display');
    statusDiv.innerHTML = '<p class="loading">Checking status...</p>';
    
    try {
        const status = await apiCall(`/data/status/${symbol}?start_date=${startDate}&end_date=${endDate}`);
        
        const completionColor = status.completion_pct >= 80 ? 'success' : 
                               status.completion_pct >= 50 ? 'warning' : 'error';
        
        statusDiv.innerHTML = `
            <div class="${completionColor}">
                <h3>Data Collection Status for ${status.symbol}</h3>
                <p><strong>Date Range:</strong> ${status.start_date} to ${status.end_date}</p>
                <p><strong>Expected Trading Days:</strong> ${status.expected_trading_days}</p>
                <p><strong>Collected Dates:</strong> ${status.collected_dates}</p>
                <p><strong>Missing Dates:</strong> ${status.missing_dates}</p>
                <p><strong>Completion:</strong> ${status.completion_pct.toFixed(1)}%</p>
                <p><strong>Total Bars:</strong> ${status.total_bars}</p>
                ${status.missing_dates > 0 ? `
                    <p><strong>Missing Dates:</strong> ${status.missing_dates_list.slice(0, 10).join(', ')}${status.missing_dates > 10 ? '...' : ''}</p>
                    <p>Run data ingestion again to fetch missing dates.</p>
                ` : ''}
            </div>
        `;
    } catch (error) {
        statusDiv.innerHTML = `<div class="error">Error: ${error.message}</div>`;
    }
}

// Configuration Functions
async function loadConfig() {
    const configDiv = document.getElementById('config-editor');
    const statusDiv = document.getElementById('config-status');
    
    try {
        const response = await apiCall('/config');
        const config = response.config;
        
        // Create editable form
        let html = '<div class="config-form">';
        html += createConfigForm(config);
        html += '</div>';
        
        configDiv.innerHTML = html;
        statusDiv.innerHTML = '<div class="success">Configuration loaded</div>';
    } catch (error) {
        statusDiv.innerHTML = `<div class="error">Error: ${error.message}</div>`;
    }
}

function createConfigForm(config, prefix = '') {
    let html = '';
    
    for (const [key, value] of Object.entries(config)) {
        const fullKey = prefix ? `${prefix}.${key}` : key;
        
        if (typeof value === 'object' && value !== null && !Array.isArray(value)) {
            html += `<div class="config-group"><h4>${key}</h4>`;
            html += createConfigForm(value, fullKey);
            html += '</div>';
        } else {
            const inputType = typeof value === 'number' ? 'number' : 'text';
            const inputId = `config-${fullKey.replace('.', '-')}`;
            html += `
                <div class="form-group">
                    <label for="${inputId}">${key}:</label>
                    <input type="${inputType}" id="${inputId}" value="${value}" data-key="${fullKey}">
                </div>
            `;
        }
    }
    
    return html;
}

async function saveConfig() {
    const statusDiv = document.getElementById('config-status');
    statusDiv.innerHTML = '<p class="loading">Saving configuration...</p>';
    
    try {
        // Collect all config values from form
        const config = {};
        document.querySelectorAll('[data-key]').forEach(input => {
            const keys = input.getAttribute('data-key').split('.');
            let current = config;
            for (let i = 0; i < keys.length - 1; i++) {
                if (!current[keys[i]]) current[keys[i]] = {};
                current = current[keys[i]];
            }
            const value = input.type === 'number' ? parseFloat(input.value) : input.value;
            current[keys[keys.length - 1]] = value;
        });
        
        const response = await apiCall('/config', 'PUT', {
            config,
            validate_only: false
        });
        
        statusDiv.innerHTML = '<div class="success">Configuration saved successfully</div>';
    } catch (error) {
        statusDiv.innerHTML = `<div class="error">Error: ${error.message}</div>`;
    }
}

async function validateConfig() {
    const statusDiv = document.getElementById('config-status');
    
    try {
        const config = {};
        document.querySelectorAll('[data-key]').forEach(input => {
            const keys = input.getAttribute('data-key').split('.');
            let current = config;
            for (let i = 0; i < keys.length - 1; i++) {
                if (!current[keys[i]]) current[keys[i]] = {};
                current = current[keys[i]];
            }
            const value = input.type === 'number' ? parseFloat(input.value) : input.value;
            current[keys[keys.length - 1]] = value;
        });
        
        await apiCall('/config', 'PUT', {
            config,
            validate_only: true
        });
        
        statusDiv.innerHTML = '<div class="success">Configuration is valid</div>';
    } catch (error) {
        statusDiv.innerHTML = `<div class="error">Validation Error: ${error.message}</div>`;
    }
}

// Pipeline Functions
async function runPhase(phase) {
    const symbol = document.getElementById('pipeline-symbol').value;
    const statusDiv = document.getElementById('pipeline-status');
    statusDiv.innerHTML = '<p class="loading">Starting pipeline phase...</p>';
    
    try {
        let endpoint = '';
        if (phase === 'features') {
            endpoint = '/pipeline/features';
        } else if (phase === 'labels') {
            endpoint = '/pipeline/labels';
        } else if (phase === 'baselines') {
            endpoint = '/pipeline/train/baselines';
        } else if (phase === 'cnn') {
            endpoint = '/pipeline/train/cnn';
        }
        
        const response = await apiCall(endpoint, 'POST', {
            symbol,
            force_rebuild: false
        });
        
        statusDiv.innerHTML = `
            <div class="success">
                <p>Job created: ${response.job_id}</p>
                <p>Status: ${response.status}</p>
            </div>
        `;
        
        pollJobStatus(response.job_id, statusDiv);
    } catch (error) {
        statusDiv.innerHTML = `<div class="error">Error: ${error.message}</div>`;
    }
}

// Trading Simulation Functions
async function runBacktest() {
    const symbol = document.getElementById('trading-symbol').value;
    const testDate = document.getElementById('trading-date').value;
    const capital = parseFloat(document.getElementById('trading-capital').value);
    const threshold = parseFloat(document.getElementById('trading-threshold').value);
    const autoDownload = document.getElementById('trading-auto-download').checked;
    
    const resultsDiv = document.getElementById('backtest-results');
    resultsDiv.innerHTML = '<p class="loading">Running backtest...</p>';
    
    try {
        const response = await apiCall('/backtest/run', 'POST', {
            symbol,
            test_date: testDate,
            initial_capital: capital,
            prob_threshold: threshold,
            auto_download: autoDownload
        });
        
        resultsDiv.innerHTML = `
            <div class="success">
                <p>Backtest job created: ${response.job_id}</p>
            </div>
        `;
        
        pollBacktestJob(response.job_id, resultsDiv);
    } catch (error) {
        resultsDiv.innerHTML = `<div class="error">Error: ${error.message}</div>`;
    }
}

// Job Polling Functions
async function pollJobStatus(jobId, statusDiv, maxAttempts = 300, jobType = 'general') {
    // Data ingestion jobs can take longer due to rate limits
    if (jobType === 'data_ingestion') {
        maxAttempts = 600; // 20 minutes for data ingestion (600 * 2s = 1200s)
    }
    
    let attempts = 0;
    const startTime = Date.now();
    
    const poll = async () => {
        try {
            const job = await apiCall(`/jobs/${jobId}`);
            const elapsed = Math.floor((Date.now() - startTime) / 1000);
            
            if (job.status === 'completed') {
                let resultHtml = '<div class="success"><p><strong>Job completed successfully</strong></p>';
                
                if (job.result) {
                    if (job.result.status === 'success' && job.result.missing_dates) {
                        resultHtml += `<p>Collected data for ${job.result.symbol}</p>`;
                        resultHtml += `<p>Stats: ${JSON.stringify(job.result.stats, null, 2)}</p>`;
                        if (job.result.missing_count > 0) {
                            resultHtml += `<p class="warning">Still missing ${job.result.missing_count} dates. You can retry fetching missing dates.</p>`;
                        }
                    } else {
                        resultHtml += `<pre>${JSON.stringify(job.result, null, 2)}</pre>`;
                    }
                }
                resultHtml += '</div>';
                statusDiv.innerHTML = resultHtml;
                return;
            } else if (job.status === 'failed') {
                statusDiv.innerHTML = `
                    <div class="error">
                        <p><strong>Job failed</strong></p>
                        <p>${job.error || 'Unknown error'}</p>
                        <p>Elapsed time: ${elapsed}s</p>
                    </div>
                `;
                return;
            }
            
            // Show progress for running jobs
            attempts++;
            const remaining = maxAttempts - attempts;
            const estimatedTime = Math.floor(remaining * 2 / 60); // minutes
            
            if (job.status === 'running') {
                statusDiv.innerHTML = `
                    <div class="loading">
                        <p><strong>Job is running...</strong></p>
                        <p>Status: ${job.status}</p>
                        <p>Elapsed: ${elapsed}s | Estimated remaining: ~${estimatedTime}min</p>
                        <p>Polling attempt: ${attempts}/${maxAttempts}</p>
                    </div>
                `;
            } else {
                statusDiv.innerHTML = `
                    <div class="loading">
                        <p><strong>Job status: ${job.status}</strong></p>
                        <p>Elapsed: ${elapsed}s</p>
                        <p>Polling attempt: ${attempts}/${maxAttempts}</p>
                    </div>
                `;
            }
            
            if (attempts < maxAttempts) {
                setTimeout(poll, 2000); // Poll every 2 seconds
            } else {
                statusDiv.innerHTML = `
                    <div class="error">
                        <p><strong>Job polling timeout</strong></p>
                        <p>Job has been running for ${elapsed}s (${Math.floor(elapsed/60)} minutes)</p>
                        <p>Current status: ${job.status}</p>
                        <p>You can check the job status manually: <a href="/api/jobs/${jobId}" target="_blank">/api/jobs/${jobId}</a></p>
                    </div>
                `;
            }
        } catch (error) {
            statusDiv.innerHTML = `
                <div class="error">
                    <p><strong>Error polling job</strong></p>
                    <p>${error.message}</p>
                    <p>Attempt: ${attempts}/${maxAttempts}</p>
                    <p>You can check the job status manually: <a href="/api/jobs/${jobId}" target="_blank">/api/jobs/${jobId}</a></p>
                </div>
            `;
            
            // Continue polling if not too many errors
            if (attempts < maxAttempts) {
                setTimeout(poll, 2000);
            }
        }
    };
    
    poll();
}

async function pollBacktestJob(jobId, resultsDiv, maxAttempts = 60) {
    let attempts = 0;
    
    const poll = async () => {
        try {
            const job = await apiCall(`/jobs/${jobId}`);
            
            if (job.status === 'completed') {
                const result = job.result;
                displayBacktestResults(result, resultsDiv);
                return;
            } else if (job.status === 'failed') {
                resultsDiv.innerHTML = `
                    <div class="error">
                        <p>Backtest failed: ${job.error}</p>
                    </div>
                `;
                return;
            }
            
            attempts++;
            if (attempts < maxAttempts) {
                setTimeout(poll, 2000);
            } else {
                resultsDiv.innerHTML = '<div class="error">Backtest polling timeout</div>';
            }
        } catch (error) {
            resultsDiv.innerHTML = `<div class="error">Error: ${error.message}</div>`;
        }
    };
    
    poll();
}

function displayBacktestResults(result, resultsDiv) {
    if (result.trades === 0) {
        resultsDiv.innerHTML = `
            <div class="warning">
                <p>No trades executed</p>
                <p>${result.message || 'Probability threshold may be too high'}</p>
            </div>
        `;
        return;
    }
    
    const metrics = result.metrics;
    let html = `
        <div class="success">
            <h3>Backtest Results</h3>
            <div class="metrics-grid">
                <div class="metric">
                    <strong>Total Trades:</strong> ${metrics.n_trades}
                </div>
                <div class="metric">
                    <strong>Win Rate:</strong> ${(metrics.win_rate * 100).toFixed(2)}%
                </div>
                <div class="metric">
                    <strong>Total Return:</strong> ${(metrics.total_return * 100).toFixed(2)}%
                </div>
                <div class="metric">
                    <strong>Total P&L:</strong> $${metrics.total_pnl.toFixed(2)}
                </div>
                <div class="metric">
                    <strong>Expectancy:</strong> $${metrics.expectancy.toFixed(2)}
                </div>
                <div class="metric">
                    <strong>Max Drawdown:</strong> ${(metrics.max_drawdown * 100).toFixed(2)}%
                </div>
                <div class="metric">
                    <strong>Sharpe Ratio:</strong> ${metrics.sharpe_ratio.toFixed(2)}
                </div>
            </div>
        </div>
    `;
    
    if (result.trade_log && result.trade_log.length > 0) {
        html += '<h4>Trade Log</h4><table><thead><tr>';
        html += '<th>Entry Time</th><th>Exit Time</th><th>Entry Price</th><th>Exit Price</th>';
        html += '<th>P&L</th><th>P&L %</th><th>Exit Reason</th><th>Holding (min)</th>';
        html += '</tr></thead><tbody>';
        
        result.trade_log.forEach(trade => {
            html += `<tr>
                <td>${trade.entry_time}</td>
                <td>${trade.exit_time}</td>
                <td>$${trade.entry_price.toFixed(2)}</td>
                <td>$${trade.exit_price.toFixed(2)}</td>
                <td>$${trade.pnl.toFixed(2)}</td>
                <td>${(trade.pnl_pct * 100).toFixed(2)}%</td>
                <td>${trade.exit_reason}</td>
                <td>${trade.holding_minutes}</td>
            </tr>`;
        });
        
        html += '</tbody></table>';
    }
    
    resultsDiv.innerHTML = html;
}

// Initialize on page load
document.addEventListener('DOMContentLoaded', () => {
    loadConfig();
    checkDataStatus();
});
