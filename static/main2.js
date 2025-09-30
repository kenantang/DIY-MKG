// main.js - UI logic, event listeners, DOM interactions, and high-level orchestration

document.addEventListener('DOMContentLoaded', function() {
    // --- Initialize Graph Manager ---
    const graphManager = new GraphManager();
    
    // --- DOM Elements ---
    const container = document.getElementById('visualization');
    const graphContainer = document.getElementById('graph-container');
    const quizContainer = document.getElementById('quiz-container');
    const quizForm = document.getElementById('quiz-form');
    const startQuizBtn = document.getElementById('start-quiz-btn');
    const submitQuizBtn = document.getElementById('submit-quiz-btn');
    const backToGraphBtn = document.getElementById('confirm-and-back-to-graph-btn');
    const nodeTagHighlighterList = document.getElementById('node-tag-highlighter-list');
    const edgeTagHighlighterList = document.getElementById('edge-tag-highlighter-list');
    const llmQueryBtn = document.getElementById('llm-query-btn');
    const llmQueryInput = document.getElementById('llm-query-input');
    const llmOutput = document.getElementById('llm-output');
    const nodeDetailsPanel = document.getElementById('node-details-panel');
    const nodeDetailsTitle = document.getElementById('node-details-title');
    const nodeTagsInput = document.getElementById('node-tags-input');
    const nodeDescriptionInput = document.getElementById('node-description-input');
    const suggestionsPanel = document.getElementById('suggestions-panel');
    const suggestionsTitle = document.getElementById('suggestions-title');
    const suggestionsListDiv = document.getElementById('suggestions-list');
    const edgeEditorModal = document.getElementById('edge-editor-modal');
    const edgeEditorTitle = document.getElementById('edge-editor-title');
    const edgeEditorLabelInput = document.getElementById('edge-editor-label-input');
    const edgeEditorTagsInput = document.getElementById('edge-editor-tags-input');
    const edgeEditorDescriptionInput = document.getElementById('edge-editor-description-input');
    const searchInput = document.getElementById('search-input');
    const nodeIdInput = document.getElementById('node-id-input');
    const saveSnapshotBtn = document.getElementById('save-snapshot-btn');
    const loadSnapshotBtn = document.getElementById('load-snapshot-btn');
    const snapshotList = document.getElementById('snapshot-list');

    // --- Prompt Ideas Drawer refs & helpers ---
    const ideasDrawer = document.getElementById('ideas-drawer');
    const ideasList = document.getElementById('ideas-list');
    const ideasClose = document.getElementById('ideas-close');
    const ideasScrim = document.getElementById('ideas-scrim');
    const ideasFilter = document.getElementById('ideas-filter');
    let _lastIdeas = [];

    // --- UI State ---
    let currentQuizData = [];

    // --- Helper Functions ---
    function openIdeas() { 
        ideasDrawer?.classList.add('open'); 
        ideasDrawer?.setAttribute('aria-hidden','false'); 
    }
    
    function closeIdeas() { 
        ideasDrawer?.classList.remove('open'); 
        ideasDrawer?.setAttribute('aria-hidden','true'); 
    }

    function normalizeSuggestions(suggestions) {
        return (suggestions || []).map(s => (typeof s === 'string' ? { prompt: s, autoAnswerable: false } : s));
    }

    async function askStructured(payload) {
        const res = await fetch('/api/assistant/ask_structured', {
            method: 'POST',
            headers: {'Content-Type':'application/json'},
            body: JSON.stringify(payload)
        });
        if (!res.ok) {
            const txt = await res.text();
            throw new Error(`ask_structured failed: ${res.status} ${txt}`);
        }
        return await res.text();
    }

    function renderIdeas(items) {
        ideasList.innerHTML = '';
        const frag = document.createDocumentFragment();
        items.forEach((item) => {
            const a = document.createElement('a');
            a.href = '#';
            a.className = 'idea-item';
            a.innerHTML = `
                <span>${item.prompt}</span>
                ${item.type ? `<span class="idea-pill">${item.type}</span>` : ''}
                ${item.autoAnswerable ? `<span class="idea-pill">auto</span>` : ''}
            `;
            a.addEventListener('click', async (e) => {
                e.preventDefault();
                if (item.autoAnswerable && item.type) {
                    try {
                        const html = await askStructured(item);
                        llmOutput.innerHTML = html;
                        closeIdeas();
                    } catch (err) {
                        llmOutput.textContent = String(err);
                    }
                } else {
                    llmQueryInput.value = item.prompt;
                    llmQueryInput.focus();
                    closeIdeas();
                }
            });
            frag.appendChild(a);
        });
        ideasList.appendChild(frag);
    }

    // --- Data refresh helpers ---
    async function postActionRefresh(saveSnapshot = false) {
        if (saveSnapshot) await fetch('/api/graph/save_snapshot', { method: 'POST' });

        const response = await fetch('/api/graph/full');
        const data = await response.json();
        await graphManager.updateGraphData(data.raw_data, data.vis_data);

        await fetchAndDisplayTags('nodes', nodeTagHighlighterList);
        await fetchAndDisplayTags('edges', edgeTagHighlighterList);
        await loadNodeList();
        await fetchAndDisplaySnapshots();

        await graphManager.refreshCurrentView();
    }

    async function fullAppReload() {
        graphManager.resetState();
        removeExistingClusterControls();
        removeExistingZoomControls();

        const result = await graphManager.drawOverviewGraph();
        if (result) {
            addClusterControls();
            addZoomControls();
        }
        
        await loadNodeList();
        await fetchAndDisplayTags('nodes', nodeTagHighlighterList);
        await fetchAndDisplayTags('edges', edgeTagHighlighterList);
        await fetchAndDisplaySnapshots();
    }

    // --- Node Details Panel ---
    function populateAndShowEditPanels(nodeId, details) {
        nodeDetailsTitle.innerText = `Details for "${nodeId}"`;
        nodeTagsInput.value = (details.tags || []).join(', ');
        nodeDescriptionInput.value = details.description || '';
        
        nodeDetailsPanel.style.display = 'block';
        nodeDetailsPanel.style.border = '2px solid #3498db';
        nodeDetailsPanel.style.borderRadius = '8px';
        nodeDetailsPanel.style.boxShadow = '0 4px 12px rgba(52, 152, 219, 0.3)';
        
        suggestionsTitle.innerText = `Suggestions for "${nodeId}"`;
        suggestionsPanel.style.display = 'block';
        suggestionsPanel.style.border = '2px solid #27ae60';
        suggestionsPanel.style.borderRadius = '8px';
        suggestionsPanel.style.boxShadow = '0 4px 12px rgba(39, 174, 96, 0.3)';
        
        suggestionsListDiv.innerHTML = `
            <div style="background: #f8f9fa; padding: 10px; border-radius: 4px; margin-bottom: 10px; font-size: 14px;">
                <strong>Focus Mode:</strong> Viewing detailed connections for "<em>${nodeId}</em>"<br>
                <strong>Tags:</strong> ${(details.tags || []).join(', ') || 'None'}<br>
                <strong>Description:</strong> ${details.description || 'No description available'}
            </div>
            <p>Click "Suggest New Nodes" to get AI-powered word suggestions related to this term.</p>
        `;

        // Update click count display
        const rawGraphData = graphManager.getRawGraphData();
        if (rawGraphData && Array.isArray(rawGraphData.nodes)) {
            const nodeData = rawGraphData.nodes.find(n => String(n.id) === String(nodeId));
            const clicksDiv = document.getElementById('node-clicks');
            if (clicksDiv && nodeData) {
                clicksDiv.textContent = String(nodeData.click_count || 0);
            }
        }
    }

    function hideEditPanels() {
        nodeDetailsPanel.style.display = 'none';
        suggestionsPanel.style.display = 'none';
    }

    // --- Data Loading Functions ---
    async function loadNodeList() {
        const response = await fetch('/api/graph/nodes/list');
        const nodes = await response.json();
        const datalist = document.getElementById('nodelist');
        datalist.innerHTML = '';
        nodes.forEach(node => { 
            const option = document.createElement('option'); 
            option.value = node; 
            datalist.appendChild(option); 
        });
    }

    async function fetchAndDisplayTags(type, listElement) {
        const response = await fetch(`/api/graph/tags/${type}`);
        const tags = await response.json();
        listElement.innerHTML = '';
        if (tags.length === 0) { 
            listElement.innerHTML = 'No tags found.'; 
            return; 
        }
        tags.forEach(tag => {
            const label = document.createElement('label');
            label.style.cssText = 'display: block; margin: 4px 0; padding: 4px; border-radius: 3px; transition: background-color 0.2s;';
            
            const checkbox = document.createElement('input');
            checkbox.type = 'checkbox';
            checkbox.value = tag;
            checkbox.style.marginRight = '8px';
            checkbox.addEventListener('change', () => graphManager.refreshCurrentView());
            
            label.appendChild(checkbox);
            label.appendChild(document.createTextNode(tag));
            
            label.addEventListener('mouseenter', () => {
                label.style.backgroundColor = '#f8f9fa';
            });
            label.addEventListener('mouseleave', () => {
                label.style.backgroundColor = '';
            });
            
            listElement.appendChild(label);
        });
    }

    async function fetchAndDisplaySnapshots() {
        const response = await fetch('/api/graph/snapshots/list');
        const files = await response.json();
        snapshotList.innerHTML = '';
        if (files.length === 0) {
            snapshotList.innerHTML = '<option>No snapshots saved yet.</option>';
        } else {
            files.forEach(file => {
                const option = document.createElement('option');
                option.value = file;
                option.textContent = file;
                snapshotList.appendChild(option);
            });
        }
    }

    // --- Quiz Functions ---
    async function startQuiz() {
        quizForm.innerHTML = '<p>Generating your quiz, please wait...</p>';
        graphContainer.style.display = 'none';
        quizContainer.style.display = 'block';
        
        const response = await fetch('/api/quiz/generate');
        const questions = await response.json();
        if (!response.ok) {
            quizForm.innerHTML = `<p style="color: red;">Error: ${questions.error}</p>`;
            submitQuizBtn.style.display = 'none';
            backToGraphBtn.style.display = 'block';
            return;
        }
        
        currentQuizData = questions;
        quizForm.innerHTML = '';
        questions.forEach((q, index) => {
            const questionDiv = document.createElement('div');
            questionDiv.className = 'quiz-question';
            questionDiv.id = `question-${index}`;
            questionDiv.dataset.answer = q.answer;
            questionDiv.dataset.type = q.type;
            
            let inputHtml = '';
            if (q.type === 'mcq') {
                inputHtml = q.options.map(option => 
                    `<label><input type="radio" name="q${index}" value="${option}"> ${option}</label>`
                ).join('');
            } else {
                inputHtml = `<input type="text" name="q${index}" class="fill-in-blank-input" placeholder="Your answer here...">`;
            }
            
            questionDiv.innerHTML = `
                <div class="question-header">
                    <p>${index + 1}. ${q.question}</p>
                    <label class="flag-question" style="display: none;">
                        Flag <input type="checkbox" class="flag-checkbox">
                    </label>
                </div>
                <div class="quiz-options">${inputHtml}</div>
                <div class="feedback" style="display: none;"></div>`;
            quizForm.appendChild(questionDiv);
        });
        
        submitQuizBtn.style.display = 'block';
        backToGraphBtn.style.display = 'none';
        document.getElementById('quiz-header').innerText = 'Knowledge Quiz';
    }

    function submitQuiz() {
        currentQuizData.forEach((q, index) => {
            const questionDiv = document.getElementById(`question-${index}`);
            let userAnswer, isCorrect = false;
            
            if (q.type === 'mcq') {
                const selectedOption = quizForm.querySelector(`input[name="q${index}"]:checked`);
                userAnswer = selectedOption ? selectedOption.value : null;
                isCorrect = userAnswer === q.answer;
            } else {
                const inputElem = quizForm.querySelector(`input[name="q${index}"]`);
                userAnswer = inputElem.value;
                isCorrect = userAnswer.trim().toLowerCase() === q.answer.trim().toLowerCase();
                inputElem.disabled = true;
            }
            
            const feedbackDiv = questionDiv.querySelector('.feedback');
            feedbackDiv.style.display = 'block';
            questionDiv.querySelector('.flag-question').style.display = 'inline-flex';
            
            if (isCorrect) {
                questionDiv.classList.add('correct');
                feedbackDiv.innerText = 'Correct!';
            } else {
                questionDiv.classList.add('incorrect');
                feedbackDiv.innerText = `Incorrect. The correct answer is: ${q.answer}`;
            }
        });
        
        quizForm.querySelectorAll('input[type="radio"]').forEach(input => input.disabled = true);
        document.getElementById('quiz-header').innerText = `Quiz Complete! Review your answers.`;
        submitQuizBtn.style.display = 'none';
        backToGraphBtn.style.display = 'block';
    }

    function confirmAndReturnToGraph() {
        const resultsToSave = [];
        currentQuizData.forEach((q, index) => {
            const questionDiv = document.getElementById(`question-${index}`);
            let userAnswer;
            if (q.type === 'mcq') {
                userAnswer = quizForm.querySelector(`input[name="q${index}"]:checked`)?.value || null;
            } else {
                userAnswer = quizForm.querySelector(`input[name="q${index}"]`).value;
            }
            const isFlagged = questionDiv.querySelector('.flag-checkbox').checked;
            resultsToSave.push({ ...q, userAnswer, flagged: isFlagged });
        });
        
        fetch('/api/quiz/save_results', { 
            method: 'POST', 
            headers: { 'Content-Type': 'application/json' }, 
            body: JSON.stringify(resultsToSave) 
        });
        
        quizContainer.style.display = 'none';
        graphContainer.style.display = 'flex';
    }

    // --- LLM Assistant Functions ---
    async function askGraphAssistant(rawText) {
        const text = (rawText || '').trim();
        if (!text) return;
        llmOutput.innerText = "Consulting the graph...";

        const mDef = /^define\s+(.+)/i.exec(text);
        const mPath = /^path\s+from\s+(.+)\s+to\s+(.+)/i.exec(text);

        let payload = { type: null, prompt: text };
        if (mDef) payload = { type: 'define', term: mDef[1].trim() };
        else if (mPath) payload = { type: 'path', from: mPath[1].trim(), to: mPath[2].trim() };

        try {
            const html = await askStructured(payload);
            llmOutput.innerHTML = html;
        } catch (e) {
            llmOutput.textContent = String(e);
        }
    }

    // --- Control UI Functions ---
    function removeExistingClusterControls() {
        const existingClusterControls = document.querySelector('#expand-all-btn')?.closest('.control-group');
        if (existingClusterControls) {
            existingClusterControls.remove();
        }
    }

    function removeExistingZoomControls() {
        const existingZoomControls = document.getElementById('zoom-controls');
        if (existingZoomControls) {
            existingZoomControls.remove();
        }
    }

    function addZoomControls() {
        removeExistingZoomControls();

        const zoomControlsHtml = `
            <div id="zoom-controls" style="
                position: absolute;
                bottom: 20px;
                right: 20px;
                display: flex;
                flex-direction: column;
                gap: 10px;
                z-index: 1000;
            ">
                <button id="zoom-in-btn" class="zoom-btn">+</button>
                <button id="zoom-out-btn" class="zoom-btn">−</button>
                <button id="zoom-reset-btn" class="zoom-btn reset">⌂</button>
            </div>
            <style>
                .zoom-btn {
                    width: 45px;
                    height: 45px;
                    border-radius: 50%;
                    border: 2px solid #3498db;
                    background: rgba(255, 255, 255, 0.95);
                    color: #3498db;
                    font-size: 18px;
                    font-weight: bold;
                    cursor: pointer;
                    box-shadow: 0 4px 12px rgba(0,0,0,0.15);
                    transition: all 0.3s ease;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    backdrop-filter: blur(5px);
                }
                .zoom-btn:hover {
                    background: #3498db;
                    color: white;
                    transform: scale(1.1);
                    box-shadow: 0 6px 16px rgba(52, 152, 219, 0.3);
                }
                .zoom-btn.reset {
                    height: 35px;
                    font-size: 16px;
                }
            </style>
        `;

        graphContainer.insertAdjacentHTML('beforeend', zoomControlsHtml);

        const zin = document.getElementById('zoom-in-btn');
        const zout = document.getElementById('zoom-out-btn');
        const zrst = document.getElementById('zoom-reset-btn');

        let zoomRAF = null;
        const clamp = (val, lo, hi) => Math.max(lo, Math.min(hi, val));

        function getCamBounds() {
            const sigmaInstance = graphManager.getSigmaInstance();
            const min = sigmaInstance?.getSetting?.('minCameraRatio') ?? 0.05;
            const max = sigmaInstance?.getSetting?.('maxCameraRatio') ?? 15;
            return { min, max };
        }

        function startHoldZoom(direction) {
            const sigmaInstance = graphManager.getSigmaInstance();
            if (!sigmaInstance || zoomRAF) return;
            const camera = sigmaInstance.getCamera();
            const { min, max } = getCamBounds();

            const step = direction === 'in' ? 0.96 : 1.04;

            const tick = () => {
                const current = camera.getState().ratio;
                const next = clamp(current * step, min, max);
                camera.setState({ ratio: next });
                zoomRAF = requestAnimationFrame(tick);
            };
            zoomRAF = requestAnimationFrame(tick);
        }

        function stopHoldZoom() {
            if (zoomRAF) {
                cancelAnimationFrame(zoomRAF);
                zoomRAF = null;
            }
        }

        function fitToGraph(animate = true, padding = 0.8) {
            const sigmaInstance = graphManager.getSigmaInstance();
            if (!sigmaInstance) return;
            const camera = sigmaInstance.getCamera();
            const graph = sigmaInstance.getGraph();

            if (!graph || graph.order === 0) {
                camera.setState({ x: 0, y: 0, ratio: 1, angle: 0 });
                return;
            }

            let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
            graph.forEachNode((n, a) => {
                const x = a.x ?? 0, y = a.y ?? 0;
                if (x < minX) minX = x;
                if (x > maxX) maxX = x;
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
            });

            const rect = container.getBoundingClientRect
                ? container.getBoundingClientRect()
                : { width: container.clientWidth, height: container.clientHeight };

            const w = Math.max(1, maxX - minX);
            const h = Math.max(1, maxY - minY);
            const cx = (minX + maxX) / 2;
            const cy = (minY + maxY) / 2;

            let targetRatio = Math.max(w / Math.max(1, rect.width), h / Math.max(1, rect.height)) * padding;
            const { min, max } = getCamBounds();
            targetRatio = clamp(targetRatio, min, max);

            stopHoldZoom();

            if (!animate) {
                camera.setState({ x: cx, y: cy, ratio: targetRatio, angle: 0 });
                return;
            }

            const start = camera.getState();
            const end = { x: cx, y: cy, ratio: targetRatio, angle: 0 };
            const duration = 500;
            const t0 = performance.now();
            const ease = t => 1 - Math.pow(1 - t, 3);

            function step(now) {
                const p = Math.min(1, (now - t0) / duration);
                const e = ease(p);
                camera.setState({
                    x: start.x + (end.x - start.x) * e,
                    y: start.y + (end.y - start.y) * e,
                    ratio: start.ratio + (end.ratio - start.ratio) * e,
                    angle: 0
                });
                if (p < 1) requestAnimationFrame(step);
            }
            requestAnimationFrame(step);
        }

        ['mousedown', 'touchstart'].forEach(evt =>
            zin.addEventListener(evt, e => { e.preventDefault(); startHoldZoom('in'); }, { passive: false })
        );
        ['mousedown', 'touchstart'].forEach(evt =>
            zout.addEventListener(evt, e => { e.preventDefault(); startHoldZoom('out'); }, { passive: false })
        );

        ['mouseup', 'mouseleave', 'touchend', 'touchcancel'].forEach(evt => {
            zin.addEventListener(evt, stopHoldZoom);
            zout.addEventListener(evt, stopHoldZoom);
        });
        window.addEventListener('mouseup', stopHoldZoom);
        window.addEventListener('touchend', stopHoldZoom);

        zin.addEventListener('click', () => {
            const sigmaInstance = graphManager.getSigmaInstance();
            if (!sigmaInstance) return;
            sigmaInstance.getCamera().animatedZoom({ duration: 220, factor: 2.0 });
        });
        
        zout.addEventListener('click', () => {
            const sigmaInstance = graphManager.getSigmaInstance();
            if (!sigmaInstance) return;
            sigmaInstance.getCamera().animatedUnzoom({ duration: 220, factor: 2.0 });
        });

        zrst.addEventListener('click', () => fitToGraph(true));
    }

    function addClusterControls() {
        removeExistingClusterControls();

        const clusterControlsHtml = `
            <div class="control-group">
                <h3 class="collapsible-header">Cluster Controls</h3>
                <div class="collapsible-content">
                    <div style="display: flex; gap: 10px; margin-bottom: 15px;">
                        <button id="expand-all-btn" style="flex: 1; padding: 8px; background: #27ae60; color: white; border: none; border-radius: 4px;">Expand All</button>
                        <button id="collapse-all-btn" style="flex: 1; padding: 8px; background: #e74c3c; color: white; border: none; border-radius: 4px;">Collapse All</button>
                    </div>
                    <div id="cluster-list"></div>
                </div>
            </div>
        `;
        const edgeTagGroup = document.querySelector('#edge-tag-highlighter-list').closest('.control-group');
        if (!edgeTagGroup) return;
        edgeTagGroup.insertAdjacentHTML('afterend', clusterControlsHtml);

        updateClusterList();

        document.getElementById('expand-all-btn').addEventListener('click', async () => {
            const clusterState = graphManager.getClusterState();
            if (clusterState.clusters) {
                clusterState.clusters.forEach((_, clusterId) => clusterState.expandedClusters.add(clusterId));
                await graphManager.redrawWithCurrentState();
                updateClusterList();
            }
        });

        document.getElementById('collapse-all-btn').addEventListener('click', async () => {
            const clusterState = graphManager.getClusterState();
            clusterState.expandedClusters.clear();
            await graphManager.redrawWithCurrentState();
            updateClusterList();
        });
    }

    function updateClusterList() {
        const clusterListDiv = document.getElementById('cluster-list');
        const clusterState = graphManager.getClusterState();
        if (!clusterListDiv || !clusterState.clusters) return;
        clusterListDiv.innerHTML = '';
        
        // Use GraphManager's CLUSTER_COLORS
        const CLUSTER_COLORS = {
            'English': { main: '#3498db', dark: '#2874a6', bg: 'rgba(52, 152, 219, 0.1)' },
            'Spanish': { main: '#e74c3c', dark: '#c0392b', bg: 'rgba(231, 76, 60, 0.1)' },
            'French': { main: '#f39c12', dark: '#d68910', bg: 'rgba(243, 156, 18, 0.1)' },
            'German': { main: '#2ecc71', dark: '#27ae60', bg: 'rgba(46, 204, 113, 0.1)' },
            'Japanese': { main: '#9b59b6', dark: '#8e44ad', bg: 'rgba(155, 89, 182, 0.1)' },
            'Korean': { main: '#e91e63', dark: '#ad1457', bg: 'rgba(233, 30, 99, 0.1)' },
            'Food': { main: '#ff6b6b', dark: '#e55555', bg: 'rgba(255, 107, 107, 0.1)' },
            'Animals': { main: '#4ecdc4', dark: '#45b7b8', bg: 'rgba(78, 205, 196, 0.1)' },
            'Colors': { main: '#45b7d1', dark: '#3da0c7', bg: 'rgba(69, 183, 209, 0.1)' },
            'Family': { main: '#96ceb4', dark: '#7fb069', bg: 'rgba(150, 206, 180, 0.1)' },
            'Actions': { main: '#ffeaa7', dark: '#fdcb6e', bg: 'rgba(255, 234, 167, 0.1)' },
            'default': { main: '#95a5a6', dark: '#7f8c8d', bg: 'rgba(149, 165, 166, 0.1)' }
        };
        
        clusterState.clusters.forEach((clusterData, clusterId) => {
            const isExpanded = clusterState.expandedClusters.has(clusterId);
            const colors = CLUSTER_COLORS[clusterId] || CLUSTER_COLORS.default;
            const row = document.createElement('div');
            row.style.cssText = `
                display: flex;
                align-items: center;
                justify-content: space-between;
                padding: 10px;
                margin: 6px 0;
                border-radius: 6px;
                border-left: 4px solid ${colors.main};
                background: linear-gradient(90deg, ${colors.bg} 0%, transparent 100%);
                transition: all 0.2s ease;
            `;
            row.innerHTML = `
                <span style="font-weight: 600; color: ${colors.dark};">${clusterId} (${clusterData.members.length})</span>
                <button class="cluster-toggle-btn" data-cluster="${clusterId}"
                        style="padding: 6px 12px; border-radius: 4px; border: 1px solid ${colors.main};
                               background: ${isExpanded ? colors.main : 'white'};
                               color: ${isExpanded ? 'white' : colors.main};
                               font-weight: 500; transition: all 0.2s ease;">
                    ${isExpanded ? 'Collapse' : 'Expand'}
                </button>
            `;
            
            row.addEventListener('mouseenter', () => {
                row.style.background = `linear-gradient(90deg, ${colors.bg.replace('0.1', '0.2')} 0%, transparent 100%)`;
            });
            row.addEventListener('mouseleave', () => {
                row.style.background = `linear-gradient(90deg, ${colors.bg} 0%, transparent 100%)`;
            });
            
            row.querySelector('.cluster-toggle-btn').addEventListener('click', () => graphManager.toggleCluster(clusterId));
            clusterListDiv.appendChild(row);
        });
    }

    // --- Prompt Ideas Drawer Event Handlers ---
    ideasClose?.addEventListener('click', closeIdeas);
    ideasScrim?.addEventListener('click', closeIdeas);

    ideasFilter?.addEventListener('input', () => {
        const q = ideasFilter.value.toLowerCase();
        const filtered = !q ? _lastIdeas : _lastIdeas.filter(i => i.prompt.toLowerCase().includes(q));
        renderIdeas(filtered);
    });

    // --- Event Listeners ---

    // Collapsible headers
    document.querySelectorAll('.collapsible-header').forEach(header => {
        header.addEventListener('click', () => {
            header.classList.toggle('collapsed');
            const content = header.nextElementSibling;
            content.classList.toggle('collapsed');
        });
    });

    // Quiz controls
    startQuizBtn.addEventListener('click', startQuiz);
    submitQuizBtn.addEventListener('click', submitQuiz);
    backToGraphBtn.addEventListener('click', confirmAndReturnToGraph);

    // LLM Assistant
    llmQueryBtn.addEventListener('click', () => askGraphAssistant(llmQueryInput.value));

    document.getElementById('prompt-ideas-btn')?.addEventListener('click', async () => {
        const node = graphManager.getCurrentFocusNode() || '';
        const url = node
            ? `/api/assistant/suggest_prompts?node_id=${encodeURIComponent(node)}`
            : `/api/assistant/suggest_prompts`;

        try {
            const r = await fetch(url);
            const { suggestions } = await r.json();
            _lastIdeas = normalizeSuggestions(suggestions);
            ideasFilter.value = '';
            renderIdeas(_lastIdeas);
            openIdeas();
        } catch (e) {
            llmOutput.textContent = `Error: ${e.message}`;
        }
    });

    // Navigation
    document.getElementById('overview-btn').addEventListener('click', async () => {
        hideEditPanels();
        await fullAppReload();
    });

    document.getElementById('search-btn').addEventListener('click', async () => {
        const result = await graphManager.drawZoomedInGraph(searchInput.value);
        if (result && result.error) {
            alert(result.error);
        } else if (result && result.success) {
            nodeIdInput.value = searchInput.value;
            populateAndShowEditPanels(searchInput.value, result.nodeData);
            addZoomControls();
        }
    });

    // Snapshot management
    saveSnapshotBtn.addEventListener('click', async () => {
        const response = await fetch('/api/graph/save_snapshot', { method: 'POST' });
        const result = await response.json();
        alert(`Snapshot saved as ${result.filename}`);
        await fetchAndDisplaySnapshots();
    });

    loadSnapshotBtn.addEventListener('click', async () => {
        const filename = snapshotList.value;
        if (!filename || filename.includes('...')) return;
        if (!confirm(`This will discard all current changes and load the snapshot '${filename}'. Are you sure?`)) return;
        
        const response = await fetch('/api/graph/load_snapshot', { 
            method: 'POST', 
            headers: {'Content-Type': 'application/json'}, 
            body: JSON.stringify({filename}) 
        });
        
        if (response.ok) {
            alert(`Snapshot ${filename} loaded successfully.`);
            await fullAppReload();
        } else {
            alert(`Error loading snapshot.`);
        }
    });

    // Node details editing
    document.getElementById('update-node-details-btn').addEventListener('click', async () => {
        const currentFocusNode = graphManager.getCurrentFocusNode();
        if (!currentFocusNode) return;
        
        const payload = { 
            tags: nodeTagsInput.value.split(',').map(tag => tag.trim()).filter(Boolean), 
            description: nodeDescriptionInput.value 
        };
        
        const response = await fetch(`/api/graph/node/${currentFocusNode}/update`, { 
            method: 'POST', 
            headers: { 'Content-Type': 'application/json' }, 
            body: JSON.stringify(payload) 
        });
        
        const result = await response.json();
        if (response.ok) { 
            await postActionRefresh(true); 
        } else { 
            alert(`Error: ${result.error}`); 
        }
    });

    // Edge editing
    document.getElementById('save-edge-details-btn').addEventListener('click', async () => {
        const currentEditingEdge = graphManager.getCurrentEditingEdge();
        if (!currentEditingEdge) return;
        
        const { from, to } = currentEditingEdge;
        const payload = { 
            label: edgeEditorLabelInput.value, 
            details: { 
                tags: edgeEditorTagsInput.value.split(',').map(tag => tag.trim()).filter(Boolean), 
                description: edgeEditorDescriptionInput.value 
            }
        };
        
        const response = await fetch(`/api/graph/edge/update?node1=${from}&node2=${to}`, { 
            method: 'POST', 
            headers: { 'Content-Type': 'application/json' }, 
            body: JSON.stringify(payload) 
        });
        
        const result = await response.json();
        if (response.ok) {
            edgeEditorModal.style.display = 'none';
            graphManager.setCurrentEditingEdge(null);
            await postActionRefresh(true);
        } else { 
            alert(`Error: ${result.error}`); 
        }
    });

    // Node/Edge creation and removal
    document.getElementById('add-node-btn').addEventListener('click', async () => {
        if (!nodeIdInput.value) return alert('Please enter a node ID.');
        
        const response = await fetch('/api/graph/add_node', { 
            method: 'POST', 
            headers: { 'Content-Type': 'application/json' }, 
            body: JSON.stringify({ id: nodeIdInput.value }) 
        });
        
        const result = await response.json();
        if (response.ok) {
            alert(`Node "${result.node_id}" added.`);
            await postActionRefresh(false);
            nodeIdInput.value = '';
        } else { 
            alert(`Error: ${result.error}`); 
        }
    });

    document.getElementById('remove-node-btn').addEventListener('click', async () => {
        const nodeIdToRemove = nodeIdInput.value;
        if (!nodeIdToRemove) return alert('Please select a node to remove.');
        if (!confirm(`Are you sure you want to remove node "${nodeIdToRemove}"?`)) return;
        
        await fetch('/api/graph/remove_node', { 
            method: 'POST', 
            headers: { 'Content-Type': 'application/json' }, 
            body: JSON.stringify({ id: nodeIdToRemove }) 
        });
        
        await fullAppReload();
        nodeIdInput.value = '';
    });

    document.getElementById('add-edge-btn').addEventListener('click', async () => {
        const node1 = document.getElementById('edge-node1-input').value;
        const node2 = document.getElementById('edge-node2-input').value;
        if (!node1 || !node2) return alert('Please provide IDs for both nodes.');
        
        const response = await fetch('/api/graph/add_edge', { 
            method: 'POST', 
            headers: { 'Content-Type': 'application/json' }, 
            body: JSON.stringify({ node1, node2 }) 
        });
        
        const result = await response.json();
        if (response.ok) {
            alert(`New edge created. Click it to add details.`);
            await postActionRefresh(false);
        } else { 
            alert(`Error: ${result.error}`); 
        }
    });

    document.getElementById('remove-edge-btn').addEventListener('click', async () => {
        const node1 = document.getElementById('edge-node1-input').value;
        const node2 = document.getElementById('edge-node2-input').value;
        if (!node1 || !node2) return alert('Please provide IDs for both nodes.');
        if (!confirm(`Remove edge between "${node1}" and "${node2}"?`)) return;
        
        const response = await fetch('/api/graph/remove_edge', { 
            method: 'POST', 
            headers: { 'Content-Type': 'application/json' }, 
            body: JSON.stringify({ node1, node2 }) 
        });
        
        const result = await response.json();
        if (response.ok) {
            alert(`Edge removed.`);
            await postActionRefresh(false);
        } else {
            alert(`Error: ${result.error}`);
        }
    });

    // AI suggestions
    document.getElementById('suggest-nodes-btn').addEventListener('click', async () => {
        const currentFocusNode = graphManager.getCurrentFocusNode();
        if (!currentFocusNode) return alert('Please zoom into a node first to get suggestions.');
        suggestionsListDiv.innerHTML = '<p>Getting AI suggestions...</p>';
        
        const response = await fetch('/api/llm/suggest_nodes', { 
            method: 'POST', 
            headers: { 'Content-Type': 'application/json' }, 
            body: JSON.stringify({ node_id: currentFocusNode }) 
        });
        
        const suggestions = await response.json();
        suggestionsListDiv.innerHTML = '';
        if (!Array.isArray(suggestions) || suggestions.length === 0) { 
            suggestionsListDiv.innerHTML = '<p>Could not get suggestions.</p>'; 
            return; 
        }
        
        const headerDiv = document.createElement('div');
        headerDiv.style.cssText = 'background: #f8f9fa; padding: 10px; border-radius: 4px; margin-bottom: 15px; font-size: 14px;';
        headerDiv.innerHTML = `
            <strong>AI Suggestions for "${currentFocusNode}":</strong><br>
            <em>Select words you'd like to add to your vocabulary graph:</em>
        `;
        suggestionsListDiv.appendChild(headerDiv);
        
        suggestions.forEach(name => {
            const label = document.createElement('label');
            label.style.cssText = 'display: block; margin: 6px 0; padding: 8px; border: 2px solid #ddd; border-radius: 6px; cursor: pointer; transition: all 0.3s; background: white;';
            
            const checkbox = document.createElement('input');
            checkbox.type = 'checkbox';
            checkbox.value = name;
            checkbox.style.marginRight = '10px';
            
            label.appendChild(checkbox);
            label.appendChild(document.createTextNode(name));
            
            label.addEventListener('mouseenter', () => {
                label.style.backgroundColor = '#e3f2fd';
                label.style.borderColor = '#2196f3';
                label.style.transform = 'translateY(-1px)';
                label.style.boxShadow = '0 2px 8px rgba(33, 150, 243, 0.2)';
            });
            label.addEventListener('mouseleave', () => {
                label.style.backgroundColor = 'white';
                label.style.borderColor = '#ddd';
                label.style.transform = 'translateY(0)';
                label.style.boxShadow = 'none';
            });
            
            suggestionsListDiv.appendChild(label);
        });
    });

    document.getElementById('add-selected-nodes-btn').addEventListener('click', async () => {
        const currentFocusNode = graphManager.getCurrentFocusNode();
        if (!currentFocusNode) return alert('Please zoom into a node first.');
        
        const selectedNodes = Array.from(suggestionsListDiv.querySelectorAll('input:checked')).map(cb => cb.value);
        if (selectedNodes.length === 0) return alert('Please select at least one node to add.');
        
        const response = await fetch('/api/graph/batch_add', { 
            method: 'POST', 
            headers: { 'Content-Type': 'application/json' }, 
            body: JSON.stringify({ source_node: currentFocusNode, nodes_to_add: selectedNodes }) 
        });
        
        const result = await response.json();
        alert(result.message || result.error);
        if (response.ok) { 
            await postActionRefresh(false); 
        }
    });

    // Word size mode toggle
    const modeDegreeEl = document.getElementById('size-mode-degree');
    const modeClicksEl = document.getElementById('size-mode-clicks');

    function applySizeModeFromUI() {
        const mode = (modeClicksEl && modeClicksEl.checked) ? 'clicks' : 'degree';
        graphManager.setWordSizeMode(mode);
    }

    modeDegreeEl?.addEventListener('change', applySizeModeFromUI);
    modeClicksEl?.addEventListener('change', applySizeModeFromUI);

    // --- Set up Sigma event handlers ---
    const handleNodeClick = async (nodeId) => {
        // Update UI inputs
        const node1Input = document.getElementById('edge-node1-input');
        const node2Input = document.getElementById('edge-node2-input');
        if (node1Input.value === '') { 
            node1Input.value = nodeId; 
            node1Input.style.backgroundColor = '#d5f4e6'; 
            setTimeout(() => node1Input.style.backgroundColor = '', 1500); 
        } else if (node2Input.value === '') { 
            node2Input.value = nodeId; 
            node2Input.style.backgroundColor = '#d5f4e6'; 
            setTimeout(() => node2Input.style.backgroundColor = '', 1500); 
        }
        
        // Draw zoomed view and update panels
        const result = await graphManager.drawZoomedInGraph(nodeId);
        if (result && result.success) {
            nodeIdInput.value = nodeId;
            populateAndShowEditPanels(nodeId, result.nodeData);
            addZoomControls();
        } else if (result && result.error) {
            alert(result.error);
        }
    };

    const handleEdgeClick = async (node1, node2) => {
        const response = await fetch(`/api/graph/edge?node1=${node1}&node2=${node2}`);
        const data = await response.json();
        if (response.ok) {
            graphManager.setCurrentEditingEdge({ from: node1, to: node2 });
            edgeEditorTitle.innerText = `Edit Edge: ${node1} → ${node2}`;
            edgeEditorLabelInput.value = data.label || '';
            edgeEditorTagsInput.value = (data.details.tags || []).join(', ');
            edgeEditorDescriptionInput.value = data.details.description || '';
            edgeEditorModal.style.display = 'flex';
        } else { 
            alert(`Error: ${data.error}`); 
        }
    };

    const handleStageClick = () => {
        // Handle stage clicks if needed
    };

    // --- Initialize Application ---
    async function initializeApp() {
        await fullAppReload();
        
        // Set up Sigma event listeners after graph is created
        graphManager.setupSigmaEventListeners(handleNodeClick, handleEdgeClick, handleStageClick);
    }

    // Start the application
    initializeApp();
});