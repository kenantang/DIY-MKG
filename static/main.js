document.addEventListener('DOMContentLoaded', function() {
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
    const graphAnswer = document.getElementById('graph-answer');
    const clearGraphAnswerBtn = document.getElementById('clear-graph-answer-btn');

    // === QUIZ LOGIC ===
    function showQuiz() {
        graphContainer.style.display = 'none';
        quizContainer.style.display = 'block';
        clearQuizUI();
        window.scrollTo({ top: 0, behavior: 'smooth' });
    }

    function showGraph() {
        quizContainer.style.display = 'none';
        graphContainer.style.display = 'flex';

        // Recompute sizes after becoming visible
        requestAnimationFrame(() => {
            if (sigmaInstance) sigmaInstance.refresh();
        });
    }
    

    function clearQuizUI() {
        // Remove any prior banners/reviews
        if (quizForm) {
            quizForm.querySelectorAll('.quiz-score-banner, .quiz-review').forEach(n => n.remove());
            // If previous quiz cards still exist, scrub their state
            quizForm.querySelectorAll('.quiz-question').forEach(card => {
                card.classList.remove('correct', 'incorrect', 'flagged');
                const fb = card.querySelector('.feedback');
                if (fb) { fb.style.display = 'none'; fb.textContent = ''; fb.innerHTML = ''; }
                card.querySelectorAll('input[type="radio"]').forEach(r => (r.checked = false));
                const inp = card.querySelector('input[type="text"]');
                if (inp) inp.value = '';
            });
            // Or just nuke UI entirely if you prefer a fresh rebuild
            // quizForm.innerHTML = '';
        }

        // Button state for a fresh attempt
        const submit = document.getElementById('submit-quiz-btn');
        const back = document.getElementById('confirm-and-back-to-graph-btn');
        if (submit) { submit.disabled = false; submit.style.display = ''; }
        if (back)   { back.style.display = 'none'; }

        currentQuizData = [];
    }


    function buildQuizUI(items) {
        currentQuizData = items || [];
        const frag = document.createDocumentFragment();

        items.forEach((q, qi) => {
            const wrap = document.createElement('div');
            wrap.className = 'quiz-question';
            wrap.dataset.index = qi;
            wrap.innerHTML = `
            <div class="question-header">
                <p>Q${qi + 1}. ${q.question || ''}</p>
                <a class="flag-question" data-index="${qi}" style="cursor:pointer;">Flag</a>
            </div>
            <div class="quiz-options"></div>
            <div class="feedback" style="display:none; margin-top:8px; font-size:.95em;"></div>
            `;

            const optsDiv = wrap.querySelector('.quiz-options');

            if (q.type === 'mcq') {
            const opts = (q.options || []).slice();
            // Shuffle options for variety
            for (let i = opts.length - 1; i > 0; i--) {
                const j = Math.floor(Math.random() * (i + 1));
                [opts[i], opts[j]] = [opts[j], opts[i]];
            }
            opts.forEach((opt, oi) => {
                const id = `q${qi}_opt${oi}`;
                const lab = document.createElement('label');
                lab.setAttribute('for', id);
                lab.style.display = 'block';
                lab.innerHTML = `<input type="radio" name="q${qi}" id="${id}" value="${opt}"> ${opt}`;
                optsDiv.appendChild(lab);
            });
            } else {
            const inp = document.createElement('input');
            inp.type = 'text';
            inp.name = `q${qi}`;
            inp.placeholder = 'Type your answer.';
            inp.autocomplete = 'off';
            inp.style.width = '100%';
            optsDiv.appendChild(inp);
            }

            frag.appendChild(wrap);
        });

        if (quizForm) {
            quizForm.innerHTML = '';
            quizForm.appendChild(frag);
        }

        // Toggle “Flag” on a card
        quizForm.querySelectorAll('.flag-question').forEach(a => {
            a.addEventListener('click', (e) => {
            e.preventDefault();
            const idx = +a.dataset.index;
            const card = quizForm.querySelector(`.quiz-question[data-index="${idx}"]`);
            const flagged = card.classList.toggle('flagged');
            a.textContent = flagged ? 'Flagged' : 'Flag';
            });
        });

        // Ready to submit
        if (submitQuizBtn) submitQuizBtn.disabled = false;
    }


    async function startQuiz() {
        try {
            clearQuizUI();
            showQuiz();
            const res = await fetch('/api/quiz/generate');
            if (!res.ok) throw new Error(await res.text());
            const data = await res.json();
            buildQuizUI(data);
        } catch (err) {
            alert('Failed to start quiz: ' + err.message);
            showGraph();
        }
    }
    function getQuizCards() {
        // Accept either .quiz-question or .question-card, in either container
        const cards = Array.from(document.querySelectorAll(
            '#quiz-form .quiz-question, #quiz-form .question-card, #quiz-container .quiz-question, #quiz-container .question-card'
        ));

        // Backfill data-index so future selectors work
        cards.forEach((card, i) => {
            if (!card.dataset.index) card.dataset.index = String(i);
        });

        return cards;
    }

    function ensureFeedbackSlot(card) {
        // Accept .quiz-feedback or .feedback, create if missing
        let fb = card.querySelector('.quiz-feedback, .feedback');
        if (!fb) {
            fb = document.createElement('div');
            fb.className = 'quiz-feedback';
            fb.style.marginTop = '8px';
            fb.style.fontSize = '.95em';
            card.appendChild(fb);
        }
        fb.style.display = 'block';
        return fb;
    }



    function gradeQuiz() {
        const cards = getQuizCards();
        if (!cards.length) {
            console.warn('gradeQuiz(): no quiz cards found in the DOM');
        }

        let correct = 0;
        const answers = [];
        const norm = (s) => (s ?? '').toString().trim().toLowerCase();

        (currentQuizData || []).forEach((q, qi) => {
            const card = cards[qi]; // use order, not querySelector by data-index
            if (!card) {
            console.warn('No card found for index', qi);
            answers.push({
                index: qi, type: q.type, question: q.question, options: q.options || null,
                user_answer: null, correct_answer: q.answer, correct: false
            });
            return;
            }

            const fb = ensureFeedbackSlot(card);

            // reset visuals
            card.classList.remove('correct', 'incorrect');
            card.style.backgroundColor = '';
            card.style.borderColor = '';
            card.querySelectorAll('.quiz-options label').forEach(l => {
            l.style.borderColor = '#ccc';
            l.style.background = '';
            });

            // read user answer
            let userAnswer = null;
            let chosenLabel = null;

            if (q.type === 'mcq') {
            const checked = card.querySelector('input[type="radio"]:checked');
            userAnswer = checked ? checked.value : null;
            if (checked) chosenLabel = checked.closest('label');
            } else {
            const inp = card.querySelector('input[type="text"]');
            userAnswer = inp ? inp.value.trim() : null;
            }

            const isCorrect = norm(userAnswer) === norm(q.answer);

            if (isCorrect) {
            correct++;
            card.classList.add('correct');
            card.style.backgroundColor = '#e9f7ef';
            card.style.borderColor = '#1aae6f';
            fb.style.color = '#0b7a3b';
            fb.textContent = '✔ Correct';
            if (chosenLabel) {
                chosenLabel.style.background = '#e9f7ef';
                chosenLabel.style.borderColor = '#1aae6f';
            }
            } else {
            card.classList.add('incorrect');
            card.style.backgroundColor = '#fce8e6';
            card.style.borderColor = '#d93025';
            fb.style.color = '#a01d1d';
            fb.innerHTML = `✘ Incorrect. <strong>Answer:</strong> ${q.answer ?? '—'}`;
            if (chosenLabel) {
                chosenLabel.style.background = '#fce8e6';
                chosenLabel.style.borderColor = '#d93025';
            }
            if (q.type === 'mcq') {
                const correctInput = Array.from(card.querySelectorAll('input[type="radio"]'))
                .find(r => norm(r.value) === norm(q.answer));
                if (correctInput) {
                const lab = correctInput.closest('label');
                if (lab) {
                    lab.style.background = '#e9f7ef';
                    lab.style.borderColor = '#1aae6f';
                }
                }
            }
            }

            answers.push({
            index: qi,
            type: q.type,
            question: q.question,
            options: q.options || null,
            user_answer: userAnswer,
            correct_answer: q.answer,
            correct: isCorrect
            });
        });

        const total = (currentQuizData || []).length;
        const score_pct = total ? Math.round((correct / total) * 100) : 0;
        return { timestamp: new Date().toISOString(), total, correct, score_pct, answers };
    }






    async function submitQuiz() {
        // must have a built quiz
        const hasQuestions = !!quizForm && quizForm.querySelector('.quiz-question');
        if (!hasQuestions || !(currentQuizData && currentQuizData.length)) {
            alert('No quiz to submit yet. Start a quiz first.');
            return;
        }

        // grade (this paints each card + feedback lines)
        const results = gradeQuiz();

        // save, but don't block UI if it fails
        try {
            await fetch('/api/quiz/save_results', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(results)
            });
        } catch (e) {
            console.warn('Saving results failed:', e);
        }

        // disable/hide submit so you don't double-submit
        const submit = document.getElementById('submit-quiz-btn');
        const back = document.getElementById('confirm-and-back-to-graph-btn');
        if (submit) { submit.disabled = true; submit.style.display = 'none'; }
        if (back)   { back.style.display = ''; }

        // remove old banners/reviews
        quizForm?.querySelectorAll('.quiz-score-banner, .quiz-review').forEach(n => n.remove());

        // score banner
        const banner = document.createElement('div');
        banner.className = 'quiz-score-banner';
        banner.style.cssText = 'margin:14px 0; padding:10px; border:1px solid #e5e7eb; border-radius:8px; background:#f8fafc;';
        banner.innerHTML = `<strong>Score:</strong> ${results.correct}/${results.total} (${results.score_pct}%)`;
        quizForm?.prepend(banner);

        // compact review list for misses
        const wrong = results.answers.filter(a => !a.correct);
        if (wrong.length) {
            const review = document.createElement('div');
            review.className = 'quiz-review';
            review.style.cssText = 'margin:12px 0 6px; padding:12px; border:1px dashed #e5e7eb; border-radius:8px; background:#fff;';
            review.innerHTML = `
            <div style="font-weight:700; margin-bottom:8px;">Review the ones you missed:</div>
            <ol style="margin:0; padding-left:18px;">
                ${wrong.map(a => `
                <li style="margin:6px 0;">
                    <div style="font-weight:600;">Q${a.index + 1}: ${a.question}</div>
                    <div>Your answer: <em>${a.user_answer ?? '—'}</em></div>
                    <div>Correct answer: <strong>${a.correct_answer ?? '—'}</strong></div>
                </li>
                `).join('')}
            </ol>
            `;
            banner.insertAdjacentElement('afterend', review);
        }

        // bring summary into view
        window.scrollTo({ top: 0, behavior: 'smooth' });
    }




    // Button wiring
    startQuizBtn?.addEventListener('click', startQuiz);
    submitQuizBtn?.addEventListener('click', submitQuiz);
    backToGraphBtn?.addEventListener('click', () => {
        showGraph();
        clearQuizUI();
    });

    clearGraphAnswerBtn?.addEventListener('click', () => {
        graphAnswer.innerHTML = '';
        setGraphQuestion('');
    });

    const graphQuestion = document.getElementById('graph-question');
    function setGraphQuestion(q) {
        const txt = (q ?? '').toString().trim();
        graphQuestion.textContent = txt || '—';
    }

    // --- Prompt Ideas Drawer refs & helpers ---
    const ideasDrawer = document.getElementById('ideas-drawer');
    const ideasList   = document.getElementById('ideas-list');
    const ideasClose  = document.getElementById('ideas-close');
    const ideasScrim  = document.getElementById('ideas-scrim');
    const ideasFilter = document.getElementById('ideas-filter');
    let _lastIdeas = [];

    function openIdeas()  { ideasDrawer?.classList.add('open');  ideasDrawer?.setAttribute('aria-hidden','false'); }
    function closeIdeas() { ideasDrawer?.classList.remove('open'); ideasDrawer?.setAttribute('aria-hidden','true'); }
    ideasClose?.addEventListener('click', closeIdeas);
    ideasScrim?.addEventListener('click', closeIdeas);

    function normalizeSuggestions(suggestions) {
        return (suggestions || []).map(s => (typeof s === 'string' ? { prompt: s, autoAnswerable: false } : s));
    }

    // --- Helper: clean up LLM responses ---
    function renderLLMResponse(raw) {
        let s = raw;

        // If backend sent a JSON-escaped string like "\"line1\\nline2\"",
        // JSON.parse will de-escape it to "line1\nline2".
        try {
            if (typeof raw === 'string' && (raw.includes('\\n') || /^"\s*[\s\S]*"\s*$/.test(raw))) {
                s = JSON.parse(raw);
            }
        } catch {
            // keep original if parse fails
        }

        // If the server actually returns plain text (not HTML),
        // convert newlines into <br> so it’s readable.
        if (typeof s === 'string' && !/<[a-z][\s\S]*>/i.test(s)) {
            s = s.replace(/\n/g, '<br>');
        }

        const el = document.getElementById('llm-output');
        if (el) el.innerHTML = s;
    }

    async function askStructured(payload) {
        const res = await fetch('/api/assistant/ask_structured', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        if (!res.ok) {
            const txt = await res.text();
            throw new Error(`ask_structured failed: ${res.status} ${txt}`);
        }
        return await res.text(); // HTML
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
                        renderLLMResponse(html);
                        closeIdeas();
                    } catch (err) {
                        renderLLMResponse(String(err));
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

    ideasFilter?.addEventListener('input', () => {
        const q = ideasFilter.value.toLowerCase();
        const filtered = !q ? _lastIdeas : _lastIdeas.filter(i => i.prompt.toLowerCase().includes(q));
        renderIdeas(filtered);
    });

    // (Duplicated helpers kept functionally identical but re-indented)
    async function askStructured(payload2) {
        // New HTML endpoint
        const res = await fetch('/api/assistant/ask_structured', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload2)
        });
        if (!res.ok) {
            const txt = await res.text();
            throw new Error(`ask_structured failed: ${res.status} ${txt}`);
        }
        return await res.text(); // HTML
    }

    function normalizeSuggestions(suggestions2) {
        // Your /suggest_prompts returns objects now; but in case any are strings, coerce them
        return (suggestions2 || []).map(s =>
            typeof s === 'string' ? { prompt: s, autoAnswerable: false } : s
        );
    }

    // --- Graph Ideas Drawer refs & helpers ---
    const graphIdeasDrawer = document.getElementById('graph-ideas-drawer');
    const graphIdeasList   = document.getElementById('graph-ideas-list');
    const graphIdeasClose  = document.getElementById('graph-ideas-close');
    const graphIdeasScrim  = document.getElementById('graph-ideas-scrim');
    const graphIdeasFilter = document.getElementById('graph-ideas-filter');
    let _lastGraphIdeas = [];

    function openGraphIdeas()  { graphIdeasDrawer?.classList.add('open');  graphIdeasDrawer?.setAttribute('aria-hidden', 'false'); }
    function closeGraphIdeas() { graphIdeasDrawer?.classList.remove('open'); graphIdeasDrawer?.setAttribute('aria-hidden', 'true'); }
    graphIdeasClose?.addEventListener('click', closeGraphIdeas);
    graphIdeasScrim?.addEventListener('click', closeGraphIdeas);

    // ← put this immediately ABOVE: function renderGraphIdeas(items) {
    function toStructuredFromPrompt(promptText) {
        const text = (promptText || '').trim();

        // neighbors: "immediate neighbors of X" / "neighbors of X"
        const mNeighbors = /(immediate\s+)?neighbors?\s+(?:of|for)\s+['"]?([^'".?,]+)['"]?/i.exec(text);
        if (mNeighbors) return { type: 'neighbors', focus: mNeighbors[2] };

        // path: "path from A to B" / "shortest path between A and B"
        const mPath = /(?:shortest\s+)?path\s+(?:between|from)\s+['"]?([^'"]+)['"]?\s+(?:and|to)\s+['"]?([^'"]+)['"]?/i.exec(text);
        if (mPath) return { type: 'path', from: mPath[1].trim(), to: mPath[2].trim() };

        // compare: "compare A and B" / "compare A vs B"
        const mCompare = /compare\s+['"]?([^'"]+)['"]?\s+(?:and|vs\.?)\s+['"]?([^'"]+)['"]?/i.exec(text);
        if (mCompare) return { type: 'compare', a: mCompare[1].trim(), b: mCompare[2].trim() };

        // hubs: "top hubs", "most connected", "highest degree"
        if (/hubs|most\s+connected|highest\s+degree|top\s+nodes/i.test(text)) return { type: 'hubs' };

        // group_by_tag: "group nodes by tag"
        if (/group\b.*by\b.*tag/i.test(text)) return { type: 'group_by_tag' };

        // tag_nodes: "nodes with the tag 'X'" / "nodes tagged X"
        const mTagNodes = /(?:nodes?\s+(?:with\s+(?:the\s+)?)?tag(?:s)?|tagged)\s+['"]?([^'"]+)['"]?(?:\s*(?:,|and\b).*)?$/i.exec(text);
        if (mTagNodes) return { type: 'tag_nodes', tag: mTagNodes[1].trim() };

        // tag_links: "links/edges with the tag 'X'"
        const mTagLinks = /(?:links?|edges?)\s+(?:with\s+(?:the\s+)?)?tag(?:s)?\s+['"]?([^'"]+)['"]?/i.exec(text);
        if (mTagLinks) return { type: 'tag_links', tag: mTagLinks[1].trim() };

        // learning_path: "learning path from A to B"
        const mLP = /learning\s+path\s+from\s+['"]?([^'"]+)['"]?\s+to\s+['"]?([^'"]+)['"]?/i.exec(text);
        if (mLP) return { type: 'learning_path', from: mLP[1].trim(), to: mLP[2].trim() };

        // fallback
        return { type: null, prompt: text };
    }

    function renderGraphIdeas(items) {
        graphIdeasList.innerHTML = '';
        const frag = document.createDocumentFragment();
        (items || []).forEach((item) => {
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
                // Show what was asked
                const asked = item.prompt || item.title || '(no question)';
                setGraphQuestion(asked);
                graphAnswer.innerText = 'Consulting the graph...';
                // Use provided structured type if present, otherwise derive one from text
                const payload = (item && item.type) ? item : toStructuredFromPrompt(asked);
                console.debug('Graph payload →', payload);
                try {
                    const html = await askStructured(payload);
                    graphAnswer.innerHTML = html;
                } catch (err) {
                    graphAnswer.textContent = `Error: ${err.message}`;
                }
                closeGraphIdeas();
            });

            const li = document.createElement('div');
            li.appendChild(a);
            frag.appendChild(li);
        });
        graphIdeasList.appendChild(frag);
    }

    graphIdeasFilter?.addEventListener('input', () => {
        const q = (graphIdeasFilter.value || '').toLowerCase();
        const filtered = !q ? _lastGraphIdeas : _lastGraphIdeas.filter(i => (i.prompt || '').toLowerCase().includes(q));
        renderGraphIdeas(filtered);
    });



    // --- Sigma.js variables ---
    let sigmaInstance = null;
    let rawGraphData = { nodes: [], links: [] };
    let visData = { nodes: [], edges: [] };
    let currentFocusNode = null;
    let currentEditingEdge = null;
    let currentQuizData = [];
    let hoveredNode = null;
    let hoveredEdge = null;
    let animationId = null;
    // --- Idle camera animation ---
    let idleCamRAF = null;
    let lastUserTs = Date.now();
    const IDLE_DELAY_MS = 3000;      // start after 3s idle
    const CAM_RAD_PER_SEC = 0.08;    // rotation speed (radians/sec)
    let camAngle = 0;                 // persist across redraws
    let easingRAF = null;
    let lastCamState = null;          // saved before redraws
    let nodeImportance = new Map();        // nodeId -> numeric importance
    let clusterTopRanks = new Map(); 

    // --- ENHANCED: Position persistence to prevent "explosions" ---
    let nodePositions = new Map(); // Store node positions between redraws
    let layoutFrozen = false; // Flag to disable force layout when expanded

    // --- Simplified visualization state ---
    let visualState = {
        edgeStrengthThreshold: 0,
        focusedNodeId: null
    };
    const MIN_NODE_SIZE = 4;
    const MAX_NODE_SIZE = 12;
    visualState.wordSizeMode = 'degree'; // 'degree' | 'clicks'

    // --- Enhanced Clustering state management ---
    let clusterState = {
        expandedClusters: new Set(),
        clusterRadii: new Map(),
        clusters: null,
        nodeToCluster: null,
        isOverviewMode: true,
        clusterPositions: new Map(),
        animatingNodes: new Set(),
        positionsLocked: false // NEW: Lock positions when expanded
    };

    // --- Enhanced Color Palette for clusters ---
    const CLUSTER_COLORS = {
        'English': { main: '#3498db', light: '#85c1e9', dark: '#2874a6', bg: 'rgba(52, 152, 219, 0.1)' },
        'Spanish': { main: '#e74c3c', light: '#f1948a', dark: '#c0392b', bg: 'rgba(231, 76, 60, 0.1)' },
        'French': { main: '#f39c12', light: '#f7dc6f', dark: '#d68910', bg: 'rgba(243, 156, 18, 0.1)' },
        'German': { main: '#2ecc71', light: '#82e0aa', dark: '#27ae60', bg: 'rgba(46, 204, 113, 0.1)' },
        'Japanese': { main: '#9b59b6', light: '#d2b4de', dark: '#8e44ad', bg: 'rgba(155, 89, 182, 0.1)' },
        'Korean': { main: '#e91e63', light: '#f48fb1', dark: '#ad1457', bg: 'rgba(233, 30, 99, 0.1)' },
        'Food': { main: '#ff6b6b', light: '#ffa8a8', dark: '#e55555', bg: 'rgba(255, 107, 107, 0.1)' },
        'Animals': { main: '#4ecdc4', light: '#7ee0da', dark: '#45b7b8', bg: 'rgba(78, 205, 196, 0.1)' },
        'Colors': { main: '#45b7d1', light: '#7cc8d8', dark: '#3da0c7', bg: 'rgba(69, 183, 209, 0.1)' },
        'Family': { main: '#96ceb4', light: '#b8dbc4', dark: '#7fb069', bg: 'rgba(150, 206, 180, 0.1)' },
        'Actions': { main: '#ffeaa7', light: '#fff3c4', dark: '#fdcb6e', bg: 'rgba(255, 234, 167, 0.1)' },
        'default': { main: '#95a5a6', light: '#bdc3c7', dark: '#7f8c8d', bg: 'rgba(149, 165, 166, 0.1)' }
    };

    // --- Simplified edge styling ---
    const EDGE_STYLES = {
        'synonym': { color: '#2ecc71', width: 2 },
        'antonym': { color: '#e74c3c', width: 2 },
        'cognate': { color: '#f39c12', width: 2.5 },
        'translation': { color: '#3498db', width: 1.5 },
        'related': { color: '#95a5a6', width: 1 },
        'default': { color: '#bdc3c7', width: 1 }
    };

    // --- Helper Functions ---
    // Compute & cache importance for every node
    function precalcImportance() {
        nodeImportance.clear();
        if (!rawGraphData?.nodes?.length) return;
        rawGraphData.nodes.forEach(n => {
            const stats = calculateNodeImportance(n.id, rawGraphData.links || []);
            // You can blend in other signals here, e.g., clicks or frequency:
            // const clicks = n.title?.clicks ?? 0;
            // const freq   = n.title?.freq   ?? 0;
            // const blended = stats.importance + 0.02 * clicks + 0.01 * freq;
            nodeImportance.set(n.id, stats.importance);
        });
    }

    // Build “top-k” rankings per cluster for label visibility at wide zoom
    function precalcClusterTopRanks() {
        clusterTopRanks.clear();
        if (!clusterState?.clusters) return;
        clusterState.clusters.forEach((clusterData, cid) => {
            const ranked = [...clusterData.members]
            .map(m => [m.id, nodeImportance.get(m.id) ?? 0])
            .sort((a, b) => b[1] - a[1])            // high → low
            .map(([id]) => id);
            clusterTopRanks.set(cid, ranked);
        });
    }

    // Utility: quick check if a node is in the top K of its cluster by importance
    function isTopKInCluster(nodeId, k = 8) {
        const cid = clusterState.nodeToCluster?.get(nodeId) ||
                    clusterState.clusters?.get(nodeId)?.id || null;
        if (!cid) return false;
        const arr = clusterTopRanks.get(cid) || [];
        if (arr.length === 0) return false;
        const idx = arr.indexOf(nodeId);
        return idx > -1 && idx < k;
    }

    // Map importance → node size (tweak the numbers to taste)
    function sizeFromImportance(imp, base = 4) {
        const clamped = Math.max(0.5, Math.min(imp, 4)); // keep sane
        return Math.round(base + clamped * 1.7);         // ~10 → 30 range
    }

    
    // ENHANCED: Save current node positions before any redraw
    function saveCurrentPositions() {
        if (!sigmaInstance) return;
        const graph = sigmaInstance.getGraph();
        graph.forEachNode((node, attributes) => {
            nodePositions.set(node, {
                x: attributes.x,
                y: attributes.y
            });
        });
    }

    // ENHANCED: Restore saved positions to new nodes
    function restorePositions(graph, dataToDraw) {
        dataToDraw.nodes.forEach(n => {
            if (nodePositions.has(n.id)) {
                const savedPos = nodePositions.get(n.id);
                n.x = savedPos.x;
                n.y = savedPos.y;
            }
        });
    }

    // Convert highlight styles that used vis.js-style objects to a plain color for Sigma
    function safeNodeColor(n, fallback = '#95a5a6') {
        if (!n || !n.color) return fallback;
        if (typeof n.color === 'string') return n.color;
        return n.color.background || n.color.color || fallback;
    }

    // --- Node importance calculation ---
    function calculateNodeImportance(nodeId, edges) {
        const connections = edges.filter(e => 
            (e.source === nodeId || e.target === nodeId || e.from === nodeId || e.to === nodeId)
        );
        const degree = connections.length;
        const weightedDegree = connections.reduce((sum, edge) => sum + (edge.weight || 1), 0);
        
        return {
            degree,
            weightedDegree,
            importance: Math.log(1 + degree) + (weightedDegree / 10)
        };
    }

    // --- Enhanced dynamic font sizing based on zoom and importance ---
    function calculateLabelSize(baseSize, zoomRatio, importance = 1, isZoomedView = false) {
        const zoomFactor = Math.min(2.5, Math.max(0.5, zoomRatio));
        const importanceFactor = Math.min(1.8, Math.max(0.8, importance));
        const zoomBonus = isZoomedView ? 1.4 : 1;
        return Math.round(baseSize * zoomFactor * importanceFactor * zoomBonus);
    }

    // --- Clustering helpers ---
    function findPrimaryTag(tags) {
        const languageTags = ['English', 'Spanish', 'French', 'German', 'Japanese', 'Korean'];
        const semanticTags = ['Food', 'Animals', 'Colors', 'Family', 'Actions', 'Body', 'House', 'Nature', 'Time', 'Objects'];
        for (const lang of languageTags) { if (tags.includes(lang)) return lang; }
        for (const sem of semanticTags) { if (tags.includes(sem)) return sem; }
        return 'default';
    }

    function analyzeGraphStructure(nodes, edges) {
        const clusters = new Map();
        const nodeToCluster = new Map();

        nodes.forEach(node => {
            const tags = node.title?.tags || [];
            const primaryTag = findPrimaryTag(tags);
            if (!clusters.has(primaryTag)) {
                clusters.set(primaryTag, {
                    id: primaryTag,
                    members: [],
                    internalEdges: 0,
                    externalConnections: new Map()
                });
            }
            clusters.get(primaryTag).members.push(node);
            nodeToCluster.set(node.id, primaryTag);
        });

        edges.forEach(edge => {
            const s = nodeToCluster.get(edge.source ?? edge.from);
            const t = nodeToCluster.get(edge.target ?? edge.to);
            if (!s || !t) return;
            if (s === t) {
                clusters.get(s).internalEdges++;
            } else {
                const c1 = clusters.get(s), c2 = clusters.get(t);
                if (c1) c1.externalConnections.set(t, (c1.externalConnections.get(t) || 0) + 1);
                if (c2) c2.externalConnections.set(s, (c2.externalConnections.get(s) || 0) + 1);
            }
        });

        return { clusters, nodeToCluster };
    }

    function calculateClusterPositions(clusters) {
        if (clusterState.positionsLocked && clusterState.clusterPositions.size > 0) {
            return clusterState.clusterPositions;
        }

        const positions = new Map();
        const radii = new Map();
        const ids = Array.from(clusters.keys());

        // 1) Estimate a safe radius per cluster (fits concentric node rings)
        function estimateRadius(memberCount) {
            // 35px base spacing matches your calculateExpandedNodePositions spacing
            const base = Math.max(180, Math.sqrt(memberCount) * 42);
            // add buffer so outer ring doesn't bleed into neighbors
            return base * 1.5;
        }

        ids.forEach((cid) => {
            const m = clusters.get(cid).members.length;
            radii.set(cid, estimateRadius(m));
        });

        // 2) Initial placement on a ring (scaled by cluster size)
        const centerX = 0, centerY = 0;
        const baseRing = 900; // push centers farther out than before
        ids.forEach((cid, i) => {
            const angle = (i / ids.length) * Math.PI * 2;
            const ringR = baseRing + radii.get(cid) * 0.8; // include size in ring radius
            positions.set(cid, { x: centerX + Math.cos(angle) * ringR, y: centerY + Math.sin(angle) * ringR });
        });

        // 3) Iterative repulsion so disks (radii) don’t overlap
        const MARGIN = 220;         // extra gap between clusters
        const ITER = 120;            // iterations
        const STEP = 0.18;          // movement step per iteration

        for (let k = 0; k < ITER; k++) {
            let moved = false;
            for (let i = 0; i < ids.length; i++) {
            for (let j = i + 1; j < ids.length; j++) {
                const a = ids[i], b = ids[j];
                const pa = positions.get(a), pb = positions.get(b);
                const ra = radii.get(a), rb = radii.get(b);

                const dx = pb.x - pa.x, dy = pb.y - pa.y;
                let dist = Math.hypot(dx, dy) || 0.0001;
                const minDist = ra + rb + MARGIN;

                if (dist < minDist) {
                // push apart proportional to overlap
                const overlap = (minDist - dist);
                const ux = dx / dist, uy = dy / dist;
                const push = overlap * STEP;

                pa.x -= ux * push;
                pa.y -= uy * push;
                pb.x += ux * push;
                pb.y += uy * push;

                positions.set(a, pa);
                positions.set(b, pb);
                moved = true;
                }
            }
            }
            if (!moved) break;
        }

        clusterState.clusterPositions = positions;
        clusterState.clusterRadii = radii;    // save radii for node layout bounds
        clusterState.positionsLocked = true;
        return positions;
    }


    function createMetaGraph(clusters) {
        const metaNodes = [];
        const theMetaEdges = [];
        
        // Use stable cluster positions
        clusterState.clusterPositions = calculateClusterPositions(clusters);
        
        clusters.forEach((clusterData, clusterId) => {
            const colors = CLUSTER_COLORS[clusterId] || CLUSTER_COLORS.default;
            const memberCount = clusterData.members.length;
            const position = clusterState.clusterPositions.get(clusterId) || { x: 0, y: 0 };
            
            metaNodes.push({
                id: `meta_${clusterId}`,
                label: `${clusterId} (${memberCount})`,
                x: position.x,
                y: position.y,
                size: Math.max(25, Math.min(80, 20 + memberCount * 2.5)),
                color: colors.main,
                nodeKind: 'meta-node',
                clusterId: clusterId,
                memberCount: memberCount,
                labelSize: Math.max(14, Math.min(20, 12 + memberCount * 0.5))
            });
        });

        const processed = new Set();
        clusters.forEach((clusterData, clusterId) => {
            clusterData.externalConnections.forEach((count, otherId) => {
                const key = [clusterId, otherId].sort().join('::');
                if (processed.has(key)) return;
                processed.add(key);
                theMetaEdges.push({
                    from: `meta_${clusterId}`,
                    to: `meta_${otherId}`,
                    label: '', 
                    size: Math.max(2, Math.min(8, count)),
                    color: '#7f8c8d',
                    opacity: 0.7,
                    edgeKind: 'meta-edge',
                    originalLabel: `${count} connections`
                });
            });
        });

        return { nodes: metaNodes, edges: theMetaEdges };
    }

    function calculateExpandedNodePositions(members, clusterCenter, clusterId) {
        const positions = [];
        const n = members.length;
        if (n === 1) return [{ ...clusterCenter, nodeId: members[0].id, alphabeticalIndex: 0 }];

        // Sort alphabetically (your current behavior)
        const sorted = [...members].sort((a, b) => {
            const A = (a.label || a.id).toLowerCase();
            const B = (b.label || b.id).toLowerCase();
            return A.localeCompare(B);
        });

        // Safe radius budget for this cluster:
        const SAFE_R = (clusterState.clusterRadii?.get(clusterId) ?? Math.max(180, Math.sqrt(n) * 42)) * 1.00;

        // Ring layout sized to fit within SAFE_R
        const R0 = Math.min(SAFE_R * 0.45, Math.max(120, Math.sqrt(n) * 30));
        const layers = Math.max(1, Math.ceil(Math.sqrt(n / 8)));
        let idx = 0;

        for (let layer = 0; layer < layers && idx < n; layer++) {
            // Interpolate radius from inner (R0) to outer (SAFE_R)
            const t = layers === 1 ? 1 : layer / (layers - 1);
            const r = Math.min(SAFE_R, R0 + (SAFE_R - R0) * t);

            // Cap nodes per ring by circumference / desired spacing
            const spacing = 110; // ~label-friendly spacing; increase to spread more
            const maxOnRing = Math.max(8, Math.floor((2 * Math.PI * r) / spacing));
            const remaining = n - idx;
            const count = Math.min(maxOnRing, remaining);

            for (let i = 0; i < count && idx < n; i++) {
            const angle = (i / count) * Math.PI * 2;
            const x = clusterCenter.x + Math.cos(angle) * r;
            const y = clusterCenter.y + Math.sin(angle) * r;

            positions.push({
                x, y,
                nodeId: sorted[idx].id,
                alphabeticalIndex: idx
            });
            idx++;
            }
        }

        return positions;
    }


    function createExpandedGraph(clusters, expandedClusterIds) {
        const nodes = [];
        const edges = [];

        clusters.forEach((clusterData, clusterId) => {
            const colors = CLUSTER_COLORS[clusterId] || CLUSTER_COLORS.default;
            
            if (expandedClusterIds.has(clusterId)) {
                const clusterCenter = clusterState.clusterPositions.get(clusterId) || { x: 0, y: 0 };
                const nodePositions = calculateExpandedNodePositions(clusterData.members, clusterCenter, clusterId);
                
                clusterData.members.forEach((member, index) => {
                    const position = nodePositions.find(pos => pos.nodeId === member.id) || { x: clusterCenter.x, y: clusterCenter.y };
                    const importance = calculateNodeImportance(member.id, rawGraphData.links);
                    
                    nodes.push({
                        id: member.id,
                        label: member.label || member.id,
                        x: position.x,
                        y: position.y,
                        targetX: position.x,
                        targetY: position.y,
                        size: sizeFromImportance(nodeImportance.get(member.id) ?? importance.importance, 9),
                        color: colors.light,
                        nodeKind: 'regular-node',
                        clusterId: clusterId,
                        originalData: member,
                        importance: importance.importance,
                        labelSize: Math.max(8, Math.min(12, 8 + importance.importance * 0.6)),
                        alphabeticalIndex: position.alphabeticalIndex
                    });
                });
            } else {
                const memberCount = clusterData.members.length;
                const position = clusterState.clusterPositions.get(clusterId) || { x: 0, y: 0 };
                
                nodes.push({
                    id: `meta_${clusterId}`,
                    label: `${clusterId} (${memberCount})`,
                    x: position.x,
                    y: position.y,
                    size: Math.max(30, Math.min(100, 25 + memberCount * 3)),
                    color: colors.main,
                    nodeKind: 'meta-node',
                    clusterId: clusterId,
                    memberCount: memberCount,
                    labelSize: Math.max(14, Math.min(24, 12 + memberCount * 0.6))
                });
            }
        });

        if (expandedClusterIds.size === 0) {
            const mg = createMetaGraph(clusters);
            edges.push(...mg.edges);
        } else {
            addMixedModeEdges(edges, clusters, expandedClusterIds);
        }

        return { nodes, edges };
    }

    // --- ENHANCED: Always show edges in expanded mode with higher opacity ---
    function addMixedModeEdges(outEdges, clusters, expandedClusterIds) {
        rawGraphData.links.forEach(edge => {
            const sNode = rawGraphData.nodes.find(n => n.id === edge.source);
            const tNode = rawGraphData.nodes.find(n => n.id === edge.target);
            if (!sNode || !tNode) return;

            const sCluster = findPrimaryTag(sNode.title?.tags || []);
            const tCluster = findPrimaryTag(tNode.title?.tags || []);
            const sExpanded = expandedClusterIds.has(sCluster);
            const tExpanded = expandedClusterIds.has(tCluster);

            const fromId = sExpanded ? edge.source : `meta_${sCluster}`;
            const toId = tExpanded ? edge.target : `meta_${tCluster}`;

            if (fromId !== toId) {
                const edgeTags = edge.details?.tags || [];
                let edgeStyle = EDGE_STYLES.default;
                for (const tag of edgeTags) {
                    if (EDGE_STYLES[tag]) {
                        edgeStyle = EDGE_STYLES[tag];
                        break;
                    }
                }

                const edgeWeight = edge.weight || 1;
                if (edgeWeight < visualState.edgeStrengthThreshold) return;

                // FIXED: Higher base opacity in expanded mode to always show connections
                const baseOpacity = expandedClusterIds.size > 0 ? 0.8 : 0.4;
                const opacity = sCluster === tCluster ? baseOpacity + 0.2 : baseOpacity;

                outEdges.push({
                    source: fromId,
                    target: toId,
                    label: '', // Start empty, show on hover/highlight
                    originalLabel: edge.label || (edgeTags.length > 0 ? edgeTags[0] : ''),
                    size: Math.max(0.8, Math.min(4, edgeStyle.width * (edgeWeight || 1))),
                    color: edgeStyle.color,
                    opacity: opacity,
                    weight: edgeWeight,
                    relationshipType: edgeTags[0] || 'related',
                    type: "line"
                });
            }
        });
    }

    // --- Animation system ---
    function animateNodeExpansion(graph, newNodes) {
        const startTime = Date.now();
        const duration = 1200;
        const initialPositions = new Map();
        
        newNodes.forEach(nodeId => {
            if (graph.hasNode(nodeId)) {
                const clusterId = graph.getNodeAttribute(nodeId, 'clusterId');
                const clusterCenter = clusterState.clusterPositions.get(clusterId) || { x: 0, y: 0 };
                initialPositions.set(nodeId, {
                    x: clusterCenter.x,
                    y: clusterCenter.y,
                    targetX: graph.getNodeAttribute(nodeId, 'targetX') || graph.getNodeAttribute(nodeId, 'x'),
                    targetY: graph.getNodeAttribute(nodeId, 'targetY') || graph.getNodeAttribute(nodeId, 'y')
                });
                
                graph.setNodeAttribute(nodeId, 'x', clusterCenter.x);
                graph.setNodeAttribute(nodeId, 'y', clusterCenter.y);
                clusterState.animatingNodes.add(nodeId);
            }
        });

        function animate() {
            const elapsed = Date.now() - startTime;
            const progress = Math.min(elapsed / duration, 1);
            
            const easedProgress = 1 - Math.pow(1 - progress, 4);
            
            let stillAnimating = false;
            
            initialPositions.forEach((pos, nodeId) => {
                if (graph.hasNode(nodeId)) {
                    const currentX = pos.x + (pos.targetX - pos.x) * easedProgress;
                    const currentY = pos.y + (pos.targetY - pos.y) * easedProgress;
                    
                    const floatOffset = Math.sin(elapsed * 0.003 + nodeId.length) * 1 * (1 - easedProgress);
                    
                    graph.setNodeAttribute(nodeId, 'x', currentX + floatOffset);
                    graph.setNodeAttribute(nodeId, 'y', currentY + floatOffset * 0.3);
                    
                    if (progress < 1) {
                        stillAnimating = true;
                    } else {
                        clusterState.animatingNodes.delete(nodeId);
                    }
                }
            });
            
            sigmaInstance.refresh();
            
            if (stillAnimating && progress < 1) {
                animationId = requestAnimationFrame(animate);
            } else {
                initialPositions.forEach((pos, nodeId) => {
                    if (graph.hasNode(nodeId)) {
                        graph.setNodeAttribute(nodeId, 'x', pos.targetX);
                        graph.setNodeAttribute(nodeId, 'y', pos.targetY);
                        graph.setNodeAttribute(nodeId, 'targetX', pos.targetX);
                        graph.setNodeAttribute(nodeId, 'targetY', pos.targetY);
                        clusterState.animatingNodes.delete(nodeId);
                    }
                });
                sigmaInstance.refresh();
                animationId = null;
                // FREEZE layout after expansion to prevent "explosions"
                layoutFrozen = true;
            }
        }
        
        if (animationId) {
            cancelAnimationFrame(animationId);
        }
        animate();
    }

    async function toggleCluster(clusterId) {
        if (!clusterState.clusters) return;
        
        const wasExpanded = clusterState.expandedClusters.has(clusterId);
        const clusterData = clusterState.clusters.get(clusterId);
        
        if (wasExpanded) {
            clusterState.expandedClusters.delete(clusterId);
            // layoutFrozen = false;
        } else {
            clusterState.expandedClusters.add(clusterId);
        }
        
        const graphData = createExpandedGraph(clusterState.clusters, clusterState.expandedClusters);
        const highlightedData = applyHighlights(graphData);
        
        const newNodes = wasExpanded ? [] : clusterData.members.map(m => m.id);
        
        drawGraph(highlightedData);
        
        if (!wasExpanded && newNodes.length > 0) {
            setTimeout(() => animateNodeExpansion(sigmaInstance.getGraph(), newNodes), 50);
        }
        
        updateClusterList();
    }


    async function redrawWithCurrentState() {
        if (!clusterState.clusters) return;
        
        // FIXED: Save positions before redraw
        saveCurrentPositions();
        
        clusterState.isOverviewMode = clusterState.expandedClusters.size === 0;
        let graphData;
        if (clusterState.isOverviewMode) {
            graphData = createMetaGraph(clusterState.clusters);
            layoutFrozen = false; // Allow layout in overview mode
        } else {
            graphData = createExpandedGraph(clusterState.clusters, clusterState.expandedClusters);
            layoutFrozen = true; // Freeze layout in expanded mode
        }
        
        // FIXED: Restore positions before applying highlights
        restorePositions(null, graphData);
        const highlightedData = applyHighlights(graphData);
        drawGraph(highlightedData);
    }

    // --- Helper functions to remove existing controls ---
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

    // --- Zoom Controls ---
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

        const zin  = document.getElementById('zoom-in-btn');
        const zout = document.getElementById('zoom-out-btn');
        const zrst = document.getElementById('zoom-reset-btn');

        // --- Hold-to-zoom state ---
        let zoomRAF = null;
        const clamp = (val, lo, hi) => Math.max(lo, Math.min(hi, val));

        function getCamBounds() {
            const min = sigmaInstance?.getSetting?.('minCameraRatio') ?? 0.05;
            const max = sigmaInstance?.getSetting?.('maxCameraRatio') ?? 15;
            return { min, max };
        }

        function startHoldZoom(direction) {
            if (!sigmaInstance || zoomRAF) return;
            const camera = sigmaInstance.getCamera();
            const { min, max } = getCamBounds();

            // Tweak speed: closer to 1 = slower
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

        // --- Fit graph (center + compute ratio) ---
        function fitToGraph(animate = true, padding = 0.8) {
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

            stopHoldZoom(); // ensure hold-zoom loop isn't fighting reset

            if (!animate) {
            camera.setState({ x: cx, y: cy, ratio: targetRatio, angle: 0 });
            return;
            }

            // Simple eased animation to target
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

        // --- Wire press-and-hold (mouse + touch) ---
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

        // --- Single-click nudge (optional) ---
        zin.addEventListener('click', () => {
            if (!sigmaInstance) return;
            sigmaInstance.getCamera().animatedZoom({ duration: 220, factor: 2.0 });
        });
        zout.addEventListener('click', () => {
            if (!sigmaInstance) return;
            sigmaInstance.getCamera().animatedUnzoom({ duration: 220, factor: 2.0 });
        });

        // --- Reset → FIT-TO-GRAPH instead of (0,0,1) ---
        zrst.addEventListener('click', () => fitToGraph(true));
    }



    // --- Cluster Control UI ---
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
            if (clusterState.clusters) {
                clusterState.clusters.forEach((_, clusterId) => clusterState.expandedClusters.add(clusterId));
                await redrawWithCurrentState();
                updateClusterList();
            }
        });

        document.getElementById('collapse-all-btn').addEventListener('click', async () => {
            clusterState.expandedClusters.clear();
            layoutFrozen = false; // Allow layout when fully collapsed
            await redrawWithCurrentState();
            updateClusterList();
        });
    }

    function updateClusterList() {
        const clusterListDiv = document.getElementById('cluster-list');
        if (!clusterListDiv || !clusterState.clusters) return;
        clusterListDiv.innerHTML = '';
        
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
            
            row.querySelector('.cluster-toggle-btn').addEventListener('click', () => toggleCluster(clusterId));
            clusterListDiv.appendChild(row);
        });
    }

    // --- ENHANCED: Conditional force layout (disabled when expanded/frozen) ---
    function applyOptimizedForceLayout(graph) {
        // FIXED: Skip force layout when layout is frozen (expanded mode)
        if (layoutFrozen) return;
        
        const nodes = graph.nodes().filter(n => 
            graph.getNodeAttribute(n, 'nodeKind') === 'regular-node'
        );
        if (nodes.length === 0) return;

        const damping = 0.15;
        const iterations = 60;
        const clusterSeparation = 420;

        for (let iter = 0; iter < iterations; iter++) {
            const forces = new Map();
            nodes.forEach(n => forces.set(n, { x: 0, y: 0 }));

            // Enhanced edge attraction with cluster awareness
            graph.forEachEdge((edge, attr, source, target) => {
                if (!nodes.includes(source) || !nodes.includes(target)) return;
                
                const cluster1 = graph.getNodeAttribute(source, 'clusterId');
                const cluster2 = graph.getNodeAttribute(target, 'clusterId');
                
                const x1 = graph.getNodeAttribute(source, 'x');
                const y1 = graph.getNodeAttribute(source, 'y');
                const x2 = graph.getNodeAttribute(target, 'x');
                const y2 = graph.getNodeAttribute(target, 'y');
                const dx = x2 - x1;
                const dy = y2 - y1;
                const dist = Math.sqrt(dx * dx + dy * dy) || 0.01;
                
                const targetLength = cluster1 === cluster2 ? 90 : 170;
                const springStrength = cluster1 === cluster2 ? 0.14 : 0.09;
                const springForce = springStrength * (dist - targetLength);
                const fx = (dx / dist) * springForce;
                const fy = (dy / dist) * springForce;
                
                forces.get(source).x += fx;
                forces.get(source).y += fy;
                forces.get(target).x -= fx;
                forces.get(target).y -= fy;
            });

            // Enhanced node repulsion with cluster consideration
            for (let i = 0; i < nodes.length; i++) {
                for (let j = i + 1; j < nodes.length; j++) {
                    const n1 = nodes[i];
                    const n2 = nodes[j];
                    
                    const cluster1 = graph.getNodeAttribute(n1, 'clusterId');
                    const cluster2 = graph.getNodeAttribute(n2, 'clusterId');
                    
                    const x1 = graph.getNodeAttribute(n1, 'x');
                    const y1 = graph.getNodeAttribute(n1, 'y');
                    const x2 = graph.getNodeAttribute(n2, 'x');
                    const y2 = graph.getNodeAttribute(n2, 'y');
                    const dx = x1 - x2;
                    const dy = y1 - y2;
                    const dist = Math.sqrt(dx * dx + dy * dy) || 0.01;
                    
                    const repulsionStrength = cluster1 === cluster2 ? 340 : clusterSeparation;
                    const repulsion = repulsionStrength / (dist * dist);
                    const fx = (dx / dist) * repulsion;
                    const fy = (dy / dist) * repulsion;
                    
                    forces.get(n1).x += fx;
                    forces.get(n1).y += fy;
                    forces.get(n2).x -= fx;
                    forces.get(n2).y -= fy;
                }
            }

            // Cluster center attraction to maintain structure
            nodes.forEach(n => {
                const clusterId = graph.getNodeAttribute(n, 'clusterId');
                const clusterCenter = clusterState.clusterPositions.get(clusterId);
                if (clusterCenter) {
                    const x = graph.getNodeAttribute(n, 'x');
                    const y = graph.getNodeAttribute(n, 'y');
                    const dx = clusterCenter.x - x;
                    const dy = clusterCenter.y - y;
                    const dist = Math.sqrt(dx * dx + dy * dy) || 0.01;
                    
                    if (dist > 300) {
                        const pullStrength = 0.02;
                        forces.get(n).x += dx * pullStrength;
                        forces.get(n).y += dy * pullStrength;
                    }
                }
            });

            // Apply forces with adaptive damping
            const adaptiveDamping = damping * (1 - iter / iterations * 0.5);
            nodes.forEach(n => {
                const f = forces.get(n);
                graph.updateNodeAttribute(n, 'x', x => x + f.x * adaptiveDamping);
                graph.updateNodeAttribute(n, 'y', y => y + f.y * adaptiveDamping);
            });
        }
        sigmaInstance.refresh();
    }

    

// --- ENHANCED: Stable graph drawing with position persistence & edge dedup ---
    function drawGraph(dataToDraw, isZoomedView = false) {
        // Preserve positions across redraws
        saveCurrentPositions();

        if (sigmaInstance) {
            saveCameraStateBeforeRedraw();
            stopIdleCamera();
            sigmaInstance.kill();
            sigmaInstance = null;
        }

        const graph = new graphology.Graph();

        // Restore saved XYs to avoid "explosions"
        restorePositions(null, dataToDraw);
        // Build degree map from the currently drawn edges (overview or zoomed)
        const deg = new Map();
        (rawGraphData.links || []).forEach(e => {
            const s = e.source ?? e.from;
            const t = e.target ?? e.to;
            if (!s || !t) return;
            deg.set(s, (deg.get(s) || 0) + 1);
            deg.set(t, (deg.get(t) || 0) + 1);
        });
        const maxDegree = Math.max(1, ...deg.values());

        // Get click_count for nodes from rawGraphData (server stores it)
        const clicksById = new Map();
        if (rawGraphData && Array.isArray(rawGraphData.nodes)) {
            rawGraphData.nodes.forEach(n => {
                clicksById.set(String(n.id), Number.isFinite(n.click_count) ? n.click_count : 0);
            });
        }
        const maxClicks = Math.max(1, ...Array.from(clicksById.values()));

        function computeSizeForNode(nodeId, fallback) {
            // Keep meta-nodes using their existing size if provided
            const baseMin = MIN_NODE_SIZE;
            const baseMax = MAX_NODE_SIZE;

            if (visualState.wordSizeMode === 'clicks') {
                const c = clicksById.get(String(nodeId)) || 0;
                const ratio = maxClicks ? (c / maxClicks) : 0;
                return Math.max(baseMin, Math.min(baseMin + ratio * (baseMax - baseMin), baseMax));
            } else {
                const d = deg.get(String(nodeId)) || 0;
                const ratio = maxDegree ? (d / maxDegree) : 0;
                return Math.max(baseMin, Math.min(baseMin + ratio * (baseMax - baseMin), baseMax));
            }
        }

        // ----- Add nodes (unchanged logic) -----
        dataToDraw.nodes.forEach(n => {
            const clusterInfo = getNodeClusterInfo(n);
            const color = safeNodeColor(n, clusterInfo.color);
            let size;
            if (n.nodeKind === 'meta-node') {
                size = (typeof n.size === 'number' ? n.size : clusterInfo.size);
            } else {
                size = computeSizeForNode(n.id, clusterInfo.size);
                if (isZoomedView && n.nodeKind === 'regular-node') size *= 1.3;
            }

            graph.addNode(n.id, {
            label: n.label || n.id,
            x: (typeof n.x === 'number') ? n.x : Math.random() * 100,
            y: (typeof n.y === 'number') ? n.y : Math.random() * 100,
            targetX: n.targetX || n.x,
            targetY: n.targetY || n.y,
            size,
            baseSize: size,
            color,
            originalColor: color,
            originalSize: size,
            labelColor: n.nodeKind === 'meta-node' ? '#2c3e50' : '#34495e',
            labelSize: n.labelSize || (n.nodeKind === 'meta-node' ? 16 : 12),
            labelWeight: n.nodeKind === 'meta-node' ? 'bold' : '600',
            nodeKind: n.nodeKind || 'regular-node',
            clusterId: n.clusterId,
            memberCount: n.memberCount,
            importance: n.importance || 1,
            title: n.title || undefined,
            alphabeticalIndex: n.alphabeticalIndex || 0
            });
        });

        // ----- Add edges with DEDUPLICATION -----
        // Many raw edges may collapse to the same (meta_) source/target pair.
        const seenPairs = new Set();

        dataToDraw.edges.forEach(e => {
            const source = e.from ?? e.source;
            const target = e.to ?? e.target;
            if (!source || !target || !graph.hasNode(source) || !graph.hasNode(target)) return;

            // Treat as undirected for dedupe; if your graph is truly directed, remove .sort()
            const pairKey = [source, target].sort().join('::');
            if (seenPairs.has(pairKey)) return;
            seenPairs.add(pairKey);

            try {
            let edgeColor = (typeof e.color === 'string') ? e.color : (e.color?.color || '#95a5a6');
            let size = (typeof e.size === 'number') ? e.size : (typeof e.width === 'number' ? e.width : 1.5);

            if (isZoomedView) size = size * 1.2;

            // Higher base opacity when clusters are expanded
            const opacity = e.opacity || (clusterState.expandedClusters.size > 0 ? 0.8 : 0.6);
            if (edgeColor.startsWith('#')) {
                const r = parseInt(edgeColor.slice(1, 3), 16);
                const g = parseInt(edgeColor.slice(3, 5), 16);
                const b = parseInt(edgeColor.slice(5, 7), 16);
                edgeColor = `rgba(${r}, ${g}, ${b}, ${opacity})`;
            }

            const key = `${source}-${target}-${Math.random().toString(36).slice(2, 7)}`;
            graph.addEdgeWithKey(key, source, target, {
                label: '', // keep empty; we toggle labels on hover/highlight
                originalLabel: e.originalLabel || e.label || '',
                size,
                color: edgeColor,
                originalColor: edgeColor,
                originalSize: size,
                edgeKind: e.edgeKind || 'regular-edge',
                labelColor: '#34495e',
                labelSize: 9,
                labelWeight: 'normal',
                relationshipType: e.relationshipType || 'related',
                weight: e.weight || 1
            });
            } catch (err) {
            console.warn('Error adding edge:', err, e);
            }
        });

        // ----- Sigma config (kept consistent with your file) -----
        const isExpandedMode = clusterState.expandedClusters.size > 0;
        sigmaInstance = new Sigma(graph, container, {
            renderLabels: true,
            renderEdgeLabels: isZoomedView || isExpandedMode,  // show labels in expanded mode
            defaultNodeType: "circle",
            defaultEdgeType: "line",
            labelDensity: isZoomedView ? 0.05 : (isExpandedMode ? 0.1 : 0.3),
            labelGridCellSize: 60,
            labelRenderedSizeThreshold: isZoomedView ? 0 : (isExpandedMode ? 0 : 8),
            labelFont: "Inter, Arial, sans-serif",
            labelSize: 9,
            labelWeight: "600",
            labelColor: { color: "#2c3e50" },
            edgeLabelSize: 10,
            edgeLabelColor: { color: "#7f8c8d" },
            edgeLabelWeight: "500",
            zIndex: true,
            enableEdgeClickEvents: true,
            enableEdgeWheelEvents: true,
            minCameraRatio: 0.05,
            maxCameraRatio: 15,
            hideEdgesOnMove: false,
            hideLabelsOnMove: false,
            renderLabelsWhileDragging: true,
            allowInvalidContainer: true
        });
        sigmaInstance.setSetting('nodeReducer', (node, attrs) => {
        // Always render the computed size (baseSize), never a tiny placeholder
            return { ...attrs, size: (attrs.baseSize ?? attrs.size) };
        });
        restoreCameraStateAfterRedraw();
        setupEnhancedHoverEffects(graph, isZoomedView);
        setupSigmaEventListeners(graph);

        // Only run force layout when not frozen & not in zoomed view
        if (!layoutFrozen && !clusterState.isOverviewMode && !isZoomedView) {
            applyOptimizedForceLayout(graph);
        }

        setupCameraListeners(isZoomedView);


    }


    // --- ENHANCED: Better hover effects with stable edge label showing ---
    function setupEnhancedHoverEffects(graph, isZoomedView = false) {
        const isExpandedMode = clusterState.expandedClusters.size > 0;
        
        sigmaInstance.on("enterNode", ({ node }) => {
            hoveredNode = node;
            
            // Enhanced node highlighting
            graph.updateNodeAttribute(node, "color", () => "#f39c12");
            graph.updateNodeAttribute(node, "size", s => (typeof s === 'number' ? s * 1.3 : 18));
            
            const nodeCluster = graph.getNodeAttribute(node, 'clusterId');
            const neighbors = new Set();
            
            // Collect neighbors and highlight connected edges + show their labels
            graph.edges(node).forEach(edge => {
                const [source, target] = graph.extremities(edge);
                const neighbor = source === node ? target : source;
                neighbors.add(neighbor);
                
                // FIXED: Always show edge labels when hovering in expanded mode
                const originalLabel = graph.getEdgeAttribute(edge, 'originalLabel');
                if (originalLabel || isExpandedMode) {
                    graph.updateEdgeAttribute(edge, "label", () => originalLabel || '');
                }
                graph.updateEdgeAttribute(edge, "color", () => "#e74c3c");
                graph.updateEdgeAttribute(edge, "size", s => (typeof s === 'number' ? s * 1.8 : 4));
            });
            
            // FIXED: Less aggressive dimming to avoid "explosions"
            if (!isExpandedMode) {
                // Only dim in overview mode
                graph.forEachNode((n, attributes) => {
                    if (n !== node && !neighbors.has(n)) {
                        graph.updateNodeAttribute(n, "color", () => "#ecf0f1");
                        graph.updateNodeAttribute(n, "size", s => (typeof s === 'number' ? s * 0.8 : 12));
                    } else if (neighbors.has(n)) {
                        const neighborCluster = graph.getNodeAttribute(n, 'clusterId');
                        const sameCluster = nodeCluster === neighborCluster;
                        graph.updateNodeAttribute(n, "color", () => sameCluster ? "#2ecc71" : "#3498db");
                    }
                });
                
                graph.forEachEdge((edge, attributes) => {
                    const [source, target] = graph.extremities(edge);
                    if (source !== node && target !== node) {
                        graph.updateEdgeAttribute(edge, "color", () => "rgba(189, 195, 199, 0.2)");
                        graph.updateEdgeAttribute(edge, "size", s => (typeof s === 'number' ? s * 0.5 : 1));
                        graph.updateEdgeAttribute(edge, "label", () => '');
                    }
                });
            }
            
            sigmaInstance.refresh();
        });

        sigmaInstance.on("leaveNode", ({ node }) => {
            if (hoveredNode !== node) return;
            hoveredNode = null;
            
            // FIXED: Don't change edge label rendering setting - keep it stable
            
            // Reset all visual states to original
            graph.forEachNode((n, attributes) => {
                const originalColor = graph.getNodeAttribute(n, "originalColor");
                const originalSize = graph.getNodeAttribute(n, "originalSize");
                graph.updateNodeAttribute(n, "color", () => originalColor || "#95a5a6");
                graph.updateNodeAttribute(n, "size", () => (typeof originalSize === 'number' ? originalSize : 15));
            });
            
            graph.forEachEdge((edge, attributes) => {
                const eColor = graph.getEdgeAttribute(edge, "originalColor");
                const eSize = graph.getEdgeAttribute(edge, "originalSize");
                graph.updateEdgeAttribute(edge, "color", () => eColor || "#95a5a6");
                graph.updateEdgeAttribute(edge, "size", () => (typeof eSize === 'number' ? eSize : 2));
                
                // FIXED: In expanded mode, keep showing edge labels; in overview mode, clear them
                if (!isExpandedMode) {
                    graph.updateEdgeAttribute(edge, "label", () => '');
                }
            });
            
            sigmaInstance.refresh();
        });

        sigmaInstance.on("enterEdge", ({ edge }) => {
            hoveredEdge = edge;
            
            // Always show edge label on hover
            const originalLabel = graph.getEdgeAttribute(edge, 'originalLabel');
            graph.updateEdgeAttribute(edge, "label", () => originalLabel || '');
            graph.updateEdgeAttribute(edge, "color", () => "#e74c3c");
            graph.updateEdgeAttribute(edge, "size", s => (typeof s === 'number' ? s * 2.5 : 5));
            
            // Highlight connected nodes
            const [source, target] = graph.extremities(edge);
            graph.updateNodeAttribute(source, "color", () => "#f39c12");
            graph.updateNodeAttribute(target, "color", () => "#f39c12");
            
            sigmaInstance.refresh();
        });

        sigmaInstance.on("leaveEdge", ({ edge }) => {
            if (hoveredEdge !== edge) return;
            hoveredEdge = null;
            
            const originalColor = graph.getEdgeAttribute(edge, "originalColor");
            const originalSize = graph.getEdgeAttribute(edge, "originalSize");
            graph.updateEdgeAttribute(edge, "color", () => originalColor || "#95a5a6");
            graph.updateEdgeAttribute(edge, "size", () => (typeof originalSize === 'number' ? originalSize : 2));
            
            // FIXED: Only clear label if not in expanded mode
            if (!isExpandedMode) {
                graph.updateEdgeAttribute(edge, "label", () => '');
            }
            
            // Reset connected nodes
            const [source, target] = graph.extremities(edge);
            const sourceOriginal = graph.getNodeAttribute(source, "originalColor");
            const targetOriginal = graph.getNodeAttribute(target, "originalColor");
            graph.updateNodeAttribute(source, "color", () => sourceOriginal || "#95a5a6");
            graph.updateNodeAttribute(target, "color", () => targetOriginal || "#95a5a6");
            
            sigmaInstance.refresh();
        });
    }

    // --- Enhanced camera listeners for dynamic label scaling ---
    function setupCameraListeners(isZoomedView = false) {
        sigmaInstance.getCamera().on('updated', () => {
            const zoomRatio = sigmaInstance.getCamera().ratio;
            const graph = sigmaInstance.getGraph();
            const isExpandedMode = clusterState.expandedClusters.size > 0;

            // How many labels to show per cluster based on zoom:
            // - Far out (ratio ~ large): show very few
            // - Zoom in (ratio smaller): show more
            // Tweak breakpoints to your dataset
            let kPerCluster;
            if (zoomRatio >= 8)      kPerCluster = 2;
            else if (zoomRatio >= 5) kPerCluster = 4;
            else if (zoomRatio >= 3) kPerCluster = 8;
            else if (zoomRatio >= 1.5) kPerCluster = 14;
            else kPerCluster = 9999; // basically all when fairly zoomed in

            graph.forEachNode((node, a) => {
            const imp = a.importance ?? nodeImportance.get(node) ?? 0.5;
            const baseSize = a.nodeKind === 'meta-node' ? 14 : 8;
            const newLabelSize = calculateLabelSize(baseSize, 1 / zoomRatio, imp, isZoomedView);

            // Decide label visibility:
            let showLabel = false;
            if (a.nodeKind === 'meta-node') {
                showLabel = true; // always show cluster labels
            } else if (isExpandedMode) {
                // In expanded mode, still limit to top-K per cluster at wide zoom
                showLabel = isTopKInCluster(node, kPerCluster);
            } else {
                // In zoomed-in focus view or very close camera, allow most labels
                showLabel = isTopKInCluster(node, kPerCluster);
            }

            graph.setNodeAttribute(node, 'labelSize', showLabel ? newLabelSize : 0);

            // Optional: tie *node draw size* slightly to zoom so important nodes pop out
            });
        });
    }


    function startIdleCamera() {
        if (!sigmaInstance) return;
        if (idleCamRAF) cancelAnimationFrame(idleCamRAF);

        const camera = sigmaInstance.getCamera();

        const tick = () => {
            // If not easing and user has been idle long enough, rotate
            if (!easingRAF && Date.now() - lastUserTs >= IDLE_DELAY_MS) {
            const dt = 1 / 60;
            camAngle += CAM_RAD_PER_SEC * dt;     // continue from current phase
            camera.setState({ angle: camAngle });
            }
            idleCamRAF = requestAnimationFrame(tick);
        };

        idleCamRAF = requestAnimationFrame(tick);
    }

    function stopIdleCamera() {
        if (idleCamRAF) cancelAnimationFrame(idleCamRAF);
        idleCamRAF = null;
    }

    function wireIdleCamera() {
        if (!sigmaInstance) return;

        // Attach once per Sigma instance
        if (!sigmaInstance.__idleListenersAttached) {
            const bumpIdle = () => {
            lastUserTs = Date.now();
            // Sync rotation phase to the camera’s current angle
            const st = sigmaInstance.getCamera().getState();
            if (typeof st.angle === 'number') camAngle = st.angle;
            };

            [
            'downNode','downEdge','clickNode','clickStage','wheel','move','mousemove',
            'mouseup','mousedown','touchstart','touchmove','touchend','enterNode','enterEdge'
            ].forEach(ev => sigmaInstance.on(ev, bumpIdle));

            sigmaInstance.__idleListenersAttached = true;
        }

        // (Re)start the RAF loop bound to the *current* instance
        startIdleCamera();
    }
    function smoothCameraTo(target, duration = 450) {
        if (!sigmaInstance) return;
        if (easingRAF) cancelAnimationFrame(easingRAF);

        const cam = sigmaInstance.getCamera();
        const start = cam.getState();
        const t0 = performance.now();

        // simple easeInOutQuad
        const ease = t => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);

        // Use only provided keys from target; keep others as current
        const from = {
            x: ('x' in target) ? start.x : undefined,
            y: ('y' in target) ? start.y : undefined,
            ratio: ('ratio' in target) ? start.ratio : undefined,
            angle: ('angle' in target) ? start.angle : undefined
        };

        const step = (ts) => {
            const p = Math.min(1, (ts - t0) / duration);
            const e = ease(p);

            cam.setState({
            x: from.x === undefined ? start.x : from.x + (target.x - from.x) * e,
            y: from.y === undefined ? start.y : from.y + (target.y - from.y) * e,
            ratio: from.ratio === undefined ? start.ratio : from.ratio + (target.ratio - from.ratio) * e,
            angle: from.angle === undefined ? start.angle : from.angle + (target.angle - from.angle) * e
            });

            if (p < 1) {
            easingRAF = requestAnimationFrame(step);
            } else {
            easingRAF = null;
            // lock camAngle to the final eased angle so idle continues seamlessly
            const st = cam.getState();
            if (typeof st.angle === 'number') camAngle = st.angle;
            }
        };

        easingRAF = requestAnimationFrame(step);
    }
    function saveCameraStateBeforeRedraw() {
        if (!sigmaInstance) return;
        // capture exact pose + phase, stop old RAF
        const st = sigmaInstance.getCamera().getState();
        lastCamState = { ...st };
        if (typeof st.angle === 'number') camAngle = st.angle;
        stopIdleCamera();
    }
    function restoreCameraStateAfterRedraw() {
        if (!sigmaInstance) return;

        // restore previous pose (no jump), keep camAngle continuity
        if (lastCamState) {
            sigmaInstance.getCamera().setState(lastCamState);
            if (typeof lastCamState.angle === 'number') camAngle = lastCamState.angle;

            // Optional: if bounds/zoom changed a lot, gently re-settle
            // smoothCameraTo({ x: lastCamState.x, y: lastCamState.y, ratio: lastCamState.ratio }, 350);
        }

        wireIdleCamera(); // attach listeners + (re)start idle loop
    }




    // --- Sigma Event Listeners ---
    function setupSigmaEventListeners(graph) {
        sigmaInstance.on('clickNode', async ({ node }) => {
            const nodeType = graph.getNodeAttribute(node, 'nodeKind');
            if (nodeType === 'meta-node') {
                const cid = graph.getNodeAttribute(node, 'clusterId');
                await toggleCluster(cid);
                return;
            }

            fetch(`/api/graph/node/${node}/increment_click`, { method: 'POST' });
            if (rawGraphData && Array.isArray(rawGraphData.nodes)) {
                const r = rawGraphData.nodes.find(n => String(n.id) === String(node));
                if (r) r.click_count = (r.click_count || 0) + 1;
                const clicksDiv = document.getElementById('node-clicks');
                if (clicksDiv && r) {
                    clicksDiv.textContent = String(r.click_count);
                }
                console.log(`[clicks] ${node} → ${r?.click_count ?? 'n/a'}`);
            }
            
            const node1Input = document.getElementById('edge-node1-input');
            const node2Input = document.getElementById('edge-node2-input');
            if (node1Input.value === '') { 
                node1Input.value = node; 
                node1Input.style.backgroundColor = '#d5f4e6'; 
                setTimeout(() => node1Input.style.backgroundColor = '', 1500); 
            } else if (node2Input.value === '') { 
                node2Input.value = node; 
                node2Input.style.backgroundColor = '#d5f4e6'; 
                setTimeout(() => node2Input.style.backgroundColor = '', 1500); 
            }
            
            await drawZoomedInGraph(node);
        });

        sigmaInstance.on('clickEdge', async ({ edge }) => {
            const [u, v] = graph.extremities(edge);
            const response = await fetch(`/api/graph/edge?node1=${u}&node2=${v}`);
            const data = await response.json();
            if (response.ok) {
                currentEditingEdge = { from: u, to: v };
                edgeEditorTitle.innerText = `Edit Edge: ${u} → ${v}`;
                edgeEditorLabelInput.value = data.label || '';
                edgeEditorTagsInput.value = (data.details.tags || []).join(', ');
                edgeEditorDescriptionInput.value = data.details.description || '';
                edgeEditorModal.style.display = 'flex';
            } else { 
                alert(`Error: ${data.error}`); 
            }
        });

        sigmaInstance.on('clickStage', () => {
            if (visualState.focusedNodeId) {
                visualState.focusedNodeId = null;
                refreshCurrentView();
            }
        });
    }

    // --- ENHANCED: Highlighting with minimal global changes ---
    function applyHighlights(visDataToHighlight) {
        const highlightedNodeTags = Array.from(nodeTagHighlighterList.querySelectorAll('input:checked')).map(cb => cb.value);
        const highlightedEdgeTags = Array.from(edgeTagHighlighterList.querySelectorAll('input:checked')).map(cb => cb.value);
        
        if (highlightedNodeTags.length === 0 && highlightedEdgeTags.length === 0) {
            return applyVisualFilters(visDataToHighlight);
        }

        const dataWithHighlights = JSON.parse(JSON.stringify(visDataToHighlight));
        const highlightedNodeIds = new Set();

        // FIXED: More conservative highlighting - only change target nodes/edges
        if (highlightedNodeTags.length > 0) {
            dataWithHighlights.nodes.forEach(node => {
                const rawNode = rawGraphData.nodes.find(n => n.id === node.id);
                const nodeTags = rawNode?.title?.tags || [];
                if (nodeTags.some(tag => highlightedNodeTags.includes(tag))) {
                    node.color = '#ff6b6b';
                    node.size = (node.size || 15) * 1.2;
                    highlightedNodeIds.add(node.id);
                }
            });
        }

        // FIXED: Show edge labels for highlighted edges, keep higher opacity in expanded mode
        const isExpandedMode = clusterState.expandedClusters.size > 0;
        dataWithHighlights.edges.forEach(edge => {
            const isConnectedToHighlightedNode = highlightedNodeIds.has(edge.from) || highlightedNodeIds.has(edge.to);
            const rawEdge = rawGraphData.links.find(e => e.source === edge.from && e.target === edge.to);
            const edgeTags = rawEdge?.details?.tags || [];
            const hasHighlightTag = highlightedEdgeTags.length > 0 && edgeTags.some(tag => highlightedEdgeTags.includes(tag));
            
            if (hasHighlightTag) {
                edge.color = '#e67e22';
                edge.size = (edge.size || 2) * 1.5;
                edge.opacity = 0.9;
                edge.label = edge.originalLabel || '';
            } else if (isConnectedToHighlightedNode) {
                edge.color = '#3498db';
                edge.opacity = isExpandedMode ? 0.8 : 0.7;
                edge.label = edge.originalLabel || '';
            } else if (isExpandedMode) {
                // FIXED: Keep good visibility in expanded mode even for non-highlighted edges
                edge.opacity = Math.max(edge.opacity || 0.6, 0.6);
            }
        });

        return applyVisualFilters(dataWithHighlights);
    }

    // --- Apply visual filters ---
    function applyVisualFilters(visDataToFilter) {
        const filteredData = JSON.parse(JSON.stringify(visDataToFilter));
        
        if (visualState.edgeStrengthThreshold > 0) {
            filteredData.edges = filteredData.edges.filter(edge => {
                const weight = edge.weight || 1;
                return weight >= visualState.edgeStrengthThreshold;
            });
        }
        
        return filteredData;
    }

    // --- Clustering helper for color/size fallbacks ---
    function getNodeClusterInfo(node) {
        const tags = node.title?.tags || [];
        const clusters = {
            'English': { color: '#3498db', size: 20, family: 'Germanic' },
            'Spanish': { color: '#e74c3c', size: 20, family: 'Romance' },
            'French': { color: '#f39c12', size: 20, family: 'Romance' },
            'German': { color: '#2ecc71', size: 20, family: 'Germanic' },
            'Japanese': { color: '#9b59b6', size: 20, family: 'East Asian' },
            'Korean': { color: '#e91e63', size: 20, family: 'East Asian' },
            'Food': { color: '#ff6b6b', size: 18, category: 'semantic' },
            'Animals': { color: '#4ecdc4', size: 18, category: 'semantic' },
            'Colors': { color: '#45b7d1', size: 18, category: 'semantic' },
            'Family': { color: '#96ceb4', size: 18, category: 'semantic' },
            'Actions': { color: '#ffeaa7', size: 18, category: 'semantic' },
            'Body': { color: '#fab1a0', size: 18, category: 'semantic' },
            'House': { color: '#fd79a8', size: 18, category: 'semantic' },
            'Nature': { color: '#00b894', size: 18, category: 'semantic' },
            'Time': { color: '#6c5ce7', size: 18, category: 'semantic' },
            'Objects': { color: '#a29bfe', size: 18, category: 'semantic' },
            'default': { color: '#95a5a6', size: 15, type: 'default' }
        };
        for (const tag of tags) if (clusters[tag]) return clusters[tag];
        return clusters.default;
    }

    // --- Data refresh helpers ---
    async function postActionRefresh(saveSnapshot = false) {
        if (saveSnapshot) await fetch('/api/graph/save_snapshot', { method: 'POST' });

        const response = await fetch('/api/graph/full');
        const data = await response.json();
        rawGraphData = data.raw_data;
        visData = data.vis_data;
        precalcImportance();
        if (clusterState.clusters) precalcClusterTopRanks();

        await fetchAndDisplayTags('nodes', nodeTagHighlighterList);
        await fetchAndDisplayTags('edges', edgeTagHighlighterList);
        await loadNodeList();
        await fetchAndDisplaySnapshots();

        await refreshCurrentView();
    }

    async function refreshCurrentView() {
        if (clusterState.clusters) {
            await redrawWithCurrentState();
            return;
        }
        if (currentFocusNode) { 
            await drawZoomedInGraph(currentFocusNode); 
        } else { 
            const highlightedVisData = applyHighlights(visData); 
            drawGraph(highlightedVisData); 
        }
    }

    // --- Enhanced fullAppReload: clean up controls and reset state ---
    async function fullAppReload() {
        // FIXED: Reset all state to prevent carrying over old positions/settings
        nodePositions.clear();
        layoutFrozen = false;
        clusterState.positionsLocked = false;
        clusterState.expandedClusters.clear();
        
        removeExistingClusterControls();
        removeExistingZoomControls();

        await drawOverviewGraph();
        await loadNodeList();
        await fetchAndDisplayTags('nodes', nodeTagHighlighterList);
        await fetchAndDisplayTags('edges', edgeTagHighlighterList);
        await fetchAndDisplaySnapshots();
    }

    // --- Graph Views (Enhanced) ---
    async function drawOverviewGraph() {
        currentFocusNode = null;
        nodeDetailsPanel.style.display = 'none';
        suggestionsPanel.style.display = 'none';

        const response = await fetch('/api/graph/full');
        const data = await response.json();
        rawGraphData = data.raw_data;
        visData = data.vis_data;

        // Analyze and create clustering data
        const { clusters, nodeToCluster } = analyzeGraphStructure(rawGraphData.nodes, rawGraphData.links);
        clusterState.clusters = clusters;
        clusterState.nodeToCluster = nodeToCluster;
        precalcImportance();
        precalcClusterTopRanks();
        clusterState.expandedClusters.clear();
        clusterState.isOverviewMode = true;
        clusterState.positionsLocked = false;
        layoutFrozen = false;

        const metaGraph = createMetaGraph(clusters);
        const highlightedData = applyHighlights(metaGraph);
        drawGraph(highlightedData);

        addClusterControls();
        addZoomControls();
    }

    // --- Enhanced zoomed-in view ---
    async function drawZoomedInGraph(nodeId) {
        if (!nodeId) return;
        currentFocusNode = nodeId;
        nodeIdInput.value = nodeId;
        
        const response = await fetch(`/api/graph/node/${nodeId}`);
        if (!response.ok) { 
            alert(`Error: Could not find node "${nodeId}"`); 
            currentFocusNode = null; 
            return; 
        }
        
        const data = await response.json();
        const highlightedVisData = applyHighlights(data.vis_data);
        
        // Reset layout state for zoomed view
        layoutFrozen = false;

        
        drawGraph(highlightedVisData, true);
        addZoomControls();

        const focusNodeRawData = rawGraphData.nodes.find(n => n.id === nodeId);
        populateAndShowEditPanels(nodeId, focusNodeRawData?.title || {});
    }

    // --- Enhanced node details panel ---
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
    }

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
            checkbox.addEventListener('change', refreshCurrentView);
            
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

    // --- Quiz Mode Logic ---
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

    async function submitQuiz() {
        const results = gradeQuiz();

        try {
            await fetch('/api/quiz/save_results', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(results)
            });
        } catch (e) {
            console.warn('Saving results failed:', e);
        }

        const submit = document.getElementById('submit-quiz-btn');
        const back = document.getElementById('confirm-and-back-to-graph-btn');
        if (submit) submit.style.display = 'none';
        if (back) back.style.display = '';

        const banner = document.createElement('div');
        banner.style.cssText =
            'margin:14px 0; padding:10px; border:1px solid #e5e7eb; border-radius:8px; background:#f8fafc;';
        banner.innerHTML = `<strong>Score:</strong> ${results.correct}/${results.total} (${results.score_pct}%)`;
        quizForm.prepend(banner);

        window.scrollTo({ top: 0, behavior: 'smooth' });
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

    // --- Graph Assistant (no-LLM) ---
    async function askGraphAssistant(rawText) {
      const text = (rawText || '').trim();
      if (!text) return;
      graphAnswer.innerText = "Consulting the graph...";

      // light intent detection for structured calls
      const mDef  = /^define\s+(.+)/i.exec(text);
      const mPath = /^path\s+from\s+(.+)\s+to\s+(.+)/i.exec(text);

      let payload = { type: null, prompt: text };
      if (mDef)      payload = { type: 'define', term: mDef[1].trim() };
      else if (mPath) payload = { type: 'path', from: mPath[1].trim(), to: mPath[2].trim() };

      try {
            const html = await askStructured(payload); // server returns HTML via answer_basic.j2
            graphAnswer.innerHTML = html;
        } catch (e) {
        graphAnswer.textContent = String(e);
      }
    }

    function renderPromptIdeas(ideas = []) {
        llmOutput.innerHTML = '';
        if (!ideas.length) {
            llmOutput.textContent = 'No ideas yet.';
            return;
        }
        const ul = document.createElement('ul');
        ul.style.paddingLeft = '18px';
        ideas.forEach(text => {
            const li = document.createElement('li');
            const a = document.createElement('a');
            a.href = '#';
            a.textContent = text;
            a.addEventListener('click', (e) => {
            e.preventDefault();
            llmQueryInput.value = text;        // fill the box
            askGraphAssistant(text);           // and run it
            });
            li.appendChild(a);
            ul.appendChild(li);
        });
        llmOutput.appendChild(ul);
    }
    document.getElementById('prompt-ideas-btn')?.addEventListener('click', async () => {
      const node = window.currentFocusNode || '';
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
    document.getElementById('graph-prompts-btn')?.addEventListener('click', async () => {
        const node = window.currentFocusNode || '';
        const url = node
            ? `/api/assistant/suggest_graph_prompts?node_id=${encodeURIComponent(node)}`
            : `/api/assistant/suggest_graph_prompts`;
        try {
            const r = await fetch(url);
            const { suggestions } = await r.json();
            _lastGraphIdeas = normalizeSuggestions(suggestions);  // reuse your existing normalizer
            graphIdeasFilter.value = '';
            renderGraphIdeas(_lastGraphIdeas);
            openGraphIdeas();
        } catch (e) {
            graphAnswer.textContent = `Error: ${e.message}`;
        }
    });



    document.getElementById('llm-query-btn')?.addEventListener('click', async () => {
        const raw = (llmQueryInput.value || '').trim();
        if (!raw) return;

        // Light intent detection for structured questions
        const mDef  = /^define\s+(.+)/i.exec(raw);
        const mPath = /^path\s+from\s+(.+)\s+to\s+(.+)/i.exec(raw);

        let payload;
        if (mDef) {
            payload = { type: 'define', term: mDef[1].trim() };
        } else if (mPath) {
            payload = { type: 'path', from: mPath[1].trim(), to: mPath[2].trim() };
        } else {
            payload = { type: null, prompt: raw }; // freeform fallback
        }

        try {
            const html = await askStructured(payload); // <- returns HTML
            llmOutput.innerHTML = html;
        } catch (err) {
            renderLLMResponse(String(err));
        }
    });




    // --- UI Button Bindings ---
    document.querySelectorAll('.collapsible-header').forEach(header => {
        header.addEventListener('click', () => {
            header.classList.toggle('collapsed');
            const content = header.nextElementSibling;
            content.classList.toggle('collapsed');
        });
    });

    startQuizBtn.addEventListener('click', startQuiz);
    submitQuizBtn.addEventListener('click', submitQuiz);
    backToGraphBtn.addEventListener('click', confirmAndReturnToGraph);
    llmQueryBtn.addEventListener('click', async () => {
        const q = (llmQueryInput.value || '').trim();
        if (!q) {
            llmOutput.innerHTML = 'Type a question first.';
            return;
        }

        // This route returns HTML (Jinja template) like the define flow
        const res = await fetch('/api/assistant/ask_structured', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'Accept': 'text/html' },
            body: JSON.stringify({ type: 'ask', question: q })
        });

        const html = await res.text(); // server returns rendered HTML snippet
        llmOutput.innerHTML = html;    // paint it into your panel
    });

    document.getElementById('overview-btn').addEventListener('click', drawOverviewGraph);
    document.getElementById('search-btn').addEventListener('click', () => drawZoomedInGraph(searchInput.value));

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

    document.getElementById('update-node-details-btn').addEventListener('click', async () => {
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

    document.getElementById('save-edge-details-btn').addEventListener('click', async () => {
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
            currentEditingEdge = null;
            await postActionRefresh(true);
        } else { 
            alert(`Error: ${result.error}`); 
        }
    });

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

    document.getElementById('suggest-nodes-btn').addEventListener('click', async () => {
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
    // --- Word Size Mode toggle wiring ---
    const modeDegreeEl = document.getElementById('size-mode-degree');
    const modeClicksEl = document.getElementById('size-mode-clicks');

    function applySizeModeFromUI() {
    visualState.wordSizeMode = (modeClicksEl && modeClicksEl.checked) ? 'clicks' : 'degree';
    // Redraw current view (keeps you in overview or zoomed mode)
    refreshCurrentView();
    }

    modeDegreeEl?.addEventListener('change', applySizeModeFromUI);
    modeClicksEl?.addEventListener('change', applySizeModeFromUI);
    // --- INITIALIZATION ---
    fullAppReload();
});