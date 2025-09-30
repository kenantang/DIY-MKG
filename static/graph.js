// graph.js - All Sigma.js visualization and graph-related logic

class GraphManager {
    constructor() {
        // --- Sigma.js variables ---
        this.sigmaInstance = null;
        this.rawGraphData = { nodes: [], links: [] };
        this.visData = { nodes: [], edges: [] };
        this.currentFocusNode = null;
        this.currentEditingEdge = null;
        this.hoveredNode = null;
        this.hoveredEdge = null;
        this.animationId = null;
        
        // --- Idle camera animation ---
        this.idleCamRAF = null;
        this.lastUserTs = Date.now();
        this.IDLE_DELAY_MS = 3000;
        this.CAM_RAD_PER_SEC = 0.08;
        this.camAngle = 0;
        this.easingRAF = null;
        this.lastCamState = null;
        this.nodeImportance = new Map();
        this.clusterTopRanks = new Map();

        // --- Position persistence ---
        this.nodePositions = new Map();
        this.layoutFrozen = false;

        // --- Visualization state ---
        this.visualState = {
            edgeStrengthThreshold: 0,
            focusedNodeId: null,
            wordSizeMode: 'degree'
        };
        this.MIN_NODE_SIZE = 4;
        this.MAX_NODE_SIZE = 12;

        // --- Clustering state ---
        this.clusterState = {
            expandedClusters: new Set(),
            clusterRadii: new Map(),
            clusters: null,
            nodeToCluster: null,
            isOverviewMode: true,
            clusterPositions: new Map(),
            animatingNodes: new Set(),
            positionsLocked: false
        };

        // --- Color Palettes ---
        this.CLUSTER_COLORS = {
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

        this.EDGE_STYLES = {
            'synonym': { color: '#2ecc71', width: 2 },
            'antonym': { color: '#e74c3c', width: 2 },
            'cognate': { color: '#f39c12', width: 2.5 },
            'translation': { color: '#3498db', width: 1.5 },
            'related': { color: '#95a5a6', width: 1 },
            'default': { color: '#bdc3c7', width: 1 }
        };
    }

    // --- Helper Functions ---
    precalcImportance() {
        this.nodeImportance.clear();
        if (!this.rawGraphData?.nodes?.length) return;
        this.rawGraphData.nodes.forEach(n => {
            const stats = this.calculateNodeImportance(n.id, this.rawGraphData.links || []);
            this.nodeImportance.set(n.id, stats.importance);
        });
    }

    precalcClusterTopRanks() {
        this.clusterTopRanks.clear();
        if (!this.clusterState?.clusters) return;
        this.clusterState.clusters.forEach((clusterData, cid) => {
            const ranked = [...clusterData.members]
                .map(m => [m.id, this.nodeImportance.get(m.id) ?? 0])
                .sort((a, b) => b[1] - a[1])
                .map(([id]) => id);
            this.clusterTopRanks.set(cid, ranked);
        });
    }

    isTopKInCluster(nodeId, k = 8) {
        const cid = this.clusterState.nodeToCluster?.get(nodeId) ||
                    this.clusterState.clusters?.get(nodeId)?.id || null;
        if (!cid) return false;
        const arr = this.clusterTopRanks.get(cid) || [];
        if (arr.length === 0) return false;
        const idx = arr.indexOf(nodeId);
        return idx > -1 && idx < k;
    }

    sizeFromImportance(imp, base = 4) {
        const clamped = Math.max(0.5, Math.min(imp, 4));
        return Math.round(base + clamped * 1.7);
    }

    saveCurrentPositions() {
        if (!this.sigmaInstance) return;
        const graph = this.sigmaInstance.getGraph();
        graph.forEachNode((node, attributes) => {
            this.nodePositions.set(node, {
                x: attributes.x,
                y: attributes.y
            });
        });
    }

    restorePositions(graph, dataToDraw) {
        dataToDraw.nodes.forEach(n => {
            if (this.nodePositions.has(n.id)) {
                const savedPos = this.nodePositions.get(n.id);
                n.x = savedPos.x;
                n.y = savedPos.y;
            }
        });
    }

    safeNodeColor(n, fallback = '#95a5a6') {
        if (!n || !n.color) return fallback;
        if (typeof n.color === 'string') return n.color;
        return n.color.background || n.color.color || fallback;
    }

    calculateNodeImportance(nodeId, edges) {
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

    calculateLabelSize(baseSize, zoomRatio, importance = 1, isZoomedView = false) {
        const zoomFactor = Math.min(2.5, Math.max(0.5, zoomRatio));
        const importanceFactor = Math.min(1.8, Math.max(0.8, importance));
        const zoomBonus = isZoomedView ? 1.4 : 1;
        return Math.round(baseSize * zoomFactor * importanceFactor * zoomBonus);
    }

    findPrimaryTag(tags) {
        const languageTags = ['English', 'Spanish', 'French', 'German', 'Japanese', 'Korean'];
        const semanticTags = ['Food', 'Animals', 'Colors', 'Family', 'Actions', 'Body', 'House', 'Nature', 'Time', 'Objects'];
        for (const lang of languageTags) { if (tags.includes(lang)) return lang; }
        for (const sem of semanticTags) { if (tags.includes(sem)) return sem; }
        return 'default';
    }

    analyzeGraphStructure(nodes, edges) {
        const clusters = new Map();
        const nodeToCluster = new Map();

        nodes.forEach(node => {
            const tags = node.title?.tags || [];
            const primaryTag = this.findPrimaryTag(tags);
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

    calculateClusterPositions(clusters) {
        if (this.clusterState.positionsLocked && this.clusterState.clusterPositions.size > 0) {
            return this.clusterState.clusterPositions;
        }

        const positions = new Map();
        const radii = new Map();
        const ids = Array.from(clusters.keys());

        function estimateRadius(memberCount) {
            const base = Math.max(180, Math.sqrt(memberCount) * 42);
            return base * 1.5;
        }

        ids.forEach((cid) => {
            const m = clusters.get(cid).members.length;
            radii.set(cid, estimateRadius(m));
        });

        const centerX = 0, centerY = 0;
        const baseRing = 900;
        ids.forEach((cid, i) => {
            const angle = (i / ids.length) * Math.PI * 2;
            const ringR = baseRing + radii.get(cid) * 0.8;
            positions.set(cid, { x: centerX + Math.cos(angle) * ringR, y: centerY + Math.sin(angle) * ringR });
        });

        const MARGIN = 220;
        const ITER = 120;
        const STEP = 0.18;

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

        this.clusterState.clusterPositions = positions;
        this.clusterState.clusterRadii = radii;
        this.clusterState.positionsLocked = true;
        return positions;
    }

    createMetaGraph(clusters) {
        const metaNodes = [];
        const theMetaEdges = [];
        
        this.clusterState.clusterPositions = this.calculateClusterPositions(clusters);
        
        clusters.forEach((clusterData, clusterId) => {
            const colors = this.CLUSTER_COLORS[clusterId] || this.CLUSTER_COLORS.default;
            const memberCount = clusterData.members.length;
            const position = this.clusterState.clusterPositions.get(clusterId) || { x: 0, y: 0 };
            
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

    calculateExpandedNodePositions(members, clusterCenter, clusterId) {
        const positions = [];
        const n = members.length;
        if (n === 1) return [{ ...clusterCenter, nodeId: members[0].id, alphabeticalIndex: 0 }];

        const sorted = [...members].sort((a, b) => {
            const A = (a.label || a.id).toLowerCase();
            const B = (b.label || b.id).toLowerCase();
            return A.localeCompare(B);
        });

        const SAFE_R = (this.clusterState.clusterRadii?.get(clusterId) ?? Math.max(180, Math.sqrt(n) * 42)) * 1.00;
        const R0 = Math.min(SAFE_R * 0.45, Math.max(120, Math.sqrt(n) * 30));
        const layers = Math.max(1, Math.ceil(Math.sqrt(n / 8)));
        let idx = 0;

        for (let layer = 0; layer < layers && idx < n; layer++) {
            const t = layers === 1 ? 1 : layer / (layers - 1);
            const r = Math.min(SAFE_R, R0 + (SAFE_R - R0) * t);

            const spacing = 110;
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

    createExpandedGraph(clusters, expandedClusterIds) {
        const nodes = [];
        const edges = [];

        clusters.forEach((clusterData, clusterId) => {
            const colors = this.CLUSTER_COLORS[clusterId] || this.CLUSTER_COLORS.default;
            
            if (expandedClusterIds.has(clusterId)) {
                const clusterCenter = this.clusterState.clusterPositions.get(clusterId) || { x: 0, y: 0 };
                const nodePositions = this.calculateExpandedNodePositions(clusterData.members, clusterCenter, clusterId);
                
                clusterData.members.forEach((member, index) => {
                    const position = nodePositions.find(pos => pos.nodeId === member.id) || { x: clusterCenter.x, y: clusterCenter.y };
                    const importance = this.calculateNodeImportance(member.id, this.rawGraphData.links);
                    
                    nodes.push({
                        id: member.id,
                        label: member.label || member.id,
                        x: position.x,
                        y: position.y,
                        targetX: position.x,
                        targetY: position.y,
                        size: this.sizeFromImportance(this.nodeImportance.get(member.id) ?? importance.importance, 9),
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
                const position = this.clusterState.clusterPositions.get(clusterId) || { x: 0, y: 0 };
                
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
            const mg = this.createMetaGraph(clusters);
            edges.push(...mg.edges);
        } else {
            this.addMixedModeEdges(edges, clusters, expandedClusterIds);
        }

        return { nodes, edges };
    }

    addMixedModeEdges(outEdges, clusters, expandedClusterIds) {
        this.rawGraphData.links.forEach(edge => {
            const sNode = this.rawGraphData.nodes.find(n => n.id === edge.source);
            const tNode = this.rawGraphData.nodes.find(n => n.id === edge.target);
            if (!sNode || !tNode) return;

            const sCluster = this.findPrimaryTag(sNode.title?.tags || []);
            const tCluster = this.findPrimaryTag(tNode.title?.tags || []);
            const sExpanded = expandedClusterIds.has(sCluster);
            const tExpanded = expandedClusterIds.has(tCluster);

            const fromId = sExpanded ? edge.source : `meta_${sCluster}`;
            const toId = tExpanded ? edge.target : `meta_${tCluster}`;

            if (fromId !== toId) {
                const edgeTags = edge.details?.tags || [];
                let edgeStyle = this.EDGE_STYLES.default;
                for (const tag of edgeTags) {
                    if (this.EDGE_STYLES[tag]) {
                        edgeStyle = this.EDGE_STYLES[tag];
                        break;
                    }
                }

                const edgeWeight = edge.weight || 1;
                if (edgeWeight < this.visualState.edgeStrengthThreshold) return;

                const baseOpacity = expandedClusterIds.size > 0 ? 0.8 : 0.4;
                const opacity = sCluster === tCluster ? baseOpacity + 0.2 : baseOpacity;

                outEdges.push({
                    from: fromId,
                    to: toId,
                    label: '',
                    originalLabel: edge.label || (edgeTags.length > 0 ? edgeTags[0] : ''),
                    size: Math.max(0.8, Math.min(4, edgeStyle.width * (edgeWeight || 1))),
                    color: edgeStyle.color,
                    opacity: opacity,
                    weight: edgeWeight,
                    relationshipType: edgeTags[0] || 'related'
                });
            }
        });
    }

    animateNodeExpansion(graph, newNodes) {
        const startTime = Date.now();
        const duration = 1200;
        const initialPositions = new Map();
        
        newNodes.forEach(nodeId => {
            if (graph.hasNode(nodeId)) {
                const clusterId = graph.getNodeAttribute(nodeId, 'clusterId');
                const clusterCenter = this.clusterState.clusterPositions.get(clusterId) || { x: 0, y: 0 };
                initialPositions.set(nodeId, {
                    x: clusterCenter.x,
                    y: clusterCenter.y,
                    targetX: graph.getNodeAttribute(nodeId, 'targetX') || graph.getNodeAttribute(nodeId, 'x'),
                    targetY: graph.getNodeAttribute(nodeId, 'targetY') || graph.getNodeAttribute(nodeId, 'y')
                });
                
                graph.setNodeAttribute(nodeId, 'x', clusterCenter.x);
                graph.setNodeAttribute(nodeId, 'y', clusterCenter.y);
                this.clusterState.animatingNodes.add(nodeId);
            }
        });

        const animate = () => {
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
                        this.clusterState.animatingNodes.delete(nodeId);
                    }
                }
            });
            
            this.sigmaInstance.refresh();
            
            if (stillAnimating && progress < 1) {
                this.animationId = requestAnimationFrame(animate);
            } else {
                initialPositions.forEach((pos, nodeId) => {
                    if (graph.hasNode(nodeId)) {
                        graph.setNodeAttribute(nodeId, 'x', pos.targetX);
                        graph.setNodeAttribute(nodeId, 'y', pos.targetY);
                        graph.setNodeAttribute(nodeId, 'targetX', pos.targetX);
                        graph.setNodeAttribute(nodeId, 'targetY', pos.targetY);
                        this.clusterState.animatingNodes.delete(nodeId);
                    }
                });
                this.sigmaInstance.refresh();
                this.animationId = null;
                this.layoutFrozen = true;
            }
        };
        
        if (this.animationId) {
            cancelAnimationFrame(this.animationId);
        }
        animate();
    }

    async toggleCluster(clusterId) {
        if (!this.clusterState.clusters) return;
        
        const wasExpanded = this.clusterState.expandedClusters.has(clusterId);
        const clusterData = this.clusterState.clusters.get(clusterId);
        
        if (wasExpanded) {
            this.clusterState.expandedClusters.delete(clusterId);
        } else {
            this.clusterState.expandedClusters.add(clusterId);
        }
        
        const graphData = this.createExpandedGraph(this.clusterState.clusters, this.clusterState.expandedClusters);
        const highlightedData = this.applyHighlights(graphData);
        
        const newNodes = wasExpanded ? [] : clusterData.members.map(m => m.id);
        
        this.drawGraph(highlightedData);
        
        if (!wasExpanded && newNodes.length > 0) {
            setTimeout(() => this.animateNodeExpansion(this.sigmaInstance.getGraph(), newNodes), 50);
        }
    }

    async redrawWithCurrentState() {
        if (!this.clusterState.clusters) return;
        
        this.saveCurrentPositions();
        
        this.clusterState.isOverviewMode = this.clusterState.expandedClusters.size === 0;
        let graphData;
        if (this.clusterState.isOverviewMode) {
            graphData = this.createMetaGraph(this.clusterState.clusters);
            this.layoutFrozen = false;
        } else {
            graphData = this.createExpandedGraph(this.clusterState.clusters, this.clusterState.expandedClusters);
            this.layoutFrozen = true;
        }
        
        this.restorePositions(null, graphData);
        const highlightedData = this.applyHighlights(graphData);
        this.drawGraph(highlightedData);
    }

    applyOptimizedForceLayout(graph) {
        if (this.layoutFrozen) return;
        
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

            nodes.forEach(n => {
                const clusterId = graph.getNodeAttribute(n, 'clusterId');
                const clusterCenter = this.clusterState.clusterPositions.get(clusterId);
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

            const adaptiveDamping = damping * (1 - iter / iterations * 0.5);
            nodes.forEach(n => {
                const f = forces.get(n);
                graph.updateNodeAttribute(n, 'x', x => x + f.x * adaptiveDamping);
                graph.updateNodeAttribute(n, 'y', y => y + f.y * adaptiveDamping);
            });
        }
        this.sigmaInstance.refresh();
    }

    drawGraph(dataToDraw, isZoomedView = false) {
        this.saveCurrentPositions();

        if (this.sigmaInstance) {
            this.saveCameraStateBeforeRedraw();
            this.stopIdleCamera();
            this.sigmaInstance.kill();
            this.sigmaInstance = null;
        }

        const graph = new graphology.Graph();

        this.restorePositions(null, dataToDraw);
        
        const deg = new Map();
        (this.rawGraphData.links || []).forEach(e => {
            const s = e.source ?? e.from;
            const t = e.target ?? e.to;
            if (!s || !t) return;
            deg.set(s, (deg.get(s) || 0) + 1);
            deg.set(t, (deg.get(t) || 0) + 1);
        });
        const maxDegree = Math.max(1, ...deg.values());

        const clicksById = new Map();
        if (this.rawGraphData && Array.isArray(this.rawGraphData.nodes)) {
            this.rawGraphData.nodes.forEach(n => {
                clicksById.set(String(n.id), Number.isFinite(n.click_count) ? n.click_count : 0);
            });
        }
        const maxClicks = Math.max(1, ...Array.from(clicksById.values()));

        const computeSizeForNode = (nodeId, fallback) => {
            const baseMin = this.MIN_NODE_SIZE;
            const baseMax = this.MAX_NODE_SIZE;

            if (this.visualState.wordSizeMode === 'clicks') {
                const c = clicksById.get(String(nodeId)) || 0;
                const ratio = maxClicks ? (c / maxClicks) : 0;
                return Math.max(baseMin, Math.min(baseMin + ratio * (baseMax - baseMin), baseMax));
            } else {
                const d = deg.get(String(nodeId)) || 0;
                const ratio = maxDegree ? (d / maxDegree) : 0;
                return Math.max(baseMin, Math.min(baseMin + ratio * (baseMax - baseMin), baseMax));
            }
        };

        dataToDraw.nodes.forEach(n => {
            const clusterInfo = this.getNodeClusterInfo(n);
            const color = this.safeNodeColor(n, clusterInfo.color);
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

        const seenPairs = new Set();

        dataToDraw.edges.forEach(e => {
            const source = e.from ?? e.source;
            const target = e.to ?? e.target;
            if (!source || !target || !graph.hasNode(source) || !graph.hasNode(target)) return;

            const pairKey = [source, target].sort().join('::');
            if (seenPairs.has(pairKey)) return;
            seenPairs.add(pairKey);

            try {
                let edgeColor = (typeof e.color === 'string') ? e.color : (e.color?.color || '#95a5a6');
                let size = (typeof e.size === 'number') ? e.size : (typeof e.width === 'number' ? e.width : 1.5);

                if (isZoomedView) size = size * 1.2;

                const opacity = e.opacity || (this.clusterState.expandedClusters.size > 0 ? 0.8 : 0.6);
                if (edgeColor.startsWith('#')) {
                    const r = parseInt(edgeColor.slice(1, 3), 16);
                    const g = parseInt(edgeColor.slice(3, 5), 16);
                    const b = parseInt(edgeColor.slice(5, 7), 16);
                    edgeColor = `rgba(${r}, ${g}, ${b}, ${opacity})`;
                }

                const key = `${source}-${target}-${Math.random().toString(36).slice(2, 7)}`;
                graph.addEdgeWithKey(key, source, target, {
                    label: '',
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

        const isExpandedMode = this.clusterState.expandedClusters.size > 0;
        this.sigmaInstance = new Sigma(graph, document.getElementById('visualization'), {
            renderLabels: true,
            renderEdgeLabels: isZoomedView || isExpandedMode,
            defaultNodeType: "circle",
            defaultEdgeType: "arrow",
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
            renderLabelsWhileDragging: true
        });
        
        this.sigmaInstance.setSetting('nodeReducer', (node, attrs) => {
            return { ...attrs, size: (attrs.baseSize ?? attrs.size) };
        });
        
        this.restoreCameraStateAfterRedraw();
        this.setupEnhancedHoverEffects(graph, isZoomedView);

        if (!this.layoutFrozen && !this.clusterState.isOverviewMode && !isZoomedView) {
            this.applyOptimizedForceLayout(graph);
        }

        this.setupCameraListeners(isZoomedView);
    }

    setupEnhancedHoverEffects(graph, isZoomedView = false) {
        const isExpandedMode = this.clusterState.expandedClusters.size > 0;
        
        this.sigmaInstance.on("enterNode", ({ node }) => {
            this.hoveredNode = node;
            
            graph.updateNodeAttribute(node, "color", () => "#f39c12");
            graph.updateNodeAttribute(node, "size", s => (typeof s === 'number' ? s * 1.3 : 18));
            
            const nodeCluster = graph.getNodeAttribute(node, 'clusterId');
            const neighbors = new Set();
            
            graph.edges(node).forEach(edge => {
                const [source, target] = graph.extremities(edge);
                const neighbor = source === node ? target : source;
                neighbors.add(neighbor);
                
                const originalLabel = graph.getEdgeAttribute(edge, 'originalLabel');
                if (originalLabel || isExpandedMode) {
                    graph.updateEdgeAttribute(edge, "label", () => originalLabel || '');
                }
                graph.updateEdgeAttribute(edge, "color", () => "#e74c3c");
                graph.updateEdgeAttribute(edge, "size", s => (typeof s === 'number' ? s * 1.8 : 4));
            });
            
            if (!isExpandedMode) {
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
            
            this.sigmaInstance.refresh();
        });

        this.sigmaInstance.on("leaveNode", ({ node }) => {
            if (this.hoveredNode !== node) return;
            this.hoveredNode = null;
            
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
                
                if (!isExpandedMode) {
                    graph.updateEdgeAttribute(edge, "label", () => '');
                }
            });
            
            this.sigmaInstance.refresh();
        });

        this.sigmaInstance.on("enterEdge", ({ edge }) => {
            this.hoveredEdge = edge;
            
            const originalLabel = graph.getEdgeAttribute(edge, 'originalLabel');
            graph.updateEdgeAttribute(edge, "label", () => originalLabel || '');
            graph.updateEdgeAttribute(edge, "color", () => "#e74c3c");
            graph.updateEdgeAttribute(edge, "size", s => (typeof s === 'number' ? s * 2.5 : 5));
            
            const [source, target] = graph.extremities(edge);
            graph.updateNodeAttribute(source, "color", () => "#f39c12");
            graph.updateNodeAttribute(target, "color", () => "#f39c12");
            
            this.sigmaInstance.refresh();
        });

        this.sigmaInstance.on("leaveEdge", ({ edge }) => {
            if (this.hoveredEdge !== edge) return;
            this.hoveredEdge = null;
            
            const originalColor = graph.getEdgeAttribute(edge, "originalColor");
            const originalSize = graph.getEdgeAttribute(edge, "originalSize");
            graph.updateEdgeAttribute(edge, "color", () => originalColor || "#95a5a6");
            graph.updateEdgeAttribute(edge, "size", () => (typeof originalSize === 'number' ? originalSize : 2));
            
            if (!isExpandedMode) {
                graph.updateEdgeAttribute(edge, "label", () => '');
            }
            
            const [source, target] = graph.extremities(edge);
            const sourceOriginal = graph.getNodeAttribute(source, "originalColor");
            const targetOriginal = graph.getNodeAttribute(target, "originalColor");
            graph.updateNodeAttribute(source, "color", () => sourceOriginal || "#95a5a6");
            graph.updateNodeAttribute(target, "color", () => targetOriginal || "#95a5a6");
            
            this.sigmaInstance.refresh();
        });
    }

    setupCameraListeners(isZoomedView = false) {
        this.sigmaInstance.getCamera().on('updated', () => {
            const zoomRatio = this.sigmaInstance.getCamera().ratio;
            const graph = this.sigmaInstance.getGraph();
            const isExpandedMode = this.clusterState.expandedClusters.size > 0;

            let kPerCluster;
            if (zoomRatio >= 8) kPerCluster = 2;
            else if (zoomRatio >= 5) kPerCluster = 4;
            else if (zoomRatio >= 3) kPerCluster = 8;
            else if (zoomRatio >= 1.5) kPerCluster = 14;
            else kPerCluster = 9999;

            graph.forEachNode((node, a) => {
                const imp = a.importance ?? this.nodeImportance.get(node) ?? 0.5;
                const baseSize = a.nodeKind === 'meta-node' ? 14 : 8;
                const newLabelSize = this.calculateLabelSize(baseSize, 1 / zoomRatio, imp, isZoomedView);

                let showLabel = false;
                if (a.nodeKind === 'meta-node') {
                    showLabel = true;
                } else if (isExpandedMode) {
                    showLabel = this.isTopKInCluster(node, kPerCluster);
                } else {
                    showLabel = this.isTopKInCluster(node, kPerCluster);
                }

                graph.setNodeAttribute(node, 'labelSize', showLabel ? newLabelSize : 0);
            });
        });
    }

    // Camera animation methods
    startIdleCamera() {
        if (!this.sigmaInstance) return;
        if (this.idleCamRAF) cancelAnimationFrame(this.idleCamRAF);

        const camera = this.sigmaInstance.getCamera();

        const tick = () => {
            if (!this.easingRAF && Date.now() - this.lastUserTs >= this.IDLE_DELAY_MS) {
                const dt = 1 / 60;
                this.camAngle += this.CAM_RAD_PER_SEC * dt;
                camera.setState({ angle: this.camAngle });
            }
            this.idleCamRAF = requestAnimationFrame(tick);
        };

        this.idleCamRAF = requestAnimationFrame(tick);
    }

    stopIdleCamera() {
        if (this.idleCamRAF) cancelAnimationFrame(this.idleCamRAF);
        this.idleCamRAF = null;
    }

    wireIdleCamera() {
        if (!this.sigmaInstance) return;

        if (!this.sigmaInstance.__idleListenersAttached) {
            const bumpIdle = () => {
                this.lastUserTs = Date.now();
                const st = this.sigmaInstance.getCamera().getState();
                if (typeof st.angle === 'number') this.camAngle = st.angle;
            };

            [
                'downNode','downEdge','clickNode','clickStage','wheel','move','mousemove',
                'mouseup','mousedown','touchstart','touchmove','touchend','enterNode','enterEdge'
            ].forEach(ev => this.sigmaInstance.on(ev, bumpIdle));

            this.sigmaInstance.__idleListenersAttached = true;
        }

        this.startIdleCamera();
    }

    smoothCameraTo(target, duration = 450) {
        if (!this.sigmaInstance) return;
        if (this.easingRAF) cancelAnimationFrame(this.easingRAF);

        const cam = this.sigmaInstance.getCamera();
        const start = cam.getState();
        const t0 = performance.now();

        const ease = t => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);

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
                this.easingRAF = requestAnimationFrame(step);
            } else {
                this.easingRAF = null;
                const st = cam.getState();
                if (typeof st.angle === 'number') this.camAngle = st.angle;
            }
        };

        this.easingRAF = requestAnimationFrame(step);
    }

    saveCameraStateBeforeRedraw() {
        if (!this.sigmaInstance) return;
        const st = this.sigmaInstance.getCamera().getState();
        this.lastCamState = { ...st };
        if (typeof st.angle === 'number') this.camAngle = st.angle;
        this.stopIdleCamera();
    }

    restoreCameraStateAfterRedraw() {
        if (!this.sigmaInstance) return;

        if (this.lastCamState) {
            this.sigmaInstance.getCamera().setState(this.lastCamState);
            if (typeof this.lastCamState.angle === 'number') this.camAngle = this.lastCamState.angle;
        }

        this.wireIdleCamera();
    }

    applyHighlights(visDataToHighlight) {
        const highlightedNodeTags = Array.from(document.getElementById('node-tag-highlighter-list').querySelectorAll('input:checked')).map(cb => cb.value);
        const highlightedEdgeTags = Array.from(document.getElementById('edge-tag-highlighter-list').querySelectorAll('input:checked')).map(cb => cb.value);
        
        if (highlightedNodeTags.length === 0 && highlightedEdgeTags.length === 0) {
            return this.applyVisualFilters(visDataToHighlight);
        }

        const dataWithHighlights = JSON.parse(JSON.stringify(visDataToHighlight));
        const highlightedNodeIds = new Set();

        if (highlightedNodeTags.length > 0) {
            dataWithHighlights.nodes.forEach(node => {
                const rawNode = this.rawGraphData.nodes.find(n => n.id === node.id);
                const nodeTags = rawNode?.title?.tags || [];
                if (nodeTags.some(tag => highlightedNodeTags.includes(tag))) {
                    node.color = '#ff6b6b';
                    node.size = (node.size || 15) * 1.2;
                    highlightedNodeIds.add(node.id);
                }
            });
        }

        const isExpandedMode = this.clusterState.expandedClusters.size > 0;
        dataWithHighlights.edges.forEach(edge => {
            const isConnectedToHighlightedNode = highlightedNodeIds.has(edge.from) || highlightedNodeIds.has(edge.to);
            const rawEdge = this.rawGraphData.links.find(e => e.source === edge.from && e.target === edge.to);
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
                edge.opacity = Math.max(edge.opacity || 0.6, 0.6);
            }
        });

        return this.applyVisualFilters(dataWithHighlights);
    }

    applyVisualFilters(visDataToFilter) {
        const filteredData = JSON.parse(JSON.stringify(visDataToFilter));
        
        if (this.visualState.edgeStrengthThreshold > 0) {
            filteredData.edges = filteredData.edges.filter(edge => {
                const weight = edge.weight || 1;
                return weight >= this.visualState.edgeStrengthThreshold;
            });
        }
        
        return filteredData;
    }

    getNodeClusterInfo(node) {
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

    // Public methods to be called from main.js
    async refreshCurrentView() {
        if (this.clusterState.clusters) {
            await this.redrawWithCurrentState();
            return;
        }
        if (this.currentFocusNode) { 
            await this.drawZoomedInGraph(this.currentFocusNode); 
        } else { 
            const highlightedVisData = this.applyHighlights(this.visData); 
            this.drawGraph(highlightedVisData); 
        }
    }

    async drawOverviewGraph() {
        this.currentFocusNode = null;
        
        const response = await fetch('/api/graph/full');
        const data = await response.json();
        this.rawGraphData = data.raw_data;
        this.visData = data.vis_data;

        const { clusters, nodeToCluster } = this.analyzeGraphStructure(this.rawGraphData.nodes, this.rawGraphData.links);
        this.clusterState.clusters = clusters;
        this.clusterState.nodeToCluster = nodeToCluster;
        this.precalcImportance();
        this.precalcClusterTopRanks();
        this.clusterState.expandedClusters.clear();
        this.clusterState.isOverviewMode = true;
        this.clusterState.positionsLocked = false;
        this.layoutFrozen = false;

        const metaGraph = this.createMetaGraph(clusters);
        const highlightedData = this.applyHighlights(metaGraph);
        this.drawGraph(highlightedData);
        
        return { clusters, nodeToCluster };
    }

    async drawZoomedInGraph(nodeId) {
        if (!nodeId) return null;
        this.currentFocusNode = nodeId;
        
        const response = await fetch(`/api/graph/node/${nodeId}`);
        if (!response.ok) { 
            this.currentFocusNode = null; 
            return { error: `Could not find node "${nodeId}"` };
        }
        
        const data = await response.json();
        const highlightedVisData = this.applyHighlights(data.vis_data);
        
        this.layoutFrozen = false;
        this.drawGraph(highlightedVisData, true);

        const focusNodeRawData = this.rawGraphData.nodes.find(n => n.id === nodeId);
        return { success: true, nodeData: focusNodeRawData?.title || {} };
    }

    setWordSizeMode(mode) {
        this.visualState.wordSizeMode = mode;
        this.refreshCurrentView();
    }

    resetState() {
        this.nodePositions.clear();
        this.layoutFrozen = false;
        this.clusterState.positionsLocked = false;
        this.clusterState.expandedClusters.clear();
    }

    // Event listener setup methods
    setupSigmaEventListeners(onNodeClick, onEdgeClick, onStageClick) {
        if (!this.sigmaInstance) return;

        this.sigmaInstance.on('clickNode', async ({ node }) => {
            const graph = this.sigmaInstance.getGraph();
            const nodeType = graph.getNodeAttribute(node, 'nodeKind');
            if (nodeType === 'meta-node') {
                const cid = graph.getNodeAttribute(node, 'clusterId');
                await this.toggleCluster(cid);
                return;
            }

            // Increment click count
            await fetch(`/api/graph/node/${node}/increment_click`, { method: 'POST' });
            if (this.rawGraphData && Array.isArray(this.rawGraphData.nodes)) {
                const r = this.rawGraphData.nodes.find(n => String(n.id) === String(node));
                if (r) r.click_count = (r.click_count || 0) + 1;
            }

            if (onNodeClick) onNodeClick(node);
        });

        this.sigmaInstance.on('clickEdge', async ({ edge }) => {
            const graph = this.sigmaInstance.getGraph();
            const [u, v] = graph.extremities(edge);
            if (onEdgeClick) onEdgeClick(u, v);
        });

        this.sigmaInstance.on('clickStage', () => {
            if (this.visualState.focusedNodeId) {
                this.visualState.focusedNodeId = null;
                this.refreshCurrentView();
            }
            if (onStageClick) onStageClick();
        });
    }

    // Getters for external access
    getCurrentFocusNode() {
        return this.currentFocusNode;
    }

    getRawGraphData() {
        return this.rawGraphData;
    }

    getVisData() {
        return this.visData;
    }

    getClusterState() {
        return this.clusterState;
    }

    getSigmaInstance() {
        return this.sigmaInstance;
    }

    setCurrentEditingEdge(edge) {
        this.currentEditingEdge = edge;
    }

    getCurrentEditingEdge() {
        return this.currentEditingEdge;
    }

    // Update data after external changes
    async updateGraphData(newRawData, newVisData) {
        this.rawGraphData = newRawData;
        this.visData = newVisData;
        this.precalcImportance();
        if (this.clusterState.clusters) this.precalcClusterTopRanks();
    }
}

// Export the class for use in main.js
window.GraphManager = GraphManager;