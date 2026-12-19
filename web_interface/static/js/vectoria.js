// Vectoria - Main JavaScript file for RAG-Vectoria Integration
// Debug: Set a global flag so we can check if this file loaded
window.VECTORIA_JS_LOADED = true;
window.VECTORIA_LOAD_TIME = new Date().toISOString();

/**
 * Update slider constraints based on selected model
 * @param {string} modelId - WebLLM model ID
 */
function updateSlidersForModel(modelId) {
    if (typeof window.getModelConstraints !== 'function') {
        console.warn('⚠️ Model constraints not loaded yet');
        return;
    }

    const constraints = window.getModelConstraints(modelId);
    // Update Search & answers sliders.
    const quickTempSlider = document.getElementById('quick-temperature');
    const quickMaxTokensSlider = document.getElementById('quick-max-tokens');

    if (quickTempSlider) {
        quickTempSlider.min = constraints.temp[0];
        quickTempSlider.max = constraints.temp[1];
        if (parseFloat(quickTempSlider.value) > constraints.temp[1]) {
            quickTempSlider.value = constraints.recommendedTemp || constraints.temp[1];
        }
        const valueDisplay = document.getElementById('quick-temperature-value');
        if (valueDisplay) valueDisplay.textContent = quickTempSlider.value;
    }

    if (quickMaxTokensSlider) {
        quickMaxTokensSlider.min = constraints.maxTokens[0];
        quickMaxTokensSlider.max = constraints.maxTokens[1];
        if (parseInt(quickMaxTokensSlider.value, 10) > constraints.maxTokens[1]) {
            quickMaxTokensSlider.value = constraints.recommendedMaxTokens || Math.min(768, constraints.maxTokens[1]);
        }
        const valueDisplay = document.getElementById('quick-max-tokens-value');
        if (valueDisplay) valueDisplay.textContent = quickMaxTokensSlider.value;
    }

    updateContextWindowOptionsForModel(constraints);

    showToast(`Sliders updated for ${constraints.description}`, 'info');
}

/**
 * Hide context-window sizes the selected model cannot serve. WebLLM accepts any
 * context_window_size override without validating it against the model, so a
 * 32K pick on a 4K model only fails later, mid-generation.
 */
function updateContextWindowOptionsForModel(constraints) {
    const select = document.getElementById('context-window-size');
    if (!select) return;
    const ceiling = Number(constraints?.contextWindow) || 4096;
    let highestAllowed = 0;
    Array.from(select.options).forEach(option => {
        const size = parseInt(option.value, 10);
        const allowed = Number.isFinite(size) && size <= ceiling;
        option.hidden = !allowed;
        option.disabled = !allowed;
        if (allowed) highestAllowed = Math.max(highestAllowed, size);
    });
    if (parseInt(select.value, 10) > ceiling && highestAllowed) {
        select.value = String(highestAllowed);
    }
}

// Store visualization instances
window.mainVisualization = null;

// Global state
let currentVisualizationData = null;
let currentSession = null;

const METADATA_ORDER_STORAGE_KEY = 'vectoria_metadata_order_v1';
const THEME_STORAGE_KEY = 'vectoria_theme_preference';
const MAX_METADATA_PREVIEW_ITEMS = 5;
const METADATA_EXCLUDED_KEYS = [
    'index', 'x', 'y', 'cluster', 'text', 'cluster_probability', 'cluster_color',
    'cluster_name', 'doc_id', 'chunk_id', 'cluster_keyword_scores', 'cluster_keywords_viz',
    'color', 'filename', 'original_filename', 'processing_type', 'selected_column',
    'num_chunks', 'metadata'
];
const LOW_PRIORITY_METADATA_KEYS = new Set(['cluster_label', 'cluster_keywords', 'cluster_keywords_viz']);
let metadataSortOrder = loadMetadataSortOrder();
let lastSelectedTextPoint = null;
let lastSelectedTextIndex = null;
let _metadataDragAbort = null;
window.__currentTextListPoints = [];
window.__textListLock = null;

// Custom cluster names storage (clusterId -> custom name)
let customClusterNames = new Map();
var clusterLabelProvenance = new Map();
try {
    localStorage.removeItem('vectoria_cluster_names');
    localStorage.removeItem('vectoria_cluster_label_provenance');
} catch (_) {}

function unlockTextList(_reason = '') {
    window.__textListLock = null;
    updateExportButtonVisibility();
}

function resolvePointForResult(result) {
    if (!currentVisualizationData || !currentVisualizationData.points) return null;
    const points = currentVisualizationData.points;

    const numericIndex = Number.isInteger(result?.index) ? result.index : Number.parseInt(result?.index, 10);
    if (Number.isInteger(numericIndex)) {
        const indexMatch = points.find(point => point.index === numericIndex);
        if (indexMatch) return indexMatch;
    }

    const candidateCoordinates = Array.isArray(result?.coordinates) && result.coordinates.length >= 2
        ? result.coordinates.map(Number)
        : null;
    if (candidateCoordinates) {
        const [cx, cy] = candidateCoordinates;
        const coordinateMatch = points.find(point => Math.abs(point.x - cx) < 1e-6 && Math.abs(point.y - cy) < 1e-6);
        if (coordinateMatch) return coordinateMatch;
    }

    const candidateChunk = result?.chunk_id ?? result?.metadata?.chunk_id;
    if (candidateChunk !== undefined && candidateChunk !== null) {
        const chunkStr = String(candidateChunk);
        const chunkMatch = points.find(point => String(point.chunk_id) === chunkStr);
        if (chunkMatch) return chunkMatch;
    }

    // Check parent_id first (for BM25 chunk results that have parent_id pointing to visualization point)
    const candidateParent = result?.parent_id ?? result?.metadata?.parent_id;
    if (candidateParent !== undefined && candidateParent !== null) {
        const parentStr = String(candidateParent);
        const parentMatch = points.find(point => String(point.doc_id) === parentStr);
        if (parentMatch) return parentMatch;
    }

    const candidateDoc = result?.doc_id ?? result?.metadata?.doc_id;
    if (candidateDoc !== undefined && candidateDoc !== null) {
        const docStr = String(candidateDoc);
        const docMatch = points.find(point => String(point.doc_id) === docStr);
        if (docMatch) return docMatch;
    }

    const candidateSource = result?.source_id ?? result?.metadata?.source_id;
    if (candidateSource !== undefined && candidateSource !== null) {
        const sourceStr = String(candidateSource);
        const sourceMatch = points.find(point => String(point.source_id) === sourceStr);
        if (sourceMatch) return sourceMatch;
    }

    const baseText = (result?.text || result?.content || '').toLowerCase().trim();
    if (baseText.length) {
        const directMatch = points.find(point => (point.text || '').toLowerCase().trim() === baseText);
        if (directMatch) return directMatch;

        if (baseText.length > 30) {
            const truncated = baseText.substring(0, 120);
            const partialMatch = points.find(point => (point.text || '').toLowerCase().includes(truncated));
            if (partialMatch) return partialMatch;
        }

        if (baseText.length > 20) {
            let bestMatch = null;
            let bestScore = 0;
            points.forEach(point => {
                if (point.text) {
                    const similarity = calculateTextSimilarity(baseText.substring(0, 150), (point.text || '').toLowerCase().substring(0, 150));
                    if (similarity > bestScore) {
                        bestScore = similarity;
                        bestMatch = point;
                    }
                }
            });
            if (bestMatch && bestScore > 0.78) {
                return bestMatch;
            }
        }
    }

    return null;
}

function applyThemePreference(theme, skipTransition) {
    const normalized = theme === 'dark' ? 'dark' : 'light';
    const htmlElement = document.documentElement;
    if (!htmlElement) return;

    // Smooth crossfade: overlay the old theme's background color, then fade it out
    if (!skipTransition) {
        const oldBg = getComputedStyle(document.body).backgroundColor;
        const overlay = document.createElement('div');
        overlay.style.cssText = `position:fixed;inset:0;z-index:99999;background:${oldBg};pointer-events:none;transition:opacity 0.3s ease;opacity:1;`;
        document.body.appendChild(overlay);
        // Force layout so the overlay is painted before we start fading
        overlay.offsetHeight; // eslint-disable-line no-unused-expressions
        requestAnimationFrame(() => {
            overlay.style.opacity = '0';
            overlay.addEventListener('transitionend', () => overlay.remove(), { once: true });
            // Safety cleanup
            setTimeout(() => { if (overlay.parentNode) overlay.remove(); }, 500);
        });
    }

    htmlElement.classList.remove('light', 'dark');
    htmlElement.classList.add(normalized);
    htmlElement.setAttribute('data-theme', normalized);

    const themeColor = document.querySelector('meta[name="theme-color"]');
    if (themeColor) {
        themeColor.setAttribute('content', normalized === 'dark' ? '#050505' : '#F0F0F0');
    }

    // Update the theme control kept in Settings.
    ['theme-toggle'].forEach(id => {
        const btn = document.getElementById(id);
        if (!btn) return;
        // A switch labelled with the state it controls: "Dark mode", on when dark
        const isDark = normalized === 'dark';
        const icon = btn.querySelector('i');
        if (icon) icon.className = 'fas fa-moon';
        const label = btn.querySelector('#theme-toggle-label');
        if (label) label.textContent = 'Dark mode';
        btn.classList.toggle('is-dark', isDark);
        btn.setAttribute('role', 'switch');
        btn.setAttribute('aria-checked', String(isDark));
        btn.setAttribute('aria-label', 'Dark mode');
        btn.setAttribute('title', isDark ? 'Switch to light mode' : 'Switch to dark mode');
    });

    updateLogoForTheme(normalized);

    if (window.mainVisualization) {
        try {
            window.mainVisualization.hideTooltip?.();
            window.mainVisualization.requestRender();
        } catch (error) {
            console.warn('Unable to redraw visualization after theme change', error);
        }
    }
}

function clearVisualizationTransientState({ clearChatPreview = true } = {}) {
    const visualization = window.mainVisualization;
    if (!visualization) return;
    visualization.cancelDeferredTooltip?.();
    visualization.hideTooltip?.();
    if (clearChatPreview) visualization.clearChatPreview?.();
}

window.clearVisualizationTransientState = clearVisualizationTransientState;

function updateLogoForTheme(theme) {
    const useDark = theme === 'dark';
    const logos = document.querySelectorAll('[data-logo-light][data-logo-dark]');
    logos.forEach((logo) => {
        const target = useDark ? logo.dataset.logoDark : logo.dataset.logoLight;
        if (target && logo.getAttribute('src') !== target) {
            logo.setAttribute('src', target);
        }
    });
}

function updateModelSetupModalModelNames() {
    const embeddingEl = document.getElementById('model-setup-embedding-name');
    const llmEl = document.getElementById('model-setup-llm-name');
    if (!embeddingEl && !llmEl) return;

    const config = window.ConfigManager ? window.ConfigManager.getConfig() : null;
    const defaults = window.ConfigManager ? window.ConfigManager.DEFAULT_CONFIG : null;

    // Model names come from the saved config, then the shipped defaults. No
    // literal fallback here: config-manager.js owns those values.
    const embeddingName = config?.embeddings?.model_name
        || defaults?.embeddings?.model_name
        || '';
    const llmName = config?.llm?.model_id
        || defaults?.llm?.model_id
        || '';

    if (embeddingEl) embeddingEl.textContent = embeddingName;
    if (llmEl) llmEl.textContent = llmName;
}

function initThemeToggle() {
    const htmlElement = document.documentElement;

    // Apply initial theme based on the class set by the early script
    const currentTheme = htmlElement.classList.contains('dark') ? 'dark' : 'light';
    applyThemePreference(currentTheme, true); // Skip transition on initial load

    const themeClickHandler = () => {
        const nextTheme = htmlElement.classList.contains('dark') ? 'light' : 'dark';
        applyThemePreference(nextTheme);
        try {
            localStorage.setItem(THEME_STORAGE_KEY, nextTheme);
        } catch (error) {
            console.warn('Unable to persist theme preference', error);
        }
    };

    const toggleBtn = document.getElementById('theme-toggle');
    if (toggleBtn) {
        toggleBtn.addEventListener('click', themeClickHandler);
    }

}

// Vibrant Tailwind-inspired color palette
const DARK24_BASE_PALETTE = [
    '#3B82F6', // blue-500
    '#EF4444', // red-500
    '#10B981', // green-500
    '#F59E0B', // amber-500
    '#8B5CF6', // violet-500
    '#EC4899', // pink-500
    '#14B8A6', // teal-500
    '#F97316', // orange-500
    '#06B6D4', // cyan-500
    '#6366F1', // indigo-500
    '#84CC16', // lime-500
    '#F43F5E', // rose-500
    '#A855F7', // purple-500
    '#22D3EE', // cyan-400
    '#EAB308', // yellow-500
    '#D946EF', // fuchsia-500
    '#16A34A', // green-600
    '#0EA5E9', // sky-500
    '#DC2626', // red-600
    '#7C3AED', // violet-600
    '#059669', // emerald-600
    '#DB2777', // pink-600
    '#2563EB', // blue-600
    '#EA580C', // orange-600
    '#0D9488'  // teal-600
];
const ACCENT_COLOR_MAP = {
    hover: '#C084FC', // purple-400
    focus: '#3B82F6', // blue-500
    search: '#F43F5E'  // rose-500
};
const GOLDEN_ANGLE = 137.508;
const OUTLIER_COLOR = '#9CA3AF'; // Desaturated gray with slight transparency
const OUTLIER_OPACITY = 0.6;
const OUTLIER_DIM_COLOR = 'rgba(148, 155, 170, 0.65)';
const DIMMED_NEUTRAL_COLOR = 'rgba(82, 86, 94, 0.75)';
const COLOR_STORAGE_KEY = 'vectoria_cluster_topics_v2_tailwind';
function clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
}

function safeClusterColor(value, fallback = null) {
    return window.VectoriaDOM?.safeColor?.(value, fallback) ?? fallback;
}

function hslToHex(h, s, l) {
    const sNorm = clamp(s, 0, 100) / 100;
    const lNorm = clamp(l, 0, 100) / 100;

    const c = (1 - Math.abs(2 * lNorm - 1)) * sNorm;
    const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
    const m = lNorm - c / 2;

    let r = 0;
    let g = 0;
    let b = 0;

    if (h >= 0 && h < 60) {
        r = c;
        g = x;
    } else if (h >= 60 && h < 120) {
        r = x;
        g = c;
    } else if (h >= 120 && h < 180) {
        g = c;
        b = x;
    } else if (h >= 180 && h < 240) {
        g = x;
        b = c;
    } else if (h >= 240 && h < 300) {
        r = x;
        b = c;
    } else {
        r = c;
        b = x;
    }

    const toHex = (value) => {
        const scaled = Math.round((value + m) * 255);
        return scaled.toString(16).padStart(2, '0');
    };

    return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
}

function hexToHsl(hex) {
    const value = parseInt(hex.replace('#', ''), 16);
    const r = (value >> 16) & 255;
    const g = (value >> 8) & 255;
    const b = value & 255;

    const rNorm = r / 255;
    const gNorm = g / 255;
    const bNorm = b / 255;

    const max = Math.max(rNorm, gNorm, bNorm);
    const min = Math.min(rNorm, gNorm, bNorm);
    let h = 0;
    let s = 0;
    const l = (max + min) / 2;

    if (max !== min) {
        const d = max - min;
        s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
        switch (max) {
            case rNorm:
                h = ((gNorm - bNorm) / d + (gNorm < bNorm ? 6 : 0));
                break;
            case gNorm:
                h = ((bNorm - rNorm) / d + 2);
                break;
            case bNorm:
                h = ((rNorm - gNorm) / d + 4);
                break;
        }
        h *= 60;
    }

    return {
        h: h,
        s: s * 100,
        l: l * 100
    };
}

function adjustPaletteColor(baseHex, variantIndex) {
    const baseHsl = hexToHsl(baseHex);
    const hueOffset = (variantIndex * GOLDEN_ANGLE) % 360;
    const hue = (baseHsl.h + hueOffset) % 360;
    const lightnessShift = ((variantIndex % 3) - 1) * 15; // -15%, 0%, +15%
    const lightness = clamp(baseHsl.l + lightnessShift, 35, 75);
    const saturation = baseHsl.s; // No clamping - preserve original vibrancy
    return hslToHex(hue, saturation, lightness);
}

class VectoriaColorManager {
    constructor() {
        this.fullPalette = [...DARK24_BASE_PALETTE];
        this.basePalette = this.fullPalette.slice(0, Math.max(1, this.fullPalette.length - 3));
        this.accentColors = ACCENT_COLOR_MAP;
        this.goldenAngle = GOLDEN_ANGLE;
        this.outlierColor = OUTLIER_COLOR;
        this.outlierDimColor = OUTLIER_DIM_COLOR;
        this.dimmedNeutralColor = DIMMED_NEUTRAL_COLOR;
        this.topicColorMap = this.loadTopicColorMap();
        this.colorCache = new Map();
    }

    loadTopicColorMap() {
        try {
            if (typeof window !== 'undefined' && window.localStorage) {
                const raw = window.localStorage.getItem(COLOR_STORAGE_KEY);
                if (raw) {
                    const parsed = JSON.parse(raw);
                    if (parsed && typeof parsed === 'object') {
                        return Object.fromEntries(
                            Object.entries(parsed)
                                .map(([key, color]) => [key, safeClusterColor(color)])
                                .filter(([, color]) => color)
                        );
                    }
                }
            }
        } catch (error) {
            console.warn('VectoriaColorManager: unable to access localStorage for color persistence', error);
        }
        return {};
    }

    saveTopicColorMap() {
        try {
            if (typeof window !== 'undefined' && window.localStorage) {
                window.localStorage.setItem(COLOR_STORAGE_KEY, JSON.stringify(this.topicColorMap));
            }
        } catch (error) {
            // Silently ignore persistence failures (private mode, etc.)
        }
    }

    normalizeTopic(name) {
        if (!name || typeof name !== 'string') return null;
        const trimmed = name.trim().toLowerCase();
        return trimmed.length ? trimmed : null;
    }

    topicKey(clusterId, clusterName) {
        const normalized = this.normalizeTopic(clusterName);
        if (normalized) return normalized;
        const numericId = Number(clusterId);
        return Number.isFinite(numericId) ? `cluster-${numericId}` : 'cluster-0';
    }

    registerColor(clusterId, clusterName, color) {
        const safeColor = safeClusterColor(color);
        if (!safeColor) return;
        const key = this.topicKey(clusterId, clusterName);
        this.colorCache.set(key, safeColor);
        const normalized = this.normalizeTopic(clusterName);
        if (normalized) {
            this.topicColorMap[normalized] = safeColor;
            this.saveTopicColorMap();
        }
    }

    generateColor(clusterId) {
        const paletteSize = this.basePalette.length;
        const baseIndex = ((clusterId % paletteSize) + paletteSize) % paletteSize;
        const variantIndex = Math.floor(clusterId / paletteSize);
        const baseColor = this.basePalette[baseIndex];
        if (variantIndex === 0) {
            return baseColor;
        }
        return this.adjustPaletteColor(baseColor, variantIndex);
    }

    adjustPaletteColor(baseHex, variantIndex) {
        return adjustPaletteColor(baseHex, variantIndex);
    }

    getColor(clusterId, clusterName = null, providedColor = null) {
        if (Number(clusterId) === -1) {
            return this.outlierColor;
        }

        if (providedColor) {
            const safeColor = safeClusterColor(providedColor);
            if (safeColor) {
                this.registerColor(clusterId, clusterName, safeColor);
                return safeColor;
            }
        }

        const normalized = this.normalizeTopic(clusterName);
        if (normalized && this.topicColorMap[normalized]) {
            const stored = this.topicColorMap[normalized];
            this.colorCache.set(normalized, stored);
            return stored;
        }

        const key = this.topicKey(clusterId, clusterName);
        if (this.colorCache.has(key)) {
            return this.colorCache.get(key);
        }

        const numericId = Number(clusterId);
        const color = this.generateColor(Number.isFinite(numericId) ? numericId : 0);
        this.colorCache.set(key, color);
        if (normalized && !this.topicColorMap[normalized]) {
            this.topicColorMap[normalized] = color;
            this.saveTopicColorMap();
        }
        return color;
    }

    getAccent(type) {
        return this.accentColors[type] || this.accentColors.focus;
    }
}

const colorManager = new VectoriaColorManager();
const colorCache = colorManager.colorCache;
window.VectoriaColorManager = colorManager;
window.VECTORIA_COLOR_PALETTE = DARK24_BASE_PALETTE; // Export palette for reference

function generateClusterColor(clusterId) {
    const numericId = Number(clusterId);
    return colorManager.generateColor(Number.isFinite(numericId) ? numericId : 0);
}

function getClusterColor(clusterId, clusterName = null) {
    return colorManager.getColor(clusterId, clusterName);
}


function parseColorToRgb(color) {
    if (typeof color !== 'string') {
        return { r: 120, g: 120, b: 120 };
    }

    const trimmed = color.trim();

    const hexMatch = /^#?([a-f\d]{6})([a-f\d]{2})?$/i.exec(trimmed);
    if (hexMatch) {
        return {
            r: parseInt(hexMatch[1].slice(0, 2), 16),
            g: parseInt(hexMatch[1].slice(2, 4), 16),
            b: parseInt(hexMatch[1].slice(4, 6), 16)
        };
    }

    const rgbaMatch = /^rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+)\s*)?\)$/i.exec(trimmed);
    if (rgbaMatch) {
        return {
            r: Math.round(parseFloat(rgbaMatch[1])),
            g: Math.round(parseFloat(rgbaMatch[2])),
            b: Math.round(parseFloat(rgbaMatch[3]))
        };
    }

    return { r: 120, g: 120, b: 120 };
}

function applyAlphaToColor(color, alpha = 0.2) {
    const { r, g, b } = parseColorToRgb(color);
    const a = clamp(alpha, 0, 1);
    return `rgba(${r}, ${g}, ${b}, ${a})`;
}

function ensureConsistentColor(clusterId, providedColor = null, clusterName = null) {
    return colorManager.getColor(clusterId, clusterName, providedColor);
}

function getClusterAccent(type) {
    return colorManager.getAccent(type);
}

function getClusterName(clusterId) {
    if (clusterId === -1) {
        return 'Outlier';
    }
    // Check for custom name
    if (customClusterNames.has(clusterId)) {
        return customClusterNames.get(clusterId);
    }
    return `Cluster ${clusterId}`;
}

/**
 * Map a raw `cluster_label` metadata value ("Cluster 0", "Outlier", "noise")
 * to its display name, applying any custom/AI label. Returns the raw value
 * unchanged for anything that isn't a recognised cluster label.
 * Used by the Filters panel so the displayed name follows renames while the
 * underlying filter value stays raw.
 */
function clusterLabelDisplay(value) {
    const m = String(value).match(/^Cluster\s+(\d+)$/i);
    if (m) return getClusterName(parseInt(m[1], 10));
    if (/^(outlier|noise)$/i.test(String(value))) return 'Outlier';
    return value;
}
window.clusterLabelDisplay = clusterLabelDisplay;

function clearActiveClusterLabels() {
    customClusterNames.clear();
    clusterLabelProvenance.clear();
    _externalHandoffState = null;
    window.browserML?.pipeline?.customClusterLabels?.clear?.();
    window.__clusterLabelCache = null;
}
window.clearActiveClusterLabels = clearActiveClusterLabels;

function renameCluster(clusterId, newName) {
    if (clusterId === -1) {
        showToast('Cannot rename outlier cluster', 'warning');
        return;
    }

    const trimmedName = newName.trim();
    if (!trimmedName) {
        // Empty name = reset to default
        customClusterNames.delete(clusterId);
        clusterLabelProvenance.delete(clusterId);
        window.browserML?.pipeline?.removeCustomClusterLabel?.(clusterId);
    } else {
        if (!window.browserML?.pipeline?.setCustomClusterLabel?.(clusterId, trimmedName, 'manual')) {
            customClusterNames.set(clusterId, trimmedName);
        }
        clusterLabelProvenance.set(clusterId, { source: 'manual', updated_at: Date.now() });
    }

    refreshClusterDisplays();
    showToast('Cluster renamed', 'success');
}

function promptRenameCluster(clusterId) {
    if (clusterId === -1) {
        showToast('Cannot rename outlier cluster', 'warning');
        return;
    }

    const defaultClusterName = `Cluster ${clusterId}`;
    const hasCustomName = customClusterNames.has(clusterId);

    const modal = document.getElementById('cluster-rename-modal');
    const input = document.getElementById('cluster-rename-input');
    const defaultLabel = document.getElementById('cluster-rename-default');
    const confirmBtn = document.getElementById('cluster-rename-confirm');
    const cancelBtn = document.getElementById('cluster-rename-cancel');
    const cancelXBtn = document.getElementById('cluster-rename-cancel-x');
    const aiOne = document.getElementById('cluster-ai-label-one');
    const aiAll = document.getElementById('cluster-ai-label-all');
    const localRadio = document.querySelector('input[name="cluster-summarizer-mode"][value="local"]');
    const extRadio = document.getElementById('cluster-summarizer-external');
    const summarizerRadios = [...document.querySelectorAll('input[name="cluster-summarizer-mode"]')];
    const extHint = document.getElementById('cluster-summarizer-external-hint');
    const aiStatus = document.getElementById('cluster-ai-label-status');

    defaultLabel.textContent = defaultClusterName;
    input.value = hasCustomName ? customClusterNames.get(clusterId) : '';
    if (aiStatus) {
        const provenance = window.browserML?.pipeline?.getCustomClusterLabel?.(clusterId)
            || clusterLabelProvenance.get(clusterId);
        const source = provenance?.source;
        aiStatus.textContent = source ? `Label source: ${source === 'local' ? 'Local AI' : source === 'manual' ? 'Manual' : source}` : '';
    }
    syncSummarizerMcpAvailability();

    const closeModal = () => {
        modal.style.display = 'none';
        confirmBtn.removeEventListener('click', onConfirm);
        cancelBtn.removeEventListener('click', onCancel);
        cancelXBtn.removeEventListener('click', onCancel);
        modal.removeEventListener('click', onOverlay);
        document.removeEventListener('keydown', onKeydown);
        document.removeEventListener('vectoria:mcp-status', syncSummarizerMcpAvailability);
        document.removeEventListener('vectoria:mcp-state', syncSummarizerMcpAvailability);
        document.removeEventListener('vectoria:generation-mode-changed', syncSummarizerMcpAvailability);
        summarizerRadios.forEach(radio => radio.removeEventListener('change', syncSummarizerMcpAvailability));
        if (aiOne) aiOne.onclick = null;
        if (aiAll) aiAll.onclick = null;
    };

    const onConfirm = () => {
        renameCluster(clusterId, input.value);
        closeModal();
    };

    const onCancel = () => closeModal();

    const onOverlay = (e) => {
        if (e.target === modal) closeModal();
    };

    const onKeydown = (e) => {
        if (e.key === 'Escape') closeModal();
        if (e.key === 'Enter' && document.activeElement === input) onConfirm();
    };

    if (aiOne) {
        aiOne.onclick = async () => {
            // The top progress banner carries live feedback now; keep a tiny inline hint.
            if (aiStatus) aiStatus.textContent = 'Working… see the banner at the top of the page.';
            try {
                const mode = getSummarizerMode();
                const newLabel = await window.aiLabelSingleCluster(clusterId, mode);
                if (newLabel) {
                    input.value = newLabel;
                    if (aiStatus) aiStatus.textContent = `New label: "${newLabel}"`;
                } else if (mode === 'external') {
                    if (aiStatus) aiStatus.textContent = 'Instruction prepared — paste and send it in your AI client.';
                } else {
                    if (aiStatus) aiStatus.textContent = '';
                }
            } catch (e) {
                if (aiStatus) aiStatus.textContent = `Failed: ${e.message}`;
            }
        };
    }
    if (aiAll) {
        aiAll.onclick = async () => {
            if (aiStatus) aiStatus.textContent = 'Working… see the banner at the top of the page.';
            try {
                const summary = await window.aiLabelAllClusters(getSummarizerMode());
                if (aiStatus) aiStatus.textContent = summary.handoff
                    ? 'Instruction prepared — paste and send it in your AI client.'
                    : `Labelled ${summary.labelled}/${summary.total} clusters.`;
            } catch (e) {
                if (aiStatus) aiStatus.textContent = `Failed: ${e.message}`;
            }
        };
    }

    confirmBtn.addEventListener('click', onConfirm);
    cancelBtn.addEventListener('click', onCancel);
    cancelXBtn.addEventListener('click', onCancel);
    modal.addEventListener('click', onOverlay);
    document.addEventListener('keydown', onKeydown);
    document.addEventListener('vectoria:mcp-status', syncSummarizerMcpAvailability);
    document.addEventListener('vectoria:mcp-state', syncSummarizerMcpAvailability);
    document.addEventListener('vectoria:generation-mode-changed', syncSummarizerMcpAvailability);
    summarizerRadios.forEach(radio => radio.addEventListener('change', syncSummarizerMcpAvailability));

    clearVisualizationTransientState();
    modal.style.display = 'flex';
    input.focus();
    input.select();

    function syncSummarizerMcpAvailability() {
        const availability = getClusterLabelAvailability();
        if (localRadio) {
            const wrapper = localRadio.closest('label') || localRadio;
            localRadio.disabled = !availability.localReady;
            wrapper.style.opacity = availability.localReady ? '1' : '0.5';
            wrapper.title = availability.localReady
                ? ''
                : availability.localReason;
        }
        if (extRadio) {
            const wrapper = extRadio.closest('label') || extRadio;
            wrapper.style.display = '';
            wrapper.style.opacity = availability.externalReady ? '1' : '0.5';
            wrapper.title = availability.externalReady ? '' : availability.externalReason;
            extRadio.disabled = !availability.externalReady;
            if (window.__vectoriaGenerationMode === 'external' && availability.externalReady) {
                extRadio.checked = true;
            } else if (extRadio.checked && !availability.externalReady && availability.localReady && localRadio) {
                localRadio.checked = true;
            }
        }
        if (extHint) {
            extHint.style.display = '';
            extHint.textContent = availability.externalReady
                ? `Connected to ${getAIClientDisplayName()}. Vectoria copies an instruction for you to paste and send.`
                : availability.externalReason;
        }
        const external = getSummarizerMode() === 'external';
        const modeReady = external ? availability.externalReady : availability.localReady;
        const clientName = getAIClientDisplayName();
        if (aiOne) aiOne.innerHTML = external
            ? `<i class="fas fa-copy"></i> Prepare this cluster for ${clientName}`
            : '<i class="fas fa-wand-magic-sparkles"></i> Label this cluster';
        if (aiAll) aiAll.innerHTML = external
            ? `<i class="fas fa-copy"></i> Prepare all for ${clientName}`
            : '<i class="fas fa-list"></i> Label all clusters';
        if (aiOne) {
            aiOne.disabled = !modeReady;
            aiOne.title = modeReady ? '' : (external ? availability.externalReason : availability.localReason);
        }
        if (aiAll) {
            aiAll.disabled = !modeReady;
            aiAll.title = modeReady ? '' : (external ? availability.externalReason : availability.localReason);
        }
    }
}

// Cancellation flag for in-flight bulk labelling. Checked between clusters.
let _cancelClusterLabelling = false;
function cancelClusterLabelling() {
    _cancelClusterLabelling = true;
    if (_externalHandoffState) {
        const total = _externalHandoffState.ids.size;
        const index = _externalHandoffState.received.size;
        _externalHandoffState = null;
        emitLabelProgress({ phase: 'dismissed', index, total, labelled: index });
        return;
    }
    _externalHandoffState = null;
    window.browserML?.pipeline?.abortRAG?.('cluster-label');
}
window.cancelClusterLabelling = cancelClusterLabelling;

function emitLabelProgress(detail) {
    document.dispatchEvent(new CustomEvent('vectoria:cluster-label-progress', { detail }));
}

/**
 * Generate a label for a single cluster via the in-pipeline analysis service
 * using the local model. Returns the new label string (or '' on failure).
 */
async function aiLabelCluster(clusterId, summarizer = 'local') {
    const pipeline = window.browserML?.pipeline;
    if (!pipeline?.analysis) throw new Error('Analysis service unavailable');
    if (summarizer === 'external') {
        await startExternalClusterLabelHandoff([Number(clusterId)]);
        return '';
    }
    const result = await pipeline.analysis.summarizeCluster({
        cluster_id: clusterId,
        summarizer,
        persist_label: summarizer === 'local'
    });
    if (result?.error) throw new Error(result.error);
    if (summarizer === 'local' && result?.label) {
        // setCustomClusterLabel already mirrors into customClusterNames + dispatches event
        return result.label;
    }
    return '';
}

/**
 * Label one cluster and drive the persistent top progress banner.
 * Used by the per-cluster sparkle button in the filter list.
 */
async function aiLabelSingleCluster(clusterId, summarizer) {
    const mode = summarizer || getSummarizerMode();
    if (mode === 'external') {
        const availability = getClusterLabelAvailability();
        if (!availability.externalReady) throw new Error(availability.externalReason);
    }
    emitLabelProgress({ phase: 'start', index: 0, total: 1, cluster_id: clusterId });
    try {
        const pipeline = window.browserML?.pipeline;
        if (mode === 'local' && !pipeline?.rag) {
            throw new Error('Local AI models are not set up. Download them before labelling clusters.');
        }
        const result = mode === 'local'
            ? await pipeline.analysis.summarizeCluster({
                cluster_id: clusterId,
                summarizer: 'local',
                persist_label: true,
                onStatus: (status, progress) => {
                    if (status === 'loading-model' || status === 'model-progress') {
                        emitLabelProgress({ phase: 'model-loading', index: 0, total: 1, progress });
                    }
                }
            })
            : null;
        const label = mode === 'local' ? (result?.label || '') : await aiLabelCluster(clusterId, mode);
        if (mode === 'external') return '';
        emitLabelProgress({ phase: 'tick', index: 1, total: 1, cluster_id: clusterId, label });
        emitLabelProgress({ phase: 'done', index: 1, total: 1, labelled: label ? 1 : 0 });
        return label;
    } catch (e) {
        emitLabelProgress({ phase: 'error', index: 1, total: 1, cluster_id: clusterId, error: e.message });
        throw e;
    }
}

/**
 * Iterate every non-noise cluster sequentially, driving the progress banner.
 * Runs the local model. (External/MCP-AI labelling is AI-initiated: the connected
 * MCP client calls summarize_cluster + set_cluster_label over the bridge itself.)
 */
async function aiLabelAllClusters(summarizer) {
    const mode = summarizer || getSummarizerMode();
    if (mode === 'external') {
        const availability = getClusterLabelAvailability();
        if (!availability.externalReady) throw new Error(availability.externalReason);
    }
    const pipeline = window.browserML?.pipeline;
    if (!pipeline?.currentDataset) throw new Error('No dataset loaded');
    const clusters = pipeline.currentDataset.clusters || [];
    const unique = [...new Set(clusters)].filter(c => c !== -1).sort((a, b) => a - b);
    const datasetRef = pipeline.currentDataset;
    const datasetId = pipeline.currentDatasetId || datasetRef.id || null;

    _cancelClusterLabelling = false;
    let labelled = 0;
    let processed = 0;
    let failed = 0;
    emitLabelProgress({ phase: 'start', index: 0, total: unique.length });

    if (!unique.length) {
        emitLabelProgress({ phase: 'empty', index: 0, total: 0, labelled: 0 });
        return { labelled: 0, total: 0, empty: true };
    }

    if (mode === 'external') {
        return aiLabelAllClustersExternal(unique);
    }

    if (!pipeline.rag) throw new Error('Local AI models are not set up. Download them before labelling clusters.');
    const operationToken = pipeline.rag.beginOperation('cluster-label', { datasetId });

    try {
        for (const cid of unique) {
            if (_cancelClusterLabelling || pipeline.rag.shouldAbort) {
                emitLabelProgress({ phase: 'cancelled', index: processed, total: unique.length, labelled });
                return { labelled, total: unique.length, cancelled: true, failed };
            }
            if (pipeline.currentDataset !== datasetRef
                || String(pipeline.currentDatasetId || '') !== String(datasetId || '')) {
                throw new Error('The active dataset changed while clusters were being labelled.');
            }
            try {
                const res = await pipeline.analysis.summarizeCluster({
                    cluster_id: cid,
                    summarizer: mode,
                    persist_label: true,
                    operationToken,
                    onStatus: (status, progress) => {
                        if (status === 'loading-model' || status === 'model-progress') {
                            emitLabelProgress({ phase: 'model-loading', index: processed, total: unique.length, progress });
                        }
                    }
                });
                if (res?.label) labelled++;
                processed++;
                emitLabelProgress({
                    phase: 'tick', index: processed, total: unique.length,
                    cluster_id: cid, label: res?.label || null
                });
            } catch (e) {
                if (_cancelClusterLabelling || pipeline.rag.shouldAbort) {
                    emitLabelProgress({ phase: 'cancelled', index: processed, total: unique.length, labelled });
                    return { labelled, total: unique.length, cancelled: true, failed };
                }
                processed++;
                failed++;
                console.warn(`Cluster ${cid} labelling failed:`, e.message);
                emitLabelProgress({
                    phase: 'tick', index: processed, total: unique.length,
                    cluster_id: cid, error: e.message
                });
            }
        }
        emitLabelProgress({ phase: 'done', index: processed, total: unique.length, labelled, failed });
        return { labelled, total: unique.length, failed };
    } finally {
        pipeline.rag.endOperation(operationToken);
    }
}

function getSummarizerMode() {
    const selected = document.querySelector('input[name="cluster-summarizer-mode"]:checked')?.value
        || document.getElementById('cluster-summarizer-quick')?.value;
    if (selected === 'external' || window.__vectoriaGenerationMode === 'external') return 'external';
    return 'local';
}

function getClusterLabelAvailability() {
    const state = window.vectoriaMCP?.state || window.__vectoriaMCPState || {};
    let bridgeEnabled = false;
    try {
        bridgeEnabled = localStorage.getItem('vectoria_mcp_enabled') === 'true';
    } catch (_) {}

    const connected = state.connected === true && window.__mcpBridgeConnected === true;
    const compatible = state.compatible !== false;
    const externalReady = bridgeEnabled && connected && compatible;
    let externalReason = '';
    if (!bridgeEnabled) {
        externalReason = 'Enable MCP Bridge in Settings → MCP integration first.';
    } else if (!compatible) {
        externalReason = 'The local MCP relay is outdated. Reinstall Vectoria MCP and restart your AI client.';
    } else if (!connected) {
        externalReason = 'Open or restart an MCP-compatible AI client and wait for Vectoria to show Connected.';
    }

    const pipeline = window.browserML?.pipeline;
    const active = pipeline?.rag?.activeOperation || null;
    const localConfigured = window.browserML?.isReady === true && Boolean(pipeline?.rag);
    const localMode = window.__vectoriaGenerationMode !== 'external';
    const localReady = localMode && localConfigured && !pipeline?.isProcessing && !active;
    let localReason = '';
    if (!localMode) {
        localReason = 'Switch the answer workflow to Local browser model to use local AI labelling.';
    } else if (!localConfigured) {
        localReason = 'Download the local AI models before labelling clusters.';
    } else if (pipeline?.isProcessing) {
        localReason = 'Wait for data processing to finish before labelling clusters.';
    } else if (active) {
        localReason = `Local AI is currently ${pipeline.rag._operationLabel(active.owner)}.`;
    }

    return {
        bridgeEnabled,
        connected,
        compatible,
        externalReady,
        externalReason,
        localReady,
        localReason
    };
}

function getAIClientDisplayName() {
    const name = String(window.vectoriaMCP?.state?.clientName || '').trim();
    if (!name) return 'your AI client';
    return name
        .replace(/[-_]+/g, ' ')
        .replace(/\s+/g, ' ')
        .split(' ')
        .map(word => /^(ai|mcp|api|llm)$/i.test(word)
            ? word.toUpperCase()
            : word.charAt(0).toUpperCase() + word.slice(1))
        .join(' ');
}

async function aiLabelAllClustersExternal(clusterIds) {
    return startExternalClusterLabelHandoff(clusterIds);
}

async function startExternalClusterLabelHandoff(clusterIds) {
    const availability = getClusterLabelAvailability();
    if (!availability.externalReady) {
        throw new Error(availability.externalReason || 'Connect an MCP-compatible AI client before using AI client labelling.');
    }
    const clientName = getAIClientDisplayName();
    const instruction = `Use Vectoria MCP to label clusters ${clusterIds.join(', ')}. For each cluster, call summarize_cluster with summarizer="external", create a concise 3-5 word label from its exemplars and keywords, then call set_cluster_label. Do not label cluster -1. Report any failures.`;
    let copied = false;
    try {
        await navigator.clipboard.writeText(instruction);
        copied = true;
    } catch (_) {
        window.prompt(`Copy this instruction, then paste and send it in ${clientName}:`, instruction);
    }
    window.lastClusterLabelInstruction = instruction;
    const pipeline = window.browserML?.pipeline;
    _externalHandoffState = {
        ids: new Set(clusterIds.map(Number)),
        received: new Set(),
        clientName,
        datasetId: String(pipeline?.currentDatasetId || pipeline?.currentDataset?.id || ''),
        invalidated: false
    };
    emitLabelProgress({ phase: 'handoff', index: 0, total: clusterIds.length, clientName, connected: true, copied });
    return { labelled: 0, total: clusterIds.length, handoff: true };
}

var _externalHandoffState = null;

window.validateExternalClusterLabelTarget = (clusterId) => {
    if (!_externalHandoffState || !_externalHandoffState.ids.has(Number(clusterId))) {
        return { ok: true };
    }
    const pipeline = window.browserML?.pipeline;
    const currentDatasetId = String(pipeline?.currentDatasetId || pipeline?.currentDataset?.id || '');
    if (_externalHandoffState.invalidated || currentDatasetId !== _externalHandoffState.datasetId) {
        return {
            ok: false,
            error: 'The dataset changed after this cluster-labelling handoff started. Start a new handoff for the active dataset.'
        };
    }
    return { ok: true };
};

window.aiLabelCluster = aiLabelCluster;
window.aiLabelSingleCluster = aiLabelSingleCluster;
window.aiLabelAllClusters = aiLabelAllClusters;
window.getSummarizerMode = getSummarizerMode;

// React to AI-driven cluster label updates (from MCP set_cluster_label, etc.)
document.addEventListener('vectoria:cluster-labels-changed', (e) => {
    const { cluster_id, label, source } = e.detail || {};
    if (cluster_id !== undefined && label) {
        customClusterNames.set(Number(cluster_id), label);
        clusterLabelProvenance.set(Number(cluster_id), { source: source || 'mcp', updated_at: Date.now() });
    }
    if (_externalHandoffState && source !== 'manual' && _externalHandoffState.ids.has(Number(cluster_id))) {
        _externalHandoffState.received.add(Number(cluster_id));
        const total = _externalHandoffState.ids.size;
        const index = _externalHandoffState.received.size;
        const clientName = _externalHandoffState.clientName;
        emitLabelProgress({ phase: 'tick', index, total, cluster_id, label, handoff: true, clientName });
        if (index >= total) {
            emitLabelProgress({ phase: 'done', index, total, labelled: index, handoff: true, clientName });
            _externalHandoffState = null;
        }
    }
    refreshClusterDisplays();
});

document.addEventListener('vectoria:dataset-changed', () => {
    const pipeline = window.browserML?.pipeline;
    if (pipeline?.rag?.activeOperation?.owner === 'cluster-label') {
        _cancelClusterLabelling = true;
        pipeline.abortRAG?.('cluster-label');
    }
    if (_externalHandoffState) {
        _externalHandoffState.invalidated = true;
        emitLabelProgress({
            phase: 'error',
            index: _externalHandoffState.received.size,
            total: _externalHandoffState.ids.size,
            error: 'Dataset changed; cluster-label handoff cancelled.'
        });
    }
});

function refreshClusterDisplays() {
    // Refresh text list if visible
    if (typeof updateTextList === 'function' && window.__currentTextListPoints && window.__currentTextListPoints.length > 0) {
        updateTextList(window.__currentTextListPoints, { force: true });
    }

    // Refresh selected text details view if open
    const selectedTextView = document.getElementById('selected-text-view');
    if (selectedTextView && selectedTextView.style.display !== 'none' && lastSelectedTextPoint) {
        showTextDetails(lastSelectedTextPoint, lastSelectedTextIndex || 0, { suppressHighlight: true, preserveScroll: true });
    }

    // Refresh filter panel
    if (typeof updateMetadataUI === 'function') {
        updateMetadataUI();
    }

    // Refresh the active visualization immediately after manual or AI labels change.
    const visualizations = new Set([window.mainVisualization, window.renderer].filter(Boolean));
    for (const visualization of visualizations) {
        if (typeof visualization.updateClusterLabels === 'function') {
            visualization.updateClusterLabels();
        }
    }
}

// Filter by a specific cluster - programmatically select cluster_label filter and apply
function filterByCluster(clusterId) {
    // Build possible cluster label values (metadata stores "Outlier" for -1, "Cluster X" for others)
    const clusterLabelValue = clusterId === -1 ? 'Outlier' : `Cluster ${clusterId}`;

    // Try to find cluster_label filter first, then fall back to cluster filter
    let filterItem = document.querySelector('.metadata-filter-item[data-field="cluster_label"]');
    if (!filterItem) {
        filterItem = document.querySelector('.metadata-filter-item[data-field="cluster"]');
    }

    if (!filterItem) {
        showToast('Cluster filter not available', 'warning');
        return;
    }

    const filterType = filterItem.dataset.type;
    let found = false;

    // Handle checkbox-based filters (<=20 unique values)
    const checkboxes = filterItem.querySelectorAll('input[type="checkbox"]');
    if (checkboxes.length > 0) {
        // Clear all checkboxes first
        checkboxes.forEach(cb => {
            cb.checked = false;
        });

        // Find and check the matching checkbox
        checkboxes.forEach(cb => {
            const cbValue = cb.value;
            if (cbValue === clusterLabelValue || cbValue === String(clusterId)) {
                cb.checked = true;
                found = true;
            }
        });

        if (!found) {
            const availableValues = Array.from(checkboxes).map(cb => cb.value);
        }
    }

    // Handle select dropdown filters
    if (!found) {
        const selectEl = filterItem.querySelector('select');
        if (selectEl) {
            // Clear previous selection
            Array.from(selectEl.options).forEach(opt => opt.selected = false);

            // Find and select matching option
            Array.from(selectEl.options).forEach(opt => {
                if (opt.value === clusterLabelValue || opt.value === String(clusterId)) {
                    opt.selected = true;
                    found = true;
                }
            });

            if (!found) {
                const availableValues = Array.from(selectEl.options).map(opt => opt.value);
            }
        }
    }

    // Handle text input filters (>20 unique values - uses datalist)
    if (!found) {
        const textInput = filterItem.querySelector('input[type="text"]');
        if (textInput) {
            textInput.value = clusterLabelValue;
            found = true;
        }
    }

    if (!found) {
        showToast(`Cluster "${getClusterName(clusterId)}" not found in filters`, 'warning');
        return;
    }

    // Apply the filter
    if (typeof applyMetadataFilters === 'function') {
        applyMetadataFilters();
    }

    const clusterName = getClusterName(clusterId);
    showToast(`Filtered to: ${clusterName}`, 'success');
}

// Main initialization function
document.addEventListener('DOMContentLoaded', function() {
    initThemeToggle();

    // Setup bidirectional config sync between duplicate controls
    setupConfigSync();

    // Enforce initial tab state: show Upload only on first load
    try {
        const tabs = document.querySelectorAll('.tab-content');
        tabs.forEach(t => t.classList.remove('active'));
        const up = document.getElementById('upload-tab');
        const ex = document.getElementById('explore-tab');
        if (up) { up.classList.add('active'); up.style.display = 'block'; }
        if (ex) { ex.classList.remove('active'); ex.style.display = 'none'; }
        const sr = document.getElementById('search-results');
        if (sr) sr.style.display = 'none';
    } catch(e) { /* no-op */ }

    // Initialize tab navigation
    initTabNavigation();
    
    // Initialize CSV upload functionality
    initCSVUpload();
    
    // Initialize data exploration functionality
    initDataExploration();
    
    // Initialize ENHANCED search functionality with fast search as default
    initEnhancedSearchFunctionality();
    
    // Set up download buttons
    initializeDownloadButtons();
    
    // Set up warning when closing browser with processed data
    
    // Initialize settings functionality
    initializeSettingsUI();
    
    // Initialize modal functionality
    initializeModalHandlers();
    
    // Initialize setting restrictions
    initializeSettingRestrictions();
    
    // Initialize enhanced model downloads
    enhanceSettingsWithModelDownloads();
    
    // Initialize metadata detection and filtering
    initializeMetadataSystem();

    // Initialize per-search RAG metadata controls
    initializeRAGMetadataControls();

    // Note: Quick settings modal is initialized in fast-search.js when opened

    // Wire up global filter status bar
    setupFilterStatusBar();

    document.addEventListener('keydown', (event) => {
        if (event.key !== 'Escape' || event.defaultPrevented) return;
        const activeModal = [...document.querySelectorAll('[aria-modal="true"]')].some((modal) => (
            !modal.hidden && modal.style.display !== 'none' && window.getComputedStyle(modal).display !== 'none'
        ));
        if (activeModal) return;

        const consumed = window.VectoriaChat?.closeTopSurface?.()
            || window.VectoriaWorkspace?.handleEscape?.()
            || window.mainVisualization?.cancelActiveTool?.();
        if (!consumed) return;
        event.preventDefault();
        event.stopImmediatePropagation();
    });

    // Lightweight scroll performance toggle to reduce heavy effects during scroll
    initScrollPerfToggle();
});



// No "Leave site?" warning outside processing: datasets, cluster labels and Ask
// history are saved in IndexedDB and reopen from Recent datasets. The warning
// during processing lives in browser-integration.js.

// Scroll performance hints centralized in height-matcher.js
function initScrollPerfToggle() {
    let timer = null;
    let active = false;
    let raf = null;

    const onScroll = () => {
        if (raf) return;

        raf = requestAnimationFrame(() => {
            if (!active) {
                active = true;
                document.body.classList.add('scrolling');
            }
            clearTimeout(timer);
            timer = setTimeout(() => {
                active = false;
                document.body.classList.remove('scrolling');
            }, 100);
            raf = null;
        });
    };

    window.addEventListener('scroll', onScroll, { passive: true });
    document.addEventListener('scroll', onScroll, { passive: true, capture: true });
}

// Function to initialize tab navigation
function initTabNavigation() {
    const tabButtons = document.querySelectorAll('.tab-btn');
    tabButtons.forEach(button => {
        button.addEventListener('click', function() {
            const tabId = this.getAttribute('data-tab');
            activateTab(tabId);
        });
    });
}

// Function to activate a specific tab (can be called externally)
function activateTab(tabId) {
    const tabButtons = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');
    
    // Remove active class from all tabs and contents
    tabButtons.forEach(btn => btn.classList.remove('active'));
    tabContents.forEach(content => {
        content.classList.remove('active');
        content.style.display = 'none';
    });
    
    // Add active class to selected tab and content
    const targetBtn = document.querySelector(`[data-tab="${tabId}"]`);
    const targetContent = document.getElementById(tabId);
    
    if (targetBtn) {
        targetBtn.classList.add('active');
    }
    if (targetContent) {
        targetContent.classList.add('active');
        targetContent.style.display = tabId === 'explore-tab' ? 'flex' : 'block';
    }
    
    document.body.classList.toggle('explore-workbench-active', tabId === 'explore-tab');
    document.body.classList.toggle('upload-scrollable', tabId !== 'explore-tab');

    // Load data for the explore tab even if no button exists
    if (tabId === 'explore-tab') {
        window.VectoriaWorkspace?.refreshLayout?.();
        try { loadVisualizationData(); } catch (e) { console.error(e); }

        // IMPORTANT: Attach filter button handlers when explore tab becomes visible
        // This ensures the buttons work even though they're initially hidden
        setTimeout(() => {
            if (typeof attachFilterButtonHandlers === 'function') {
                attachFilterButtonHandlers();
            }
            if (typeof setupFilterStatusBar === 'function') {
                setupFilterStatusBar();
            }

            // Initialize pending visualization if we deferred it earlier
            if (window._pendingVisualizationData) {
                initializeEnhancedVisualization(window._pendingVisualizationData);
            }
        }, 100); // Small delay to ensure DOM is fully visible
    }
}

// Function to initialize CSV upload
function initCSVUpload() {
    const uploadForm = document.getElementById('csv-upload-form');
    const uploadError = document.getElementById('upload-error');
    const uploadSuccess = document.getElementById('upload-success');
    const uploadLoader = document.getElementById('upload-loader');
    const fileInput = document.getElementById('csv-file');
    const columnSelectionDiv = document.getElementById('column-selection');
    const processingSuccess = document.getElementById('processing-success');
    const processingError = document.getElementById('processing-error');
    const processBtn = document.getElementById('process-csv-btn');
    const customFileBtn = document.getElementById('custom-file-btn');
    const customFileName = document.getElementById('custom-file-name');

    // Custom file button click triggers hidden file input
    if (customFileBtn) {
        customFileBtn.addEventListener('click', function() {
            if (!fileInput.disabled) {
                fileInput.click();
            }
        });
    }

    // Update file name display when file is selected
    if (fileInput && customFileName) {
        fileInput.addEventListener('change', function() {
            if (this.files && this.files.length > 0) {
                customFileName.textContent = this.files[0].name;
                customFileName.classList.add('has-file');
            } else {
                customFileName.textContent = 'CSV, Excel, JSON, TXT';
                customFileName.classList.remove('has-file');
            }
        });
    }

    // Click anywhere on the drop zone to open file picker
    const fileDropZone = document.querySelector('.file-drop-zone');
    if (fileDropZone && fileInput) {
        fileDropZone.addEventListener('click', function(e) {
            if (e.target.closest('.file-browse-link')) return; // let the browse link handle its own click
            if (!fileInput.disabled) {
                fileInput.click();
            }
        });
    }

    // Drag-and-drop support on the file input wrapper
    const dropZone = document.querySelector('.custom-file-input-wrapper');
    if (dropZone && fileInput) {
        const acceptedExts = ['.csv', '.xlsx', '.xls', '.json', '.txt'];

        dropZone.addEventListener('dragover', function(e) {
            e.preventDefault();
            dropZone.classList.add('drag-over');
        });

        dropZone.addEventListener('dragenter', function(e) {
            e.preventDefault();
            dropZone.classList.add('drag-over');
        });

        dropZone.addEventListener('dragleave', function(e) {
            e.preventDefault();
            dropZone.classList.remove('drag-over');
        });

        dropZone.addEventListener('drop', function(e) {
            e.preventDefault();
            dropZone.classList.remove('drag-over');

            if (fileInput.disabled) return;

            const file = e.dataTransfer.files[0];
            if (!file) return;

            const ext = '.' + file.name.split('.').pop().toLowerCase();
            if (!acceptedExts.includes(ext)) {
                if (typeof showToast === 'function') {
                    showToast('Unsupported file type. Accepted: CSV, Excel, JSON, TXT', 'error');
                }
                return;
            }

            const dt = new DataTransfer();
            dt.items.add(file);
            fileInput.files = dt.files;
            fileInput.dispatchEvent(new Event('change', { bubbles: true }));
        });
    }

    // Define the reset function
    function resetUploadForm() {
        fileInput.value = '';
        if (customFileName) {
            customFileName.textContent = 'No file selected';
            customFileName.classList.remove('has-file');
        }

        // Restore no-scroll initial state
        document.body.classList.remove('upload-scrollable');

        uploadError.style.display = 'none';
        uploadSuccess.style.display = 'none';
        uploadLoader.style.display = 'none';
        columnSelectionDiv.style.display = 'none';
        processingSuccess.style.display = 'none';
        processingError.style.display = 'none';
        
        processBtn.disabled = true;
        delete processBtn.dataset.filepath;
        
        const columnSelect = document.getElementById('text-column-select');
        columnSelect.innerHTML = '<option value="">Select a column...</option>';
        
        const sampleDataTable = document.getElementById('sample-data-table');
        sampleDataTable.innerHTML = '';
        document.getElementById('sample-data-container').style.display = 'none';

        const statsPanel = document.getElementById('data-stats-panel');
        if (statsPanel) statsPanel.style.display = 'none';
    }
    window.resetUploadForm = resetUploadForm;

    uploadForm.addEventListener('submit', function(e) {
        e.preventDefault();

        // Reset previous states before new upload attempt
        uploadError.style.display = 'none';
        uploadSuccess.style.display = 'none';
        columnSelectionDiv.style.display = 'none';
        processingSuccess.style.display = 'none';
        processingError.style.display = 'none';

        const file = fileInput.files[0];
        
        if (!file) {
            uploadError.textContent = 'Please select a file to upload.';
            uploadError.style.display = 'block';
            return;
        }
        
        // Hide error and show loader
        uploadError.style.display = 'none';
        uploadSuccess.style.display = 'none';
        uploadLoader.style.display = 'block';
        
        // Create FormData and send request
        const formData = new FormData();
        formData.append('file', file);
        
        fetch('/api/csv_columns', {
            method: 'POST',
            body: formData
        })
        .then(response => {
            if (!response.ok) {
                return response.json().then(data => {
                    throw new Error(data.error || 'Error uploading file');
                });
            }
            return response.json();
        })
        .then(data => {
            // Hide loader
            uploadLoader.style.display = 'none';

            // Show success feedback
            uploadSuccess.innerHTML = '<i class="fas fa-check-circle"></i> File loaded — select a text column below to continue.';
            uploadSuccess.style.display = 'block';

            // Enable scrolling now that content overflows
            document.body.classList.add('upload-scrollable');

            // Show column selection form
            columnSelectionDiv.style.display = 'block';

            // Populate data statistics panel
            populateDataStats(data);

            // Populate column select dropdown
            populateColumnSelect(data.columns);

            // Display sample data
            displaySampleData(data.sample_data);

            // Keep process button disabled until column is selected
            processBtn.disabled = true;

            // Scroll to the column selection section
            setTimeout(() => {
                columnSelectionDiv.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }, 100);
        })
        .catch(error => {
            // Hide loader
            uploadLoader.style.display = 'none';
            
            // Show error
            uploadError.textContent = error.message;
            uploadError.style.display = 'block';
            console.error('Upload error:', error);
            processBtn.disabled = true;
        });
    });
    
    // Process CSV button
    processBtn.addEventListener('click', function() {
        const textColumn = document.getElementById('text-column-select').value;
        
        if (!textColumn) {
            processingError.textContent = 'Please select a text column to analyze.';
            processingError.style.display = 'block';
            return;
        }
        
        // Hide previous messages and show loader
        processingError.style.display = 'none';
        processingSuccess.style.display = 'none';
        document.getElementById('processing-loader').style.display = 'block';
        
        // Disable button during processing
        processBtn.disabled = true;
        
        // Get advanced parameters
        const umapParams = {
            n_neighbors: parseInt(document.getElementById('umap-n-neighbors').value, 10) || 15,
            min_dist: parseFloat(document.getElementById('umap-min-dist').value) || 0.1,
            metric: document.getElementById('umap-metric').value || 'cosine'
        };
        
        const hdbscanParams = {
            min_cluster_size: parseInt(document.getElementById('hdbscan-min-cluster-size')?.value, 10) || 5,
            min_samples: parseInt(document.getElementById('hdbscan-min-samples')?.value, 10) || 5
        };
        
        // Send processing request
        fetch('/api/process_csv', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                text_column: textColumn,
                umap_params: umapParams,
                hdbscan_params: hdbscanParams
            })
        })
        .then(response => {
            if (!response.ok) {
                return response.json().then(data => {
                    throw new Error(data.error || 'Error processing file');
                });
            }
            return response.json();
        })
        .then(data => {
            // Hide loader
            document.getElementById('processing-loader').style.display = 'none';
            
            // Show success message
            const processedRows = Number(data.rows ?? data.num_documents);
            const generatedChunks = Number(data.num_chunks);
            const processingSeconds = Number(data.processing_time);
            processingSuccess.innerHTML = `
                <strong>Processing completed successfully!</strong><br>
                • Processed ${Number.isFinite(processedRows) ? Math.max(0, processedRows) : 0} rows using column: <strong>${escapeHtml(data.text_column || 'text')}</strong><br>
                • Generated ${Number.isFinite(generatedChunks) ? Math.max(0, generatedChunks) : 0} text chunks<br>
                • Created ${data.has_visualization ? 'interactive visualization' : 'embeddings only'}<br>
                ${Number.isFinite(processingSeconds) && processingSeconds > 0 ? `• Processing time: ${processingSeconds.toFixed(2)}s` : ''}
            `;
            processingSuccess.style.display = 'block';
            
            // Re-enable button
            processBtn.disabled = false;

            // Enable export dataset button now that data is processed
            const exportDatasetBtn = document.getElementById('export-dataset-btn');
            if (exportDatasetBtn) {
                exportDatasetBtn.disabled = false;
            }

            // Clear current visualization data to force reload
            currentVisualizationData = null;
            window.currentVisualizationData = null;

            // Show processing summary modal then transition to Explore
            showProcessingSummaryModal(data);
            showToast('File processed successfully! Preparing Explore…', 'success');
            
        })
        .catch(error => {
            // Hide loader
            document.getElementById('processing-loader').style.display = 'none';
            
            // Show error
            processingError.textContent = error.message;
            processingError.style.display = 'block';
            
            // Re-enable button
            processBtn.disabled = false;
            
            console.error('Processing error:', error);
        });
    });
}

// Reveal Explore tab button and navigate with fade-in animation
// Show modal with processing summary and then transition to Explore
function showProcessingSummaryModal(data) {
    const modal = document.getElementById('processing-summary-modal');
    const content = document.getElementById('processing-summary-content');
    if (!modal || !content) {
        // Fallback: transition automatically after 5 seconds
        setTimeout(() => transitionToExplore(), 5000);
        return;
    }

    // Debug: Log the data to see what we're receiving
    // Extract data with fallbacks
    const finiteOr = (value, fallback = 0) => {
        const numeric = Number(value);
        return Number.isFinite(numeric) ? numeric : fallback;
    };
    const numDocuments = finiteOr(data.numDocuments ?? data.num_documents ?? data.rows, '—');
    const numClusters = finiteOr(data.numClusters ?? data.num_clusters, '—');
    const emptyRowCount = Math.max(0, finiteOr(data.emptyRowCount, 0));
    const duplicateCount = Math.max(0, finiteOr(data.duplicateCount ?? data.duplicatesRemoved, 0));
    const fileName = data.fileName || data.filename || '—';
    const textCol = data.textColumn || data.text_column || '—';
    
    // Extract timing data
    const timings = data.timings || {};
    const totalTime = Math.max(0, finiteOr(timings.total ?? data.processing_time, 0));
    const embeddingTime = Math.max(0, finiteOr(timings.embedding, 0));
    const umapTime = Math.max(0, finiteOr(timings.umap, 0));
    const clusteringTime = Math.max(0, finiteOr(timings.clustering, 0));
    const indexingTime = Math.max(0, finiteOr(timings.indexing, 0));
    
    const timingValue = (value) => (value > 0 ? `${value.toFixed(2)}s` : '—');

    content.innerHTML = `
        <div class="processing-summary-card">
            <header class="processing-summary-header">
                <span class="processing-summary-icon" aria-hidden="true">
                    <svg class="processing-summary-icon-graphic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M20 6L9 17l-5-5"></path>
                    </svg>
                </span>
                <div class="processing-summary-heading">
                    <h2>Processing Complete</h2>
                    <p class="processing-summary-subtitle">The dataset is structured and ready for exploration.</p>
                </div>
            </header>

            <section class="processing-summary-metrics">
                <article class="processing-summary-stat">
                    <span class="processing-summary-label">Documents</span>
                    <span class="processing-summary-value">${numDocuments}</span>
                </article>
                <article class="processing-summary-stat">
                    <span class="processing-summary-label">Clusters</span>
                    <span class="processing-summary-value">${numClusters}</span>
                </article>
                <article class="processing-summary-stat">
                    <span class="processing-summary-label">Total Time</span>
                    <span class="processing-summary-value">${totalTime.toFixed(2)}s</span>
                </article>
            </section>

            <section class="processing-summary-section">
                <h3 class="processing-summary-section-title">
                    <span class="processing-summary-section-icon" aria-hidden="true">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
                            <circle cx="12" cy="12" r="9"></circle>
                            <path d="M12 7v5l3 2"></path>
                        </svg>
                    </span>
                    Processing Timeline
                </h3>
                <dl class="processing-summary-timings">
                    <div class="processing-summary-timing">
                        <dt>Embeddings</dt>
                        <dd>${timingValue(embeddingTime)}</dd>
                    </div>
                    <div class="processing-summary-timing">
                        <dt>Indexing</dt>
                        <dd>${timingValue(indexingTime)}</dd>
                    </div>
                    <div class="processing-summary-timing">
                        <dt>UMAP</dt>
                        <dd>${timingValue(umapTime)}</dd>
                    </div>
                    <div class="processing-summary-timing">
                        <dt>HDBSCAN Clustering</dt>
                        <dd>${timingValue(clusteringTime)}</dd>
                    </div>
                </dl>
            </section>

            <section class="processing-summary-meta">
                <div class="processing-summary-meta-row">
                    <span class="processing-summary-meta-label">File</span>
                    <span class="processing-summary-meta-value">${escapeHtml(fileName)}</span>
                </div>
                <div class="processing-summary-meta-row">
                    <span class="processing-summary-meta-label">Text Column</span>
                    <span class="processing-summary-meta-value">${escapeHtml(textCol)}</span>
                </div>
            </section>

            ${emptyRowCount > 0 ? `
                <section class="processing-summary-note processing-summary-note--attention">
                    <span class="processing-summary-note-icon" aria-hidden="true">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
                            <path d="M12 9v4"></path>
                            <path d="M12 17h.01"></path>
                            <path d="M10.29 3.86 1.82 18a1 1 0 0 0 .86 1.5h18.64a1 1 0 0 0 .86-1.5L13.71 3.86a1 1 0 0 0-1.72 0Z"></path>
                        </svg>
                    </span>
                    <div>
                        <p class="processing-summary-note-title">Dropped Rows</p>
                        <p class="processing-summary-note-body">
                            ${emptyRowCount} row${emptyRowCount !== 1 ? 's were' : ' was'} skipped because the selected column contained no text.
                        </p>
                    </div>
                </section>
            ` : ''}

            ${duplicateCount > 0 ? `
                <section class="processing-summary-note">
                    <span class="processing-summary-note-icon" aria-hidden="true">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
                            <rect x="3" y="3" width="7" height="7" rx="1"></rect>
                            <rect x="14" y="14" width="7" height="7" rx="1"></rect>
                            <path d="M7 14h10"></path>
                            <path d="M7 10v4"></path>
                            <path d="M17 10v4"></path>
                        </svg>
                    </span>
                    <div>
                        <p class="processing-summary-note-title">Repeated Text</p>
                        <p class="processing-summary-note-body">
                            ${duplicateCount} row${duplicateCount !== 1 ? 's repeat' : ' repeats'} another row's text. All rows were kept, so counts stay accurate.
                        </p>
                    </div>
                </section>
            ` : ''}

            <footer class="processing-summary-footer">
                <p class="processing-summary-countdown">
                    Continuing to Explore in <span id="countdown-seconds">10</span> seconds...
                </p>
            </footer>
        </div>
    `;

    // Open modal with animation
    clearVisualizationTransientState();
    modal.style.display = 'flex';
    document.body.classList.add('modal-open');
    setTimeout(() => modal.classList.add('modal-visible'), 10);

    // Countdown timer (10 seconds)
    let countdown = 10;
    const countdownEl = document.getElementById('countdown-seconds');
    
    if (modal.__countdownInterval) clearInterval(modal.__countdownInterval);
    if (modal.__autoTimer) clearTimeout(modal.__autoTimer);
    
    modal.__countdownInterval = setInterval(() => {
        countdown--;
        if (countdownEl) {
            countdownEl.textContent = countdown;
        }
        if (countdown <= 0) {
            clearInterval(modal.__countdownInterval);
        }
    }, 1000);

    // Auto-continue after 10 seconds
    modal.__autoTimer = setTimeout(() => {
        if (modal.classList.contains('modal-visible')) {
            clearInterval(modal.__countdownInterval);
            closeProcessingSummaryModal(() => transitionToExplore());
        }
    }, 10000);
}

function closeProcessingSummaryModal(afterCloseCb = null) {
    const modal = document.getElementById('processing-summary-modal');
    if (!modal) return;
    
    // Clear any running timers
    if (modal.__countdownInterval) {
        clearInterval(modal.__countdownInterval);
        modal.__countdownInterval = null;
    }
    if (modal.__autoTimer) {
        clearTimeout(modal.__autoTimer);
        modal.__autoTimer = null;
    }
    
    modal.classList.remove('modal-visible');
    setTimeout(() => {
        modal.style.display = 'none';
        document.body.classList.remove('modal-open');
        if (typeof afterCloseCb === 'function') afterCloseCb();
    }, 300);
}

function transitionToExplore() {
    const uploadSection = document.getElementById('upload-tab');
    if (!uploadSection) {
        activateTab('explore-tab');
        return;
    }
    // If already not active, just show explore
    if (!uploadSection.classList.contains('active')) {
        activateTab('explore-tab');
        return;
    }
    // Animate upload section out, then show explore (which fades in via CSS)
    let switched = false;
    const onAnimEnd = () => {
        uploadSection.removeEventListener('animationend', onAnimEnd);
        // Now swap to explore
        if (!switched) {
            switched = true;
            activateTab('explore-tab');
        }
        // Clean up the class for next time
        uploadSection.classList.remove('fade-out-up');
    };
    uploadSection.addEventListener('animationend', onAnimEnd);
    uploadSection.classList.add('fade-out-up');
    // Fallback in case animationend doesn't fire
    setTimeout(() => {
        if (!switched) {
            switched = true;
            activateTab('explore-tab');
            uploadSection.classList.remove('fade-out-up');
        }
    }, 700);
}

// Function to populate data statistics panel
function populateDataStats(data) {
    const panel = document.getElementById('data-stats-panel');
    if (!panel) return;

    const numRows = data.num_rows || (data.sample_data ? '~' + data.sample_data.length : '--');
    const numCols = data.columns ? data.columns.length : '--';
    const fileType = data.file_type ? data.file_type.toUpperCase() : '--';
    const fileName = data.filename || '--';

    const statRows = document.getElementById('stat-rows');
    const statCols = document.getElementById('stat-columns');
    const statType = document.getElementById('stat-file-type');
    const statName = document.getElementById('stat-file-name');

    if (statRows) statRows.textContent = typeof numRows === 'number' ? numRows.toLocaleString() : numRows;
    if (statCols) statCols.textContent = numCols;
    if (statType) statType.textContent = fileType;
    if (statName) statName.textContent = fileName;

    // Show large file warning if > 100MB
    const warningEl = document.getElementById('large-file-warning');
    if (warningEl) {
        warningEl.style.display = (data.file_size && data.file_size > 100 * 1024 * 1024) ? 'flex' : 'none';
    }

    // Summary line
    const summaryEl = document.getElementById('data-stats-summary');
    if (summaryEl && data.column_stats) {
        const textCols = data.column_stats.filter(c => c.type === 'text').length;
        const numCols = data.column_stats.filter(c => c.type === 'numeric').length;
        const mixedCols = data.column_stats.filter(c => c.type === 'mixed').length;
        const emptyCols = data.column_stats.filter(c => c.type === 'empty').length;
        const missingCols = data.column_stats.filter(c => c.fillRate < 1).length;

        let parts = [];
        if (textCols > 0) parts.push(`${textCols} text`);
        if (numCols > 0) parts.push(`${numCols} numeric`);
        if (mixedCols > 0) parts.push(`${mixedCols} mixed`);
        if (emptyCols > 0) parts.push(`${emptyCols} empty`);

        let html = parts.join(', ') + ' column' + (data.column_stats.length !== 1 ? 's' : '');
        if (missingCols > 0) {
            html += ` &middot; ${missingCols} with missing values`;
        }
        if (data.duplicate_count > 0) {
            html += `<div class="data-stats-duplicates"><i class="fas fa-copy"></i> ${data.duplicate_count.toLocaleString()} duplicate row${data.duplicate_count !== 1 ? 's' : ''} detected</div>`;
        }
        summaryEl.innerHTML = html;
        summaryEl.style.display = 'block';
    }

    // Column details table
    const detailsEl = document.getElementById('data-column-details');
    const tableBody = document.querySelector('#data-column-table tbody');
    if (detailsEl && tableBody && data.column_stats) {
        tableBody.innerHTML = '';
        data.column_stats.forEach(col => {
            const tr = document.createElement('tr');

            // Column name
            const tdName = document.createElement('td');
            tdName.textContent = col.name;
            tdName.style.fontWeight = '500';
            tr.appendChild(tdName);

            // Type badge
            const tdType = document.createElement('td');
            tdType.innerHTML = `<span class="col-type-badge col-type-${col.type}">${col.type}</span>`;
            tr.appendChild(tdType);

            // Fill rate
            const tdFill = document.createElement('td');
            const pct = Math.round(col.fillRate * 100);
            const fillClass = pct < 50 ? 'low' : pct < 90 ? 'mid' : '';
            tdFill.innerHTML = `<span class="fill-rate-bar"><span class="fill-rate-bar-track"><span class="fill-rate-bar-fill ${fillClass}" style="width:${pct}%"></span></span>${pct}%</span>`;
            tr.appendChild(tdFill);

            // Unique count
            const tdUnique = document.createElement('td');
            tdUnique.textContent = col.uniqueCount != null ? col.uniqueCount.toLocaleString() : '--';
            tr.appendChild(tdUnique);

            // Details
            const tdDetails = document.createElement('td');
            let details = [];
            if (col.textStats) {
                details.push(`len: ${col.textStats.minLen}–${col.textStats.maxLen}, avg ${col.textStats.avgLen}`);
            }
            if (col.numericStats) {
                details.push(`${col.numericStats.min}–${col.numericStats.max}, μ ${col.numericStats.mean}, med ${col.numericStats.median}`);
            }
            tdDetails.textContent = details.join(' | ') || '—';
            tdDetails.style.color = 'var(--text-muted)';
            tdDetails.style.fontSize = '11px';
            tr.appendChild(tdDetails);

            tableBody.appendChild(tr);
        });
        detailsEl.style.display = 'block';
    }

    panel.style.display = 'block';
}

// Function to populate column select dropdown
function populateColumnSelect(columns) {
    const select = document.getElementById('text-column-select');
    select.innerHTML = '<option value="">Select a column...</option>';
    select.classList.remove('has-selection');

    columns.forEach(column => {
        const option = document.createElement('option');
        option.value = column;
        option.textContent = column;
        select.appendChild(option);
    });

    // Add change listener for selection styling and process button state
    select.addEventListener('change', function() {
        const processBtn = document.getElementById('process-csv-btn');
        if (this.value) {
            this.classList.add('has-selection');
            processBtn.disabled = false;
            processBtn.classList.add('ready-to-process');
        } else {
            this.classList.remove('has-selection');
            processBtn.disabled = true;
            processBtn.classList.remove('ready-to-process');
        }
    });
}

// Function to display sample data
function displaySampleData(sampleData) {
    const container = document.getElementById('sample-data-container');
    const table = document.getElementById('sample-data-table');
    
    if (!sampleData || sampleData.length === 0) {
        container.style.display = 'none';
        return;
    }
    
    // Create table HTML
    const columns = Object.keys(sampleData[0]);
    let html = '<table class="sample-table-content"><thead><tr>';
    
    // Table headers
    columns.forEach(column => {
        html += `<th>${escapeHtml(column)}</th>`;
    });
    html += '</tr></thead><tbody>';
    
    // Table rows
    sampleData.forEach(row => {
        html += '<tr>';
        columns.forEach(column => {
            let cellValue = row[column] || '';
            // Truncate long values
            if (typeof cellValue === 'string' && cellValue.length > 100) {
                cellValue = cellValue.substring(0, 100) + '...';
            }
            html += `<td>${escapeHtml(String(cellValue))}</td>`;
        });
        html += '</tr>';
    });
    
    html += '</tbody></table>';
    table.innerHTML = html;
    container.style.display = 'block';
}

// Function to initialize data exploration
function initDataExploration() {
    // This will be called when the explore tab is activated
}

// Legacy backend loader retained for compatibility/debugging. The active
// WebGL loader is declared later in this file.
function loadLegacyVisualizationData() {
    if (currentVisualizationData) {
        initializeVisualization(currentVisualizationData);
        return;
    }
    
    const loader = document.getElementById('loader');
    const errorDiv = document.getElementById('visualization-error');
    const noDataDiv = document.getElementById('no-data-message');
    
    // Show loader
    loader.style.display = 'block';
    errorDiv.style.display = 'none';
    noDataDiv.style.display = 'none';
    
    fetch('/api/visualization_data')
        .then(response => {
            if (!response.ok) {
                return response.json().then(data => {
                    throw new Error(data.error || 'Failed to load visualization data');
                });
            }
            return response.json();
        })
        .then(data => {
            loader.style.display = 'none';
        currentVisualizationData = data;
        window.currentVisualizationData = data; // Make available globally for fast search
        unlockTextList('filter update');
        unlockTextList('visualization reset');
            unlockTextList('visualization data loaded');
            initializeVisualization(data);
        })
        .catch(error => {
            loader.style.display = 'none';
            
            if (error.message.includes('No processed data')) {
                noDataDiv.style.display = 'block';
            } else {
                errorDiv.textContent = error.message;
                errorDiv.style.display = 'block';
            }
            
            console.error('Visualization data error:', error);
        });
}

// Enhanced visualization initialization with fast search integration
function initializeVisualization(data) {
    if (!data || !data.points || data.points.length === 0) {
        const noData = document.getElementById('no-data-message');
        if (noData) noData.style.display = 'block';
        return;
    }

    // Route to enhanced WebGL-capable initializer with Canvas fallback
    try {
        initializeEnhancedVisualization(data);

        // Update text list
        updateTextList(data.points);

        // Initialize fast search with visualization data (deferred)
        if (window.initializeFastSearch) {
            setTimeout(() => {
                window.initializeFastSearch(data.points);
            }, 100);
        }
    } catch (error) {
        console.error('Error initializing visualization:', error);
        const vizError = document.getElementById('visualization-error');
        if (vizError) {
            vizError.textContent = 'Error initializing visualization';
            vizError.style.display = 'block';
        }
    }
}

const TEXT_LIST_BATCH_SIZE = 100;
let textListDisplayedCount = 0;
let textListObserver = null;
let textListDelegationReady = false;

function announceTextListCount() {
    const total = window.__currentTextListPoints?.length || 0;
    const displayed = Math.min(textListDisplayedCount, total);
    const live = document.getElementById('workspace-live-status');
    if (live) live.textContent = `Showing ${displayed.toLocaleString()} of ${total.toLocaleString()} documents`;
}

function setupTextListDelegation(container) {
    if (textListDelegationReady) return;
    textListDelegationReady = true;
    const activateRow = (event) => {
        const item = event.target.closest('.text-item');
        if (!item || !container.contains(item)) return;
        const listIndex = Number(item.dataset.listIndex);
        const point = window.__currentTextListPoints?.[listIndex];
        if (!point) return;
        const badge = event.target.closest('.cluster-badge-filter');
        if (badge) {
            event.stopPropagation();
            filterByCluster(point.cluster);
            return;
        }
        showTextDetails(point, Number(item.dataset.index));
    };
    container.addEventListener('click', activateRow);
    container.addEventListener('keydown', (event) => {
        if (event.key !== 'Enter' && event.key !== ' ') return;
        if (!event.target.closest('.text-item')) return;
        event.preventDefault();
        activateRow(event);
    });
    document.getElementById('text-list-load-more')?.addEventListener('click', renderNextTextListBatch);
}

function renderNextTextListBatch() {
    const container = document.getElementById('text-list');
    const points = window.__currentTextListPoints || [];
    if (!container || textListDisplayedCount >= points.length) return;
    container.setAttribute('aria-busy', 'true');
    try {
        container.querySelector('#text-list-sentinel')?.remove();
        const end = Math.min(points.length, textListDisplayedCount + TEXT_LIST_BATCH_SIZE);
        const fragment = document.createDocumentFragment();
        for (let index = textListDisplayedCount; index < end; index += 1) {
            fragment.appendChild(renderTextListItem(points[index], index));
        }
        textListDisplayedCount = end;
        container.appendChild(fragment);

        const pagination = document.getElementById('text-list-pagination');
        const hasMore = textListDisplayedCount < points.length;
        // IntersectionObserver advances the list automatically. The button is
        // only exposed as a keyboard-safe fallback when observers are absent.
        if (pagination) pagination.hidden = !hasMore || Boolean(textListObserver);
        if (hasMore) {
            const sentinel = document.createElement('span');
            sentinel.id = 'text-list-sentinel';
            sentinel.setAttribute('aria-hidden', 'true');
            container.appendChild(sentinel);
            textListObserver?.observe(sentinel);
        }
        announceTextListCount();
    } finally {
        container.setAttribute('aria-busy', 'false');
    }
}

function setupTextListObserver(container) {
    textListObserver?.disconnect();
    if (!('IntersectionObserver' in window)) return;
    textListObserver = new IntersectionObserver((entries) => {
        if (entries.some((entry) => entry.isIntersecting)) renderNextTextListBatch();
    }, { root: container, rootMargin: '160px 0px' });
}

// Function to update text list
function updateTextList(points, options = {}) {
    const { force = false } = options;
    if (!force && window.__textListLock === 'lasso') {
        return;
    }
    if (force) {
        unlockTextList('forced update');
    }

    const container = document.getElementById('text-list');
    if (!container) return;

    updateTextContentCount(points ? points.length : 0);
    window.__currentTextListPoints = Array.isArray(points) ? points : [];

    // Update export button visibility (only shown for full unfiltered dataset)
    updateExportButtonVisibility();

    container.innerHTML = '';
    container.scrollTop = 0;
    textListDisplayedCount = 0;
    setupTextListDelegation(container);
    setupTextListObserver(container);
    renderNextTextListBatch();
}

function updateTextContentCount(count) {
    const label = document.getElementById('text-content-count');
    if (!label) return;
    const total = typeof count === 'number' && count >= 0 ? count : 0;
    label.textContent = `(${total})`;
}

// Render a single text list item element with improved performance
function renderTextListItem(point, index) {
    const item = document.createElement('div');
    item.className = 'text-item';
    item.setAttribute('role', 'button');
    item.setAttribute('tabindex', '0');
    const originalIndex = (typeof point.index === 'number') ? point.index : index;
    item.dataset.index = originalIndex;
    item.dataset.listIndex = index;
    item.dataset.clusterId = point.cluster;

    const clusterColor = ensureConsistentColor(point.cluster, point.cluster_color, point.cluster_name);
    const clusterBadgeColor = applyAlphaToColor(clusterColor, 0.18);
    // Use getClusterName() to support custom names
    const clusterName = getClusterName(point.cluster);
    const clusterId = point.cluster;

    // Add keywords if available
    let keywordText = '';
    const keywordPreview = (point.cluster_keywords_viz && point.cluster_keywords_viz.length > 0)
        ? point.cluster_keywords_viz
        : (point.cluster_keywords || []);
    if (keywordPreview && keywordPreview.length > 0) {
        keywordText = ` • ${keywordPreview.slice(0, 3).join(', ')}`;
    }

    const metadataPreviewItems = buildMetadataPreviewItems(point);
    const metadataPreviewHtml = metadataPreviewItems
        ? `<div class="text-item-metadata-preview">${metadataPreviewItems}</div>`
        : '';

    // Create proper HTML structure with fixed layout
    item.innerHTML = `
        <div class="text-item-header">
            <span class="text-item-number">Item ${index + 1}</span>
            <span class="text-item-cluster cluster-badge-filter"
                  data-cluster-id="${clusterId}"
                  style="--cluster-color: ${clusterColor}; --cluster-tint: ${clusterBadgeColor}; cursor: pointer;"
                  title="Click to filter by this cluster">
                ${escapeHtml(clusterName)}${escapeHtml(keywordText)}
            </span>
        </div>
        <div class="text-item-content">
            ${point.text ? escapeHtml(point.text.length > 200 ? point.text.substring(0, 200) + '...' : point.text) : 'No text available'}
        </div>
        ${metadataPreviewHtml}
    `;

    return item;
}


// Function to show text details
function showTextDetails(point, index, options = {}) {
    const {
        suppressHighlight = false,
        preserveScroll = false,
        focusVisualization = true
    } = options;
    const textList = document.getElementById('text-list');
    const pagination = document.getElementById('text-list-pagination');
    const selectedTextView = document.getElementById('selected-text-view');
    const selectedTextContent = document.getElementById('selected-text-content');
    const previousScrollTop = preserveScroll && selectedTextView ? selectedTextView.scrollTop : 0;
    
    // Hide list and show details
    textList.style.display = 'none';
    if (pagination) pagination.hidden = true;
    selectedTextView.style.display = 'block';
    updateExportButtonVisibility();

    // Populate details
    const clusterColor = ensureConsistentColor(point.cluster, point.cluster_color, point.cluster_name);
    // Use getClusterName() to support custom names - it handles -1 (Outlier) and custom names
    const clusterName = getClusterName(point.cluster);
    
    // Build comprehensive metadata display
    let metadataHtml = formatAllMetadata(point);
    lastSelectedTextPoint = point;
    lastSelectedTextIndex = index;
    
    const clusterId = point.cluster;
    const canRename = clusterId !== -1;

    selectedTextContent.innerHTML = `
        <div class="selected-text-header">
            <span class="cluster-indicator" style="background-color: ${clusterColor}"></span>
            <h3>Item ${index + 1} - <span class="${canRename ? 'cluster-name-rename' : ''}"
                ${canRename ? `data-cluster-id="${clusterId}" style="cursor: pointer; border-bottom: 0.2px solid currentColor; padding-bottom: 1px;" title="Click to rename cluster"` : ''}>${escapeHtml(clusterName)}</span></h3>
        </div>
        <div class="selected-text-body">
            <div class="full-text-section">
                <p><strong>Full Text:</strong></p>
                <div class="full-text-content">${escapeHtml(point.text || 'No text available')}</div>
            </div>

            <div class="metadata-section">
                <div class="primary-metadata">
                    ${point.cluster !== -1 ? `
                    <div class="metadata-item">
                        <span class="metadata-label">Cluster Probability:</span>
                        <span class="metadata-value">${(Math.trunc(point.cluster_probability * 10000) / 100).toFixed(2)}%</span>
                    </div>
                    ` : ''}
                    <div class="metadata-item">
                        <span class="metadata-label">Coordinates:</span>
                        <span class="metadata-value">(${point.x.toFixed(3)}, ${point.y.toFixed(3)})</span>
                    </div>
                </div>

                ${metadataHtml}
            </div>
        </div>
    `;

    // Add click handler for cluster name rename in header
    const clusterNameEl = selectedTextContent.querySelector('.cluster-name-rename');
    if (clusterNameEl) {
        clusterNameEl.addEventListener('click', (e) => {
            e.stopPropagation();
            const cid = parseInt(clusterNameEl.dataset.clusterId, 10);
            promptRenameCluster(cid);
        });
    }

    if (selectedTextView) {
        selectedTextView.scrollTop = preserveScroll ? previousScrollTop : 0;
    }

    initMetadataDragAndDrop(selectedTextContent);

    // Highlight point in visualization
    if (!suppressHighlight && window.mainVisualization) {
        window.mainVisualization.highlightPoint(index, { focus: focusVisualization, revealTooltip: true });
    }
}

// Function to format all metadata flexibly
function formatAllMetadata(point) {
    const entries = getSortedMetadataEntries(point);
    
    if (!entries.length) {
        return '<div class="no-metadata">No metadata available</div>';
    }
    
    let metadataItems = '';
    entries.forEach((entry, idx) => {
        metadataItems += `
            <div class="metadata-item metadata-item-reorderable" data-metadata-key="${escapeHtml(entry.key)}">
                <div class="metadata-item-header">
                    <span class="metadata-label">${escapeHtml(entry.label)}</span>
                    <span class="metadata-drag-handle" title="Drag to reorder">
                        <i class="fas fa-grip-lines"></i>
                    </span>
                </div>
                <span class="metadata-value">${entry.formattedValue}</span>
            </div>
        `;
        
        if (idx === MAX_METADATA_PREVIEW_ITEMS - 1 && entries.length > MAX_METADATA_PREVIEW_ITEMS) {
            metadataItems += '<div class="metadata-priority-divider" role="presentation"></div>';
        }
    });
    
    return `
        <div class="additional-metadata">
            <div class="metadata-section-title">
                <h4>Metadata</h4>
                <p class="metadata-section-subtitle">Drag metadata to prioritize which fields appear first in the text list.</p>
            </div>
            <div class="metadata-list">
                ${metadataItems}
            </div>
        </div>
    `;
}

function getSortedMetadataEntries(point) {
    if (!point || typeof point !== 'object') {
        return [];
    }
    
    const metadataEntries = [];
    for (const [key, value] of Object.entries(point)) {
        if (!METADATA_EXCLUDED_KEYS.includes(key) && value !== null && value !== undefined && value !== ''
            && !(Array.isArray(value) && value.length === 0)) {
            metadataEntries.push({ key, value });
        }
    }
    
    if (!metadataEntries.length) {
        return [];
    }
    
    const defaultSortedEntries = metadataEntries.slice().sort((a, b) => defaultMetadataSort(a.key, b.key));
    ensureMetadataOrderForKeys(defaultSortedEntries.map(entry => entry.key));
    
    const orderedEntries = defaultSortedEntries.slice().sort((a, b) => compareMetadataByOrder(a.key, b.key));
    return orderedEntries.map(({ key, value }) => ({
        key,
        label: formatMetadataKey(key),
        formattedValue: formatMetadataValue(value),
        previewValue: formatMetadataPreviewValue(value),
        value
    }));
}

function defaultMetadataSort(keyA, keyB) {
    const aLow = LOW_PRIORITY_METADATA_KEYS.has(keyA);
    const bLow = LOW_PRIORITY_METADATA_KEYS.has(keyB);
    if (aLow !== bLow) {
        return aLow ? 1 : -1;
    }

    const aIsMetadata = keyA.startsWith('metadata_');
    const bIsMetadata = keyB.startsWith('metadata_');
    
    if (aIsMetadata && !bIsMetadata) return -1;
    if (!aIsMetadata && bIsMetadata) return 1;
    return keyA.localeCompare(keyB);
}

function ensureMetadataOrderForKeys(keys) {
    if (!Array.isArray(keys) || !keys.length) return;
    let changed = false;
    
    keys.forEach((key) => {
        if (!metadataSortOrder.includes(key)) {
            metadataSortOrder.push(key);
            changed = true;
        }
    });
    
    if (changed) {
        saveMetadataSortOrder();
    }
}

function compareMetadataByOrder(keyA, keyB) {
    const aLow = LOW_PRIORITY_METADATA_KEYS.has(keyA);
    const bLow = LOW_PRIORITY_METADATA_KEYS.has(keyB);
    if (aLow !== bLow) {
        return aLow ? 1 : -1;
    }

    const indexA = metadataSortOrder.indexOf(keyA);
    const indexB = metadataSortOrder.indexOf(keyB);
    
    if (indexA === -1 && indexB === -1) {
        return defaultMetadataSort(keyA, keyB);
    }
    
    if (indexA === -1) return 1;
    if (indexB === -1) return -1;
    return indexA - indexB;
}

function buildMetadataPreviewItems(point) {
    const entries = getSortedMetadataEntries(point).slice(0, MAX_METADATA_PREVIEW_ITEMS);
    if (!entries.length) return '';
    
    return entries.map((entry) => `
        <div class="metadata-chip" data-metadata-key="${escapeHtml(entry.key)}">
            <span class="metadata-chip-key">${escapeHtml(entry.label)}</span>
            <span class="metadata-chip-value">${entry.previewValue}</span>
        </div>
    `).join('');
}

// Function to format metadata keys for display
function formatMetadataKey(key) {
    // Remove metadata_ prefix if present
    let displayKey = key.replace(/^metadata_/, '');
    
    // Remove "Column" prefix if present (case insensitive)
    displayKey = displayKey.replace(/^Column\s+/i, '');
    
    // Convert snake_case and camelCase to Title Case
    displayKey = displayKey
        .replace(/[_-]/g, ' ')
        .replace(/([a-z])([A-Z])/g, '$1 $2')
        .split(' ')
        .map(word => word.charAt(0).toUpperCase() + word.slice(1).toLowerCase())
        .join(' ');
    
    return displayKey;
}

// Function to format metadata values flexibly
function formatMetadataValue(value) {
    if (value === null || value === undefined) {
        return '<em>null</em>';
    }
    
    // Handle different data types
    if (typeof value === 'boolean') {
        return value ? '<span class="bool-true">True</span>' : '<span class="bool-false">False</span>';
    }
    
    if (typeof value === 'number') {
        // Check if it's an integer or float
        if (Number.isInteger(value)) {
            return `<span class="number-int">${String(value)}</span>`; // raw cell value: no grouping (years, IDs)
        } else {
            return `<span class="number-float">${value.toFixed(3)}</span>`;
        }
    }
    
    if (typeof value === 'string') {
        // Check if it looks like a date
        const dateRegex = /^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}:\d{2})?/;
        if (dateRegex.test(value)) {
            try {
                const date = new Date(value);
                if (!isNaN(date.getTime())) {
                    return `<span class="date-value">${date.toLocaleDateString()} ${date.toLocaleTimeString()}</span>`;
                }
            } catch (e) {
                // Fall through to string handling
            }
        }
        
        // Check if it's a very long string (truncate if needed)
        if (value.length > 200) {
            return `<span class="string-long" title="${escapeHtml(value)}">${escapeHtml(value.substring(0, 200))}...</span>`;
        }
        
        return `<span class="string-value">${escapeHtml(value)}</span>`;
    }
    
    // Handle arrays and objects
    if (Array.isArray(value)) {
        const allStrings = value.every(item => typeof item === 'string');
        if (allStrings) {
            const joined = value.join(', ');
            return `<span class="array-string-value">${escapeHtml(joined)}</span>`;
        }
        return `<span class="array-value">[${value.length} items]</span>`;
    }
    
    if (typeof value === 'object') {
        return `<span class="object-value">{${Object.keys(value).length} properties}</span>`;
    }
    
    // Fallback
    return `<span class="unknown-value">${escapeHtml(String(value))}</span>`;
}

function formatMetadataPreviewValue(value) {
    let displayValue = '';
    
    if (value === null || value === undefined) {
        displayValue = '—';
    } else if (typeof value === 'boolean') {
        displayValue = value ? 'True' : 'False';
    } else if (typeof value === 'number') {
        displayValue = Number.isInteger(value)
            ? String(value) // raw cell value: no grouping (years, IDs)
            : (Math.round(value * 100) / 100).toString();
    } else if (typeof value === 'string') {
        displayValue = value.trim();
    } else if (Array.isArray(value)) {
        const allStrings = value.every(item => typeof item === 'string');
        if (allStrings) {
            displayValue = value.join(', ');
        } else {
            displayValue = `${value.length} item${value.length === 1 ? '' : 's'}`;
        }
    } else if (typeof value === 'object') {
        const keys = Object.keys(value);
        displayValue = `${keys.length} propert${keys.length === 1 ? 'y' : 'ies'}`;
    } else {
        displayValue = String(value);
    }
    
    if (displayValue.length > 60) {
        displayValue = `${displayValue.substring(0, 57)}...`;
    }
    
    return escapeHtml(displayValue);
}

/**
 * Top-priority metadata for a point, in the order the user arranged in the
 * text detail panel. Shared with the canvas tooltip so hovering a point shows
 * the same fields, in the same order, as the text list — one source of truth
 * for priority, read live so a drag reorder applies to the next hover.
 * Values are already escaped and truncated by formatMetadataPreviewValue.
 */
function getMetadataPreviewEntries(point, limit = MAX_METADATA_PREVIEW_ITEMS) {
    const max = Number.isFinite(limit) && limit > 0 ? limit : MAX_METADATA_PREVIEW_ITEMS;
    return getSortedMetadataEntries(point)
        .slice(0, max)
        .map(({ key, label, previewValue }) => ({ key, label, previewValue }));
}
window.getMetadataPreviewEntries = getMetadataPreviewEntries;

// Helper function to escape HTML
function escapeHtml(text) {
    return window.VectoriaDOM?.escapeHTML?.(text) ?? String(text ?? '');
}

function loadMetadataSortOrder() {
    try {
        if (typeof window !== 'undefined' && window.localStorage) {
            const stored = window.localStorage.getItem(METADATA_ORDER_STORAGE_KEY);
            if (stored) {
                const parsed = JSON.parse(stored);
                if (Array.isArray(parsed)) {
                    return parsed.filter((value) => typeof value === 'string');
                }
            }
        }
    } catch (error) {
        console.warn('Vectoria metadata order: unable to load order from storage', error);
    }
    return [];
}

function saveMetadataSortOrder(order = metadataSortOrder) {
    try {
        if (typeof window !== 'undefined' && window.localStorage) {
            window.localStorage.setItem(METADATA_ORDER_STORAGE_KEY, JSON.stringify(order));
        }
    } catch (error) {
        console.warn('Vectoria metadata order: unable to persist order', error);
    }
}

function refreshTextListMetadataPreview() {
    const container = document.getElementById('text-list');
    const points = window.__currentTextListPoints;
    
    if (!container || !Array.isArray(points) || !points.length) {
        return;
    }
    
    const renderedItems = container.querySelectorAll('.text-item');
    renderedItems.forEach((item) => {
        const listIndex = Number(item.dataset.listIndex);
        if (!Number.isFinite(listIndex)) return;
        const point = points[listIndex];
        if (!point) return;
        
        const previewContent = buildMetadataPreviewItems(point);
        let previewContainer = item.querySelector('.text-item-metadata-preview');
        
        if (!previewContent) {
            if (previewContainer) {
                previewContainer.remove();
            }
            return;
        }
        
        if (!previewContainer) {
            previewContainer = document.createElement('div');
            previewContainer.className = 'text-item-metadata-preview';
            item.appendChild(previewContainer);
        }
        
        previewContainer.innerHTML = previewContent;
    });
}

function handleMetadataOrderChanged() {
    refreshTextListMetadataPreview();
    
    if (lastSelectedTextPoint) {
        showTextDetails(lastSelectedTextPoint, lastSelectedTextIndex || 0, { suppressHighlight: true, preserveScroll: true });
    }
}

function reorderMetadataKey(key, action) {
    if (!key || !action || !Array.isArray(metadataSortOrder) || !metadataSortOrder.length) {
        return;
    }
    
    const currentIndex = metadataSortOrder.indexOf(key);
    if (currentIndex === -1) return;
    
    let targetIndex = currentIndex;
    switch (action) {
        case 'up':
            targetIndex = Math.max(0, currentIndex - 1);
            break;
        case 'down':
            targetIndex = Math.min(metadataSortOrder.length - 1, currentIndex + 1);
            break;
        case 'top':
            targetIndex = 0;
            break;
        case 'bottom':
            targetIndex = metadataSortOrder.length - 1;
            break;
        default:
            return;
    }
    
    if (targetIndex === currentIndex) return;
    
    const [entry] = metadataSortOrder.splice(currentIndex, 1);
    metadataSortOrder.splice(targetIndex, 0, entry);
    saveMetadataSortOrder();
    handleMetadataOrderChanged();
}

function initMetadataDragAndDrop(rootElement) {
    if (!rootElement) return;
    const list = rootElement.querySelector('.metadata-list');
    if (!list) return;

    // Idempotent cleanup via AbortController
    if (_metadataDragAbort) _metadataDragAbort.abort();
    _metadataDragAbort = new AbortController();
    const sig = { signal: _metadataDragAbort.signal };

    let dragged = null;   // the item being dragged
    let startX = 0, startY = 0;
    let hasMoved = false;
    let rafId = 0;
    // Remove any leftover indicator element from previous implementation
    const oldIndicator = list.querySelector('.metadata-drag-indicator');
    if (oldIndicator) oldIndicator.remove();

    // Find the drop target at pointer (x,y).
    // First: direct hit-test (pointer inside a card's rect).
    // Fallback: closest card by center distance.
    function dropTargetAt(x, y) {
        const items = [...list.querySelectorAll('.metadata-item-reorderable:not(.is-pointer-dragging)')];
        if (items.length === 0) return null;

        // Direct hit-test — pointer is inside a card
        for (const item of items) {
            const r = item.getBoundingClientRect();
            if (x >= r.left && x <= r.right && y >= r.top && y <= r.bottom) {
                return item;
            }
        }

        // Fallback: closest by 2D center distance (for gaps between cards)
        let best = null, bestDist = Infinity;
        for (const item of items) {
            const r = item.getBoundingClientRect();
            const cx = r.left + r.width / 2;
            const cy = r.top + r.height / 2;
            const d = Math.hypot(x - cx, y - cy);
            if (d < bestDist) { bestDist = d; best = item; }
        }
        return best;
    }

    function clearHighlight() {
        list.querySelectorAll('.drag-target')
            .forEach(el => el.classList.remove('drag-target'));
    }

    list.addEventListener('pointerdown', (e) => {
        const handle = e.target.closest('.metadata-drag-handle');
        if (!handle) return;
        const item = handle.closest('.metadata-item-reorderable');
        if (!item) return;

        e.preventDefault();
        dragged = item;
        startX = e.clientX;
        startY = e.clientY;
        hasMoved = false;
        list.setPointerCapture(e.pointerId);
    }, sig);

    list.addEventListener('pointermove', (e) => {
        if (!dragged) return;

        // 5px dead zone (2D)
        if (!hasMoved && Math.hypot(e.clientX - startX, e.clientY - startY) < 5) return;

        if (!hasMoved) {
            hasMoved = true;
            dragged.classList.add('is-pointer-dragging');
            list.classList.add('is-reordering');
        }

        cancelAnimationFrame(rafId);
        rafId = requestAnimationFrame(() => {
            const target = dropTargetAt(e.clientX, e.clientY);
            if (!target || target === dragged) {
                clearHighlight();
                return;
            }
            clearHighlight();
            target.classList.add('drag-target');
        });
    }, sig);

    const endDrag = (e) => {
        if (!dragged) return;
        cancelAnimationFrame(rafId);
        const wasMoved = hasMoved;
        const draggedItem = dragged;

        draggedItem.classList.remove('is-pointer-dragging');
        list.classList.remove('is-reordering');
        clearHighlight();
        dragged = null;

        if (!wasMoved) return;

        // Determine drop target
        const target = dropTargetAt(e.clientX, e.clientY);
        if (!target || target === draggedItem) return;

        // FLIP: snapshot positions before DOM mutation
        const allChildren = [...list.querySelectorAll('.metadata-item-reorderable, .metadata-priority-divider')];
        const firstRects = new Map();
        for (const child of allChildren) {
            firstRects.set(child, child.getBoundingClientRect());
        }

        // Swap positions: place dragged where target is
        const allItems = [...list.querySelectorAll('.metadata-item-reorderable')];
        const dragIdx = allItems.indexOf(draggedItem);
        const targetIdx = allItems.indexOf(target);
        if (dragIdx < targetIdx) {
            list.insertBefore(draggedItem, target.nextSibling);
        } else {
            list.insertBefore(draggedItem, target);
        }

        // Reposition the priority divider
        const divider = list.querySelector('.metadata-priority-divider');
        if (divider) {
            const allItems = [...list.querySelectorAll('.metadata-item-reorderable')];
            if (allItems.length > MAX_METADATA_PREVIEW_ITEMS) {
                const ref = allItems[MAX_METADATA_PREVIEW_ITEMS];
                list.insertBefore(divider, ref);
            }
        }

        // FLIP: animate from old positions to new
        for (const child of allChildren) {
            const first = firstRects.get(child);
            if (!first) continue;
            const last = child.getBoundingClientRect();
            const dx = first.left - last.left;
            const dy = first.top - last.top;
            if (dx === 0 && dy === 0) continue;
            child.style.transform = `translate(${dx}px, ${dy}px)`;
            child.style.transition = 'none';
            requestAnimationFrame(() => {
                child.style.transition = 'transform 200ms ease';
                child.style.transform = '';
                child.addEventListener('transitionend', function cleanup() {
                    child.style.transition = '';
                    child.removeEventListener('transitionend', cleanup);
                }, { once: true });
            });
        }

        // Update sort order from DOM order
        const newOrder = [...list.querySelectorAll('.metadata-item-reorderable')]
            .map(el => el.dataset.metadataKey)
            .filter(Boolean);
        metadataSortOrder.length = 0;
        metadataSortOrder.push(...newOrder);

        saveMetadataSortOrder();
        refreshTextListMetadataPreview();
    };

    list.addEventListener('pointerup', endDrag, sig);
    list.addEventListener('pointercancel', endDrag, sig);
}

// Duplicate function removed - using global getClusterColor at top of file

// Back to list button
document.addEventListener('DOMContentLoaded', function() {
    const backBtn = document.getElementById('back-to-list-btn');
    if (backBtn) {
        backBtn.addEventListener('click', () => {
            const returnToChat = window.__returnToChatAfterReader === true;
            window.__returnToChatAfterReader = false;
            document.getElementById('text-list').style.display = 'block';
            document.getElementById('selected-text-view').style.display = 'none';
            const pagination = document.getElementById('text-list-pagination');
            if (pagination) {
                const total = window.__currentTextListPoints?.length || 0;
                pagination.hidden = Boolean(textListObserver) || textListDisplayedCount >= total;
            }

            // Clear individual point highlight but preserve search results
            if (window.mainVisualization) {
                window.mainVisualization.clearIndividualHighlight();
                window.mainVisualization.clearChatPreview?.();
            }
            updateExportButtonVisibility();
            if (returnToChat && window.VectoriaChat?.showChat) {
                window.VectoriaChat.showChat({ restoreScroll: true });
            }
        });
    }
});

function initEnhancedSearchFunctionality() {
    const clearBtn = document.getElementById('clear-search');
    
    // Initialize the global search interface
    if (!window.globalSearchInterface) {
        window.globalSearchInterface = new SearchInterface();
    }
    
    if (clearBtn) {
        clearBtn.addEventListener('click', clearSearch);
    }
    
    // Initialize delete data & cache button
    const deleteDataBtn = document.getElementById('delete-data-cache-btn');
    if (deleteDataBtn) {
        deleteDataBtn.addEventListener('click', handleDeleteAllData);
    }
    
}

function clearSearch() {
    // Clear is intentionally available as soon as results appear, including
    // during the short fast-search completion window.
    window.searchInProgress = false;
    lockSearchControls(false);

    const searchInput = document.getElementById('search-input');
    if (searchInput) {
        searchInput.value = '';
        searchInput.focus({ preventScroll: true });
    }

    const searchResults = document.getElementById('search-results');
    if (searchResults) {
        searchResults.style.display = 'none';
    }

    if (window.mainVisualization) {
        window.mainVisualization.disableSearchHighlightMode();
        window.mainVisualization.clearSearchHighlight();

        // Clear lasso selection and exit lasso mode
        if (window.mainVisualization.lassoMode) {
            window.mainVisualization.toggleLassoMode();
            const lassoBtn = document.getElementById('lasso-select-btn');
            if (lassoBtn) {
                lassoBtn.classList.remove('active');
                lassoBtn.setAttribute('aria-pressed', 'false');
            }
        } else if (window.mainVisualization.lassoSelectedIndices) {
            window.mainVisualization.clearLassoSelection();
        }
    }

    unlockTextList('search cleared');
    if (currentVisualizationData && currentVisualizationData.points) {
        updateTextList(filterVisualizationPointsByMetadata(currentVisualizationData.points, activeMetadataFilters), { force: true });
    }
    
    // Hide AI answer card if visible
    const answerCard = document.getElementById('rag-answer-card');
    const answerText = document.getElementById('rag-answer-text');
    const answerMeta = document.getElementById('rag-answer-meta');
    if (answerCard) {
        answerCard.style.display = 'none';
    }
    if (answerText) answerText.textContent = '';
    if (answerMeta) answerMeta.textContent = '';
    
    // Clear global search state
    window.currentSearchResults = null;
    window.currentVisualizationSearchResults = null;

    updateExportButtonVisibility();

    // Clear fast search results if using fast search interface
    if (window.globalSearchInterface) {
        window.globalSearchInterface.clearSearchResults();
    }

    // Update RAG scope text
    updateRAGScopeTextNow();

    showToast('Search cleared', 'info');
}

async function handleDeleteAllData() {
    // Handle delete all data and cache button click
    
    // Confirmation dialog
    if (!confirm('⚠️ DELETE ALL DATA & CACHE\n\nThis will permanently delete:\n• All uploaded documents\n• All embeddings and vector data\n• All visualization cache\n• All search indices\n\nThis action cannot be undone!\n\nAre you sure you want to continue?')) {
        return;
    }
    
    // Second confirmation for safety
    if (!confirm(' FINAL CONFIRMATION\n\nThis will completely reset the system to empty state.\n\nClick OK to DELETE EVERYTHING or Cancel to abort.')) {
        return;
    }
    
    const deleteBtn = document.getElementById('delete-data-cache-btn');
    const originalText = deleteBtn.innerHTML;
    
    try {
        // Show loading state
        deleteBtn.disabled = true;
        deleteBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Deleting...';
        
        const response = await fetch('/api/delete_all_data', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            }
        });
        
        const result = await response.json();
        
        if (response.ok && result.success) {
            // Clear UI state
            currentVisualizationData = null;
            window.currentVisualizationData = null;
            window.currentSearchResults = null;
            window.currentVisualizationSearchResults = null;
            
            // Clear visualization
            if (window.mainVisualization) {
                window.mainVisualization.clearHighlight();
                window.mainVisualization.data = [];
            }
            
            // Clear text list
            const textList = document.getElementById('text-list');
            if (textList) {
                textList.innerHTML = '<div class="no-data-message">No data available. Upload and process a file to get started.</div>';
            }
            
            // Show success message and reload
            showToast('All data deleted. Reloading page...', 'success');
            setTimeout(() => {
                window.location.reload();
            }, 1500);

        } else {
            throw new Error(result.error || 'Failed to delete data');
        }
        
    } catch (error) {
        console.error('❌ Delete all data failed:', error);
        showToast(`Failed to delete data: ${error.message}`, 'error');
        
    } finally {
        // Restore button state
        deleteBtn.disabled = false;
        deleteBtn.innerHTML = originalText;
    }
}

function performSearch() {
    const searchInput = document.getElementById('search-input');
    const searchTypeSelect = document.getElementById('search-type');
    const resultCountSelect = document.getElementById('result-count');
    const searchBtn = document.getElementById('search-btn');
    
    if (!searchInput) {
        console.error('Search input not found');
        showToast('Search interface not properly loaded', 'error');
        return;
    }
    
    // Check for ongoing search with more specific state tracking
    if (window.searchInProgress) {
        return;
    }
    
    const searchType = searchTypeSelect ? searchTypeSelect.value : 'fast';
    let resultCount = 10;
    if (resultCountSelect && !resultCountSelect.disabled && resultCountSelect.style.display !== 'none') {
        const parsed = parseInt(resultCountSelect.value, 10);
        if (!Number.isNaN(parsed) && parsed > 0) {
            resultCount = parsed;
        }
    }
    if (searchType === 'semantic' || searchType === 'hybrid') {
        const semanticAllowed = [5, 10, 20, 50];
        if (!semanticAllowed.includes(resultCount)) {
            resultCount = 10;
        }
    }
    let ragSearchMode = 'semantic';
    let ragResultCount = Number.isFinite(resultCount) && resultCount > 0 ? resultCount : 5;
    
    if (searchType === 'rag') {
        try {
            const configJson = localStorage.getItem('vectoria_config');
            if (configJson) {
                const config = JSON.parse(configJson);
                const searchConfig = config.search || {};
                const userSelectedCountValid = Number.isFinite(resultCount) && resultCount > 0;
                if ((!userSelectedCountValid || !resultCountSelect) && searchConfig.num_results !== undefined && searchConfig.num_results !== null) {
                    const parsedNum = parseInt(searchConfig.num_results, 10);
                    if (!Number.isNaN(parsedNum) && parsedNum > 0) {
                        ragResultCount = parsedNum;
                    }
                }
            }
        } catch (error) {
            console.warn('Unable to load quick settings config for RAG search:', error);
        }
    }
    
    const query = searchInput.value.trim();
    
    if (!query) {
        showToast('Please enter a search query', 'warning');
        return;
    }

    // Keep one evidence-linked answer surface. Legacy callers that select RAG
    // still work, but their question is persisted and rendered in Ask.
    if (searchType === 'rag' && window.VectoriaChat?.submitQuestion) {
        void window.VectoriaChat.submitQuestion(query, { scope: 'all' });
        return;
    }
    
    // Route to appropriate search method
    if (searchType === 'fast') {
        // Use fast search interface
        if (window.globalSearchInterface && window.fastSearchReady) {
            window.searchInProgress = true;
            window.globalSearchInterface.performFastSearch(query);
            // Fast search completes quickly, reset state after short delay
            setTimeout(() => {
                window.searchInProgress = false;
            }, 500);
        } else {
            showToast('Fast search is still loading, please wait...', 'warning');
        }
        return;
    }
    
    // Handle semantic/RAG search (existing functionality)
    window.searchInProgress = true;
    lockSearchControls(true);
    
    // Show loading state
    const originalText = searchBtn ? searchBtn.innerHTML : '<i class="fas fa-search"></i> Search';
    if (searchBtn) {
        searchBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Searching...';
    }
    
    // After 60s, show "still generating" hint but keep spinner going
    const searchTimeout = setTimeout(() => {
        if (window.searchInProgress) {
            console.warn(' Search timeout - still generating');
            if (searchBtn) {
                searchBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Still searching...';
            }
            const answerText = document.getElementById('rag-answer-text');
            if (answerText && answerText.innerHTML.includes('Generating answer')) {
                answerText.innerHTML = '<div class="loading-spinner"></div> Still generating...';
            }
            showToast('Still generating — this may take a while for large contexts.', 'info');
        }
    }, 60000); // 60 seconds (RAG can take 30-40s)
    
    // Choose endpoint based on search type
    const endpoint = searchType === 'rag' ? '/query' : '/search';
    
    // Collect metadata filters if available
    const metadataFilters = window.collectMetadataFiltersForSearch ? window.collectMetadataFiltersForSearch() : {};
    const hasActiveFilters = Object.keys(metadataFilters).length > 0;
    
    // Collect per-search metadata inclusion fields for RAG and semantic search
    let includeMetadata = false;
    let metadataFields = undefined;
    let metadataFieldMode = undefined;
    if (searchType === 'rag' || searchType === 'semantic' || searchType === 'hybrid') {
        const includeBox = document.getElementById('rag-include-metadata');
        const fieldSelect = document.getElementById('rag-metadata-fields');
        includeMetadata = !!(includeBox && includeBox.checked);
        if (includeMetadata && fieldSelect) {
            const selected = Array.from(fieldSelect.selectedOptions).map(o => o.value).filter(Boolean);
            if (selected.length > 0) {
                metadataFields = selected;
                metadataFieldMode = 'custom';
            } else if (Array.isArray(detectedMetadataFields) && detectedMetadataFields.length > 0) {
                metadataFields = detectedMetadataFields.map(field => field.name);
                metadataFieldMode = 'all';
            } else {
                metadataFields = [];
                metadataFieldMode = 'custom';
            }
        }
    }

    const ragScope = 'all';
    const basePayload = {
        metadata_filters: searchType === 'rag' ? {} : metadataFilters,
        include_metadata: includeMetadata,
        metadata_fields: metadataFields,
        metadata_field_mode: metadataFieldMode
    };

    const requestData = searchType === 'rag' ?
        { question: query, num_results: ragResultCount, search_type: ragSearchMode, scope: ragScope, ...basePayload } :
        { query: query, search_type: searchType, k: resultCount, ...basePayload };

    // Perform search
    fetch(endpoint, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify(requestData)
    })
    .then(response => {
        if (!response.ok) {
            return response.json().then(data => {
                throw new Error(data.error || 'Search failed');
            });
        }
        return response.json();
    })
    .then(data => {
        if (searchType === 'rag') {
            // Check if the query was cancelled or stopped - skip result display but keep AI Answer card
            const wasCancelled = data.metadata?.cancelled || data.metadata?.error;
            const wasStopped = data.metadata?.wasStopped;

            if (wasCancelled || (wasStopped && (!data.answer || !data.answer.trim()))) {
                // Don't display results, don't show toast, don't highlight
                // The AI Answer card with "Generation stopped" is already shown by browser-integration.js
                return;
            }

            displayRAGResults(data);

            // For RAG, show source documents in text list and highlight in visualization
            if (data.sources) {
                showSearchResultsInTextList(data.sources, 'rag', query);
                highlightSearchResultsInVisualization(data.sources, query);
            }

            const action = data.metadata?.generationProvider === 'mcp_handoff' ? 'RAG handoff prepared' : 'RAG response generated';
            showToast(`${action} with ${data.sources ? data.sources.length : 0} sources`, 'success');
        } else {
            displaySearchResults(data);
            
            // Show search results in text list and highlight in visualization
            if (data.results) {
                showSearchResultsInTextList(data.results, searchType, query);
                highlightSearchResultsInVisualization(data.results, query);
            }
            
            const filterNote = hasActiveFilters ? ` (in filtered data)` : '';
            showToast(`Found ${data.results.length} results${filterNote}`, 'success');
        }
        // Ensure UI reset in success path
        resetSearchUI();
    })
    .catch(error => {
        console.error('Search error:', error);
        
        // More specific error messages
        let errorMessage = 'Search failed';
        if (error.message.includes('Network')) {
            errorMessage = 'Network error - please check your connection';
        } else if (error.message.includes('timeout')) {
            errorMessage = 'Search timed out - please try again';
        } else if (error.message.includes('No processed data')) {
            errorMessage = 'Please upload and process a file first';
        } else {
            errorMessage = error.message;
        }
        
        showToast(errorMessage, 'error');
        // Ensure UI reset in error path
        resetSearchUI();
    })
    .finally(() => {
        // Clear the safety timeout
        clearTimeout(searchTimeout);
        
        // Unlock search controls and restore button (final safeguard)
        try {
            window.searchInProgress = false;
            lockSearchControls(false);
            if (searchBtn) {
                searchBtn.innerHTML = originalText;
                searchBtn.disabled = false;
                searchBtn.classList.remove('loading');
            }
        } catch (cleanupError) {
            console.error('Error during search UI cleanup:', cleanupError);
            // Force reset as fallback
            resetSearchUI();
        }
    });
}

function resetSearchUI() {
    const searchBtn = document.getElementById('search-btn');
    window.searchInProgress = false;
    lockSearchControls(false);
    if (searchBtn) {
        // Force restore to default label in case originalText was corrupted
        searchBtn.innerHTML = '<i class="fas fa-search"></i> Search';
        searchBtn.disabled = false;
        searchBtn.style.opacity = '1';
        searchBtn.style.cursor = 'pointer';
    }
}

// New function to lock/unlock search controls
function lockSearchControls(locked) {
    const searchInput = document.getElementById('search-input');
    const searchBtn = document.getElementById('search-btn');
    const searchTypeSelect = document.getElementById('search-type');
    const resultCountSelect = document.getElementById('result-count');
    const clearBtn = document.getElementById('clear-search');
    
    // Lock/unlock all search-related controls
    [searchInput, searchBtn, searchTypeSelect, resultCountSelect].forEach(element => {
        if (element) {
            element.disabled = locked;
            if (locked) {
                element.style.opacity = '0.6';
                element.style.cursor = 'not-allowed';
            } else {
                element.style.opacity = '1';
                element.style.cursor = '';
            }
        }
    });
    
    // Clear button should remain enabled during search
    if (clearBtn) {
        clearBtn.disabled = false;
        clearBtn.style.opacity = '1';
        clearBtn.style.cursor = 'pointer';
    }
}

function displaySearchResults(data) {
    const resultsDiv = document.getElementById('search-results');
    const resultsCount = document.getElementById('results-count');
    const resultsArray = Array.isArray(data)
        ? data
        : Array.isArray(data?.results)
            ? data.results
            : [];

    // Detect if this is a lasso selection
    const query = data?.query || '';
    const isLasso = query.toLowerCase().includes('lasso selection');

    // Update results count for compact view
    if (resultsCount) {
        const resultNoun = resultsArray.length === 1 ? 'result' : 'results';
        const itemNoun = resultsArray.length === 1 ? 'item' : 'items';
        let countText = isLasso
            ? `${resultsArray.length} ${itemNoun} selected`
            : `${resultsArray.length} ${resultNoun} found`;

        if (!isLasso && !Array.isArray(data) && data?.metadata_filters_applied && Array.isArray(data.active_filters) && data.active_filters.length > 0) {
            countText += ` (${data.active_filters.length} filter${data.active_filters.length > 1 ? 's' : ''} applied)`;
        }

        countText += isLasso ? ' • Lasso' : ' • Search';
        resultsCount.textContent = countText;
    }

    // Show results section
    if (resultsDiv) {
        resultsDiv.style.display = 'block';
    }
}

function highlightQuery(text, query) {
    if (!query || query.length < 2) return text;
    
    const regex = new RegExp(`(${query.replace(/[.*+?^${}()|[\\]\\\\]/g, '\\$&')})`, 'gi');
    return text.replace(regex, '<mark>$1</mark>');
}

// Removed old highlightSearchResults function - now using highlightSearchResultsInVisualization

// Download functionality
function initializeDownloadButtons() {
    // This would be implemented based on the original Vectoria download functionality
}

// Toast notification function
function showToast(message, type = 'info') {
    const normalizedType = ['error', 'warning'].includes(type) ? type : null;
    if (!normalizedType) return;
    const key = `${normalizedType}:${String(message)}`;
    const existing = [...document.querySelectorAll('.toast-notification')]
        .find(element => element.dataset.toastKey === key);
    if (existing) return;

    const toast = document.createElement('div');
    toast.className = `toast-notification ${normalizedType}`;
    toast.dataset.toastKey = key;
    toast.setAttribute('role', normalizedType === 'error' ? 'alert' : 'status');
    toast.setAttribute('aria-live', normalizedType === 'error' ? 'assertive' : 'polite');
    const messageElement = document.createElement('span');
    messageElement.className = 'toast-message';
    messageElement.textContent = message;
    toast.appendChild(messageElement);
    document.body.appendChild(toast);

    const remove = () => toast.remove();
    const timer = setTimeout(remove, 3000);
    toast.addEventListener('click', () => {
        clearTimeout(timer);
        remove();
    }, { once: true });
}

// No global overlay loader (use button spinner only)

function filterTextListBySearch(searchResults) {
    if (!currentVisualizationData || !currentVisualizationData.points) {
        return;
    }
    
    // Get all text items
    const textItems = document.querySelectorAll('.text-item');
    
    // Clear previous search styling
    textItems.forEach(item => {
        item.classList.remove('search-match');
        const scoreSpan = item.querySelector('.search-score');
        if (scoreSpan) {
            scoreSpan.remove();
        }
    });
    
    // Add search result indicators to matching items
    searchResults.slice(0, Math.min(searchResults.length, textItems.length)).forEach((result, index) => {
        if (textItems[index]) {
            textItems[index].classList.add('search-match');
            
            // Add search score indicator
            const header = textItems[index].querySelector('.text-item-header');
            if (header) {
                const scoreSpan = document.createElement('span');
                scoreSpan.className = 'search-score';
                scoreSpan.textContent = `${result.score.toFixed(3)}`;
                header.appendChild(scoreSpan);
            }
        }
    });
}

function displayRAGResults(data) {
    const resultsDiv = document.getElementById('search-results');
    const resultsCount = document.getElementById('results-count');
    
    // Update results count (no answer here)
    if (resultsCount) {
        resultsCount.innerHTML = `<div>${data.sources ? data.sources.length : 0} results found • RAG</div>`;
    }

    // Populate dedicated AI answer card
    const answerCard = document.getElementById('rag-answer-card');
    const answerText = document.getElementById('rag-answer-text');
    const answerMeta = document.getElementById('rag-answer-meta');
    if (answerCard && answerText && answerMeta) {
        // Use textContent to avoid HTML injection; CSS preserves newlines
        answerText.textContent = data.answer || 'No answer generated';
        const used = Array.isArray(data.metadata_fields_used) ? data.metadata_fields_used : [];
        if (data.include_metadata && used.length) {
            answerMeta.textContent = `Context metadata: ${used.join(', ')}`;
        } else {
            answerMeta.textContent = '';
        }
        answerCard.style.display = 'block';
        updateExportButtonVisibility();
    }

    // Show results section
    if (resultsDiv) {
        resultsDiv.style.display = 'block';
    }
}

function showSearchResultsInTextList(results, searchType, query, force = false) {
    const textList = document.getElementById('text-list');
    if (!textList) return;

    const isLasso = query && query.toLowerCase().includes('lasso selection');
    if (!force && window.__textListLock === 'lasso' && !isLasso) {
        return;
    }

    if (isLasso) {
        window.__textListLock = 'lasso';
    } else if (force || window.__textListLock === 'lasso') {
        window.__textListLock = null;
    }

    updateTextContentCount(results ? results.length : 0);
    
    // Store current search results globally for consistency
    window.currentSearchResults = {
        results: results,
        searchType: searchType,
        query: query
    };

    updateExportButtonVisibility();

    // Clear current text list
    textList.innerHTML = '';
    window.__currentTextListPoints = Array.isArray(results) ? results : [];

    const activeFilters = window.activeMetadataFilters || {};
    const hasActiveFilters = Object.keys(activeFilters).length > 0;
    const filterCount = Object.keys(activeFilters).length;
    
    // Add search results header
    const header = document.createElement('div');
    header.className = 'search-results-header';
    const isRag = searchType === 'rag';
    const headerGradient = isLasso ? 'linear-gradient(135deg, #3498db 0%, #2980b9 100%)' : 'linear-gradient(135deg, #ffd700 0%, #ff8f00 100%)';
    const textColor = '#000';
    const shadowColor = isLasso ? 'rgba(52, 152, 219, 0.3)' : 'rgba(255, 215, 0, 0.3)';

    const filterBadge = hasActiveFilters ? `<span style="background: rgba(255,255,255,0.2); padding: 2px 8px; border-radius: 12px; font-size: 0.8em; margin-left: 8px;"> ${filterCount} filter${filterCount > 1 ? 's' : ''}</span>` : '';
    const filterNote = hasActiveFilters ? ` (filtered data)` : '';

    const headerTitle = isLasso ? 'Lasso Selection' : (isRag ? 'RAG Search Results' : 'Search Results');
    const headerSubtext = isLasso ? `${results.length} items selected` : `${results.length} matches for "${escapeHtml(query)}"${filterNote}`;

    header.innerHTML = `
        <div style="padding: 12px; background: ${headerGradient}; color: ${textColor}; border-radius: 8px; margin-bottom: 16px; box-shadow: 0 2px 8px ${shadowColor};">
            <h3 style="margin: 0 0 8px 0; font-size: 1.1em; color: ${textColor};">
                ${headerTitle}${filterBadge}
            </h3>
            <div style="font-size: 0.9em; opacity: 0.9; color: ${textColor};">
                ${headerSubtext}
            </div>
        </div>
    `;
    textList.appendChild(header);
    
    // Show search results with enhanced styling
    results.forEach((result, index) => {
        const item = document.createElement('div');
        item.className = 'text-item search-match priority-result';
        item.dataset.index = index;
        item.dataset.searchResult = 'true';

        const matchingPoint = resolvePointForResult(result) || null;
        if (matchingPoint) {
            result.cluster = matchingPoint.cluster;
            result.cluster_name = matchingPoint.cluster_name || getClusterName(matchingPoint.cluster);
            result.cluster_color = matchingPoint.cluster_color || ensureConsistentColor(matchingPoint.cluster, matchingPoint.cluster_color, matchingPoint.cluster_name);
            result.index = matchingPoint.index;
            result.doc_id = matchingPoint.doc_id;
            result.chunk_id = matchingPoint.chunk_id;
            if (!result.coordinates) {
                result.coordinates = [matchingPoint.x, matchingPoint.y];
            }
        }

        const cluster = matchingPoint ? matchingPoint.cluster : (result.cluster !== undefined ? result.cluster : 0);
        const clusterColor = (matchingPoint?.cluster_color) || result.cluster_color || ensureConsistentColor(cluster, matchingPoint?.cluster_color || result.cluster_color, matchingPoint?.cluster_name || result.cluster_name);
        const clusterName = cluster === -1 ? 'Outlier' : (matchingPoint?.cluster_name || result.cluster_name || getClusterName(cluster));

        // Format the result text with consistent handling
        let displayText = '';
        let displayScore = '';
        let itemTitle = '';

        if (isLasso) {
            // For lasso selections, show original item number and cluster
            displayText = result.text || 'No text available';
            const originalIndex = result.index !== undefined ? result.index + 1 : index + 1;
            itemTitle = `Item ${originalIndex} - ${escapeHtml(clusterName)}`;
            displayScore = ''; // No score for lasso selections
        } else if (searchType === 'rag') {
            displayText = result.content || result.text || 'No content available';
            displayScore = `<span class="rag-source">Source ${index + 1}</span>`;
            itemTitle = `Result ${index + 1} - ${escapeHtml(clusterName)}`;
        } else {
            displayText = result.text || 'No text available';
            const score = result.score || 0;
            displayScore = `<span class="search-score-value">${score.toFixed(3)}</span>`;
            itemTitle = `Result ${index + 1} - ${escapeHtml(clusterName)}`;
        }

        // Enhanced item styling with priority indicator
        const priorityBadge = isLasso ? '' : '<span class="priority-badge">TOP</span>';

        item.innerHTML = `
            <div class="text-item-header">
                <span class="cluster-indicator" style="background-color: ${clusterColor};"></span>
                <span class="item-title">${itemTitle}</span>
                <div class="result-badges">
                    ${displayScore}
                    ${priorityBadge}
                </div>
            </div>
            <div class="text-preview enhanced-preview">
                ${isLasso ? escapeHtml(displayText.substring(0, 200)) : highlightQuery(escapeHtml(displayText.substring(0, 200)), query)}${displayText.length > 200 ? '...' : ''}
            </div>
        `;
        
        // Enhanced click handler with better highlighting
        item.addEventListener('click', () => {
            // Find the actual visualization index for this search result
            let visualizationIndex = index; // fallback to search result index
            if (currentVisualizationData && currentVisualizationData.points) {
                // Try to find matching point by chunk_id or doc_id
                let matchingPointIndex = -1;
                
                // Try exact chunk_id match first
                if (result.chunk_id) {
                    matchingPointIndex = currentVisualizationData.points.findIndex(point => 
                        point.chunk_id === result.chunk_id
                    );
                }
                
                // Try doc_id match if chunk_id failed
                if (matchingPointIndex === -1 && result.doc_id) {
                    matchingPointIndex = currentVisualizationData.points.findIndex(point => 
                        point.doc_id === result.doc_id
                    );
                }
                
                // Use the found index if valid
                if (matchingPointIndex !== -1) {
                    visualizationIndex = matchingPointIndex;
                }
            }
            
            // Get the actual point data from visualization dataset
            let pointData;
            if (currentVisualizationData && currentVisualizationData.points && 
                visualizationIndex < currentVisualizationData.points.length) {
                // Use actual visualization point data
                pointData = {
                    ...currentVisualizationData.points[visualizationIndex],
                    // Add search-specific metadata
                    search_score: result.score || 0,
                    search_type: searchType,
                    search_rank: index + 1,
                    search_query: query || '',
                    is_search_result: true
                };
            } else {
                // Fallback to search result data if visualization data not available
                pointData = {
                    index: visualizationIndex,
                    cluster: cluster,
                    cluster_color: clusterColor,
                    cluster_probability: result.cluster_probability || 1.0,
                    coordinates: result.coordinates || [0, 0],
                    text: displayText,
                    doc_id: result.doc_id,
                    chunk_id: result.chunk_id,
                    score: result.score || 0,
                    search_type: searchType,
                    metadata: result.metadata || {},
                    search_rank: index + 1,
                    search_query: query || '',
                    is_search_result: true,
                    ...result
                };
            }
            
            showTextDetails(pointData, visualizationIndex);
            
            // Enhanced selection highlighting
            document.querySelectorAll('.text-item').forEach(i => i.classList.remove('selected'));
            item.classList.add('selected');
            
            // Force visualization highlight for this specific result
            if (window.mainVisualization && result.coordinates) {
                window.mainVisualization.highlightPoint(visualizationIndex, { focus: true, revealTooltip: true });
            }
        });
        
        textList.appendChild(item);
    });
    
    // Add footer with search info
    const highlightEnabled = document.getElementById('highlight-results')?.checked !== false;
    const highlightOnText = 'Search results are displayed at the top and highlighted in the visualization';
    const highlightOffText = 'Search results are displayed at the top';
    const footerText = highlightEnabled ? highlightOnText : highlightOffText;
    const footer = document.createElement('div');
    footer.className = 'search-results-footer';
    footer.innerHTML = `
        <div style="padding: 8px 12px; background: rgba(0,0,0,0.05); border-radius: 6px; margin-top: 16px; text-align: center; font-size: 0.85em; color: #666;">
            <i class="fas fa-info-circle"></i> 
            <span class="search-results-footer-message" data-highlight-on="${highlightOnText}" data-highlight-off="${highlightOffText}">${footerText}</span>
        </div>
    `;
    textList.appendChild(footer);
}

function highlightSearchResultsInVisualization(results, query) {
    if (!window.mainVisualization || !results || results.length === 0) {
        return;
    }

    const highlightEnabled = document.getElementById('highlight-results')?.checked !== false;
    if (!highlightEnabled) {
        window.mainVisualization.disableSearchHighlightMode();
        window.mainVisualization.clearSearchHighlight();
        return;
    }

    const isLasso = query && query.toLowerCase().includes('lasso');
    if (window.__textListLock === 'lasso' && !isLasso) {
        return;
    }
    
    // Enhanced coordinate matching with multiple fallback strategies
    const searchResultsData = results.map((result, index) => {
        let coordinates = [0, 0];
        let coordinateSource = 'default';
        let matchingPoint = resolvePointForResult(result);

        if (matchingPoint) {
            coordinates = [matchingPoint.x, matchingPoint.y];
            coordinateSource = 'matched';
            result.cluster = matchingPoint.cluster;
            result.cluster_name = matchingPoint.cluster_name || getClusterName(matchingPoint.cluster);
            result.cluster_color = matchingPoint.cluster_color || ensureConsistentColor(matchingPoint.cluster, matchingPoint.cluster_color, matchingPoint.cluster_name);
            result.index = matchingPoint.index;
            result.doc_id = matchingPoint.doc_id;
            result.chunk_id = matchingPoint.chunk_id;
            if (!result.coordinates) {
                result.coordinates = coordinates;
            }
        } else if (result.coordinates && Array.isArray(result.coordinates) && result.coordinates.length >= 2) {
            coordinates = [parseFloat(result.coordinates[0]), parseFloat(result.coordinates[1])];
            coordinateSource = 'provided';
        }

        if (matchingPoint) {
            result.cluster = matchingPoint.cluster;
            result.cluster_name = matchingPoint.cluster_name || getClusterName(matchingPoint.cluster);
            result.cluster_color = matchingPoint.cluster_color || ensureConsistentColor(matchingPoint.cluster, matchingPoint.cluster_color, matchingPoint.cluster_name);
            result.index = matchingPoint.index;
            result.doc_id = matchingPoint.doc_id;
            result.chunk_id = matchingPoint.chunk_id;
            if (!result.coordinates) {
                result.coordinates = coordinates;
            }
        }

        return {
            chunk_id: result.chunk_id,
            doc_id: result.doc_id,
            score: result.score || 0,
            rank: index,
            text: result.text || result.content || '',
            coordinates: coordinates,
            coordinateSource: coordinateSource,
            cluster: matchingPoint ? matchingPoint.cluster : (result.cluster !== undefined ? result.cluster : 0),
            cluster_color: matchingPoint ? (matchingPoint.cluster_color || ensureConsistentColor(matchingPoint.cluster, matchingPoint.cluster_color, matchingPoint.cluster_name)) : (result.cluster_color || ensureConsistentColor(result.cluster || 0, null, result.cluster_name)),
            cluster_name: matchingPoint ? (matchingPoint.cluster_name || getClusterName(matchingPoint.cluster)) : (result.cluster_name || getClusterName(result.cluster || 0)),
            isValid: coordinateSource !== 'default' // Flag for valid coordinate matches
        };
    });
    
    // Log matching success rate
    const validMatches = searchResultsData.filter(r => r.isValid).length;
    if (validMatches === 0) {
        console.warn('No search results could be matched to visualization coordinates');
        // Still show the search in progress, but without coordinate highlighting
        window.mainVisualization.enableSearchHighlightMode();
        return;
    }
    
    // Store search results globally for persistence
    window.currentVisualizationSearchResults = searchResultsData;
    
    // Enable enhanced search highlighting mode
    window.mainVisualization.enableSearchHighlightMode();
    
    // Apply highlighting with enhanced error handling
    try {
        window.mainVisualization.highlightSearchResults(searchResultsData);
        
        // Force re-render to ensure highlighting is applied
        setTimeout(() => {
            if (window.mainVisualization && window.mainVisualization.needsRedraw !== false) {
                window.mainVisualization.requestRender();
            }
        }, 100);
        
    } catch (error) {
        console.error('Error applying search result highlighting:', error);
        // Fallback to simple highlighting
        window.mainVisualization.clearSearchHighlight();
    }
}

// Helper function for text similarity calculation
function calculateTextSimilarity(text1, text2) {
    if (!text1 || !text2) return 0;
    
    // Simple similarity based on common words
    const words1 = text1.toLowerCase().split(/\s+/).filter(w => w.length > 3);
    const words2 = text2.toLowerCase().split(/\s+/).filter(w => w.length > 3);
    
    if (words1.length === 0 || words2.length === 0) return 0;
    
    const commonWords = words1.filter(word => words2.includes(word));
    const similarity = commonWords.length / Math.min(words1.length, words2.length);
    
    return similarity;
}

// Global access to functions
window.activateTab = activateTab;
window.showTextDetails = showTextDetails;
window.updateTextList = updateTextList;
window.showSearchResultsInTextList = showSearchResultsInTextList;
window.getClusterColor = getClusterColor;
window.getClusterName = getClusterName;
window.getClusterAccent = getClusterAccent;
window.getClusterNames = () => Object.fromEntries(customClusterNames);
window.setClusterNames = (names) => {
    customClusterNames.clear();
    if (names && typeof names === 'object') {
        for (const [id, name] of Object.entries(names)) {
            customClusterNames.set(parseInt(id, 10), name);
        }
    }
    refreshClusterDisplays();
};
window.performSearch = performSearch;
window.clearSearch = clearSearch;
window.unlockTextList = unlockTextList;

// ---------------------------------------------------------------------------
// Cluster-label toolbar + progress banner wiring
// ---------------------------------------------------------------------------

// Show the "Label clusters" toolbar in the Filters card once a dataset exists.
function syncClusterLabelToolbar() {
    const toolbar = document.getElementById('cluster-label-toolbar');
    if (!toolbar) return;
    const hasDataset = !!window.browserML?.pipeline?.currentDataset;
    const availability = getClusterLabelAvailability();
    toolbar.style.display = hasDataset ? 'flex' : 'none';

    const select = document.getElementById('cluster-summarizer-quick');
    if (select) {
        const localOption = select.querySelector('option[value="local"]');
        const externalOption = select.querySelector('option[value="external"]');
        if (localOption) {
            localOption.disabled = !availability.localReady;
            localOption.title = availability.localReady ? '' : availability.localReason;
        }
        if (externalOption) {
            externalOption.disabled = !availability.externalReady;
            externalOption.title = availability.externalReady ? '' : availability.externalReason;
        }
        if (window.__vectoriaGenerationMode === 'external') {
            select.value = 'external';
        } else if (select.value === 'external' && !availability.externalReady) {
            select.value = 'local';
        }
        select.disabled = !availability.localReady && !availability.externalReady;
        select.title = availability.externalReady
            ? 'Which AI labels the clusters'
            : `AI client via MCP unavailable: ${availability.externalReason}`;
    }

    const allBtn = document.getElementById('cluster-label-all-quick');
    if (allBtn) {
        const external = select?.value === 'external' || window.__vectoriaGenerationMode === 'external';
        const modeReady = external ? availability.externalReady : availability.localReady;
        const clientName = getAIClientDisplayName();
        allBtn.innerHTML = external
            ? `<i class="fas fa-copy"></i> Prepare for ${clientName}`
            : '<i class="fas fa-wand-magic-sparkles"></i> Label clusters';
        allBtn.disabled = !hasDataset || !modeReady;
        allBtn.title = !modeReady
            ? (external ? availability.externalReason : availability.localReason)
            : external
            ? `Copy an instruction to paste and send in ${clientName}`
            : 'Auto-label all clusters with the local browser model';
    }
}
window.syncClusterLabelToolbar = syncClusterLabelToolbar;

function setupClusterLabelControls() {
    const select = document.getElementById('cluster-summarizer-quick');
    if (select) {
        let saved = 'local';
        try { saved = localStorage.getItem('vectoria_summarizer_mode') || 'local'; } catch (_) {}
        select.value = saved;
        select.addEventListener('change', () => {
            try { localStorage.setItem('vectoria_summarizer_mode', select.value); } catch (_) {}
            syncClusterLabelToolbar();
        });
    }

    const allBtn = document.getElementById('cluster-label-all-quick');
    if (allBtn) {
        allBtn.addEventListener('click', async () => {
            const mode = (select && select.value) || getSummarizerMode();
            try { localStorage.setItem('vectoria_summarizer_mode', mode); } catch (_) {}
            allBtn.disabled = true;
            try {
                await window.aiLabelAllClusters(mode);
            } catch (e) {
                showToast(`Labelling failed: ${e.message}`, 'error');
            } finally {
                syncClusterLabelToolbar();
            }
        });
    }

    // Progress banner: single listener drives show/update/hide for both flows.
    const banner = document.getElementById('cluster-label-progress-banner');
    const text = document.getElementById('cluster-label-progress-text');
    const fill = document.getElementById('cluster-label-progress-fill');
    const cancelBtn = document.getElementById('cluster-label-progress-cancel');
    let hideTimer = null;

    if (cancelBtn) {
        cancelBtn.addEventListener('click', () => {
            if (typeof window.cancelClusterLabelling === 'function') window.cancelClusterLabelling();
        });
    }

    document.addEventListener('vectoria:cluster-label-progress', (e) => {
        if (!banner) return;
        const d = e.detail || {};
        const rawTotal = Number.isFinite(Number(d.total)) ? Number(d.total) : 0;
        const total = Math.max(1, rawTotal);
        const pct = total ? Math.round((d.index / total) * 100) : 0;

        if (hideTimer) { clearTimeout(hideTimer); hideTimer = null; }

        const show = () => { banner.style.display = 'flex'; requestAnimationFrame(() => banner.classList.add('visible')); };
        const hide = () => { banner.classList.remove('visible'); setTimeout(() => { banner.style.display = 'none'; }, 350); };

        if (d.phase === 'start') {
            show();
            if (cancelBtn) cancelBtn.title = 'Cancel labelling';
            if (fill) fill.style.width = '0%';
            if (text) text.textContent = rawTotal > 1 ? `Labelling clusters (0/${rawTotal})…` : 'Labelling cluster…';
        } else if (d.phase === 'model-loading') {
            show();
            if (cancelBtn) cancelBtn.title = 'Cancel labelling';
            const progressValue = Number(d.progress?.progress);
            const progressText = Number.isFinite(progressValue) && progressValue > 0
                ? ` ${Math.round(progressValue > 1 ? progressValue : progressValue * 100)}%`
                : '';
            if (text) text.textContent = `Loading cached local AI${progressText}…`;
        } else if (d.phase === 'handoff') {
            show();
            if (cancelBtn) cancelBtn.title = 'Dismiss label tracking';
            if (fill) fill.style.width = '0%';
            if (text) {
                const ready = d.copied === false ? 'Instruction ready' : 'Instruction copied';
                text.textContent = `${ready} — paste and send it in ${d.clientName || 'your AI client'} · 0/${total} labels received`;
            }
        } else if (d.phase === 'tick') {
            show();
            if (fill) fill.style.width = `${pct}%`;
            if (text) {
                const labelPart = d.label ? ` — “${d.label}”` : (d.error ? ' — failed' : '');
                text.textContent = d.handoff
                    ? `Labels received from ${d.clientName || 'AI client'} (${d.index}/${total})${labelPart}`
                    : total > 1
                        ? `Labelling clusters (${d.index}/${total})${labelPart}`
                        : `Labelling cluster${labelPart}`;
            }
        } else if (d.phase === 'done') {
            if (fill) fill.style.width = '100%';
            const failures = Number(d.failed) || 0;
            if (text) text.textContent = d.handoff
                ? `Applied ${d.labelled ?? d.index}/${total} labels from ${d.clientName || 'AI client'}`
                : failures
                    ? `Labelled ${d.labelled ?? d.index}/${total}; ${failures} failed`
                    : `Labelled ${d.labelled ?? d.index}/${total} cluster${total === 1 ? '' : 's'}`;
            showToast(d.handoff
                ? `Applied ${d.labelled ?? d.index}/${total} cluster labels from ${d.clientName || 'AI client'}`
                : failures
                    ? `AI-labelled ${d.labelled ?? d.index}/${total}; ${failures} failed`
                    : `AI-labelled ${d.labelled ?? d.index}/${total} cluster${total === 1 ? '' : 's'}`,
                failures ? 'warning' : 'success');
            hideTimer = setTimeout(hide, 1200);
        } else if (d.phase === 'empty') {
            if (text) text.textContent = 'No labelable clusters';
            showToast('No labelable clusters were found; the dataset contains only outliers.', 'info');
            hideTimer = setTimeout(hide, 1500);
        } else if (d.phase === 'dismissed') {
            hide();
        } else if (d.phase === 'cancelled') {
            if (text) text.textContent = `Cancelled at ${d.index}/${total}`;
            showToast(`Cluster labelling cancelled at ${d.index}/${total}`, 'warning');
            hideTimer = setTimeout(hide, 1200);
        } else if (d.phase === 'error') {
            if (text) text.textContent = `Failed: ${d.error || 'unknown error'}`;
            hideTimer = setTimeout(hide, 2000);
        }
    });

    document.addEventListener('vectoria:local-ai-operation', syncClusterLabelToolbar);

    // Keep toolbar in sync with MCP connection + dataset state.
    document.addEventListener('vectoria:mcp-status', syncClusterLabelToolbar);
    document.addEventListener('vectoria:mcp-state', syncClusterLabelToolbar);
    document.addEventListener('vectoria:generation-mode-changed', syncClusterLabelToolbar);
    syncClusterLabelToolbar();
}

document.addEventListener('DOMContentLoaded', setupClusterLabelControls);

// ---------------------------------------------------------------------------
// Quick Analysis & Statistics modal
// ---------------------------------------------------------------------------

function _qaPipeline() {
    return window.browserML?.pipeline || null;
}

function openQuickAnalysisModal() {
    const pipeline = _qaPipeline();
    const docs = pipeline?.currentDataset?.documents;
    if (!docs || !docs.length) {
        showToast('Load and process data first', 'warning');
        return;
    }
    const modal = document.getElementById('quick-analysis-modal');
    if (!modal) return;
    try {
        renderQuickAnalysis();
    } catch (e) {
        console.error('❌ Quick analysis failed:', e);
        showToast(`Analysis failed: ${e.message}`, 'error');
        return;
    }
    clearVisualizationTransientState();
    modal.style.display = 'flex';
    document.body.classList.add('modal-open');
    requestAnimationFrame(() => modal.classList.add('modal-visible'));
}
window.openQuickAnalysisModal = openQuickAnalysisModal;

function closeQuickAnalysisModal() {
    const modal = document.getElementById('quick-analysis-modal');
    if (!modal) return;
    modal.classList.remove('modal-visible');
    setTimeout(() => {
        modal.style.display = 'none';
        document.body.classList.remove('modal-open');
    }, 250);
}
window.closeQuickAnalysisModal = closeQuickAnalysisModal;

function renderQuickAnalysis() {
    const container = document.getElementById('quick-analysis-content');
    if (!container) return;
    const pipeline = _qaPipeline();
    const ds = pipeline.currentDataset;
    const docs = ds.documents;
    const clusters = ds.clusters || [];
    const fields = Array.isArray(detectedMetadataFields) ? detectedMetadataFields : [];

    container.innerHTML =
        _qaOverviewSection(pipeline, docs, clusters) +
        _qaFieldsSection(pipeline, docs, fields) +
        _qaClusterSection(pipeline, clusters) +
        _qaExploreSection(fields);

    _qaWireExplore(fields);
}

// ---- section 1: dataset overview ------------------------------------------
function _qaOverviewSection(pipeline, docs, clusters) {
    const clusterIds = new Set();
    const sizes = new Map();
    for (const c of clusters) {
        if (c === undefined || c === null || c === -1) continue;
        clusterIds.add(c);
        sizes.set(c, (sizes.get(c) || 0) + 1);
    }
    const sizeVals = [...sizes.values()];
    const largest = sizeVals.length ? Math.max(...sizeVals) : 0;
    const smallest = sizeVals.length ? Math.min(...sizeVals) : 0;

    let outlierCount = 0;
    try {
        outlierCount = pipeline.analysis.getOutliers({ threshold: 0.5, k: docs.length }).count;
    } catch (_) { outlierCount = 0; }

    const probs = docs
        .map(d => d?.metadata?.cluster_probability)
        .filter(p => typeof p === 'number' && Number.isFinite(p));
    const avgProb = probs.length ? probs.reduce((a, b) => a + b, 0) / probs.length : null;

    const stat = (label, value) =>
        `<article class="processing-summary-stat">
            <span class="processing-summary-label">${escapeHtml(label)}</span>
            <span class="processing-summary-value">${escapeHtml(String(value))}</span>
        </article>`;

    return `<section class="qa-section">
        <h3 class="qa-section-title">Dataset Overview</h3>
        <section class="processing-summary-metrics">
            ${stat('Documents', docs.length.toLocaleString())}
            ${stat('Clusters', clusterIds.size.toLocaleString())}
            ${stat('Outliers', outlierCount.toLocaleString())}
            ${stat('Largest cluster', largest.toLocaleString())}
            ${stat('Smallest cluster', smallest.toLocaleString())}
            ${stat('Avg confidence', avgProb === null ? '—' : avgProb.toFixed(2))}
        </section>
    </section>`;
}

// ---- section 2: per-field stats -------------------------------------------
function _qaFieldsSection(pipeline, docs, fields) {
    if (!fields.length) {
        return `<section class="qa-section">
            <h3 class="qa-section-title">Field Statistics</h3>
            <p class="qa-empty">No metadata fields detected.</p>
        </section>`;
    }

    const total = docs.length;
    const rows = fields.map(field => {
        const name = field.name;
        let filled = 0;
        let sum = 0, numCount = 0;
        for (const doc of docs) {
            const v = doc?.metadata?.[name] ?? doc?.[name];
            if (v === undefined || v === null || v === '') continue;
            filled++;
            if (field.type === 'number') {
                const n = typeof v === 'number' ? v : parseFloat(v);
                if (Number.isFinite(n)) { sum += n; numCount++; }
            }
        }
        const fillPct = total ? Math.round((filled / total) * 100) : 0;
        const unique = field.uniqueValues ? field.uniqueValues.length : 0;

        let details;
        if (field.type === 'number') {
            const mean = numCount ? (sum / numCount) : null;
            const fmt = x => (x === null || x === undefined) ? '—' : (Math.abs(x) >= 1000 ? x.toLocaleString(undefined, { maximumFractionDigits: 2 }) : Number(x.toFixed(3)));
            details = `min ${fmt(field.minValue)} · max ${fmt(field.maxValue)} · mean ${fmt(mean)}`;
        } else {
            let top = [];
            try {
                const agg = pipeline.analysis.aggregate({ group_by: name, agg: 'count' });
                top = agg.groups.slice(0, 3).map(g => `${g.key} (${g.value})`);
            } catch (_) { top = []; }
            details = top.length ? top.join(', ') : '—';
        }

        return `<tr>
            <td>${escapeHtml(field.displayName || name)}</td>
            <td>${escapeHtml(field.type || 'string')}</td>
            <td>${fillPct}%</td>
            <td>${unique.toLocaleString()}</td>
            <td>${escapeHtml(details)}</td>
        </tr>`;
    }).join('');

    return `<section class="qa-section">
        <h3 class="qa-section-title">Field Statistics</h3>
        <div class="data-column-table-wrapper">
            <table class="data-column-table">
                <thead><tr><th>Field</th><th>Type</th><th>Fill</th><th>Unique</th><th>Details</th></tr></thead>
                <tbody>${rows}</tbody>
            </table>
        </div>
    </section>`;
}

// ---- section 3: cluster breakdown -----------------------------------------
function _qaClusterSection(pipeline, clusters) {
    const sizes = new Map();
    for (const c of clusters) {
        if (c === undefined || c === null) continue;
        sizes.set(c, (sizes.get(c) || 0) + 1);
    }
    if (!sizes.size) {
        return `<section class="qa-section">
            <h3 class="qa-section-title">Cluster Breakdown</h3>
            <p class="qa-empty">No clusters available.</p>
        </section>`;
    }

    let kwMap = null;
    try { kwMap = pipeline.clustering?.getClusterKeywords?.(); } catch (_) { kwMap = null; }

    const ordered = [...sizes.entries()].sort((a, b) => b[1] - a[1]);
    const rows = ordered.map(([cid, size]) => {
        let label;
        if (cid === -1) {
            label = 'Outliers';
        } else {
            const custom = pipeline.getCustomClusterLabel?.(cid);
            label = (custom && custom.label) || `Cluster ${cid}`;
        }
        const keywords = (kwMap && kwMap.get(cid)) ? kwMap.get(cid).slice(0, 5).join(', ') : '—';
        return `<tr>
            <td>${escapeHtml(String(cid))}</td>
            <td>${escapeHtml(label)}</td>
            <td>${size.toLocaleString()}</td>
            <td>${escapeHtml(keywords)}</td>
        </tr>`;
    }).join('');

    return `<section class="qa-section">
        <h3 class="qa-section-title">Cluster Breakdown</h3>
        <div class="data-column-table-wrapper">
            <table class="data-column-table">
                <thead><tr><th>ID</th><th>Label</th><th>Size</th><th>Top keywords</th></tr></thead>
                <tbody>${rows}</tbody>
            </table>
        </div>
    </section>`;
}

// ---- section 4: interactive aggregate + cross-tab -------------------------
function _qaExploreSection(fields) {
    const fieldOpts = (includeNumericOnly) => {
        const opts = ['<option value="__cluster__">Cluster</option>'];
        for (const f of fields) {
            if (includeNumericOnly && f.type !== 'number') continue;
            opts.push(`<option value="${escapeHtml(f.name)}">${escapeHtml(f.displayName || f.name)}</option>`);
        }
        return opts.join('');
    };

    return `<section class="qa-section">
        <h3 class="qa-section-title">Aggregate</h3>
        <div class="qa-controls">
            <select id="qa-agg-group" class="qa-select">${fieldOpts(false)}</select>
            <select id="qa-agg-metric" class="qa-select">
                <option value="__count__">Count</option>
                ${fields.filter(f => f.type === 'number').map(f => `<option value="${escapeHtml(f.name)}">${escapeHtml(f.displayName || f.name)}</option>`).join('')}
            </select>
            <select id="qa-agg-fn" class="qa-select">
                <option value="count">count</option>
                <option value="mean">mean</option>
                <option value="sum">sum</option>
                <option value="median">median</option>
                <option value="min">min</option>
                <option value="max">max</option>
            </select>
            <button id="qa-agg-run" type="button" class="apply-filters-btn">Run</button>
        </div>
        <div id="qa-agg-result" class="qa-result"></div>

        <h3 class="qa-section-title" style="margin-top:18px;">Cross-Tabulation</h3>
        <div class="qa-controls">
            <select id="qa-xt-row" class="qa-select">${fieldOpts(false)}</select>
            <select id="qa-xt-col" class="qa-select">${fieldOpts(false)}</select>
            <select id="qa-xt-norm" class="qa-select">
                <option value="none">No normalize</option>
                <option value="row">By row</option>
                <option value="col">By column</option>
                <option value="total">By total</option>
            </select>
            <button id="qa-xt-run" type="button" class="apply-filters-btn">Run</button>
        </div>
        <div id="qa-xt-result" class="qa-result"></div>
    </section>`;
}

function _qaWireExplore(fields) {
    const pipeline = _qaPipeline();

    const aggRun = document.getElementById('qa-agg-run');
    if (aggRun) {
        aggRun.addEventListener('click', () => {
            const group_by = document.getElementById('qa-agg-group').value;
            const metric = document.getElementById('qa-agg-metric').value;
            const agg = document.getElementById('qa-agg-fn').value;
            const out = document.getElementById('qa-agg-result');
            try {
                const res = pipeline.analysis.aggregate({ group_by, metric, agg });
                const fmt = v => Number.isInteger(v) ? v.toLocaleString() : Number(v.toFixed(3));
                const rows = res.groups.slice(0, 100).map(g =>
                    `<tr><td>${escapeHtml(g.key)}</td><td>${fmt(g.value)}</td><td>${g.n.toLocaleString()}</td></tr>`
                ).join('');
                out.innerHTML = `<div class="data-column-table-wrapper"><table class="data-column-table">
                    <thead><tr><th>Group</th><th>${escapeHtml(agg)}</th><th>n</th></tr></thead>
                    <tbody>${rows}</tbody></table></div>`;
            } catch (e) {
                out.innerHTML = `<p class="qa-empty">${escapeHtml(e.message)}</p>`;
            }
        });
    }

    const xtRun = document.getElementById('qa-xt-run');
    if (xtRun) {
        xtRun.addEventListener('click', () => {
            const row_field = document.getElementById('qa-xt-row').value;
            const col_field = document.getElementById('qa-xt-col').value;
            const normalize = document.getElementById('qa-xt-norm').value;
            const out = document.getElementById('qa-xt-result');
            try {
                const res = pipeline.analysis.crossTabulate({ row_field, col_field, normalize });
                const fmt = v => (normalize === 'none') ? (v || 0).toLocaleString() : Number((v || 0).toFixed(3));
                const head = `<tr><th></th>${res.col_keys.map(c => `<th>${escapeHtml(c)}</th>`).join('')}</tr>`;
                const body = res.row_keys.map(rk =>
                    `<tr><th>${escapeHtml(rk)}</th>${res.col_keys.map(ck => `<td>${fmt(res.table[rk][ck])}</td>`).join('')}</tr>`
                ).join('');
                const stats = `n=${res.n.toLocaleString()} · χ²=${res.chi_square.toFixed(2)} · dof=${res.dof} · p=${res.p_value.toFixed(4)} · Cramér's V=${res.cramers_v.toFixed(3)}`;
                out.innerHTML = `<div class="data-column-table-wrapper"><table class="data-column-table qa-xtab">
                    <thead>${head}</thead><tbody>${body}</tbody></table></div>
                    <p class="qa-stats">${escapeHtml(stats)}</p>`;
            } catch (e) {
                out.innerHTML = `<p class="qa-empty">${escapeHtml(e.message)}</p>`;
            }
        });
    }
}

function setupQuickAnalysisControls() {
    const openBtn = document.getElementById('quick-analysis-btn');
    if (openBtn) openBtn.addEventListener('click', openQuickAnalysisModal);

    const closeBtn = document.getElementById('close-quick-analysis');
    if (closeBtn) closeBtn.addEventListener('click', closeQuickAnalysisModal);

    const modal = document.getElementById('quick-analysis-modal');
    if (modal) {
        modal.addEventListener('click', (e) => {
            if (e.target === modal) closeQuickAnalysisModal();
        });
    }
}
document.addEventListener('DOMContentLoaded', setupQuickAnalysisControls);

// Enhanced visualization initialization with WebGL support
function loadVisualizationData() {
    fetch('/api/visualization_data')
        .then(response => {
            if (!response.ok) {
                throw new Error(`HTTP ${response.status}: ${response.statusText}`);
            }
            return response.json();
        })
        .then(data => {
            currentVisualizationData = data;
            window.currentVisualizationData = data; // Make available globally for fast search
            unlockTextList('data refreshed');

            colorCache.clear();
            
            // Ensure color consistency from server data
            if (data.cluster_colors) {
                colorCache.clear();
                Object.entries(data.cluster_colors).forEach(([clusterId, color]) => {
                    const numericId = parseInt(clusterId, 10);
                    const topicName = (data.cluster_names && data.cluster_names[clusterId]) || null;
                    colorCache.set(numericId, color);
                    colorManager.registerColor(numericId, topicName, color);
                });
            }
            
            // Initialize enhanced visualization with WebGL support
            initializeEnhancedVisualization(data);
            
            // Update text list with consistent colors
            updateTextList(data.points);
            
            // Load metadata schema from backend if available
            loadMetadataFromProcessedData().catch(console.error);
            
        })
        .catch(error => {
            console.error('Error loading visualization data:', error);
            
            const vizContainer = document.getElementById('main-viz-container');
            const loader = document.getElementById('loader');
            const vizError = document.getElementById('visualization-error');
            
            if (loader) loader.style.display = 'none';
            
            if (vizError) {
                vizError.textContent = `Failed to load visualization: ${error.message}`;
                vizError.style.display = 'block';
            }
        });
}

function initializeEnhancedVisualization(data) {
    // Check if canvas element exists
    const canvas = document.getElementById('viz-canvas');
    if (!canvas) {
        console.warn('Canvas element not found, deferring visualization initialization...');
        // Store data for later initialization when tab becomes visible
        window._pendingVisualizationData = data;
        return;
    }

    try {
        // Initialize WebGL-enhanced canvas visualization
        if (window.mainVisualization) {
            window.mainVisualization.destroy();
        }

        // Try WebGL first, fall back to Canvas 2D
        const useWebGL = window.EnhancedCanvasVisualization && window.WebGLRenderer;

        if (useWebGL) {
            window.mainVisualization = new window.EnhancedCanvasVisualization(
                'viz-canvas',
                'tooltip',
                {
                    useWebGL: true,
                    maxPoints: 2000000,
                    enableOutlines: true
                }
            );
        } else {
            window.mainVisualization = new CanvasVisualization('viz-canvas', 'tooltip');
        }

        // Check if visualization was created successfully
        if (!window.mainVisualization || !window.mainVisualization.canvas) {
            console.warn('Visualization canvas not ready, deferring...');
            window._pendingVisualizationData = data;
            return;
        }

        // Load data with enhanced color consistency
        window.mainVisualization.loadData(data.points);

        // Hide loader and error messages
        const loader = document.getElementById('loader');
        const vizError = document.getElementById('visualization-error');
        const noDataMessage = document.getElementById('no-data-message');

        if (loader) loader.style.display = 'none';
        if (vizError) vizError.style.display = 'none';
        if (noDataMessage) noDataMessage.style.display = 'none';

        // Clear pending data since we've initialized
        window._pendingVisualizationData = null;

        const actualMode = (window.mainVisualization && window.mainVisualization.useWebGL) ? 'WebGL' : 'Canvas 2D';
    } catch (error) {
        console.error('Error initializing visualization:', error);

        // Fallback to basic Canvas 2D if enhanced fails
        try {
            window.mainVisualization = new CanvasVisualization('viz-canvas', 'tooltip');
            if (window.mainVisualization && window.mainVisualization.canvas) {
                window.mainVisualization.loadData(data.points);
                window._pendingVisualizationData = null;
            } else {
                window._pendingVisualizationData = data;
            }
        } catch (fallbackError) {
            console.error('Fallback visualization also failed:', fallbackError);
            window._pendingVisualizationData = data;
        }
    }
}

// =================================================================
// ENHANCED CSS INTEGRATION - Connect new styles with existing logic
// =================================================================

/**
 * Initialize all CSS enhancements when the DOM is ready
 */
function initializeEnhancements() {
    // Initialize fast search integration
    initializeFastSearchIntegration();
    
    // Initialize tooltip enhancements
    initializeTooltipEnhancements();
    
    // Initialize responsive enhancements
    initializeResponsiveEnhancements();
    
}

/**
 * Fast Search Integration
 */
function initializeFastSearchIntegration() {
    // Connect fast search with visualization highlighting
    if (window.globalSearchInterface && window.mainVisualization) {
        const originalHighlightFn = window.globalSearchInterface.highlightFastSearchResults;
        
        window.globalSearchInterface.highlightFastSearchResults = function(results) {
            // Call original function
            if (originalHighlightFn) {
                originalHighlightFn.call(this, results);
            }
            
            // Add CSS class enhancements
            const textItems = document.querySelectorAll('.text-item.search-match');
            textItems.forEach((item, index) => {
                // Add enhanced CSS classes for fast search results
                item.classList.add('fast-match');
                
                // Add performance indicators
                if (index < 5) { // Top 5 results get priority styling
                    item.classList.add('priority-result');
                }
            });
            
            // Update results counter with new styling
            const counter = document.querySelector('.search-results-counter');
            if (counter) {
                counter.classList.add('enhanced-counter');
            }
        };
    }
}

/**
 * Tooltip Enhancement Integration
 */
function initializeTooltipEnhancements() {
    if (window.mainVisualization && window.mainVisualization.showTooltip) {
        const originalShowTooltip = window.mainVisualization.showTooltip;
        
        window.mainVisualization.showTooltip = function(point, clientX, clientY) {
            // Call original tooltip logic
            originalShowTooltip.call(this, point, clientX, clientY);
            
            // Add CSS custom properties for dynamic positioning
            const tooltip = document.getElementById('tooltip');
            if (tooltip) {
                const rect = tooltip.getBoundingClientRect();
                const canvasRect = this.canvas.getBoundingClientRect();
                
                // Calculate optimal position using CSS variables
                let optimalX = clientX - canvasRect.left;
                let optimalY = clientY - canvasRect.top;
                
                // Dynamic repositioning with CSS custom properties
                tooltip.style.setProperty('--tooltip-offset-x', `${optimalX}px`);
                tooltip.style.setProperty('--tooltip-offset-y', `${optimalY}px`);
                
                // Add positioning classes based on viewport constraints
                tooltip.classList.remove('tooltip-top', 'tooltip-bottom', 'tooltip-left', 'tooltip-right');
                
                if (optimalX + rect.width > canvasRect.width) {
                    tooltip.classList.add('tooltip-left');
                }
                if (optimalY - rect.height < 0) {
                    tooltip.classList.add('tooltip-bottom');
                }
            }
        };
    }
}



/**
 * Responsive Enhancement Integration
 */
function initializeResponsiveEnhancements() {
    // Add responsive breakpoint detection
    function updateBreakpoint() {
        const width = window.innerWidth;
        const body = document.body;
        
        body.classList.remove('bp-mobile', 'bp-tablet', 'bp-desktop', 'bp-wide');
        
        if (width < 768) {
            body.classList.add('bp-mobile');
        } else if (width < 1024) {
            body.classList.add('bp-tablet');
        } else if (width < 1440) {
            body.classList.add('bp-desktop');
        } else {
            body.classList.add('bp-wide');
        }
    }
    
    // Update on load and resize
    updateBreakpoint();
    window.addEventListener('resize', updateBreakpoint);
    
    // Add high contrast and reduced motion detection
    if (window.matchMedia) {
        const prefersHighContrast = window.matchMedia('(prefers-contrast: high)');
        const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
        
        function updateAccessibilityClasses() {
            document.body.classList.toggle('high-contrast', prefersHighContrast.matches);
            document.body.classList.toggle('reduced-motion', prefersReducedMotion.matches);
        }
        
        updateAccessibilityClasses();
        
        prefersHighContrast.addListener(updateAccessibilityClasses);
        prefersReducedMotion.addListener(updateAccessibilityClasses);
    }
}

/**
 * Zoom Indicator Integration
 */
function initializeZoomIndicator() {
    if (!window.mainVisualization) return;
    
    const vizContainer = document.querySelector('.visualization-container');
    if (!vizContainer) return;
    
    // Create zoom indicator
    const zoomIndicator = document.createElement('div');
    zoomIndicator.className = 'zoom-indicator';
    zoomIndicator.textContent = '1.0x';
    vizContainer.appendChild(zoomIndicator);
    
    // Update zoom indicator when zoom changes
    const originalHandleWheel = window.mainVisualization.handleWheel;
    if (originalHandleWheel) {
        window.mainVisualization.handleWheel = function(e) {
            originalHandleWheel.call(this, e);
            
            // Update zoom display
            zoomIndicator.textContent = `${this.zoomScale.toFixed(1)}x`;
            zoomIndicator.classList.add('visible');
            
            // Hide after delay
            clearTimeout(this.zoomIndicatorTimeout);
            this.zoomIndicatorTimeout = setTimeout(() => {
                zoomIndicator.classList.remove('visible');
            }, 1500);
        };
    }
}

// Initialize enhancements when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    // Wait a bit for other scripts to load
    setTimeout(() => {
        initializeEnhancements();
        initializeZoomIndicator();
    }, 100);
});

// Also initialize when visualization data is loaded
const originalInitVisualization = initializeVisualization;
if (originalInitVisualization) {
    window.initializeVisualization = function(data) {
        const result = originalInitVisualization.call(this, data);
        
        // Apply enhancements after visualization is ready
        setTimeout(() => {
            initializeEnhancements();
            initializeZoomIndicator();
        }, 200);
        
        return result;
    };
}

// Make enhancement functions globally available for debugging
window.initializeEnhancements = initializeEnhancements;
window.initializeFastSearchIntegration = initializeFastSearchIntegration;
window.initializeTooltipEnhancements = initializeTooltipEnhancements;

const CHUNKING_STRATEGY_HELP = {
    token: 'Predictable character-sized chunks with configurable overlap.',
    recursive: 'Preserves paragraph, sentence, punctuation, and word boundaries where possible.',
    sentence: 'Builds chunks from complete sentences using configurable boundary delimiters.',
    semantic: 'Finds topic changes by comparing local sentence-window embeddings.',
    code: 'Uses a browser Tree-sitter grammar to preserve code structure.',
    table: 'Splits Markdown or HTML tables while repeating their headers.',
    fast: 'Uses Chonkie WASM boundary detection. Chunk size is measured in UTF-8 bytes.'
};

function updateChunkingStrategyUI() {
    const strategy = document.getElementById('chunking-strategy')?.value || 'token';
    const sentenceOptions = document.getElementById('chunking-sentence-options');
    const semanticOptions = document.getElementById('chunking-semantic-options');
    const codeOptions = document.getElementById('chunking-code-options');
    const tableOptions = document.getElementById('chunking-table-options');
    const fastOptions = document.getElementById('chunking-fast-options');
    const tableMode = document.getElementById('table-mode')?.value || 'row';
    const tableRowsGroup = document.getElementById('table-rows-per-chunk-group');
    const overlapGroup = document.getElementById('chunk-overlap-group');
    const help = document.getElementById('chunking-strategy-help');
    const sizeInput = document.getElementById('chunk-size');
    const sizeHelp = document.getElementById('chunk-size-help');

    if (sentenceOptions) sentenceOptions.style.display = (strategy === 'sentence' || strategy === 'semantic') ? 'block' : 'none';
    if (semanticOptions) semanticOptions.style.display = strategy === 'semantic' ? 'block' : 'none';
    if (codeOptions) codeOptions.style.display = strategy === 'code' ? 'block' : 'none';
    if (tableOptions) tableOptions.style.display = strategy === 'table' ? 'block' : 'none';
    if (fastOptions) fastOptions.style.display = strategy === 'fast' ? 'block' : 'none';
    if (tableRowsGroup) tableRowsGroup.style.display = tableMode === 'row' ? '' : 'none';
    if (overlapGroup) overlapGroup.style.display = (strategy === 'token' || strategy === 'sentence') ? '' : 'none';
    if (help) help.textContent = CHUNKING_STRATEGY_HELP[strategy] || CHUNKING_STRATEGY_HELP.token;
    if (sizeHelp) {
        if (strategy === 'fast') {
            sizeHelp.textContent = 'UTF-8 bytes per chunk (multibyte characters may use more than one byte)';
        } else if (strategy === 'table' && tableMode === 'row') {
            sizeHelp.textContent = 'Used only when table chunks are sized by characters';
        } else {
            sizeHelp.textContent = 'Characters per chunk (~128 tokens at 512 chars)';
        }
    }
    if (sizeInput) {
        sizeInput.max = strategy === 'fast' ? '16384' : '4096';
        sizeInput.step = strategy === 'fast' ? '256' : '64';
    }
}

function setupChunkingStrategyControls() {
    const strategySelect = document.getElementById('chunking-strategy');
    if (!strategySelect || strategySelect.dataset.strategyUiInitialized === 'true') return;
    strategySelect.dataset.strategyUiInitialized = 'true';
    strategySelect.addEventListener('change', updateChunkingStrategyUI);
    document.getElementById('table-mode')?.addEventListener('change', updateChunkingStrategyUI);
    updateChunkingStrategyUI();
}

function organizeAdvancedSettings() {
    // Search & answers now lives directly in the settings shell. Keep this
    // compatibility initializer because other modules still own its values.
    if (typeof initializeQuickSettingsModal === 'function') {
        initializeQuickSettingsModal();
    }
}

function selectAdvancedSettingsCategory(category = 'storage') {
    const modal = document.getElementById('advanced-settings-modal');
    if (!modal) return;

    const buttons = Array.from(modal.querySelectorAll('.settings-nav-btn'));
    const selectedButton = buttons.find(button => button.dataset.category === category)
        || buttons.find(button => button.dataset.category === 'storage');
    const selectedCategory = selectedButton?.dataset.category || 'storage';

    buttons.forEach(button => {
        const isSelected = button === selectedButton;
        button.classList.toggle('active', isSelected);
        button.setAttribute('aria-selected', String(isSelected));
        button.tabIndex = isSelected ? 0 : -1;
    });
    modal.querySelectorAll('.settings-category').forEach(panel => {
        const isSelected = panel.dataset.category === selectedCategory;
        panel.classList.toggle('active', isSelected);
        panel.hidden = !isSelected;
    });

    const content = modal.querySelector('.settings-content');
    if (content) content.scrollTop = 0;

    if (selectedCategory === 'rag' && typeof window.loadQuickSettingsFromStorage === 'function') {
        window.loadQuickSettingsFromStorage();
    }
}

window.openAdvancedSettingsCategory = function(category = 'storage') {
    openAdvancedSettingsModal(category);
};

// Settings UI initialization function
function initializeSettingsUI() {
    organizeAdvancedSettings();

    // Initialize settings navigation
    const settingsNavBtns = Array.from(document.querySelectorAll('.settings-nav-btn'));
    
    settingsNavBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            selectAdvancedSettingsCategory(btn.dataset.category);
        });

        btn.addEventListener('keydown', event => {
            const currentIndex = settingsNavBtns.indexOf(btn);
            let nextIndex = null;
            if (event.key === 'ArrowDown' || event.key === 'ArrowRight') {
                nextIndex = (currentIndex + 1) % settingsNavBtns.length;
            } else if (event.key === 'ArrowUp' || event.key === 'ArrowLeft') {
                nextIndex = (currentIndex - 1 + settingsNavBtns.length) % settingsNavBtns.length;
            } else if (event.key === 'Home') {
                nextIndex = 0;
            } else if (event.key === 'End') {
                nextIndex = settingsNavBtns.length - 1;
            }

            if (nextIndex !== null) {
                event.preventDefault();
                const nextButton = settingsNavBtns[nextIndex];
                selectAdvancedSettingsCategory(nextButton.dataset.category);
                nextButton.focus();
            }
        });
    });

    selectAdvancedSettingsCategory('storage');

    setupChunkingStrategyControls();
    
    // Initialize range value displays
    const ranges = document.querySelectorAll('input[type="range"]');
    ranges.forEach(range => {
        const valueDisplay = range.nextElementSibling;
        if (valueDisplay && valueDisplay.classList.contains('range-value')) {
            // Update display on input
            range.addEventListener('input', () => {
                // Special formatting for percentage-based sliders
                if (range.id === 'hdbscan-sample-ratio') {
                    valueDisplay.textContent = Math.round(parseFloat(range.value) * 100) + '%';
                } else {
                    valueDisplay.textContent = range.value;
                }
            });

            // Initialize display
            if (range.id === 'hdbscan-sample-ratio') {
                valueDisplay.textContent = Math.round(parseFloat(range.value) * 100) + '%';
            } else {
                valueDisplay.textContent = range.value;
            }
        }
    });
    
    // Initialize settings action buttons
    const resetBtn = document.getElementById('reset-settings-btn');
    
    if (resetBtn) {
        resetBtn.addEventListener('click', resetConfiguration);
    }
    
    // Sync advanced panel with persisted RAG defaults/local settings
    applyRAGSettingsToForms();
    
    // Add auto-save functionality - save settings automatically when changed
    setupAutoSaveSettings();
    
}

// Auto-save settings when any input changes (debounced)
let autoSaveTimeout = null;
function setupAutoSaveSettings() {
    const modal = document.getElementById('advanced-settings-modal');
    if (!modal) return;

    // Get all form inputs in the settings modal
    const inputs = modal.querySelectorAll('input, select, textarea');

    // These controls have their own confirmation-modal flow and must NOT be auto-saved
    const modalControlledIds = new Set(['llm-model-id', 'context-window-size']);

    inputs.forEach(input => {
        // Skip the save/reset/load buttons themselves
        if (input.id === 'save-settings-btn' || input.id === 'reset-settings-btn') {
            return;
        }

        // Skip controls that require a confirmation modal (model, context window)
        if (modalControlledIds.has(input.id)) {
            return;
        }

        // Use 'input' event for range sliders and number inputs (fires on each keystroke/drag)
        // Use 'change' event for select, checkbox, and text inputs
        const eventType = (input.type === 'range' || input.type === 'number') ? 'input' : 'change';

        input.addEventListener(eventType, () => {
            // Debounce auto-save to avoid excessive saves
            clearTimeout(autoSaveTimeout);
            autoSaveTimeout = setTimeout(() => {
                autoSaveConfiguration();
            }, 500); // Save 500ms after last change
        });
    });

}

async function autoSaveConfiguration() {
    try {
        const config = collectConfigurationData();

        // Use updateConfig (deep merge) to preserve sections not in the Advanced Settings modal
        // (hyde, ui_preferences, visualization)
        if (window.ConfigManager) {
            window.ConfigManager.updateConfig(config);
            showAutoSaveIndicator();
        } else {
            console.warn('⚠️ ConfigManager not available yet');
        }

    } catch (error) {
        console.error('Error auto-saving configuration:', error);
        // Silently fail for auto-save, don't disturb user with toast
    }
}

function showAutoSaveIndicator() {
    const label = document.querySelector('#advanced-settings-modal .settings-autosave-label');
    if (label) {
        const originalText = label.innerHTML;
        label.innerHTML = '<i class="fas fa-check-circle" aria-hidden="true"></i> Saved';
        setTimeout(() => {
            label.innerHTML = originalText;
        }, 1500);
    }
}

// Configuration management functions
async function saveConfiguration() {
    const saveBtn = document.getElementById('save-settings-btn');
    const originalText = saveBtn?.textContent || '';

    try {
        if (saveBtn) {
            saveBtn.textContent = 'Saving...';
            saveBtn.disabled = true;
        }

        const config = collectConfigurationData();

        // Use updateConfig (deep merge) to preserve sections not in the Advanced Settings modal
        // (hyde, ui_preferences, visualization)
        if (window.ConfigManager) {
            window.ConfigManager.updateConfig(config);
            showToast('Configuration saved successfully!', 'success');

            // Update current markers
            const llmModelId = document.getElementById('llm-model-id');
            if (llmModelId) llmModelId.setAttribute('data-current-model', llmModelId.value);
        } else {
            throw new Error('Configuration manager not available');
        }

    } catch (error) {
        console.error('Error saving configuration:', error);
        showToast(`Failed to save configuration: ${error.message}`, 'error');
    } finally {
        if (saveBtn) {
            saveBtn.textContent = originalText;
            saveBtn.disabled = false;
        }
    }
}

function resetConfiguration() {
    const modal = document.getElementById('reset-settings-modal');
    if (!modal) return;

    clearVisualizationTransientState();
    modal.style.display = 'flex';

    const closeModal = () => {
        modal.style.display = 'none';
        confirmBtn.removeEventListener('click', onConfirm);
        cancelBtn.removeEventListener('click', onCancel);
        cancelXBtn.removeEventListener('click', onCancel);
        modal.removeEventListener('click', onOverlay);
        document.removeEventListener('keydown', onEscape);
    };

    const onConfirm = () => {
        closeModal();
        try {
            if (window.ConfigManager) {
                const defaults = window.ConfigManager.DEFAULT_CONFIG;
                const currentConfig = window.ConfigManager.getConfig();
                const partialReset = {
                    llm: { ...defaults.llm },
                    embeddings: { ...defaults.embeddings },
                    chunking: { ...defaults.chunking },
                    rag_prompts: { ...defaults.rag_prompts },
                    chat: { ...defaults.chat },
                    search: { ...defaults.search },
                    clustering: { ...defaults.clustering },
                    visualization: { ...defaults.visualization },
                    ui_preferences: { ...defaults.ui_preferences },
                    hyde: { ...defaults.hyde }
                };
                window.ConfigManager.saveConfig(partialReset);
            }
            window.location.reload();
        } catch (error) {
            console.error('Error resetting configuration:', error);
            showToast(`Failed to reset configuration: ${error.message}`, 'error');
        }
    };

    const onCancel = () => { closeModal(); };
    const onOverlay = (evt) => { if (evt.target === modal) onCancel(); };
    const onEscape = (evt) => { if (evt.key === 'Escape') onCancel(); };

    const confirmBtn = document.getElementById('reset-settings-confirm');
    const cancelBtn = document.getElementById('reset-settings-cancel');
    const cancelXBtn = document.getElementById('reset-settings-cancel-x');

    confirmBtn.addEventListener('click', onConfirm);
    cancelBtn.addEventListener('click', onCancel);
    cancelXBtn.addEventListener('click', onCancel);
    modal.addEventListener('click', onOverlay);
    document.addEventListener('keydown', onEscape);
}

/**
 * Setup bidirectional sync between duplicate controls via ConfigManager observers
 * This ensures when config changes in one location, all UI controls update
 */
function setupConfigSync() {
    if (!window.ConfigManager) {
        console.warn('⚠️ ConfigManager not available, skipping config sync setup');
        return;
    }

    // Observe config changes and sync UI controls
    window.ConfigManager.observeConfig((newConfig) => {
        // Sync search type
        const searchTypeSelect = document.getElementById('search-type');
        if (searchTypeSelect && newConfig.ui_preferences?.search_type) {
            if (searchTypeSelect.value !== newConfig.ui_preferences.search_type) {
                searchTypeSelect.value = newConfig.ui_preferences.search_type;
            }
        }

        // Sync result count
        const resultCountSelect = document.getElementById('result-count');
        if (resultCountSelect && newConfig.ui_preferences?.result_count !== undefined) {
            const newValue = String(newConfig.ui_preferences.result_count);
            if (resultCountSelect.value !== newValue) {
                resultCountSelect.value = newValue;
            }
        }

        // Sync HyDE toggle
        const hydeToggle = document.getElementById('hyde-mode-toggle');
        if (hydeToggle && newConfig.ui_preferences?.hyde_enabled !== undefined) {
            if (hydeToggle.checked !== newConfig.ui_preferences.hyde_enabled) {
                hydeToggle.checked = newConfig.ui_preferences.hyde_enabled;
            }
        }

        const highlightToggle = document.getElementById('highlight-results');
        if (highlightToggle && newConfig.ui_preferences?.highlight_results !== undefined) {
            const enabled = Boolean(newConfig.ui_preferences.highlight_results);
            highlightToggle.checked = enabled;
            if (!enabled) window.globalSearchInterface?.clearVisualizationHighlight?.();
            window.globalSearchInterface?.updateSearchResultsFooterMessages?.(enabled);
        }

        const rerankerToggle = document.getElementById('reranker-enabled');
        if (rerankerToggle && newConfig.search?.reranker_enabled !== undefined) {
            rerankerToggle.checked = newConfig.search.reranker_enabled === true;
        }

        const hoverMetadataToggle = document.getElementById('hover-metadata-enabled');
        if (hoverMetadataToggle && newConfig.ui_preferences?.hover_metadata !== undefined) {
            hoverMetadataToggle.checked = newConfig.ui_preferences.hover_metadata !== false;
        }

        // Sync the in-place Search & answers controls.
        const advancedModal = document.getElementById('advanced-settings-modal');
        if (advancedModal) {
            const vectorWeightSlider = document.getElementById('quick-vector-weight');
            if (vectorWeightSlider && newConfig.search?.vector_weight !== undefined) {
                vectorWeightSlider.value = newConfig.search.vector_weight * 100;
            }

            const retrievalKSlider = document.getElementById('quick-retrieval-k');
            if (retrievalKSlider && newConfig.search?.retrieval_k !== undefined) {
                retrievalKSlider.value = newConfig.search.retrieval_k;
            }

            const quickTempSlider = document.getElementById('quick-temperature');
            if (quickTempSlider && newConfig.llm?.temperature !== undefined) {
                quickTempSlider.value = newConfig.llm.temperature;
            }

            const quickMaxTokensSlider = document.getElementById('quick-max-tokens');
            if (quickMaxTokensSlider && newConfig.llm?.max_tokens !== undefined) {
                quickMaxTokensSlider.value = newConfig.llm.max_tokens;
            }

            const quickTopPSlider = document.getElementById('quick-top-p');
            if (quickTopPSlider && newConfig.llm?.top_p !== undefined) {
                quickTopPSlider.value = newConfig.llm.top_p;
            }

            const quickRepeatPenaltySlider = document.getElementById('quick-repeat-penalty');
            if (quickRepeatPenaltySlider && newConfig.llm?.repeat_penalty !== undefined) {
                quickRepeatPenaltySlider.value = newConfig.llm.repeat_penalty;
            }

            // Sync prompts in Quick Settings
            const quickSystemPrompt = document.getElementById('quick-system-prompt');
            if (quickSystemPrompt && newConfig.rag_prompts?.system_prompt !== undefined) {
                quickSystemPrompt.value = newConfig.rag_prompts.system_prompt;
            }

            const quickUserTemplate = document.getElementById('quick-user-template');
            if (quickUserTemplate && newConfig.rag_prompts?.user_template !== undefined) {
                quickUserTemplate.value = newConfig.rag_prompts.user_template;
            }

            // Sync HyDE settings
            const hydeTemp = document.getElementById('hyde-temperature');
            if (hydeTemp && newConfig.hyde?.temperature !== undefined) {
                hydeTemp.value = newConfig.hyde.temperature;
            }

            const hydeMaxTokens = document.getElementById('hyde-max-tokens');
            if (hydeMaxTokens && newConfig.hyde?.max_tokens !== undefined) {
                hydeMaxTokens.value = newConfig.hyde.max_tokens;
            }

            const hydePrompt = document.getElementById('hyde-prompt');
            if (hydePrompt && newConfig.hyde?.prompt !== undefined) {
                hydePrompt.value = newConfig.hyde.prompt;
            }

            const vectorPercent = parseInt(vectorWeightSlider?.value || '60', 10);
            const displays = {
                'quick-weight-value': `${vectorPercent} / ${100 - vectorPercent}`,
                'quick-retrieval-k-value': retrievalKSlider?.value,
                'quick-temperature-value': quickTempSlider?.value,
                'quick-max-tokens-value': quickMaxTokensSlider?.value,
                'quick-top-p-value': quickTopPSlider?.value,
                'quick-repeat-penalty-value': quickRepeatPenaltySlider?.value,
                'hyde-temperature-value': hydeTemp?.value,
                'hyde-max-tokens-value': hydeMaxTokens?.value
            };
            Object.entries(displays).forEach(([id, value]) => {
                const display = document.getElementById(id);
                if (display && value !== undefined) display.textContent = value;
            });
        }
    });

}

function collectConfigurationData() {
    const getValueSafe = (id, defaultValue = '') => {
        const el = document.getElementById(id);
        return el ? el.value : defaultValue;
    };

    const getCheckedSafe = (id, defaultValue = false) => {
        const el = document.getElementById(id);
        return el ? el.checked : defaultValue;
    };

    const decodeEscapes = (value) => String(value || '')
        .replace(/\\n/g, '\n')
        .replace(/\\t/g, '\t')
        .replace(/\\r/g, '\r');

    const getSentenceDelimiters = () => {
        const value = getValueSafe('sentence-delimiters');
        if (!value) return defaults.chunking?.sentence_delimiters || ['. ', '! ', '? ', '\n'];
        const delimiters = value.split('\n')
            .filter(line => line.length > 0)
            .map(decodeEscapes);
        return delimiters.length ? delimiters : ['. ', '! ', '? ', '\n'];
    };

    // Read saved config to preserve values for fields not present in the Advanced Settings modal DOM
    const savedConfig = window.ConfigManager ? window.ConfigManager.getConfig() : {};
    const defaults = window.ConfigManager ? window.ConfigManager.DEFAULT_CONFIG : {};

    // Helper: use DOM element value if it exists, otherwise preserve saved config value, then default
    const getFromDomOrConfig = (id, configPath, defaultValue) => {
        const el = document.getElementById(id);
        if (el) return el.value;
        // Element doesn't exist in DOM - preserve current saved config value
        const parts = configPath.split('.');
        let val = savedConfig;
        for (const p of parts) { val = val?.[p]; }
        return val !== undefined ? val : defaultValue;
    };

    return {
        llm: {
            model_id: savedConfig.llm?.model_id || getValueSafe('llm-model-id', defaults.llm?.model_id),
            reasoning_mode: getValueSafe(
                'llm-reasoning-mode',
                savedConfig.llm?.reasoning_mode || defaults.llm?.reasoning_mode || 'direct'
            ),
            temperature: parseFloat(getFromDomOrConfig('quick-temperature', 'llm.temperature', defaults.llm?.temperature)),
            max_tokens: parseInt(getFromDomOrConfig('quick-max-tokens', 'llm.max_tokens', defaults.llm?.max_tokens), 10),
            top_p: parseFloat(getFromDomOrConfig('quick-top-p', 'llm.top_p', defaults.llm?.top_p)),
            repeat_penalty: parseFloat(getFromDomOrConfig('quick-repeat-penalty', 'llm.repeat_penalty', defaults.llm?.repeat_penalty)),
            context_window_size: savedConfig.llm?.context_window_size || parseInt(getValueSafe('context-window-size', String(defaults.llm?.context_window_size)), 10)
        },
        embeddings: {
            model_name: 'intfloat/multilingual-e5-small',
            batch_size: getValueSafe('embedding-batch-size') ? parseInt(getValueSafe('embedding-batch-size'), 10) : (savedConfig.embeddings?.batch_size ?? null),
            device: savedConfig.embeddings?.device ?? defaults.embeddings?.device ?? 'auto',
            max_length: parseInt(getValueSafe('embedding-max-length', String(defaults.embeddings?.max_length)), 10),
            tokens_per_batch: getValueSafe('embedding-tokens-per-batch') ? parseInt(getValueSafe('embedding-tokens-per-batch'), 10) : (savedConfig.embeddings?.tokens_per_batch ?? null),
            use_worker: savedConfig.embeddings?.use_worker ?? defaults.embeddings?.use_worker ?? true,
            aggressive_mode: savedConfig.embeddings?.aggressive_mode ?? defaults.embeddings?.aggressive_mode ?? true
        },
        chunking: {
            enabled: getCheckedSafe('chunking-enabled', true),
            strategy: getValueSafe('chunking-strategy', defaults.chunking?.strategy || 'token'),
            chunk_size: parseInt(getValueSafe('chunk-size', String(defaults.chunking?.chunk_size)), 10),
            chunk_overlap: parseInt(getValueSafe('chunk-overlap', String(defaults.chunking?.chunk_overlap)), 10),
            min_chunk_size: parseInt(getValueSafe('min-chunk-size', String(defaults.chunking?.min_chunk_size)), 10),
            sentence_min_sentences: parseInt(getValueSafe('sentence-min-sentences', String(defaults.chunking?.sentence_min_sentences || 1)), 10),
            sentence_min_characters: parseInt(getValueSafe('sentence-min-characters', String(defaults.chunking?.sentence_min_characters || 12)), 10),
            sentence_delimiters: getSentenceDelimiters(),
            sentence_include_delimiter: getValueSafe('sentence-include-delimiter', defaults.chunking?.sentence_include_delimiter || 'prev'),
            semantic_threshold: parseFloat(getValueSafe('semantic-threshold', String(defaults.chunking?.semantic_threshold ?? 0.8))),
            semantic_similarity_window: parseInt(getValueSafe('semantic-similarity-window', String(defaults.chunking?.semantic_similarity_window ?? 3)), 10),
            semantic_filter_window: parseInt(getValueSafe('semantic-filter-window', String(defaults.chunking?.semantic_filter_window ?? 5)), 10),
            semantic_filter_polyorder: parseInt(getValueSafe('semantic-filter-polyorder', String(defaults.chunking?.semantic_filter_polyorder ?? 3)), 10),
            semantic_filter_tolerance: parseFloat(getValueSafe('semantic-filter-tolerance', String(defaults.chunking?.semantic_filter_tolerance ?? 0.2))),
            semantic_skip_window: parseInt(getValueSafe('semantic-skip-window', String(defaults.chunking?.semantic_skip_window ?? 0)), 10),
            code_language: getValueSafe('code-language', defaults.chunking?.code_language || 'auto'),
            table_mode: getValueSafe('table-mode', defaults.chunking?.table_mode || 'row'),
            table_rows_per_chunk: parseInt(getValueSafe('table-rows-per-chunk', String(defaults.chunking?.table_rows_per_chunk ?? 10)), 10),
            fast_delimiters: decodeEscapes(getValueSafe('fast-delimiters', defaults.chunking?.fast_delimiters || '\\n.?')),
            fast_prefix: getCheckedSafe('fast-prefix', defaults.chunking?.fast_prefix || false),
            fast_consecutive: getCheckedSafe('fast-consecutive', defaults.chunking?.fast_consecutive || false),
            fast_forward_fallback: getCheckedSafe('fast-forward-fallback', defaults.chunking?.fast_forward_fallback !== false)
        },
        rag_prompts: {
            system_prompt: getFromDomOrConfig('quick-system-prompt', 'rag_prompts.system_prompt', defaults.rag_prompts?.system_prompt),
            user_template: getFromDomOrConfig('quick-user-template', 'rag_prompts.user_template', defaults.rag_prompts?.user_template)
        },
        search: {
            num_results: parseInt(getFromDomOrConfig('rag-num-results', 'search.num_results', defaults.search?.num_results), 10),
            retrieval_k: parseInt(getFromDomOrConfig('quick-retrieval-k', 'search.retrieval_k', defaults.search?.retrieval_k), 10),
            vector_weight: document.getElementById('quick-vector-weight')
                ? parseFloat(document.getElementById('quick-vector-weight').value) / 100
                : (savedConfig.search?.vector_weight ?? defaults.search?.vector_weight ?? 0.6),
            similarity_threshold: parseFloat(getFromDomOrConfig('similarity-threshold', 'search.similarity_threshold', defaults.search?.similarity_threshold)),
            retrieval_mode: savedConfig.search?.retrieval_mode ?? defaults.search?.retrieval_mode ?? 'hybrid',
            quick_mode: savedConfig.search?.quick_mode ?? defaults.search?.quick_mode ?? 'hybrid',
            reranker_enabled: document.getElementById('reranker-enabled')
                ? document.getElementById('reranker-enabled').checked
                : (savedConfig.search?.reranker_enabled ?? false)
        },
        clustering: {
            umap_n_neighbors: parseInt(getValueSafe('umap-n-neighbors', String(defaults.clustering?.umap_n_neighbors)), 10),
            umap_min_dist: parseFloat(getValueSafe('umap-min-dist', String(defaults.clustering?.umap_min_dist))),
            umap_metric: getValueSafe('umap-metric', defaults.clustering?.umap_metric),
            umap_clustering_dimensions: parseInt(getValueSafe('umap-clustering-dimensions', String(defaults.clustering?.umap_clustering_dimensions)), 10),
            umap_sample_size: savedConfig.clustering?.umap_sample_size ?? defaults.clustering?.umap_sample_size ?? 10000,
            hdbscan_min_cluster_size: parseInt(getValueSafe('hdbscan-min-cluster-size', String(defaults.clustering?.hdbscan_min_cluster_size)), 10),
            hdbscan_min_samples: parseInt(getValueSafe('hdbscan-min-samples', String(defaults.clustering?.hdbscan_min_samples)), 10),
            hdbscan_metric: getValueSafe('hdbscan-metric', defaults.clustering?.hdbscan_metric)
        }
    };
}

function populateConfigurationForm(config) {
    // Populate embedding model options from available models
    try {
        const select = document.getElementById('embedding-model-select');
        if (select && config.embeddings && config.embeddings.available_models) {
            const groups = config.embeddings.available_models;
            // Clear old options
            select.innerHTML = '';
            const addOption = (value, label) => {
                const opt = document.createElement('option');
                opt.value = value;
                opt.textContent = label || value;
                select.appendChild(opt);
            };
            // Flatten grouped models to simple options list with friendly labels
            Object.keys(groups).forEach(groupName => {
                const models = groups[groupName];
                Object.keys(models).forEach(key => {
                    const entry = models[key];
                    const name = entry.name || key;
                    const label = entry.description ? `${name} — ${entry.description}` : name;
                    addOption(name, label);
                });
            });
        }
    } catch (e) {
        console.warn('Unable to populate embedding model options:', e);
    }
    // Populate LLM settings
    if (config.llm) {
        const llm = config.llm;
        setElementValue('llm-model-id', llm.model_id || llm.model_name);
        setElementValue('llm-reasoning-mode', llm.reasoning_mode || 'direct');
        window.updateReasoningModeControl?.(llm.model_id || llm.model_name, llm.reasoning_mode);
        setElementValue('quick-temperature', llm.temperature);
        setElementValue('quick-max-tokens', llm.max_tokens);
        setElementValue('quick-top-p', llm.top_p);
        setElementValue('quick-repeat-penalty', llm.repeat_penalty);
        setElementValue('context-window-size', llm.context_window_size);
    }
    
    // Populate embedding settings
    if (config.embeddings) {
        const emb = config.embeddings;
        setElementValue('embedding-batch-size', emb.batch_size);
        setElementValue('embedding-device', emb.device || 'auto');
        setElementValue('embedding-max-length', emb.max_length);
        setElementValue('embedding-tokens-per-batch', emb.tokens_per_batch);
    }

    // Populate chunking settings
    if (config.chunking) {
        const chunk = config.chunking;
        const chunkingEnabled = document.getElementById('chunking-enabled');
        if (chunkingEnabled) chunkingEnabled.checked = chunk.enabled !== false;
        setElementValue('chunking-strategy', chunk.strategy || 'token');
        setElementValue('chunk-size', chunk.chunk_size);
        setElementValue('chunk-overlap', chunk.chunk_overlap);
        setElementValue('min-chunk-size', chunk.min_chunk_size);
        setElementValue('sentence-min-sentences', chunk.sentence_min_sentences ?? 1);
        setElementValue('sentence-min-characters', chunk.sentence_min_characters ?? 12);
        setElementValue('sentence-include-delimiter', chunk.sentence_include_delimiter || 'prev');
        setElementValue('sentence-delimiters', (chunk.sentence_delimiters || ['. ', '! ', '? ', '\n'])
            .map(delimiter => delimiter === '\n' ? '\\n' : delimiter)
            .join('\n'));
        setElementValue('semantic-threshold', chunk.semantic_threshold ?? 0.8);
        setElementValue('semantic-similarity-window', chunk.semantic_similarity_window ?? 3);
        setElementValue('semantic-filter-window', chunk.semantic_filter_window ?? 5);
        setElementValue('semantic-filter-polyorder', chunk.semantic_filter_polyorder ?? 3);
        setElementValue('semantic-filter-tolerance', chunk.semantic_filter_tolerance ?? 0.2);
        setElementValue('semantic-skip-window', chunk.semantic_skip_window ?? 0);
        setElementValue('code-language', chunk.code_language || 'auto');
        setElementValue('table-mode', chunk.table_mode || 'row');
        setElementValue('table-rows-per-chunk', chunk.table_rows_per_chunk ?? 10);
        setElementValue('fast-delimiters', String(chunk.fast_delimiters || '\n.?').replace(/\n/g, '\\n'));
        const fastPrefix = document.getElementById('fast-prefix');
        const fastConsecutive = document.getElementById('fast-consecutive');
        const fastForwardFallback = document.getElementById('fast-forward-fallback');
        if (fastPrefix) fastPrefix.checked = chunk.fast_prefix === true;
        if (fastConsecutive) fastConsecutive.checked = chunk.fast_consecutive === true;
        if (fastForwardFallback) fastForwardFallback.checked = chunk.fast_forward_fallback !== false;
        updateChunkingStrategyUI();
    }

    // Populate prompts
    if (config.rag_prompts) {
        const prompts = config.rag_prompts;
        setElementValue('quick-system-prompt', prompts.system_prompt);
        setElementValue('quick-user-template', prompts.user_template);
    }

    // Populate search settings
    if (config.search) {
        const search = config.search;
        setElementValue('rag-num-results', search.num_results);
        setElementValue('quick-retrieval-k', search.retrieval_k ?? 60);
        setElementValue('quick-vector-weight', search.vector_weight !== undefined ? search.vector_weight * 100 : 60);
        setElementValue('similarity-threshold', search.similarity_threshold);
        setElementValue('reranker-enabled', search.reranker_enabled === true);
        const retrievalSelect = document.getElementById('rag-retrieval-mode');
        if (retrievalSelect) {
            retrievalSelect.value = 'semantic';
        }
    }
    
    // Populate clustering settings
    if (config.clustering) {
        const cluster = config.clustering;
        setElementValue('umap-n-neighbors', cluster.umap_n_neighbors);
        setElementValue('umap-min-dist', cluster.umap_min_dist);
        setElementValue('umap-metric', cluster.umap_metric);
        setElementValue('umap-clustering-dimensions', cluster.umap_clustering_dimensions);
        setElementValue('umap-sample-size', cluster.umap_sample_size);
        setElementValue('hdbscan-min-cluster-size', cluster.hdbscan_min_cluster_size);
        setElementValue('hdbscan-min-samples', cluster.hdbscan_min_samples);
        setElementValue('hdbscan-metric', cluster.hdbscan_metric);
    }
    
    // Appearance: hover metadata on the map. Bound once, then kept in sync by
    // the config observer above. Default on when the preference is unset.
    const hoverMetadataToggle = document.getElementById('hover-metadata-enabled');
    if (hoverMetadataToggle) {
        hoverMetadataToggle.checked = config.ui_preferences?.hover_metadata !== false;
        if (hoverMetadataToggle.dataset.configBound !== 'true') {
            hoverMetadataToggle.dataset.configBound = 'true';
            hoverMetadataToggle.addEventListener('change', () => {
                window.ConfigManager?.updateConfig({
                    ui_preferences: { hover_metadata: hoverMetadataToggle.checked }
                });
            });
        }
    }

    // Update range displays
    const ranges = document.querySelectorAll('input[type="range"]');
    ranges.forEach(range => {
        const valueDisplay = range.nextElementSibling;
        if (valueDisplay && valueDisplay.classList.contains('range-value')) {
            valueDisplay.textContent = range.value;
        }
    });
}

function setElementValue(id, value) {
    const element = document.getElementById(id);
    if (!element || value === undefined || value === null) return;
    
    if (element.type === 'checkbox') {
        element.checked = value;
    } else {
        element.value = value;
    }
}

function applyRAGSettingsToForms() {
    if (typeof window.loadRAGSettings !== 'function') {
        // The current settings UI is driven by ConfigManager. Older builds
        // exposed loadRAGSettings globally, so retain the compatibility hook
        // without warning when that retired API is absent.
        return;
    }

    try {
        const defaults = window.RAG_DEFAULTS || {};
        const settings = window.loadRAGSettings() || {};
        const getValue = (key, fallback) => settings[key] !== undefined ? settings[key] : (defaults[key] !== undefined ? defaults[key] : fallback);

        setElementValue('rag-num-results', getValue('numResults', 5));
        setElementValue('rag-retrieval-k', getValue('retrievalK', 60));

        const similarityValue = getValue('similarityThreshold', 0.1);
        const similarityInput = document.getElementById('similarity-threshold');
        if (similarityInput) {
            similarityInput.value = similarityValue;
            const rangeDisplay = similarityInput.nextElementSibling;
            if (rangeDisplay && rangeDisplay.classList.contains('range-value')) {
                rangeDisplay.textContent = similarityValue;
            }
        }

        setElementValue('quick-temperature', getValue('temperature', 0.7));
        setElementValue('quick-max-tokens', getValue('maxTokens', 768));
        setElementValue('quick-system-prompt', getValue('systemPrompt', ''));
        setElementValue('quick-user-template', getValue('userTemplate', ''));
    } catch (error) {
        console.warn('Failed to apply persisted RAG settings to advanced panel:', error);
    }
}

function syncLocalRAGSettingsFromConfig(config) {
    if (typeof window.loadRAGSettings !== 'function' || typeof window.saveRAGSettings !== 'function') {
        return;
    }

    try {
        const current = window.loadRAGSettings() || {};
        const defaults = window.RAG_DEFAULTS || {};
        const next = {
            ...current,
            numResults: config?.search?.num_results ?? current.numResults ?? defaults.numResults ?? 5,
            vectorWeight: current.vectorWeight ?? defaults.vectorWeight ?? 0.6,
            enableBM25: current.enableBM25 ?? defaults.enableBM25 ?? true,
            retrievalK: config?.search?.retrieval_k ?? current.retrievalK ?? defaults.retrievalK ?? 60,
            similarityThreshold: config?.search?.similarity_threshold ?? current.similarityThreshold ?? defaults.similarityThreshold ?? 0.1,
            temperature: config?.llm?.temperature ?? current.temperature ?? defaults.temperature ?? 0.4,
            maxTokens: config?.llm?.max_tokens ?? current.maxTokens ?? defaults.maxTokens ?? 768,
            systemPrompt: config?.rag_prompts?.system_prompt ?? current.systemPrompt ?? defaults.systemPrompt ?? '',
            userTemplate: config?.rag_prompts?.user_template ?? current.userTemplate ?? defaults.userTemplate ?? ''
        };

        window.saveRAGSettings(next);
    } catch (error) {
        console.warn('Failed to sync RAG settings to local storage:', error);
    }
}

// Modal functionality
let advancedSettingsInvoker = null;

function initializeModalHandlers() {
    const openButton = document.getElementById('open-advanced-settings');
    const headerSettingsButton = document.getElementById('header-settings-btn');
    const modelSetupButton = document.getElementById('settings-open-model-setup');
    const modal = document.getElementById('advanced-settings-modal');
    const closeButton = document.getElementById('close-advanced-settings');
    const modalOverlay = modal;
    
    if (openButton) {
        openButton.addEventListener('click', () => {
            openAdvancedSettingsModal();
        });
    }

    if (headerSettingsButton) {
        headerSettingsButton.addEventListener('click', () => {
            openAdvancedSettingsModal('storage');
        });
    }

    if (modelSetupButton) {
        modelSetupButton.addEventListener('click', () => {
            closeAdvancedSettingsModal({ restoreFocus: false });
            setTimeout(() => window.openVectoriaModelSetup?.(), 300);
        });
    }

    if (closeButton) {
        closeButton.addEventListener('click', () => {
            closeAdvancedSettingsModal();
        });
    }
    
    // Close modal with escape key
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && modal && modal.style.display !== 'none') {
            closeAdvancedSettingsModal();
        }
    });
    
    // Processing summary modal handlers
    const procModal = document.getElementById('processing-summary-modal');
    const procClose = document.getElementById('close-processing-summary');
    const procContinue = document.getElementById('continue-to-explore');
    if (procClose) {
        procClose.addEventListener('click', () => closeProcessingSummaryModal(() => transitionToExplore()));
    }
    if (procContinue) {
        procContinue.addEventListener('click', () => closeProcessingSummaryModal(() => transitionToExplore()));
    }
    if (procModal) {
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && procModal.style.display !== 'none') {
                closeProcessingSummaryModal(() => transitionToExplore());
            }
        });
    }

}

function openAdvancedSettingsModal(category = 'storage') {
    const modal = document.getElementById('advanced-settings-modal');
    if (modal) {
        const activeElement = document.activeElement;
        if (activeElement && activeElement !== document.body && !modal.contains(activeElement)) {
            advancedSettingsInvoker = activeElement;
        }

        // Load current configuration when opening modal
        if (window.ConfigManager) {
            const config = window.ConfigManager.getConfig();
            populateConfigurationForm(config);
        }

        const modelSetupGroup = document.getElementById('settings-model-setup-group');
        if (modelSetupGroup) {
            let modelsReady = false;
            try { modelsReady = localStorage.getItem('vectoria_models_ready') === 'true'; } catch (_) {}
            modelSetupGroup.hidden = modelsReady;
        }

        selectAdvancedSettingsCategory(category);
        
        // Ensure auto-save is set up (in case it wasn't ready on page load)
        if (!modal.hasAttribute('data-autosave-initialized')) {
            setupAutoSaveSettings();
            modal.setAttribute('data-autosave-initialized', 'true');
        }
        
        // Show modal with animation
        clearVisualizationTransientState();
        modal.style.display = 'flex';
        document.body.classList.add('modal-open');
        
        // Animate in
        setTimeout(() => {
            modal.classList.add('modal-visible');
            modal.querySelector(`.settings-nav-btn[data-category="${category}"]`)?.focus();
        }, 10);
        
    }
}

function closeAdvancedSettingsModal({ restoreFocus = true } = {}) {
    const modal = document.getElementById('advanced-settings-modal');
    if (modal) {
        // Animate out
        modal.classList.remove('modal-visible');
        
        setTimeout(() => {
            modal.style.display = 'none';
            document.body.classList.remove('modal-open');
            if (restoreFocus && advancedSettingsInvoker?.isConnected) {
                advancedSettingsInvoker.focus();
            }
        }, 300);
        
    }
}

// Add model download tracking
let modelDownloadStates = new Map();

function startModelDownload(modelType, modelName, modelUrl = null) {
    const downloadId = `${modelType}_${modelName}`;
    modelDownloadStates.set(downloadId, {
        type: modelType,
        name: modelName,
        url: modelUrl,
        status: 'downloading',
        progress: 0,
        startTime: Date.now()
    });
    
    const downloadText = modelUrl ? `${modelName} from ${modelUrl}` : modelName;
    showToast(`Starting download of ${downloadText}...`, 'info');
    
    // Simulate download progress (in real implementation, this would be connected to actual download)
    simulateModelDownload(downloadId);
}

function simulateModelDownload(downloadId) {
    const state = modelDownloadStates.get(downloadId);
    if (!state) return;
    
    const interval = setInterval(() => {
        state.progress += Math.random() * 10;
        
        if (state.progress >= 100) {
            state.progress = 100;
            state.status = 'ready';
            clearInterval(interval);
            
            showToast(`${state.name} model is ready!`, 'success');
            
            // Enable the model in UI
            enableModelInUI(state.type, state.name);
        } else {
            // Update progress in UI if needed
            updateModelDownloadProgress(downloadId, state.progress);
        }
    }, 500);
}

function enableModelInUI(modelType, modelName) {
    // Enable model selection and remove downloading indicator
    const selector = getModelSelector(modelType);
    if (selector) {
        const option = selector.querySelector(`option[value="${modelName}"]`);
        if (option) {
            option.disabled = false;
            option.textContent = option.textContent.replace(' (Downloading...)', '');
        }
    }
}

function updateModelDownloadProgress(downloadId, progress) {
    // Update progress in UI if there's a progress indicator
    const progressElement = document.querySelector(`[data-download-id="${downloadId}"]`);
    if (progressElement) {
        progressElement.style.width = `${progress}%`;
    }
}

function getModelSelector(modelType) {
    switch (modelType) {
        case 'llm':
            return document.getElementById('llm-model-id');
        case 'embedding':
            return null; // Embedding model is fixed in browser version
        default:
            return null;
    }
}

// Enhance settings UI to handle model changes
function enhanceSettingsWithModelDownloads() {
    const llmModelId = document.getElementById('llm-model-id');
    const llmModelUrl = document.getElementById('llm-model-url');
    const llmModelName = document.getElementById('llm-model-name');
    const embeddingSelect = document.getElementById('embedding-model-select');
    
    // Handle LLM model changes
    if (llmModelId) {
        llmModelId.addEventListener('change', (e) => {
            const newModel = e.target.value;
            const currentUrl = e.target.getAttribute('data-current-url');
            const newUrl = llmModelUrl ? llmModelUrl.value || '' : '';
            const modelName = llmModelName ? llmModelName.value || newModel : newModel;
            
            if (newUrl && newUrl !== currentUrl) {
                if (confirm(`Download and switch to ${modelName} from this URL? This may take a few minutes.`)) {
                    startModelDownload('llm', modelName, newUrl);
                    e.target.setAttribute('data-current-url', newUrl);
                } else {
                    // Revert to previous URL
                    e.target.value = currentUrl || '';
                }
            }
        });
    }
    
    // Handle embedding model changes
    if (embeddingSelect) {
        embeddingSelect.addEventListener('change', (e) => {
            const newModel = e.target.value;
            const currentModel = e.target.getAttribute('data-current-model');
            
            if (newModel !== currentModel) {
                if (confirm(`Download and switch to ${newModel} embedding model? This may take a few minutes.`)) {
                    startModelDownload('embedding', newModel);
                    e.target.setAttribute('data-current-model', newModel);
                } else {
                    // Revert selection
                    e.target.value = currentModel;
                }
            }
        });
    }

    // Handle Context Window Size changes - save via ConfigManager
    const maxContextInput = document.getElementById('max-context');
    if (maxContextInput) {
        maxContextInput.addEventListener('change', (e) => {
            const contextSize = parseInt(e.target.value, 10);
            if (contextSize >= 1024 && contextSize <= 32768) {
                if (window.ConfigManager) {
                    window.ConfigManager.updateConfig({ llm: { context_window_size: contextSize } });
                }
                // Update current size display
                const currentSizeSpan = document.getElementById('current-context-size');
                if (currentSizeSpan) {
                    currentSizeSpan.textContent = contextSize;
                }

                // Show warning about reload
                showToast('Context window size saved. Reload page to apply changes.', 'warning');
            }
        });

        // Load current value from ConfigManager
        try {
            if (window.ConfigManager) {
                const config = window.ConfigManager.getConfig();
                const storedSize = config.llm?.context_window_size;
                if (storedSize) {
                    maxContextInput.value = storedSize;
                    const currentSizeSpan = document.getElementById('current-context-size');
                    if (currentSizeSpan) {
                        currentSizeSpan.textContent = storedSize;
                    }
                }
            }
        } catch (error) {
            console.warn('Failed to load context window from config:', error);
        }
    }

    // Handle LLM Model ID changes - show confirmation modal before saving/reloading
    const llmModelSelect = document.getElementById('llm-model-id');
    let _previousModelValue = llmModelSelect ? llmModelSelect.value : '';
    if (llmModelSelect) {
        llmModelSelect.addEventListener('change', async (e) => {
            const modelId = e.target.value;
            const activeOperation = window.browserML?.pipeline?.rag?.activeOperation;
            if (activeOperation) {
                e.target.value = _previousModelValue;
                const description = window.browserML.pipeline.rag._operationLabel?.(activeOperation.owner) || 'running a local AI task';
                showToast(`Local AI is currently ${description}. Finish or stop it before changing models.`, 'warning');
                return;
            }
            const constraints = typeof getModelConstraints === 'function' ? getModelConstraints(modelId) : {};
            const modelName = constraints.description || modelId;
            const modelSize = window.formatModelDownloadSize?.(constraints.downloadBytes) || 'Unknown';
            const modelVRAM = window.formatModelVRAM?.(constraints) || 'Unknown';
            window.updateReasoningModeControl?.(
                modelId,
                window.ConfigManager?.getConfig()?.llm?.reasoning_mode || 'direct'
            );
            let isCached = false;
            try {
                if (typeof window.isWebLLMModelCached === 'function') {
                    isCached = await window.isWebLLMModelCached(modelId);
                }
            } catch (_) { /* Treat an unavailable cache inspection as not cached. */ }

            // Show confirmation modal
            const modal = document.getElementById('model-change-modal');
            const nameEl = document.getElementById('model-change-name');
            const sizeEl = document.getElementById('model-change-size');
            const sizeLabelEl = document.getElementById('model-change-size-label');
            const vramEl = document.getElementById('model-change-vram');
            const cacheStatusEl = document.getElementById('model-change-cache-status');
            const tierEl = document.getElementById('model-change-rag-tier');
            if (modal && nameEl && sizeEl) {
                nameEl.textContent = modelName;
                sizeEl.textContent = modelSize;
                if (sizeLabelEl) sizeLabelEl.textContent = 'First download:';
                if (vramEl) vramEl.textContent = modelVRAM;
                if (cacheStatusEl) cacheStatusEl.textContent = isCached ? 'Already downloaded' : 'Not downloaded';
                if (tierEl) {
                    const labels = {
                        limited: 'Limited — best for extractive or single-source questions',
                        recommended: 'Recommended for multi-source answers',
                        quality: 'Quality tier for multi-source answers'
                    };
                    tierEl.textContent = labels[constraints.ragTier] || labels.recommended;
                }
                const f16WarningEl = document.getElementById('model-change-f16-warning');
                if (f16WarningEl) {
                    const webgpu = window.browserCapabilities?.webgpu;
                    f16WarningEl.hidden = !(constraints.requiresShaderF16 && webgpu?.supported && webgpu.shaderF16 === false);
                }
                clearVisualizationTransientState();
                modal.style.display = 'flex';

                const closeModal = () => {
                    modal.style.display = 'none';
                    // Remove listeners
                    confirmBtn.removeEventListener('click', onConfirm);
                    cancelBtn.removeEventListener('click', onCancel);
                    cancelXBtn.removeEventListener('click', onCancel);
                    modal.removeEventListener('click', onOverlay);
                    document.removeEventListener('keydown', onEscape);
                };

                const onConfirm = () => {
                    closeModal();
                    try {
                        if (window.ConfigManager) {
                            window.ConfigManager.updateConfig({ llm: { model_id: modelId } });
                        }
                        updateSlidersForModel(modelId);
                        _previousModelValue = modelId;
                        // Readiness is model-specific. Autostart setup after the
                        // reload so "Download & Reload" really prepares the newly
                        // selected model instead of deferring a surprise download
                        // until the next chat or cluster-label request.
                        try {
                            localStorage.removeItem('vectoria_models_ready');
                            localStorage.removeItem('vectoria_models_ready_signature');
                            localStorage.removeItem('vectoria_models_cached');
                            localStorage.setItem('vectoria_model_setup_autostart', 'true');
                        } catch (_) {}
                        window.location.reload();
                    } catch (error) {
                        console.error('Failed to save LLM model:', error);
                    }
                };

                const onCancel = () => {
                    closeModal();
                    llmModelSelect.value = _previousModelValue;
                    window.updateReasoningModeControl?.(
                        _previousModelValue,
                        window.ConfigManager?.getConfig()?.llm?.reasoning_mode || 'direct'
                    );
                };

                const onOverlay = (evt) => {
                    if (evt.target === modal) onCancel();
                };

                const onEscape = (evt) => {
                    if (evt.key === 'Escape') onCancel();
                };

                const confirmBtn = document.getElementById('model-change-confirm');
                const cancelBtn = document.getElementById('model-change-cancel');
                const cancelXBtn = document.getElementById('model-change-cancel-x');

                confirmBtn.textContent = isCached ? 'Reload with Model' : 'Download & Reload';

                confirmBtn.addEventListener('click', onConfirm);
                cancelBtn.addEventListener('click', onCancel);
                cancelXBtn.addEventListener('click', onCancel);
                modal.addEventListener('click', onOverlay);
                document.addEventListener('keydown', onEscape);
            }
        });

        // Load current value from unified config
        try {
            if (window.ConfigManager) {
                const config = window.ConfigManager.getConfig();
                const storedModel = config.llm?.model_id;
                if (storedModel) {
                    llmModelSelect.value = storedModel;
                    _previousModelValue = storedModel;
                    window.updateReasoningModeControl?.(storedModel, config.llm?.reasoning_mode);
                    // Update sliders for current model
                    updateSlidersForModel(storedModel);
                }
            }
        } catch (error) {
            console.warn('Failed to load LLM model from config:', error);
        }
    }

    // Handle Context Window Size changes - auto-reload
    const contextWindowSelect = document.getElementById('context-window-size');
    let _previousContextValue = contextWindowSelect ? contextWindowSelect.value : '';
    if (contextWindowSelect) {
        contextWindowSelect.addEventListener('change', async (e) => {
            const contextSize = parseInt(e.target.value, 10);

            // Show confirmation modal
            const modal = document.getElementById('context-window-change-modal');
            const sizeEl = document.getElementById('context-window-new-size');
            if (modal && sizeEl) {
                sizeEl.textContent = contextSize.toLocaleString();
                clearVisualizationTransientState();
                modal.style.display = 'flex';

                const closeModal = () => {
                    modal.style.display = 'none';
                    confirmBtn.removeEventListener('click', onConfirm);
                    cancelBtn.removeEventListener('click', onCancel);
                    cancelXBtn.removeEventListener('click', onCancel);
                    modal.removeEventListener('click', onOverlay);
                    document.removeEventListener('keydown', onEscape);
                };

                const onConfirm = () => {
                    closeModal();
                    try {
                        if (window.ConfigManager) {
                            window.ConfigManager.updateConfig({ llm: { context_window_size: contextSize } });
                        }
                        _previousContextValue = String(contextSize);
                        window.location.reload();
                    } catch (error) {
                        console.error('Failed to save context window size:', error);
                    }
                };

                const onCancel = () => {
                    closeModal();
                    contextWindowSelect.value = _previousContextValue;
                };

                const onOverlay = (evt) => {
                    if (evt.target === modal) onCancel();
                };

                const onEscape = (evt) => {
                    if (evt.key === 'Escape') onCancel();
                };

                const confirmBtn = document.getElementById('context-window-confirm');
                const cancelBtn = document.getElementById('context-window-cancel');
                const cancelXBtn = document.getElementById('context-window-cancel-x');

                confirmBtn.addEventListener('click', onConfirm);
                cancelBtn.addEventListener('click', onCancel);
                cancelXBtn.addEventListener('click', onCancel);
                modal.addEventListener('click', onOverlay);
                document.addEventListener('keydown', onEscape);
            }
        });

        // Load current value from unified config
        try {
            if (window.ConfigManager) {
                const config = window.ConfigManager.getConfig();
                const storedContextSize = config.llm?.context_window_size;
                if (storedContextSize) {
                    contextWindowSelect.value = storedContextSize;
                    // Re-apply the per-model ceiling: this block runs after the
                    // model select restores its own value, so a stored size above
                    // the model's limit would otherwise survive.
                    if (typeof window.getModelConstraints === 'function') {
                        updateContextWindowOptionsForModel(window.getModelConstraints(config.llm?.model_id));
                    }
                    _previousContextValue = contextWindowSelect.value;
                }
            }
        } catch (error) {
            console.warn('Failed to load context window size from config:', error);
        }
    }

    // Handle RAG number of results changes - save to localStorage immediately
    const ragNumResultsInput = document.getElementById('rag-num-results');
    if (ragNumResultsInput) {
        ragNumResultsInput.addEventListener('change', (e) => {
            const numResults = parseInt(e.target.value, 10);
            if (numResults >= 1 && numResults <= 20) {
                if (window.ConfigManager) {
                    window.ConfigManager.updateConfig({ search: { num_results: numResults } });
                }
                showToast(`RAG will now use ${numResults} results for context.`, 'success');
            }
        });

        // Load current value
        try {
            if (window.ConfigManager) {
                const config = window.ConfigManager.getConfig();
                const storedNumResults = config.search?.num_results;
                if (storedNumResults) {
                    ragNumResultsInput.value = storedNumResults;
                }
            }
        } catch (error) {
            console.warn('Failed to load RAG num results from config:', error);
        }
    }

    // Handle browser storage estimate button
    const checkStorageBtn = document.getElementById('check-storage-btn');
    if (checkStorageBtn) {
        checkStorageBtn.addEventListener('click', async () => {
            try {
                if ('storage' in navigator && 'estimate' in navigator.storage) {
                    const estimate = await navigator.storage.estimate();
                    const usage = estimate.usage || 0;
                    const quota = estimate.quota || 0;
                    // Brave reports a fixed, made-up quota that can be below current
                    // usage; a quota smaller than usage tells us nothing.
                    const quotaKnown = quota > 0 && usage <= quota;
                    const available = quotaKnown ? quota - usage : 0;
                    const percentUsed = quotaKnown ? (usage / quota) * 100 : 0;
                    const isPersistent = typeof navigator.storage.persisted === 'function'
                        ? await navigator.storage.persisted()
                        : null;

                    // Format sizes intelligently
                    const formatSize = (bytes) => {
                        if (bytes >= 1024 * 1024 * 1024) {
                            return (bytes / 1024 / 1024 / 1024).toFixed(2) + ' GB';
                        } else if (bytes >= 1024 * 1024) {
                            return (bytes / 1024 / 1024).toFixed(1) + ' MB';
                        } else if (bytes >= 1024) {
                            return (bytes / 1024).toFixed(0) + ' KB';
                        }
                        return bytes + ' B';
                    };

                    const storageInfo = document.getElementById('storage-info');
                    const storageDetails = document.getElementById('storage-details');
                    const storageBarFill = document.getElementById('storage-bar-fill');
                    const storageUsedLabel = document.getElementById('storage-used-label');
                    const storagePercentLabel = document.getElementById('storage-percent-label');
                    const storageAvailableLabel = document.getElementById('storage-available-label');

                    if (storageInfo && storageDetails) {
                        // Update progress bar
                        if (storageBarFill) {
                            storageBarFill.style.width = `${Math.min(percentUsed, 100)}%`;
                            storageBarFill.classList.toggle('warning', percentUsed > 80);
                        }

                        // Update labels
                        if (storageUsedLabel) {
                            storageUsedLabel.textContent = `${formatSize(usage)} used`;
                        }
                        if (storagePercentLabel) {
                            storagePercentLabel.textContent = quotaKnown
                                ? `${percentUsed.toFixed(1)}% of current site quota`
                                : 'Site quota not reported by this browser';
                        }
                        if (storageAvailableLabel) {
                            storageAvailableLabel.textContent = quotaKnown
                                ? `~${formatSize(available)} estimated remaining`
                                : 'Remaining space unavailable';
                        }

                        const detailLabels = {
                            indexedDB: 'Datasets & chat models',
                            caches: 'Embedding model & app files',
                            serviceWorkerRegistrations: 'Service worker',
                            fileSystem: 'Browser files'
                        };
                        const breakdown = Object.entries(estimate.usageDetails || {})
                            .filter(([key, value]) => detailLabels[key] && Number(value) > 0)
                            .map(([key, value]) => `<div class="storage-breakdown-item"><span>${detailLabels[key]}</span><strong>${formatSize(Number(value))}</strong></div>`)
                            .join('');
                        const usageText = quotaKnown
                            ? `vectoria.app is using ${formatSize(usage)} of its current ${formatSize(quota)} browser allowance.`
                            : `vectoria.app is using ${formatSize(usage)}. This browser doesn't report a usable allowance for the site.`;
                        const persistenceText = isPersistent === true
                            ? 'The browser has granted persistent storage.'
                            : isPersistent === false
                                ? 'The browser may reclaim this site data under storage pressure.'
                                : 'Storage retention is managed by your browser.';
                        const pressureText = quotaKnown && percentUsed >= 85
                            ? '<br><strong>Nearly full:</strong> reset Vectoria data if you need to free this browser quota.'
                            : '';

                        storageDetails.innerHTML = `
                            <p class="storage-explanation"><strong>What this means:</strong> ${usageText} This is an estimate for this site—not your device's free disk space—and the allowance can change. ${persistenceText}${pressureText}</p>
                            ${breakdown ? `<div class="storage-breakdown" aria-label="Reported storage breakdown">${breakdown}</div>` : ''}
                        `;

                        storageInfo.style.display = 'block';
                        checkStorageBtn.innerHTML = '<i class="fas fa-rotate"></i> Refresh usage';
                    }

                } else {
                    showToast('Storage API not supported in this browser', 'warning');
                }
            } catch (error) {
                console.error('❌ Failed to check storage:', error);
                showToast('Failed to check storage usage', 'error');
            }
        });
    }

    // Handle Reset and clear all data button
    const clearCacheBtn = document.getElementById('clear-model-cache-btn');
    if (clearCacheBtn) {
        clearCacheBtn.addEventListener('click', () => {
            const modal = document.getElementById('reset-all-data-modal');
            if (!modal) return;

            clearVisualizationTransientState();
            modal.style.display = 'flex';

            const closeModal = () => {
                modal.style.display = 'none';
                confirmBtn.removeEventListener('click', onConfirm);
                cancelBtn.removeEventListener('click', onCancel);
                cancelXBtn.removeEventListener('click', onCancel);
                modal.removeEventListener('click', onOverlay);
                document.removeEventListener('keydown', onEscape);
            };

            const onConfirm = async () => {
                closeModal();
                const failedSteps = [];
                const withResetTimeout = (promise, label, timeoutMs = 8000) => Promise.race([
                    Promise.resolve(promise),
                    new Promise((_, reject) => setTimeout(() => reject(new Error(`${label} timed out`)), timeoutMs))
                ]);
                const runResetStep = async (label, task, timeoutMs) => {
                    try {
                        await withResetTimeout(Promise.resolve().then(task), label, timeoutMs);
                    } catch (error) {
                        failedSteps.push(label);
                        console.warn(`Unable to finish ${label}:`, error);
                    }
                };
                const resetWatchdog = setTimeout(() => {
                    try { localStorage.clear(); } catch (_) {}
                    try { sessionStorage.clear(); } catch (_) {}
                    try { window.browserML?.pipeline?.clearDataset?.(); } catch (_) {}
                    window.location.reload();
                }, 15000);

                try {
                    clearCacheBtn.disabled = true;
                    clearCacheBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Resetting...';

                    // 1. Clear Vectoria's known stores through their live
                    //    localForage connections first. Deleting an IndexedDB
                    //    database can remain blocked while this or another tab
                    //    still has it open; clearing the stores guarantees the
                    //    user's datasets and conversations are removed anyway.
                    await runResetStep('Vectoria IndexedDB stores', async () => {
                        await window.browserML?.pipeline?.storage?.clearAll?.();
                    }, 6000);

                    // 2. Unregister all service workers FIRST, so a wedged/old
                    //    worker can't keep serving stale assets or re-populate
                    //    caches while we clear them. (This was the main gap that
                    //    let corrupted profiles survive a "reset".)
                    if ('serviceWorker' in navigator) {
                        await runResetStep('service workers', async () => {
                            const regs = await navigator.serviceWorker.getRegistrations();
                            await Promise.allSettled(regs.map(registration => registration.unregister()));
                        });
                    }

                    // 3. Clear all Cache API caches
                    if ('caches' in window) {
                        await runResetStep('Cache Storage', async () => {
                            const cacheNames = await caches.keys();
                            await Promise.allSettled(cacheNames.map(name => caches.delete(name)));
                        }, 12000);
                    }

                    // 4. Delete ALL IndexedDB databases. Enumerate them when the
                    //    browser supports it (Chromium); fall back to a known
                    //    list for Firefox/Safari where databases() is missing.
                    //    A hardcoded list alone misses version-specific DBs that
                    //    WebLLM / transformers.js create.
                    await runResetStep('IndexedDB databases', async () => {
                        let dbNames = [];
                        if (indexedDB.databases) {
                            const dbs = await indexedDB.databases();
                            dbNames = dbs.map(d => d.name).filter(Boolean);
                        }
                        // Always include known names as a fallback / belt-and-braces.
                        const fallback = [
                            'vectoria',
                            'webllm', 'webllm-cache', 'webllm/model', 'webllm/wasm',
                            'mlc-llm', 'mlc-cache',
                            'vectoria-embeddings', 'vectoria-indexes', 'vectoria-data',
                            'localforage', 'transformers-cache', 'keyval-store'
                        ];
                        await Promise.allSettled([...new Set([...dbNames, ...fallback])].map(name =>
                            new Promise((resolve) => {
                                    const req = indexedDB.deleteDatabase(name);
                                    req.onsuccess = req.onerror = req.onblocked = () => resolve();
                            })
                        ));
                    }, 12000);

                    // 5. Best-effort wipe of the Origin Private File System,
                    //    used by some model loaders for large files.
                    await runResetStep('origin-private files', async () => {
                        if (navigator.storage && navigator.storage.getDirectory) {
                            const root = await navigator.storage.getDirectory();
                            for await (const [name] of root.entries()) {
                                try { await root.removeEntry(name, { recursive: true }); } catch (_) {}
                            }
                        }
                    }, 8000);
                } catch (error) {
                    console.error('❌ Failed to reset:', error);
                    failedSteps.push('reset');
                } finally {
                    clearTimeout(resetWatchdog);
                    // Clear synchronous stores even if a browser storage API
                    // above failed or timed out, then reload unconditionally so
                    // the app cannot remain stuck on "Resetting...".
                    try { localStorage.clear(); } catch (e) { console.warn('Unable to clear localStorage:', e); }
                    try { sessionStorage.clear(); } catch (e) { console.warn('Unable to clear sessionStorage:', e); }
                    try { window.browserML?.pipeline?.clearDataset?.(); } catch (_) {}

                    showToast(
                        failedSteps.length
                            ? 'Local data cleared. Reloading; some browser caches may finish clearing in the background.'
                            : 'All data cleared. Reloading...',
                        failedSteps.length ? 'warning' : 'success'
                    );
                    setTimeout(() => window.location.reload(), 500);
                }
            };

            const onCancel = () => { closeModal(); };
            const onOverlay = (evt) => { if (evt.target === modal) onCancel(); };
            const onEscape = (evt) => { if (evt.key === 'Escape') onCancel(); };

            const confirmBtn = document.getElementById('reset-all-data-confirm');
            const cancelBtn = document.getElementById('reset-all-data-cancel');
            const cancelXBtn = document.getElementById('reset-all-data-cancel-x');

            confirmBtn.addEventListener('click', onConfirm);
            cancelBtn.addEventListener('click', onCancel);
            cancelXBtn.addEventListener('click', onCancel);
            modal.addEventListener('click', onOverlay);
            document.addEventListener('keydown', onEscape);
        });
    }
}

// Make settings functions globally available
window.initializeSettingsUI = initializeSettingsUI;
window.saveConfiguration = saveConfiguration;
window.resetConfiguration = resetConfiguration;
window.initializeModalHandlers = initializeModalHandlers;
window.openAdvancedSettingsModal = openAdvancedSettingsModal;
window.closeAdvancedSettingsModal = closeAdvancedSettingsModal;
window.applyRAGSettingsToForms = applyRAGSettingsToForms;

// Setting restrictions functionality
let isFileProcessed = false;
// The chat model is not tied to a dataset (switching it confirms and reloads),
// so it stays editable; only settings baked into the embeddings are locked.
const restrictedSettings = [
    'embedding-batch-size',
    'embedding-max-length',
    'embedding-tokens-per-batch'
];
const clusteringRestrictedSettings = [
    'umap-n-neighbors',
    'umap-min-dist',
    'umap-metric',
    'umap-clustering-dimensions',
    'hdbscan-min-cluster-size',
    'hdbscan-min-samples',
    'hdbscan-metric',
    'hdbscan-sample-ratio',
    'hdbscan-epsilon',
    'hdbscan-method'
];

function initializeSettingRestrictions() {
    // A dataset becomes authoritative only after processing, importing, or
    // restoring succeeds. Listening to that lifecycle avoids locking settings
    // on a failed processing attempt and covers every way data can be loaded.
    document.addEventListener('vectoria:dataset-changed', (event) => {
        if (event.detail?.datasetId) handleFileProcessingStart();
        else removeSettingRestrictions({ notify: false });
    });

    const fileInput = document.getElementById('file-input');
    fileInput?.addEventListener('change', (event) => {
        if (event.target.files?.length > 0) removeSettingRestrictions();
    });

    const activeDatasetId = window.browserML?.pipeline?.currentDatasetId;
    if (activeDatasetId) handleFileProcessingStart();
}

function handleFileProcessingStart() {
    // Mark that a file has been processed
    isFileProcessed = true;
    
    // Apply restrictions to model-related settings
    applySettingRestrictions();
    
    // Add visual indicators
    addRestrictionIndicators();
}

function applySettingRestrictions() {
    // Restrict model-related settings
    restrictedSettings.forEach(settingId => {
        const element = document.getElementById(settingId);
        if (element) {
            element.disabled = true;
            element.classList.add('setting-restricted');
            
            // Add tooltip explaining restriction
            addRestrictionTooltip(element, 'This setting cannot be changed after processing a file. Upload a new file to modify.');
        }
    });
    
    // Restrict clustering parameters
    clusteringRestrictedSettings.forEach(settingId => {
        const element = document.getElementById(settingId);
        if (element) {
            element.disabled = true;
            element.classList.add('setting-clustering-restricted');
            
            // Add tooltip explaining clustering restriction
            addRestrictionTooltip(element, 'Clustering parameters are locked after data processing. Reprocess data to modify these settings.');
        }
    });
    
    // Show warning message in modal
    showSettingRestrictionWarning();
}

function addRestrictionIndicators() {
    const addGroupIndicator = (element, className, message, icon) => {
        const group = element.closest('.settings-group');
        if (!group || Array.from(group.children).some(child => child.classList?.contains(className))) return;
        const indicator = document.createElement('div');
        indicator.className = className;
        // message can include a heading's textContent, so it must stay text.
        const iconEl = document.createElement('i');
        iconEl.className = `fas ${icon}`;
        iconEl.setAttribute('aria-hidden', 'true');
        indicator.append(iconEl, ` ${message}`);
        const heading = group.querySelector(':scope > h4');
        if (heading) heading.insertAdjacentElement('afterend', indicator);
        else group.prepend(indicator);
    };

    document.querySelectorAll('.setting-restricted').forEach(element => {
        addGroupIndicator(element, 'restriction-indicator', 'Settings locked after file processing', 'fa-lock');
    });

    document.querySelectorAll('.setting-clustering-restricted').forEach(element => {
        const heading = element.closest('.settings-group')?.querySelector(':scope > h4')?.textContent || 'Clustering';
        addGroupIndicator(element, 'clustering-restriction-indicator', `${heading} settings locked after data processing`, 'fa-chart-bar');
    });
}

function addRestrictionTooltip(element, message) {
    element.title = message;
    element.style.cursor = 'not-allowed';
}

function showSettingRestrictionWarning() {
    // Group-level lock notices are added beside the controls they explain.
}

function removeSettingRestrictions({ notify = true } = {}) {
    isFileProcessed = false;
    
    // Remove model restrictions from elements
    restrictedSettings.forEach(settingId => {
        const element = document.getElementById(settingId);
        if (element) {
            element.disabled = false;
            element.classList.remove('setting-restricted');
            element.style.cursor = '';
            element.removeAttribute('title');
        }
    });
    
    // Remove clustering restrictions from elements
    clusteringRestrictedSettings.forEach(settingId => {
        const element = document.getElementById(settingId);
        if (element) {
            element.disabled = false;
            element.classList.remove('setting-clustering-restricted');
            element.style.cursor = '';
            element.removeAttribute('title');
        }
    });
    
    // Remove all restriction indicators
    const indicators = document.querySelectorAll('.restriction-indicator, .clustering-restriction-indicator');
    indicators.forEach(indicator => indicator.remove());
    
    // Remove warning from modal
    const warning = document.querySelector('.setting-restriction-warning');
    if (warning) {
        warning.remove();
    }
    
    if (notify) showToast('All settings unlocked for new file', 'info');
}

// Function to check if settings are currently restricted
function areSettingsRestricted() {
    return isFileProcessed;
}

// Function to get list of restricted settings
function getRestrictedSettings() {
    return restrictedSettings.filter(settingId => {
        const element = document.getElementById(settingId);
        return element && element.disabled;
    });
}

// Track processing states for better UX
let processingStates = {
    uploading: false,
    processing: false,
    embedding: false,
    clustering: false
};

function updateProcessingState(state, isActive) {
    processingStates[state] = isActive;
    
    // Update UI based on processing state
    if (isActive) {
        showProcessingIndicator(state);
    } else {
        hideProcessingIndicator(state);
    }
    
    // Check if any processing is active
    const isAnyProcessing = Object.values(processingStates).some(active => active);
    
    if (isAnyProcessing) {
        // Disable all restricted settings during processing
        applyTemporaryRestrictions();
    } else {
        // Remove temporary restrictions but keep permanent ones
        removeTemporaryRestrictions();
    }
}

function applyTemporaryRestrictions() {
    const allSettings = [
        ...restrictedSettings
        // Note: LLM URL and name are already included in restrictedSettings
    ];
    
    allSettings.forEach(settingId => {
        const element = document.getElementById(settingId);
        if (element) {
            element.disabled = true;
            element.classList.add('setting-processing');
        }
    });
}

function removeTemporaryRestrictions() {
    // Remove temporary processing restrictions
    const processingElements = document.querySelectorAll('.setting-processing');
    processingElements.forEach(element => {
        element.classList.remove('setting-processing');
        
        // Only re-enable if not permanently restricted
        if (!element.classList.contains('setting-restricted')) {
            element.disabled = false;
        }
    });
}

function showProcessingIndicator(state) {
    const stateMessages = {
        uploading: 'Uploading file...',
        processing: 'Processing data...',
        embedding: 'Generating embeddings...',
        clustering: 'Creating clusters...'
    };
    
    showToast(stateMessages[state] || 'Processing...', 'info');
}

function hideProcessingIndicator(state) {
    const stateMessages = {
        uploading: 'File uploaded successfully',
        processing: 'Data processed successfully',
        embedding: 'Embeddings generated successfully',
        clustering: 'Clusters created successfully'
    };
    
    showToast(stateMessages[state] || 'Processing completed', 'success');
}

// Enhanced model change detection
function handleModelChange(modelType, newModel, oldModel) {
    if (areSettingsRestricted() && restrictedSettings.includes(`${modelType}-model-select`)) {
        // Revert the change and show warning
        const select = document.getElementById(`${modelType}-model-select`);
        if (select) {
            select.value = oldModel;
        }
        
        showToast('Cannot change model settings after processing a file. Upload a new file to modify.', 'error');
        return false;
    }
    
    // Proceed with model change
    if (confirm(`Download and switch to ${newModel} model? This may take a few minutes.`)) {
        startModelDownload(modelType, newModel);
        return true;
    }
    
    return false;
}

// Make restriction functions globally available
window.initializeSettingRestrictions = initializeSettingRestrictions;
window.handleFileProcessingStart = handleFileProcessingStart;
window.removeSettingRestrictions = removeSettingRestrictions;
window.areSettingsRestricted = areSettingsRestricted;
window.updateProcessingState = updateProcessingState;
window.handleModelChange = handleModelChange;

// Metadata system functionality
let detectedMetadataFields = [];
let activeMetadataFilters = {};
let metadataFilterUI = null;

function initializeMetadataSystem() {
    // Listen for file upload to detect metadata
    const fileInput = document.getElementById('file-input');
    if (fileInput) {
        fileInput.addEventListener('change', handleFileUpload);
    }
    
    // Create metadata filter UI container
    createMetadataFilterContainer();
    
}

function handleFileUpload(event) {
    const file = event.target.files[0];
    if (file) {
        analyzeFileForMetadata(file);
    }
}

function analyzeFileForMetadata(file) {
    // Reset previous metadata
    detectedMetadataFields = [];
    activeMetadataFilters = {};
    
    if (file.name.endsWith('.csv')) {
        analyzeCSVMetadata(file);
    } else if (file.name.endsWith('.json') || file.name.endsWith('.jsonl')) {
        analyzeJSONMetadata(file);
    } else if (file.name.endsWith('.xlsx') || file.name.endsWith('.xls')) {
        analyzeExcelMetadata(file);
    } else if (file.name.endsWith('.txt')) {
        analyzeTXTMetadata(file);
    } else {
    }
}

function analyzeCSVMetadata(file) {
    const reader = new FileReader();
    reader.onload = function(e) {
        const text = e.target.result;
        const lines = text.split('\n');
        if (lines.length > 0) {
            const headers = lines[0].split(',').map(header => header.trim().replace(/['"]/g, ''));
            
            // Sample some rows to understand data types
            const sampleRows = lines.slice(1, Math.min(11, lines.length))
                .map(line => line.split(',').map(cell => cell.trim().replace(/['"]/g, '')));
            
            detectedMetadataFields = headers.map((header, index) => {
                const sampleValues = sampleRows.map(row => row[index]).filter(val => val && val.length > 0);
                const dataType = inferDataType(sampleValues);
                const uniqueValues = [...new Set(sampleValues)].slice(0, 50); // Limit unique values
                
                return {
                    name: header,
                    displayName: formatFieldName(header),
                    type: dataType,
                    uniqueValues: uniqueValues,
                    isTextColumn: header.toLowerCase().includes('text') || 
                                  header.toLowerCase().includes('content') ||
                                  header.toLowerCase().includes('description') ||
                                  header.toLowerCase().includes('body')
                };
            });
            
            updateMetadataUI();
        }
    };
    reader.readAsText(file);
}

function analyzeJSONMetadata(file) {
    const reader = new FileReader();
    reader.onload = function(e) {
        try {
            const text = e.target.result;
            let jsonData;
            
            if (file.name.endsWith('.jsonl')) {
                // Handle JSON Lines format
                const lines = text.split('\n').filter(line => line.trim());
                jsonData = lines.slice(0, 10).map(line => JSON.parse(line)); // Sample first 10 lines
            } else {
                jsonData = JSON.parse(text);
                if (!Array.isArray(jsonData)) {
                    jsonData = [jsonData]; // Convert single object to array
                }
            }
            
            if (jsonData.length > 0) {
                const allFields = new Set();
                const fieldSamples = {};
                
                // Collect all possible fields and their sample values
                jsonData.forEach(item => {
                    Object.keys(item).forEach(key => {
                        allFields.add(key);
                        if (!fieldSamples[key]) fieldSamples[key] = [];
                        if (fieldSamples[key].length < 10) {
                            fieldSamples[key].push(item[key]);
                        }
                    });
                });
                
                detectedMetadataFields = Array.from(allFields).map(fieldName => {
                    const sampleValues = fieldSamples[fieldName].filter(val => val != null);
                    const dataType = inferDataType(sampleValues);
                    const uniqueValues = [...new Set(sampleValues.map(String))].slice(0, 50);
                    
                    return {
                        name: fieldName,
                        displayName: formatFieldName(fieldName),
                        type: dataType,
                        uniqueValues: uniqueValues,
                        isTextColumn: fieldName.toLowerCase().includes('text') || 
                                      fieldName.toLowerCase().includes('content') ||
                                      fieldName.toLowerCase().includes('description') ||
                                      fieldName.toLowerCase().includes('body')
                    };
                });
                
                updateMetadataUI();
            }
        } catch (error) {
            console.error('Error parsing JSON file for metadata:', error);
        }
    };
    reader.readAsText(file);
}

function analyzeExcelMetadata(file) {
    // For Excel files, we'd need a library like xlsx
    // For now, show a message that Excel metadata detection is not yet implemented
    showToast('Excel metadata detection coming soon', 'info');
}

function analyzeTXTMetadata(file) {
    const reader = new FileReader();
    reader.onload = function(e) {
        const text = e.target.result;
        const lines = text.split(/\r?\n/).filter(line => line.trim().length > 0);

        detectedMetadataFields = [
            {
                name: 'text',
                displayName: 'Text',
                type: 'text',
                uniqueValues: lines.slice(0, 50),
                isTextColumn: true
            },
            {
                name: 'line_number',
                displayName: 'Line Number',
                type: 'number',
                uniqueValues: [],
                isTextColumn: false
            }
        ];

        updateMetadataUI();
    };
    reader.readAsText(file);
}

function inferDataType(sampleValues) {
    if (sampleValues.length === 0) return 'text';
    
    const stringValues = sampleValues.map(String);
    
    // Check if all values are numbers
    const numericValues = stringValues.filter(val => !isNaN(val) && val.trim() !== '');
    if (numericValues.length === stringValues.length) {
        return stringValues.some(val => val.includes('.')) ? 'number' : 'integer';
    }
    
    // Check if all values are dates
    const dateValues = stringValues.filter(val => !isNaN(Date.parse(val)));
    if (dateValues.length === stringValues.length && dateValues.length > 0) {
        return 'date';
    }
    
    // Check if values are boolean-like
    const booleanLike = stringValues.filter(val => 
        ['true', 'false', 'yes', 'no', '1', '0', 'y', 'n'].includes(val.toLowerCase())
    );
    if (booleanLike.length === stringValues.length) {
        return 'boolean';
    }
    
    // Check if it's categorical (limited unique values)
    const uniqueValues = new Set(stringValues);
    if (uniqueValues.size <= Math.max(5, stringValues.length * 0.1)) {
        return 'category';
    }
    
    return 'text';
}

function formatFieldName(fieldName) {
    return fieldName
        .replace(/^Column\s+/i, '')  // Remove "Column" prefix if present
        .replace(/[_-]/g, ' ')
        .replace(/([A-Z])/g, ' $1')
        .replace(/\b\w/g, l => l.toUpperCase())
        .trim();
}

function createMetadataFilterContainer() {
    // Use the inline metadata filters under the visualization
    metadataFilterUI = document.getElementById('metadata-filters-section');
    if (!metadataFilterUI) {
        console.warn('⚠️ Inline metadata filters section not found (may be on hidden tab)');
        // Try again later when tab becomes visible
        return;
    }
    metadataFilterUI.style.display = 'block';

    // Wire actions - use direct event listeners without cloning
    // This ensures they work even if buttons are on hidden tabs
    attachFilterButtonHandlers();
    
}

// Separate function to attach button handlers - can be called multiple times safely
function attachFilterButtonHandlers() {
    const clearBtn = document.getElementById('clear-metadata-filters');
    if (clearBtn) {
        // Remove old listeners by cloning
        const newClearBtn = clearBtn.cloneNode(true);
        clearBtn.parentNode.replaceChild(newClearBtn, clearBtn);
        
        // Add new listener with capture phase
        newClearBtn.addEventListener('click', function(e) {
            e.preventDefault();
            e.stopPropagation();
            try {
                clearMetadataFilters();
            } catch (err) {
                console.error('Error in clearMetadataFilters:', err);
            }
        }, true);
        
    } else {
        console.warn('⚠️ Clear All button (#clear-metadata-filters) not found in DOM');
    }

}

async function loadMetadataSchemaFromBackend() {
    try {
        const response = await fetch('/metadata_schema');
        if (!response.ok) return null;
        const data = await response.json();
        if (data.metadata_fields && Object.keys(data.metadata_fields).length > 0) {
            return data.metadata_fields;
        }
    } catch (_) {}
    return null;
}

function extractMetadataFromVisualizationData() {
    // Use the same data that's already working in the text display
    if (!currentVisualizationData || !currentVisualizationData.points) {
        return false;
    }
    
    const excludedKeys = ['index', 'x', 'y', 'cluster', 'text', 'cluster_probability', 'cluster_color', 'cluster_name', 'doc_id', 'chunk_id', 'cluster_keyword_scores', 'cluster_keywords', 'cluster_keywords_viz', 'color', 'filename', 'original_filename', 'processing_type', 'selected_column', 'num_chunks', 'metadata'];
    const columnData = {};
    
    // Extract all unique columns and their unique values from ALL points
    currentVisualizationData.points.forEach(point => {
        Object.entries(point).forEach(([key, value]) => {
            // Skip excluded keys
            if (excludedKeys.includes(key)) return;
            
            // Skip null, undefined, or empty string values
            if (value === null || value === undefined || value === '') return;
            
            // Initialize column if not seen before
            if (!columnData[key]) {
                columnData[key] = {
                    name: key,
                    displayName: formatMetadataKey(key),
                    uniqueValues: new Set(),
                    type: null
                };
            }
            
            // Add unique value
            columnData[key].uniqueValues.add(String(value));
            
            // Determine type on first non-null value
            if (!columnData[key].type) {
                columnData[key].type = inferTypeFromValue(value);
            }
        });
    });
    
    // Convert to final format
    detectedMetadataFields = Object.values(columnData)
        .filter(column => column.uniqueValues.size > 0) // Only include columns with values
        .map(column => {
            const uniqueValues = Array.from(column.uniqueValues).sort();
            
            // Calculate min/max for numeric fields
            let minValue = null;
            let maxValue = null;
            if (column.type === 'number') {
                const numericValues = uniqueValues.map(Number).filter(n => !isNaN(n));
                if (numericValues.length > 0) {
                    minValue = Math.min(...numericValues);
                    maxValue = Math.max(...numericValues);
                }
            }
            
            return {
                name: column.name,
                displayName: column.displayName,
                type: column.type,
                uniqueValues: uniqueValues,
                minValue: minValue,
                maxValue: maxValue
            };
        })
        .sort((a, b) => a.displayName.localeCompare(b.displayName)); // Sort by display name
    
    detectedMetadataFields.forEach(field => {
    });

    if (window.browserML?.pipeline?.currentDataset) {
        window.browserML.pipeline.currentDataset.metadataSchema = detectedMetadataFields;
    }
    
    updateMetadataUI();
    
    // Also update RAG metadata controls
    if (window.populateRAGMetadataFields) {
        try {
            window.populateRAGMetadataFields();
        } catch (error) {
            console.error('❌ Error populating RAG metadata fields:', error);
        }
    } else {
        console.warn('⚠️ window.populateRAGMetadataFields not available - will be populated when switching to RAG mode');
    }
    
    return true;
}

function inferTypeFromValue(value) {
    if (typeof value === 'boolean') return 'boolean';
    if (typeof value === 'number') return 'number';
    
    // Try to parse as number
    const numValue = Number(value);
    if (!isNaN(numValue) && String(numValue) === String(value)) {
        return 'number';
    }
    
    // Try to detect dates
    if (typeof value === 'string') {
        const datePatterns = [
            /^\d{4}-\d{2}-\d{2}$/,           // YYYY-MM-DD
            /^\d{4}-\d{2}-\d{2}T/,          // ISO datetime
            /^\d{2}\/\d{2}\/\d{4}$/,        // MM/DD/YYYY
            /^\d{2}-\d{2}-\d{4}$/           // MM-DD-YYYY
        ];
        
        if (datePatterns.some(pattern => pattern.test(value))) {
            return 'date';
        }
        
        // Short strings are likely categories
        if (value.length < 50 && !value.includes('\n') && !value.includes('\t')) {
            return 'category';
        }
    }
    
    return 'text';
}

async function loadMetadataFromProcessedData() {
    // First try to extract from visualization data (this is the working source)
    if (extractMetadataFromVisualizationData()) {
        return true;
    }
    
    // Fallback to backend schema if visualization data isn't available
    const backendSchema = await loadMetadataSchemaFromBackend();
    if (backendSchema) {
        // Convert backend schema to our format and filter out invalid fields
        detectedMetadataFields = Object.values(backendSchema)
            .filter(field => {
                // Filter out fields with no valid data
                const hasValidValues = field.unique_values && field.unique_values.length > 0;
                const hasValidRange = field.type === 'number' && (field.min_value !== null || field.max_value !== null);
                const isValidField = field.name && field.type && (hasValidValues || hasValidRange || field.type === 'text');
                
                return isValidField;
            })
            .map(field => ({
                name: field.name,
                type: field.type,
                uniqueValues: (field.unique_values || []).filter(value => 
                    value !== null && 
                    value !== undefined && 
                    value !== '' && 
                    String(value).toLowerCase() !== 'undefined'
                ),
                minValue: field.min_value,
                maxValue: field.max_value
            }));
        
        if (window.browserML?.pipeline?.currentDataset) {
            window.browserML.pipeline.currentDataset.metadataSchema = detectedMetadataFields;
        }
        updateMetadataUI();
        return true;
    }
    return false;
}

function updateMetadataUI() {
    // Reveal/refresh the "Label clusters" toolbar whenever filters (re)render.
    if (typeof syncClusterLabelToolbar === 'function') syncClusterLabelToolbar();

    // Try to get the filter UI if we don't have it yet
    if (!metadataFilterUI) {
        metadataFilterUI = document.getElementById('metadata-filters-section');
    }
    
    if (!metadataFilterUI) {
        console.warn('⚠️ Cannot update metadata UI - metadata-filters-section element not found');
        return;
    }
    
    if (detectedMetadataFields.length === 0) {
        return;
    }
    
    // Show inline filters by default
    metadataFilterUI.style.display = 'block';
    
    const filtersGrid = document.getElementById('metadata-filters-grid');
    const filterActions = document.querySelector('.filter-panel-footer');
    
    if (detectedMetadataFields.length === 0) {
        filtersGrid.innerHTML = '<p class="no-metadata-message">No metadata fields detected in this file.</p>';
        if (filterActions) filterActions.style.display = 'none';
        return;
    }
    
    // Filter out text columns from metadata filters (they're used for content, not filtering)
    const filterableFields = detectedMetadataFields.filter(field => !field.isTextColumn);
    
    if (filterableFields.length === 0) {
        filtersGrid.innerHTML = '<p class="no-metadata-message">No filterable metadata fields detected. All fields appear to be text content.</p>';
        if (filterActions) filterActions.style.display = 'none';
        return;
    }
    
    // Create filter UI for each field
    let filtersHTML = '';
    filterableFields.forEach(field => {
        filtersHTML += createFilterUI(field);
    });
    
    filtersGrid.innerHTML = filtersHTML;
    if (filterActions) filterActions.style.display = 'grid';
    
    // Add event listeners to filter controls
    addFilterEventListeners();
    
    showToast(`Detected ${filterableFields.length} filterable metadata fields`, 'success');
}

function metadataFilterId(fieldName) {
    const value = String(fieldName ?? '');
    const readable = value.replace(/[^a-zA-Z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 36) || 'field';
    let hash = 2166136261;
    for (let index = 0; index < value.length; index++) {
        hash ^= value.charCodeAt(index);
        hash = Math.imul(hash, 16777619);
    }
    return `filter-${readable}-${(hash >>> 0).toString(36)}`;
}

function createFilterUI(field) {
    const fieldName = String(field.name ?? '');
    const filterId = metadataFilterId(fieldName);
    const displayName = String(field.displayName || formatMetadataKey(fieldName));
    const escapedFieldName = escapeHtml(fieldName);
    const escapedDisplayName = escapeHtml(displayName);
    const uniqueValues = Array.isArray(field.uniqueValues) ? field.uniqueValues : [];
    
    switch (field.type) {
        case 'category': {
            const categoryOptions = uniqueValues.map((value, index) => {
                const checkboxId = `${filterId}-${index}`;
                const display = fieldName === 'cluster_label' ? clusterLabelDisplay(value) : value;
                return `
                    <label class="checkbox-option" for="${checkboxId}" title="Double-click to add or remove this filter">
                        <input type="checkbox"
                               id="${checkboxId}"
                               class="metadata-filter-checkbox"
                               data-field="${escapedFieldName}"
                               value="${escapeHtml(value)}"
                               aria-label="${escapeHtml(display)}; double-click to toggle filter">
                        <span class="checkbox-custom"></span>
                        <span class="checkbox-label-text">${escapeHtml(display)}</span>
                    </label>
                `;
            }).join('');

            return `
                <div class="metadata-filter-item metadata-filter-checkboxes" data-field="${escapedFieldName}" data-type="category">
                    <div class="filter-header">
                        <label class="filter-title">${escapedDisplayName}</label>
                        <span class="filter-option-count">${uniqueValues.length}</span>
                    </div>
                    <div class="checkbox-group" id="${filterId}" role="group" aria-label="${escapedDisplayName} filter values">
                        ${categoryOptions}
                    </div>
                </div>
            `;
        }
        
        case 'integer':
        case 'number':
            const numericValues = uniqueValues.map(Number).filter(Number.isFinite);
            const configuredMin = Number(field.minValue);
            const configuredMax = Number(field.maxValue);
            const minVal = Number.isFinite(configuredMin) ? configuredMin : (numericValues.length ? Math.min(...numericValues) : '');
            const maxVal = Number.isFinite(configuredMax) ? configuredMax : (numericValues.length ? Math.max(...numericValues) : '');
            const rangeLabel = minVal === '' && maxVal === ''
                ? 'No numeric range detected'
                : `Range: ${minVal === '' ? '—' : minVal} - ${maxVal === '' ? '—' : maxVal}`;
            return `
                <div class="metadata-filter-item" data-field="${escapedFieldName}" data-type="number">
                    <label for="${filterId}-min">${escapedDisplayName}</label>
                    <div class="range-filter">
                        <input type="number" id="${filterId}-min" class="metadata-filter" 
                               data-range="min" aria-label="${escapedDisplayName} minimum"
                               placeholder="Min" min="${minVal}" max="${maxVal}">
                        <span>to</span>
                        <input type="number" id="${filterId}-max" class="metadata-filter"
                               data-range="max" aria-label="${escapedDisplayName} maximum"
                               placeholder="Max" min="${minVal}" max="${maxVal}">
                    </div>
                    <small class="filter-help">${rangeLabel}</small>
                </div>
            `;
        
        case 'date':
            return `
                <div class="metadata-filter-item" data-field="${escapedFieldName}" data-type="date">
                    <label for="${filterId}-from">${escapedDisplayName}</label>
                    <div class="date-filter">
                        <input type="date" id="${filterId}-from" class="metadata-filter" data-range="from"
                               aria-label="${escapedDisplayName} start date">
                        <span>to</span>
                        <input type="date" id="${filterId}-to" class="metadata-filter" data-range="to"
                               aria-label="${escapedDisplayName} end date">
                    </div>
                    <small class="filter-help">Date range filter</small>
                </div>
            `;
        
        case 'boolean':
            return `
                <div class="metadata-filter-item" data-field="${escapedFieldName}" data-type="boolean">
                    <label for="${filterId}">${escapedDisplayName}</label>
                    <select id="${filterId}" class="metadata-filter">
                        <option value="">All</option>
                        <option value="true">True/Yes</option>
                        <option value="false">False/No</option>
                    </select>
                    <small class="filter-help">Boolean filter</small>
                </div>
            `;
        
        default:
            // For text fields with limited unique values, treat as category with checkboxes
            if (uniqueValues.length <= 20) {
                const checkboxes = uniqueValues.map((value, idx) => {
                    const checkboxId = `${filterId}-${idx}`;
                    // For cluster_label field, show the custom/AI-generated cluster name
                    // (value attr stays raw — see clusterLabelDisplay).
                    const displayValue = fieldName === 'cluster_label'
                        ? escapeHtml(clusterLabelDisplay(value))
                        : escapeHtml(value);
                    return `
                        <label class="checkbox-option" for="${checkboxId}">
                            <input type="checkbox"
                                   id="${checkboxId}"
                                   class="metadata-filter-checkbox"
                                   data-field="${escapedFieldName}"
                                   value="${escapeHtml(value)}">
                            <span class="checkbox-custom"></span>
                            <span class="checkbox-label-text">${displayValue}</span>
                        </label>
                    `;
                }).join('');

                return `
                    <div class="metadata-filter-item metadata-filter-checkboxes" data-field="${escapedFieldName}" data-type="category">
                        <div class="filter-header">
                            <label class="filter-title">${escapedDisplayName}</label>
                            <span class="filter-option-count">${uniqueValues.length}</span>
                            <button class="select-all-btn" data-field="${escapedFieldName}" type="button">
                                <i class="fas fa-check-double"></i> All
                            </button>
                            <button class="clear-all-btn" data-field="${escapedFieldName}" type="button">
                                <i class="fas fa-times"></i> Clear
                            </button>
                        </div>
                        <div class="checkbox-group" id="${filterId}" role="group" aria-label="${escapedDisplayName} filter values">
                            ${checkboxes}
                        </div>
                    </div>
                `;
            } else {
                // Create datalist with suggestions (limit to 100 for performance)
                const datalistId = `${filterId}-suggestions`;
                const suggestions = uniqueValues.slice(0, 100);
                const datalistOptions = suggestions.map(v => `<option value="${escapeHtml(String(v))}">`).join('');

                return `
                    <div class="metadata-filter-item" data-field="${escapedFieldName}" data-type="text">
                        <label for="${filterId}">${escapedDisplayName}</label>
                        <input type="text" id="${filterId}" class="metadata-filter"
                               placeholder="Search ${escapeHtml(displayName.toLowerCase())}..."
                               list="${datalistId}" autocomplete="off">
                        <datalist id="${datalistId}">${datalistOptions}</datalist>
                        <small class="filter-help">Text search in ${uniqueValues.length} values</small>
                    </div>
                `;
            }
    }
}

let metadataFilterApplyTimer = 0;

function scheduleMetadataFilterApply(immediate = false) {
    clearTimeout(metadataFilterApplyTimer);
    const apply = () => {
        metadataFilterApplyTimer = 0;
        applyMetadataFilters();
    };
    if (immediate) apply();
    else metadataFilterApplyTimer = setTimeout(apply, 250);
}

function addFilterEventListeners() {
    const filterElements = document.querySelectorAll('.metadata-filter');
    filterElements.forEach(element => {
        // Update count on change/input
        element.addEventListener('change', () => {
            updateFilterCount();
            scheduleMetadataFilterApply(true);
        });
        element.addEventListener('input', () => {
            updateFilterCount();
            scheduleMetadataFilterApply(false);
        });

    });

    const toggleCategoryCheckbox = (checkbox, forceChecked) => {
        checkbox.checked = typeof forceChecked === 'boolean' ? forceChecked : !checkbox.checked;
        updateFilterCount();
        scheduleMetadataFilterApply(true);
    };

    // Mouse users deliberately toggle category filters with a double-click.
    // Keyboard users retain the equivalent Enter/Space activation.
    const checkboxes = document.querySelectorAll('.metadata-filter-checkbox');
    checkboxes.forEach(checkbox => {
        const option = checkbox.closest('.checkbox-option');
        option?.addEventListener('click', (event) => {
            event.preventDefault();
            checkbox.focus({ preventScroll: true });
        });
        option?.addEventListener('dblclick', (event) => {
            event.preventDefault();
            toggleCategoryCheckbox(checkbox);
        });
        checkbox.addEventListener('keydown', (event) => {
            if (event.key !== 'Enter' && event.key !== ' ') return;
            event.preventDefault();
            toggleCategoryCheckbox(checkbox);
        });
    });

    const bindDoubleClickBulkAction = (button, checked) => {
        const apply = (event) => {
            event.preventDefault();
            const fieldName = button.dataset.field;
            const fieldCheckboxes = document.querySelectorAll(`.metadata-filter-checkbox[data-field="${fieldName}"]`);
            fieldCheckboxes.forEach(checkbox => { checkbox.checked = checked; });
            updateFilterCount();
            scheduleMetadataFilterApply(true);
        };
        button.addEventListener('click', (event) => {
            // A keyboard-generated click has detail 0 and is the accessible
            // equivalent of the requested mouse double-click.
            if (event.detail === 0) apply(event);
            else event.preventDefault();
        });
        button.addEventListener('dblclick', apply);
    };

    // Bulk category actions follow the same deliberate activation contract.
    const selectAllBtns = document.querySelectorAll('.select-all-btn');
    selectAllBtns.forEach(btn => {
        bindDoubleClickBulkAction(btn, true);
    });

    const clearAllBtns = document.querySelectorAll('.clear-all-btn');
    clearAllBtns.forEach(btn => {
        bindDoubleClickBulkAction(btn, false);
    });

}

function updateFilterCount() {
    const activeFilters = collectActiveFilters();
    const count = Object.keys(activeFilters).length;
    
    const filterCountElement = document.getElementById('active-filter-count');
    if (filterCountElement) {
        if (count === 0) {
            filterCountElement.textContent = '';
            filterCountElement.className = 'filter-count';
            filterCountElement.style.display = 'none';
        } else {
            filterCountElement.textContent = `${count}`;
            filterCountElement.className = 'filter-count active';
            filterCountElement.style.display = 'inline-block';
        }
    }
}

// Persistent filter status bar (always accessible near search)
function setupFilterStatusBar() {
    const clearBtn = document.getElementById('clear-active-filters');
    if (clearBtn) {
        // Remove any existing handlers to avoid duplicates
        const newBtn = clearBtn.cloneNode(true);
        clearBtn.parentNode.replaceChild(newBtn, clearBtn);
        
        newBtn.addEventListener('click', (event) => {
            event.preventDefault();
            event.stopPropagation();
            
            try {
                // Clear all filters - this function handles everything
                clearMetadataFilters();
            } catch (e) {
                console.error('❌ Failed to clear filters:', e);
                if (typeof showToast === 'function') {
                    showToast('Error clearing filters: ' + e.message, 'error');
                }
            }
        });
    } else {
        console.warn('⚠️ Clear Filters button not found in DOM');
    }
    // Initial paint
    updateFilterStatusBar();
}

function updateFilterStatusBar() {
    const bar = document.getElementById('filter-status-bar');
    const text = document.getElementById('filter-status-text');
    const countEl = document.getElementById('filter-status-count');
    const listEl = document.getElementById('filter-status-list');
    if (!bar || !text || !countEl) return;

    // Prefer the active tracked filters; fall back to current UI collection
    const filters = (window.getActiveMetadataFilters && window.getActiveMetadataFilters()) ||
                    (window.collectMetadataFiltersForSearch && window.collectMetadataFiltersForSearch()) || {};
    const count = Object.keys(filters).length;

    if (count > 0) {
        bar.style.display = 'flex';
        countEl.textContent = String(count);
        countEl.style.display = 'inline-block';
        text.textContent = 'Filters active';
        if (listEl) {
            listEl.innerHTML = renderActiveFilterChips(filters);
            attachFilterChipHandlers();
        }
    } else {
        // Keep bar visible but update the display to show no filters
        bar.style.display = 'none';
        countEl.style.display = 'none';
        if (listEl) listEl.innerHTML = '';
    }
}

function collectActiveFilters() {
    const filters = {};
    const filterElements = document.querySelectorAll('.metadata-filter');
    
    filterElements.forEach(element => {
        const field = element.dataset.field;
        const type = element.dataset.type;
        const value = element.value;
        
        if (value && value.trim()) {
            if (!filters[field]) {
                filters[field] = { type: type, conditions: [] };
            }
            
            if (type === 'range') {
                const rangeType = element.dataset.range;
                if (!filters[field].range) filters[field].range = {};
                filters[field].range[rangeType] = value;
            } else if (type === 'date') {
                const rangeType = element.dataset.range;
                if (!filters[field].range) filters[field].range = {};
                filters[field].range[rangeType] = value;
            } else if (type === 'category') {
                const selectedValues = Array.from(element.selectedOptions).map(option => option.value);
                if (selectedValues.length > 0) {
                    filters[field].conditions = selectedValues;
                }
            } else {
                filters[field].conditions = [value];
            }
        }
    });
    
    // Clean up empty filters
    Object.keys(filters).forEach(field => {
        const filter = filters[field];
        if (filter.conditions && filter.conditions.length === 0) {
            if (!filter.range || Object.keys(filter.range).length === 0) {
                delete filters[field];
            }
        }
    });
    
    return filters;
}

function collectMetadataFilterControls() {
    const filters = {};
    const filterElements = document.querySelectorAll('.metadata-filter-item input, .metadata-filter-item select');

    filterElements.forEach(element => {
        const filterItem = element.closest('.metadata-filter-item');
        const field = filterItem.dataset.field;
        const type = filterItem.dataset.type;
        
        if (!field || !type) return;
        
        let value = null;
        
        if (type === 'number') {
            // Handle range inputs
            const minInput = filterItem.querySelector('input[data-range="min"]');
            const maxInput = filterItem.querySelector('input[data-range="max"]');
            
            if (minInput && maxInput && (minInput.value || maxInput.value)) {
                value = {};
                if (minInput.value) value.min = parseFloat(minInput.value);
                if (maxInput.value) value.max = parseFloat(maxInput.value);
            }
        } else if (type === 'date') {
            // Handle date range inputs
            const minInput = filterItem.querySelector('input[data-range="from"]');
            const maxInput = filterItem.querySelector('input[data-range="to"]');
            
            if (minInput && maxInput && (minInput.value || maxInput.value)) {
                value = {};
                if (minInput.value) value.min = minInput.value;
                if (maxInput.value) value.max = maxInput.value;
            }
        } else if (type === 'boolean') {
            // Handle select dropdown for boolean
            const select = filterItem.querySelector('select');
            if (select && select.value && select.value !== '') {
                value = select.value.toLowerCase();
            }
        } else if (type === 'category') {
            // Handle checkbox-based multi-select
            const checkboxes = filterItem.querySelectorAll('input[type="checkbox"]:checked');
            if (checkboxes.length > 0) {
                // Collect all checked values
                value = Array.from(checkboxes)
                    .map(checkbox => checkbox.value)
                    .filter(val => val !== '');
            } else {
                const multiSelect = filterItem.querySelector('select[multiple]');
                if (multiSelect) {
                    const selected = Array.from(multiSelect.selectedOptions)
                        .map(option => option.value)
                        .filter(val => val !== '');
                    if (selected.length > 0) {
                        value = selected;
                    }
                }
            }
        } else if (type === 'text') {
            // Handle text input
            const textInput = filterItem.querySelector('input[type="text"]');
            if (textInput && textInput.value.trim()) {
                value = textInput.value.trim();
            }
        }
        
        if (value !== null) {
            if (Array.isArray(value) && value.length === 0) {
                value = null;
            }
        }

        if (value !== null) {
            filters[field] = {
                type: type,
                value: value
            };
        }
    });

    return filters;
}

window.collectMetadataFiltersForSearch = function() {
    return JSON.parse(JSON.stringify(activeMetadataFilters || {}));
};

function restoreMetadataFilterControls(filters = {}) {
    document.querySelectorAll('.metadata-filter-item').forEach((item) => {
        const field = item.dataset.field;
        const config = filters[field];
        const value = config?.value;
        item.querySelectorAll('input, select').forEach((element) => {
            if (element.type === 'checkbox') element.checked = Array.isArray(value) && value.map(String).includes(element.value);
            else if (element.multiple) Array.from(element.options).forEach((option) => { option.selected = Array.isArray(value) && value.map(String).includes(option.value); });
            else if (element.dataset.range === 'min' || element.dataset.range === 'from') element.value = value?.min ?? '';
            else if (element.dataset.range === 'max' || element.dataset.range === 'to') element.value = value?.max ?? '';
            else element.value = value ?? '';
        });
    });
}

// Render active filter chips (as HTML string)
function renderActiveFilterChips(filters) {
    const parts = [];
    const formatRange = (v) => {
        if (!v || (v.min === undefined && v.max === undefined)) return '';
        const min = v.min !== undefined ? v.min : '';
        const max = v.max !== undefined ? v.max : '';
        if (min !== '' && max !== '') return `${min} – ${max}`;
        if (min !== '') return `≥ ${min}`;
        if (max !== '') return `≤ ${max}`;
        return '';
    };
    Object.entries(filters).forEach(([field, cfg]) => {
        const type = cfg.type;
        const value = cfg.value;
        const prettyKey = formatMetadataKey(field);
        const removeLabel = escapeHtml(`Remove ${prettyKey} filter`);
        if (type === 'category') {
            if (Array.isArray(value)) {
                value.forEach(val => {
                    parts.push(
                        `<span class="filter-chip" data-field="${escapeHtml(field)}" data-type="category" data-value="${escapeHtml(val)}">` +
                        `<span class="chip-key">${escapeHtml(prettyKey)}:</span> <span class="chip-value">${escapeHtml(val)}</span>` +
                        `<button class="chip-remove" type="button" title="Remove" aria-label="${removeLabel}">×</button>` +
                        `</span>`
                    );
                });
            } else if (value !== undefined && value !== null && value !== '') {
                parts.push(
                    `<span class="filter-chip" data-field="${escapeHtml(field)}" data-type="category" data-value="${escapeHtml(String(value))}">` +
                    `<span class="chip-key">${escapeHtml(prettyKey)}:</span> <span class="chip-value">${escapeHtml(String(value))}</span>` +
                    `<button class="chip-remove" type="button" title="Remove" aria-label="${removeLabel}">×</button>` +
                    `</span>`
                );
            }
        } else if (type === 'number' || type === 'date') {
            const rangeText = formatRange(value);
            if (rangeText) {
                parts.push(
                    `<span class="filter-chip" data-field="${escapeHtml(field)}" data-type="${type}" data-value="">` +
                    `<span class="chip-key">${escapeHtml(prettyKey)}:</span> <span class="chip-value">${escapeHtml(rangeText)}</span>` +
                    `<button class="chip-remove" type="button" title="Remove" aria-label="${removeLabel}">×</button>` +
                    `</span>`
                );
            }
        } else if (type === 'boolean') {
            const label = (value === true || value === 'true') ? 'True' : 'False';
            parts.push(
                `<span class="filter-chip" data-field="${escapeHtml(field)}" data-type="boolean" data-value="${value}">` +
                `<span class="chip-key">${escapeHtml(prettyKey)}:</span> <span class="chip-value">${label}</span>` +
                `<button class="chip-remove" type="button" title="Remove" aria-label="${removeLabel}">×</button>` +
                `</span>`
            );
        } else if (type === 'text') {
            const label = String(value);
            if (label) {
                parts.push(
                    `<span class="filter-chip" data-field="${escapeHtml(field)}" data-type="text" data-value="">` +
                    `<span class="chip-key">${escapeHtml(prettyKey)}:</span> <span class="chip-value">"${escapeHtml(label)}"</span>` +
                    `<button class="chip-remove" type="button" title="Remove" aria-label="${removeLabel}">×</button>` +
                    `</span>`
                );
            }
        }
    });
    return parts.join('');
}

function attachFilterChipHandlers() {
    const listEl = document.getElementById('filter-status-list');
    if (!listEl) return;

    // Remove any existing listeners to prevent duplicates
    const oldListEl = listEl.cloneNode(true);
    listEl.parentNode.replaceChild(oldListEl, listEl);

    // Use event delegation on the list container
    oldListEl.addEventListener('click', (e) => {
        const removeBtn = e.target.closest('.chip-remove');
        if (!removeBtn) return;

        e.preventDefault();
        e.stopPropagation();

        const chip = removeBtn.closest('.filter-chip');
        if (!chip) return;

        const field = chip.getAttribute('data-field');
        const type = chip.getAttribute('data-type');
        const value = chip.getAttribute('data-value');

        removeSingleFilter(field, type, value);
    });
}

function removeSingleFilter(field, type, value) {
    const filterItem = document.querySelector(`.metadata-filter-item[data-field="${CSS.escape(field)}"]`);
    if (!filterItem) {
        console.warn(`⚠️ Filter item not found for field: ${field}`);
        return;
    }

    if (type === 'number') {
        const minInput = filterItem.querySelector('input[data-range="min"]');
        const maxInput = filterItem.querySelector('input[data-range="max"]');
        if (minInput) {
            minInput.value = '';
        }
        if (maxInput) {
            maxInput.value = '';
        }
    } else if (type === 'date') {
        const fromInput = filterItem.querySelector('input[data-range="from"]');
        const toInput = filterItem.querySelector('input[data-range="to"]');
        if (fromInput) {
            fromInput.value = '';
        }
        if (toInput) {
            toInput.value = '';
        }
    } else if (type === 'boolean') {
        const select = filterItem.querySelector('select');
        if (select) {
            select.value = '';
        }
    } else if (type === 'category') {
        // Handle both select-based and checkbox-based category filters
        const selectElement = filterItem.querySelector('select[multiple]');
        const hasCheckboxes = filterItem.querySelectorAll('input[type="checkbox"]').length > 0;

        if (selectElement) {
            // Handle multi-select dropdown
            if (value) {
                const options = Array.from(selectElement.options);
                const option = options.find(opt => opt.value === value);
                if (option) {
                    option.selected = false;
                } else {
                    console.warn(`  ⚠️ Option not found for value: "${value}"`);
                }
            } else {
                // Clear all selections
                Array.from(selectElement.options).forEach(opt => opt.selected = false);
            }
        } else if (hasCheckboxes) {
            // Handle checkbox-based filters
            if (value) {
                // Clear specific value
                // Find checkbox by value
                const allCheckboxes = filterItem.querySelectorAll('input[type="checkbox"]');
                const checkbox = Array.from(allCheckboxes).find(cb => {
                    return cb.value === value;
                });

                if (checkbox) {
                    checkbox.checked = false;
                } else {
                    console.warn(`  ⚠️ Checkbox not found for value: "${value}"`);
                }
            } else {
                // Clear all checkboxes in this category
                const checkboxes = filterItem.querySelectorAll('input[type="checkbox"]');
                checkboxes.forEach(cb => cb.checked = false);
            }
        } else {
            console.warn(`  ⚠️ No select or checkboxes found in category filter`);
        }
    } else if (type === 'text') {
        const input = filterItem.querySelector('input[type="text"]');
        if (input) {
            input.value = '';
        }
    }

    // Re-apply filters
    updateFilterCount();
    if (typeof applyMetadataFilters === 'function') {
        applyMetadataFilters();
    } else {
        console.warn('⚠️ applyMetadataFilters function not found');
    }
}

// Function to filter visualization points based on metadata filters (for local filtering)
function filterVisualizationPointsByMetadata(points, metadataFilters) {
    if (!metadataFilters || Object.keys(metadataFilters).length === 0) {
        return points;
    }
    
    // Debug: Show what filters are actually being applied
    Object.entries(metadataFilters).forEach(([fieldName, filterConfig]) => {
    });
    
    const normalizeValue = (value) => String(value ?? '').trim().toLowerCase();
    const toValueArray = (rawValue) => {
        if (rawValue === null || rawValue === undefined) return [];
        if (Array.isArray(rawValue)) {
            return rawValue.map(normalizeValue).filter(val => val.length > 0);
        }
        const normalized = normalizeValue(rawValue);
        return normalized ? [normalized] : [];
    };
    const toBoolean = (value) => {
        const normalized = normalizeValue(value);
        if (!normalized) return null;
        if (['true', 'yes', '1', 'y'].includes(normalized)) return true;
        if (['false', 'no', '0', 'n'].includes(normalized)) return false;
        return null;
    };

    return points.filter((point, index) => {
        // Debug first few points to see what's happening
        // Check if point matches all filters
        for (const [fieldName, filterConfig] of Object.entries(metadataFilters)) {
            const filterType = filterConfig.type;
            const filterValue = filterConfig.value;
            
            // Get the actual value from the point (same as text display)
            let actualValue = point[fieldName];
            if (actualValue === undefined && point.metadata) {
                actualValue = point.metadata[fieldName];
            }
            if (actualValue === undefined && point.data) {
                actualValue = point.data[fieldName];
            }
            
            // Skip if field doesn't exist on this point
            if (actualValue === null || actualValue === undefined || actualValue === '' ||
                (Array.isArray(actualValue) && actualValue.length === 0)) {
                return false;
            }
            
            // Apply type-specific filtering
            if (filterType === 'category') {
                // Handle both single values and arrays of values
                const selectedValues = toValueArray(filterValue);
                if (selectedValues.length === 0) continue;
                const candidateValues = toValueArray(actualValue);
                const matches = candidateValues.some(val => selectedValues.includes(val));
                if (!matches) {
                    return false;
                }
            } else if (filterType === 'number') {
                const actualNum = Number(actualValue);
                if (!Number.isFinite(actualNum)) return false;
                
                if (filterValue.min !== undefined) {
                    const minVal = Number(filterValue.min);
                    if (!Number.isFinite(minVal) || actualNum < minVal) {
                        return false;
                    }
                }
                if (filterValue.max !== undefined) {
                    const maxVal = Number(filterValue.max);
                    if (!Number.isFinite(maxVal) || actualNum > maxVal) {
                        return false;
                    }
                }
            } else if (filterType === 'boolean') {
                const expectedBool = toBoolean(filterValue);
                if (expectedBool === null) continue;
                const actualBool = toBoolean(actualValue);
                if (actualBool === null || actualBool !== expectedBool) {
                    return false;
                }
            } else if (filterType === 'text') {
                const searchText = normalizeValue(filterValue);
                const actualText = normalizeValue(actualValue);
                if (!actualText.includes(searchText)) {
                    return false;
                }
            } else if (filterType === 'date') {
                try {
                    const actualDate = new Date(actualValue);
                    if (filterValue.min) {
                        const minDate = new Date(filterValue.min);
                        if (actualDate < minDate) return false;
                    }
                    if (filterValue.max) {
                        const maxDate = new Date(filterValue.max);
                        if (actualDate > maxDate) return false;
                    }
                } catch (error) {
                    return false;
                }
            }
        }
        
        return true;
    });
}
window.filterVisualizationPointsByMetadata = filterVisualizationPointsByMetadata;

// Update RAG scope text based on current filter/lasso state
function updateRAGScopeTextNow() {
    const scopeText = document.getElementById('rag-scope-text');
    if (!scopeText) return;

    const lassoIndices = window.mainVisualization?.lassoSelectedIndices;
    const filteredIndices = window.mainVisualization?.metadataFilteredIndices;
    const totalCount = currentVisualizationData?.points?.length || 0;

    if (lassoIndices && lassoIndices.size > 0) {
        const count = lassoIndices.size;
        scopeText.textContent = `Analyzing ${count.toLocaleString()} document${count === 1 ? '' : 's'} from lasso selection`;
    } else if (filteredIndices && filteredIndices.size > 0) {
        const count = filteredIndices.size;
        scopeText.textContent = `Analyzing ${count.toLocaleString()} document${count === 1 ? '' : 's'} from filtered view`;
    } else {
        scopeText.textContent = `Analyzing ${totalCount.toLocaleString()} document${totalCount === 1 ? '' : 's'} from the entire dataset`;
    }
    document.dispatchEvent(new CustomEvent('vectoria:scope-changed'));
}
window.updateRAGScopeTextNow = updateRAGScopeTextNow;

async function applyMetadataFilters() {
    const filters = collectMetadataFilterControls();
    activeMetadataFilters = filters;

    updateExportButtonVisibility();

    // INSTANT UPDATE: Apply visual filter preview immediately for responsiveness
    applyInstantFilterPreview(filters);

    // Update RAG scope text immediately after filter preview is applied
    updateRAGScopeTextNow();

    // Update the persistent status bar immediately
    updateFilterStatusBar();

    /* DISABLED: Backend sync not needed - frontend filtering works perfectly
    try {
        // BACKEND CONFIRMATION: Get authoritative filtered data from backend (optional)
        const backendStartTime = performance.now();
        const response = await fetch('/apply_metadata_filters', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
                filters: filters
            })
        });
        
        if (!response.ok) {
            throw new Error(`HTTP ${response.status}: ${response.statusText}`);
        }
        
        const data = await response.json();
        const backendTime = performance.now() - backendStartTime;
        // AUTHORITATIVE UPDATE: If backend provides filtered content, sync it. Otherwise keep preview state.
        const syncStartTime = performance.now();
        
        // If backend returns a filtered list, use it to refine UI; otherwise, keep instant preview
        if (data.text_content_list && Array.isArray(data.text_content_list)) {
            updateTextList(data.text_content_list);
            
            // Update visualization highlight from backend doc_ids
            const backendDocIds = new Set(data.text_content_list.map(item => item.doc_id));
            const matchingPoints = (currentVisualizationData.points || []).filter(point => 
                backendDocIds.has(point.doc_id) || backendDocIds.has(point.id)
            );
            const visibleIndices = new Set(matchingPoints.map(point => point.index));
            if (window.mainVisualization && window.mainVisualization.enableMetadataFilterMode) {
                window.mainVisualization.enableMetadataFilterMode(visibleIndices);
            }
        } else {
            // No authoritative list from backend; retain instant preview state
        }
        
        const syncTime = performance.now() - syncStartTime;
        // If there are active search results, re-apply them with metadata filters
        if (window.currentSearchResults || window.currentVisualizationSearchResults) {
            reapplySearchWithMetadataFilters();
        }

        // Update the persistent status bar
        updateFilterStatusBar();

    } catch (error) {
        console.error('❌ Error applying metadata filters:', error);
        showToast('Error applying filters. Please try again.', 'error');

        // ROLLBACK: If backend fails, revert to unfiltered state
        applyInstantFilterPreview({});
    }
    */ // End of disabled backend sync code

    // Update UI
    updateFilterCount();

    return filters;
}

// Helper function to debug data structure
function debugPointStructure() {
    if (currentVisualizationData && currentVisualizationData.points && currentVisualizationData.points.length > 0) {
        const firstPoint = currentVisualizationData.points[0];
        // Look for sentiment field specifically
        const sentimentLocations = [];
        if (firstPoint.sentiment !== undefined) sentimentLocations.push('point.sentiment');
        if (firstPoint.metadata && firstPoint.metadata.sentiment !== undefined) sentimentLocations.push('point.metadata.sentiment');
        if (firstPoint.data && firstPoint.data.sentiment !== undefined) sentimentLocations.push('point.data.sentiment');
        
    }
}

// INSTANT FILTERING: Apply visual preview immediately for responsiveness  
function applyInstantFilterPreview(filters) {
    if (!window.mainVisualization || !currentVisualizationData || !currentVisualizationData.points) {
        return;
    }
    
    const normalizeValue = (value) => String(value ?? '').trim().toLowerCase();
    const toValueArray = (rawValue) => {
        if (rawValue === null || rawValue === undefined) return [];
        if (Array.isArray(rawValue)) {
            return rawValue.map(normalizeValue).filter(val => val.length > 0);
        }
        const normalized = normalizeValue(rawValue);
        return normalized ? [normalized] : [];
    };
    const toBoolean = (value) => {
        const normalized = normalizeValue(value);
        if (!normalized) return null;
        if (['true', 'yes', '1', 'y'].includes(normalized)) return true;
        if (['false', 'no', '0', 'n'].includes(normalized)) return false;
        return null;
    };

    // Debug the data structure on first run
    if (Object.keys(filters).length > 0) {
        debugPointStructure();
    }
    
    const hasFilters = filters && Object.keys(filters).length > 0;
    
    if (hasFilters) {
        // Apply instant client-side filtering for immediate visual feedback
        const filteredPoints = currentVisualizationData.points.filter(point => {
            // Check if point matches all filters
            for (const [fieldName, filterConfig] of Object.entries(filters)) {
                if (!filterConfig || !filterConfig.value) continue;
                
                const filterType = filterConfig.type;
                const filterValue = filterConfig.value;
                
                // Look for field in multiple locations: direct property, metadata, or nested
                let actualValue = point[fieldName];
                if (actualValue === undefined && point.metadata) {
                    actualValue = point.metadata[fieldName];
                }
                if (actualValue === undefined && point.data) {
                    actualValue = point.data[fieldName];
                }
                
                // Quick filtering logic (same as DataManager but optimized for speed)
                if (filterType === 'category') {
                    const selectedValues = toValueArray(filterValue);
                    if (selectedValues.length === 0) continue;
                    const candidateValues = toValueArray(actualValue);
                    const matches = candidateValues.some(value => selectedValues.includes(value));
                    if (!matches) return false;
                } else if (filterType === 'text') {
                    const searchText = normalizeValue(filterValue);
                    const actualText = normalizeValue(actualValue);
                    if (!actualText.includes(searchText)) return false;
                } else if (filterType === 'number') {
                    const actualNum = Number(actualValue);
                    if (!Number.isFinite(actualNum)) return false;
                    const minVal = filterValue.min !== undefined ? Number(filterValue.min) : -Infinity;
                    const maxVal = filterValue.max !== undefined ? Number(filterValue.max) : Infinity;
                    if ((filterValue.min !== undefined && !Number.isFinite(minVal)) ||
                        (filterValue.max !== undefined && !Number.isFinite(maxVal))) {
                        return false;
                    }
                    if (actualNum < minVal || actualNum > maxVal) return false;
                } else if (filterType === 'boolean') {
                    const expectedBool = toBoolean(filterValue);
                    if (expectedBool === null) continue;
                    const actualBool = toBoolean(actualValue);
                    if (actualBool === null) return false;
                    if (actualBool !== expectedBool) return false;
                }
            }
            return true;
        });
        
        // Create instant visual filtering effect
        const visibleIndices = new Set(filteredPoints.map(point => point.index));

        // Apply instant visual filtering
        if (window.mainVisualization && window.mainVisualization.enableMetadataFilterMode) {
            window.mainVisualization.enableMetadataFilterMode(visibleIndices);
        }
        
        // Update text list instantly with filtered points (preserve original indices)
        updateTextList(filteredPoints);
        
    } else {
        // Clear all filters
        if (window.mainVisualization.disableMetadataFilterMode) {
            window.mainVisualization.disableMetadataFilterMode();
        }
        
        // Show all data
        if (currentVisualizationData.points) {
            updateTextList(currentVisualizationData.points);
        }
    }
}

// BACKEND SYNC: Synchronize with authoritative backend data 
async function syncVisualizationWithBackend() {
    try {
        const response = await fetch('/visualization_data?refresh=true', {
            method: 'GET',
            headers: {'Content-Type': 'application/json'}
        });
        
        if (!response.ok) {
            throw new Error(`HTTP ${response.status}: ${response.statusText}`);
        }
        
        const data = await response.json();
        
        if (data.error) {
            return;
        }
        
        // Update current data with authoritative backend data
        currentVisualizationData = data;
        
        // Re-render visualization with authoritative data (this may correct any preview inaccuracies)
        if (window.mainVisualization && data.points) {
            window.mainVisualization.loadData(data.points);
        }
        
    } catch (error) {
        console.error('❌ Error syncing with backend:', error);
    }
}

// DEPRECATED: Replace with instant preview approach
// New function to refresh visualization data from backend with current filters
async function refreshVisualizationWithFilters() {
    try {
        const response = await fetch('/visualization_data?refresh=true', {
            method: 'GET',
            headers: {'Content-Type': 'application/json'}
        });
        
        if (!response.ok) {
            throw new Error(`HTTP ${response.status}: ${response.statusText}`);
        }
        
        const data = await response.json();
        
        if (data.error) {
            return;
        }
        
        // Update the current visualization data with backend-filtered data
        currentVisualizationData = data;
        
        // Re-render the visualization with the updated data
        if (window.mainVisualization && data.points) {
            window.mainVisualization.loadData(data.points);
        }
        
    } catch (error) {
        console.error('❌ Error refreshing visualization data:', error);
    }
}

function updateVisualizationWithMetadataFilters(filters) {
    if (!window.mainVisualization || !currentVisualizationData) return;
    
    const hasFilters = filters && Object.keys(filters).length > 0;
    
    if (hasFilters) {
        // Backend has already filtered the data - just show which points match
        // The filtered data is already in currentVisualizationData.points from refreshVisualizationWithFilters()
        const visibleIndices = new Set(currentVisualizationData.points.map(point => point.index));
        
        // Use the existing search highlighting system but for metadata filtering
        window.mainVisualization.enableMetadataFilterMode(visibleIndices);
    } else {
        // Disable metadata filter mode
        window.mainVisualization.disableMetadataFilterMode();
    }
}

function reapplySearchWithMetadataFilters() {
    // If there are active search results, we need to perform a new search
    // with the current metadata filters to get updated results
    const searchInput = document.getElementById('search-input');
    const searchTypeSelect = document.getElementById('search-type');
    
    if (searchInput && searchInput.value.trim()) {
        // Trigger a new search which will include the metadata filters
        performSearch();
    }
}

function clearMetadataFilters() {
    // Clear all filter inputs
    const filterElements = document.querySelectorAll('.metadata-filter-item input, .metadata-filter-item select');
    filterElements.forEach(element => {
        if (element.tagName === 'SELECT') {
            // For multi-select, clear all selections
            if (element.multiple) {
                Array.from(element.options).forEach(option => option.selected = false);
            } else {
                element.selectedIndex = 0;
            }
        } else if (element.type === 'checkbox') {
            element.checked = false;
        } else if (element.type === 'radio') {
            element.checked = false;
        } else {
            element.value = '';
        }
    });
    
    activeMetadataFilters = {};
    // Ensure any in-flight preview state is reset immediately
    if (typeof applyInstantFilterPreview === 'function') {
        applyInstantFilterPreview({});
    }

    // Reset visualization to show all points
    if (currentVisualizationData && currentVisualizationData.points) {
        unlockTextList('filters cleared');
        updateTextList(currentVisualizationData.points, { force: true });
        // Clear metadata filtering from visualization
        updateVisualizationWithMetadataFilters({});
    }
    
    // Clear any visualization highlights
    if (window.mainVisualization) {
        window.mainVisualization.clearHighlight();
    }
    
    // Update UI
    updateFilterCount();
    updateFilterStatusBar();
    
    // Update RAG scope text immediately
    updateRAGScopeTextNow();

    updateExportButtonVisibility();
}

// Expose globally for console testing
window.clearAllFilters = clearMetadataFilters;
window.applyFilters = applyMetadataFilters;

// Expose function to reinitialize button handlers if needed
window.reinitFilterButtons = function() {
    if (typeof attachFilterButtonHandlers === 'function') {
        attachFilterButtonHandlers();
    }
    if (typeof setupFilterStatusBar === 'function') {
        setupFilterStatusBar();
    }
};

// Expose attachFilterButtonHandlers globally for debugging
window.attachFilterButtonHandlers = attachFilterButtonHandlers;

// Debug function - expose globally
window.debugVectoriaState = function() {
};

// Make metadata functions globally available
window.initializeMetadataSystem = initializeMetadataSystem;
window.analyzeFileForMetadata = analyzeFileForMetadata;
window.applyMetadataFilters = applyMetadataFilters;
window.clearMetadataFilters = clearMetadataFilters;

window.getActiveMetadataFilters = () => activeMetadataFilters;
window.getDetectedMetadataFields = () => detectedMetadataFields;

// Define RAG metadata population function GLOBALLY (outside DOM-dependent init)
async function populateRAGMetadataFields() {
    const chipsContainer = document.getElementById('rag-metadata-chips');
    const contextContainer = document.getElementById('rag-metadata-context');
    const fieldSelectEl = document.getElementById('rag-metadata-fields');
    const includeCheckbox = document.getElementById('rag-include-metadata');
    if (!chipsContainer || !fieldSelectEl || !includeCheckbox) {
        console.warn('⚠️ RAG metadata chip elements not found');
        return;
    }

    let fields = [];

    // First try detectedMetadataFields (most reliable)
    if (detectedMetadataFields && detectedMetadataFields.length) {
        fields = detectedMetadataFields.map(f => f.name || f.displayName);
    }
    // Try backend schema second
    else {
        const schema = await loadMetadataSchemaFromBackend();
        if (schema && schema.fields) {
            fields = Object.keys(schema.fields);
        } else if (schema && typeof schema === 'object') {
            fields = Object.keys(schema);
        }
    }

    // Fallback: inspect currentVisualizationData
    if ((!fields || fields.length === 0) && window.currentVisualizationData && window.currentVisualizationData.points && window.currentVisualizationData.points.length > 0) {
        const excluded = new Set(['index','x','y','cluster','text','cluster_probability','cluster_color','cluster_name','doc_id','chunk_id','cluster_keyword_scores','cluster_keywords','cluster_keywords_viz','color','filename','original_filename','processing_type','selected_column','num_chunks','metadata']);
        const sample = window.currentVisualizationData.points[0] || {};
        fields = Object.keys(sample).filter(k => !excluded.has(k));
    }

    if (fields && fields.length > 0) {
        fields.sort();
        // Restore saved selection from localStorage
        let saved = [];
        try {
            const raw = localStorage.getItem('vectoria_rag_metadata_fields');
            if (raw) saved = JSON.parse(raw);
        } catch(e) {}
        const savedSet = new Set(saved);

        chipsContainer.innerHTML = '';
        fieldSelectEl.innerHTML = '';
        fields.forEach(name => {
            // Create chip button
            const chip = document.createElement('button');
            chip.type = 'button';
            chip.className = 'rag-context-chip';
            chip.dataset.field = name;
            chip.textContent = name;
            if (savedSet.has(name)) chip.classList.add('active');
            chip.addEventListener('click', () => {
                chip.classList.toggle('active');
                syncChipsToHiddenElements();
            });
            chipsContainer.appendChild(chip);

            // Create backing option
            const opt = document.createElement('option');
            opt.value = name;
            opt.textContent = name;
            if (savedSet.has(name)) opt.selected = true;
            fieldSelectEl.appendChild(opt);
        });

        // Sync initial state
        syncChipsToHiddenElements();

        if (contextContainer) contextContainer.style.display = 'flex';
    } else {
        chipsContainer.innerHTML = '';
        if (contextContainer) contextContainer.style.display = 'none';
        includeCheckbox.checked = false;
    }

    function syncChipsToHiddenElements() {
        const activeFields = [];
        chipsContainer.querySelectorAll('.rag-context-chip.active').forEach(c => {
            activeFields.push(c.dataset.field);
        });
        // Sync hidden checkbox
        includeCheckbox.checked = activeFields.length > 0;
        // Sync hidden select
        Array.from(fieldSelectEl.options).forEach(opt => {
            opt.selected = activeFields.includes(opt.value);
        });
        // Persist to localStorage
        try { localStorage.setItem('vectoria_rag_metadata_fields', JSON.stringify(activeFields)); } catch (_) {}
    }
}

// Expose globally
window.populateRAGMetadataFields = populateRAGMetadataFields;
// Initialize RAG metadata field selection UI
function initializeRAGMetadataControls() {
    const searchType = document.getElementById('search-type');
    const controls = document.getElementById('rag-metadata-controls');
    const fieldSelect = document.getElementById('rag-metadata-fields');
    const includeBox = document.getElementById('rag-include-metadata');
    
    // If elements are missing, we still expose the function but can't set up handlers
    if (!searchType || !controls || !fieldSelect || !includeBox) {
        // The legacy search-dropdown RAG controls were intentionally removed;
        // chat metadata controls now live in the Chat settings popover.
        return;
    }

    const handleIncludeToggle = () => {
        fieldSelect.disabled = !includeBox.checked;
        if (!includeBox.checked) {
            fieldSelect.selectedIndex = -1;
        }
    };

    if (!includeBox.dataset.listenerAttached) {
        includeBox.addEventListener('change', handleIncludeToggle);
        includeBox.dataset.listenerAttached = 'true';
    }

    // Show/hide on search type changes
    function updateVisibility() {
        const searchMode = searchType.value;
        // Show metadata controls only for RAG (Semantic Search RAG)
        const showControls = searchMode === 'rag';
        controls.hidden = !showControls;
        if (showControls) {
            controls.style.display = 'flex';
            // Always try to populate when switching to RAG mode
            populateRAGMetadataFields();
            handleIncludeToggle();
        } else {
            controls.style.display = 'none';
        }
    }

    searchType.addEventListener('change', updateVisibility);
    updateVisibility();
}

// ============================================================================
// Quick Settings Panel for Explore Tab
// ============================================================================

// Quick settings modal initialization moved to fast-search.js
// See initializeQuickSettingsModal() in fast-search.js

// ============================================================================
// Export/Import Handlers
// ============================================================================

/**
 * Show/hide the "Export data" button.
 * Visible only when showing the full unfiltered dataset (no search, lasso, filter, or RAG active).
 */
function updateExportButtonVisibility() {
    const btn = document.getElementById('export-selection-btn');
    if (!btn) return;

    const lassoActive = window.__textListLock === 'lasso';
    const searchActive = window.currentSearchResults && Array.isArray(window.currentSearchResults.results) && window.currentSearchResults.results.length > 0;
    const filtersActive = typeof activeMetadataFilters !== 'undefined' && activeMetadataFilters && Object.keys(activeMetadataFilters).length > 0;
    const ragCard = document.getElementById('rag-answer-card');
    const ragActive = ragCard && ragCard.style.display !== 'none';
    const detailView = document.getElementById('selected-text-view');
    const detailActive = detailView && detailView.style.display !== 'none';
    const hasData = (window.browserML && window.browserML.pipeline) ||
        (Array.isArray(window.currentDataset) && window.currentDataset.length > 0) ||
        (Array.isArray(window.canvasData) && window.canvasData.length > 0) ||
        (window.currentVisualizationData && Array.isArray(window.currentVisualizationData.points) && window.currentVisualizationData.points.length > 0);

    if (hasData && !lassoActive && !searchActive && !filtersActive && !ragActive && !detailActive) {
        btn.style.display = '';
        btn.disabled = false;
    } else {
        btn.style.display = 'none';
        btn.disabled = true;
    }
}

/**
 * Initialize export/import buttons
 */
function initializeExportImportHandlers() {
    // Export Button (full dataset only)
    const exportSelectionBtn = document.getElementById('export-selection-btn');
    if (exportSelectionBtn) {
        exportSelectionBtn.addEventListener('click', async () => {
            // Prefer pipeline's full dataset, fall back to visualization points
            const pipeline = window.browserML?.pipeline;
            if (pipeline && pipeline.currentDataset && typeof exportFullDataset === 'function') {
                try {
                    await exportFullDataset();
                } catch (error) {
                    console.error('Export failed:', error);
                }
                return;
            }

            // Fallback: export from visualization data
            const allDocs = getFilteredDocuments();
            if (!allDocs || allDocs.length === 0) {
                showToast('No documents to export', 'warning');
                return;
            }

            if (typeof exportSelection !== 'function') {
                console.error('❌ exportSelection function not found!');
                showToast('Export function not available. Please refresh the page.', 'error');
                return;
            }

            await exportSelection(allDocs, 'full', {});
        });
    }

    // Export Full Dataset Button
    const exportDatasetBtn = document.getElementById('export-dataset-btn');
    if (exportDatasetBtn) {
        exportDatasetBtn.addEventListener('click', async () => {
            if (!window.browserML || !window.browserML.pipeline) {
                showToast('No processed dataset available', 'warning');
                return;
            }

            if (typeof exportFullDataset !== 'function') {
                console.error('❌ exportFullDataset function not found!');
                showToast('Export function not available. Please refresh the page.', 'error');
                return;
            }

            try {
                await exportFullDataset();
            } catch (error) {
                console.error('Export failed:', error);
            }
        });
    }

    // Import Dataset Button
    const importDatasetBtn = document.getElementById('import-dataset-btn');
    const importDatasetFile = document.getElementById('import-dataset-file');

    if (importDatasetBtn && importDatasetFile) {
        importDatasetBtn.addEventListener('click', () => {
            importDatasetFile.click();
        });

        importDatasetFile.addEventListener('change', async (e) => {
            const file = e.target.files[0];
            if (!file) return;

            if (!window.browserML || !window.browserML.pipeline) {
                showToast('Browser ML not initialized', 'error');
                e.target.value = '';
                return;
            }

            if (typeof importDataset !== 'function') {
                console.error('❌ importDataset function not found!');
                showToast('Import function not available. Please refresh the page.', 'error');
                e.target.value = '';
                return;
            }

            try {
                const result = await importDataset(file);

                if (result.success) {
                    // Update visualization with loaded data
                    await updateVisualizationWithLoadedData(result.data);

                    // Rebuild metadata filters and RAG controls from loaded snapshot
                    if (window.loadMetadataFromProcessedData) {
                        try {
                            await window.loadMetadataFromProcessedData();
                        } catch (err) {
                            console.error('Metadata load failed after import:', err);
                        }
                    }

                    if (window.populateRAGMetadataFields) {
                        try {
                            await window.populateRAGMetadataFields();
                        } catch (err) {
                            console.error('RAG metadata population failed after import:', err);
                        }
                    }

                    // Switch to explore tab
                    activateTab('explore-tab');

                }
            } catch (error) {
                console.error('Import failed:', error);
                showToast(`Import failed: ${error.message}`, 'error');
            }

            // Reset file input
            e.target.value = '';
        });
    }

    // Sample Dataset Button
    const loadSampleBtn = document.getElementById('load-sample-btn');
    if (loadSampleBtn) {
        loadSampleBtn.addEventListener('click', async () => {
            const btnText = document.getElementById('load-sample-btn-text');
            const spinner = document.getElementById('load-sample-spinner');

            try {
                btnText.style.display = 'none';
                spinner.style.display = 'inline';
                loadSampleBtn.disabled = true;

                // Fetch with retry: a concurrent model (WebLLM WASM) download
                // can saturate the storage/network layer and make Chrome
                // spuriously fail this unrelated fetch with ERR_FAILED even on a
                // 200. cache:'no-store' avoids any cache-layer interference, and
                // a couple of retries ride out the transient failure.
                let response = null;
                let lastErr = null;
                for (let attempt = 1; attempt <= 3; attempt++) {
                    try {
                        response = await fetch('static/samples/sampledata.json', { cache: 'no-store' });
                        if (response.ok) break;
                        lastErr = new Error(`HTTP ${response.status}`);
                        response = null;
                    } catch (err) {
                        lastErr = err;
                        response = null;
                    }
                    if (attempt < 3) {
                        await new Promise(r => setTimeout(r, 400 * attempt));
                    }
                }
                if (!response) {
                    throw new Error(
                        'Could not load the sample dataset. If a model is still downloading, wait a moment and try again. ' +
                        (lastErr ? `(${lastErr.message})` : '')
                    );
                }

                // Read into memory, not response.blob(): Chromium may back a
                // large fetched blob with disk, which fails with "Failed to
                // fetch" once cached models have filled the storage quota.
                const bytes = await response.arrayBuffer();
                const file = new File([bytes], 'sampledata.json', { type: 'application/json' });

                if (typeof importDataset !== 'function') {
                    throw new Error('Import function not available. Please refresh the page.');
                }

                const result = await importDataset(file);

                if (result.success) {
                    removeOlderSampleCopies();
                    await updateVisualizationWithLoadedData(result.data);

                    if (window.loadMetadataFromProcessedData) {
                        try {
                            await window.loadMetadataFromProcessedData();
                        } catch (err) {
                            console.error('Metadata load failed after sample import:', err);
                        }
                    }

                    if (window.populateRAGMetadataFields) {
                        try {
                            await window.populateRAGMetadataFields();
                        } catch (err) {
                            console.error('RAG metadata population failed after sample import:', err);
                        }
                    }

                    activateTab('explore-tab');
                }
            } catch (error) {
                console.error('❌ Sample dataset load failed:', error);
                showToast(error.message, 'error');
            } finally {
                btnText.style.display = 'inline';
                spinner.style.display = 'none';
                loadSampleBtn.disabled = false;
            }
        });
    }

    // HyDE Viewer Button
    const hydeViewerBtn = document.getElementById('hyde-viewer-btn');
    if (hydeViewerBtn) {
        hydeViewerBtn.addEventListener('click', () => {
            const hydeModal = document.getElementById('hyde-modal');
            const hydeContent = document.getElementById('hyde-answer-content');

            if (window.lastHyDEAnswer) {
                hydeContent.textContent = window.lastHyDEAnswer;
                clearVisualizationTransientState();
                hydeModal.style.display = 'flex';
            } else {
                showToast('HyDE answer not available', 'warning');
            }
        });
    }

}

/**
 * Get currently filtered/displayed documents
 */
function getFilteredDocuments() {
    if (Array.isArray(window.currentDataset) && window.currentDataset.length > 0) {
        return window.currentDataset;
    }

    if (Array.isArray(window.canvasData) && window.canvasData.length > 0) {
        return window.canvasData;
    }

    if (window.currentVisualizationData && Array.isArray(window.currentVisualizationData.points) && window.currentVisualizationData.points.length > 0) {
        return window.currentVisualizationData.points;
    }

    return [];
}

/**
 * Update visualization with loaded dataset
 */
async function updateVisualizationWithLoadedData(vizData) {
    // Update metadata schema
    if (vizData.metadataSchema) {
        window.metadataSchema = vizData.metadataSchema;
    }

    // Clear any stale visualization data so loadVisualizationData() goes through
    // the fetch interception path which builds proper points via
    // getBrowserVisualizationData() (with cluster_color, cluster_name, etc.)
    currentVisualizationData = null;
    window.currentVisualizationData = null;

    // Populate filters
    if (typeof populateFilterPanel === 'function') {
        populateFilterPanel();
    }

    updateExportButtonVisibility();
}

// ---- Recent datasets ----
// Every processed or imported dataset is saved in IndexedDB. The upload screen
// lists them so people can switch datasets and come back after a reload.
const SAMPLE_DATASET_FILE = 'sampledata.json';
const MAX_RECENT_DATASETS = 8;

async function listSavedDatasets() {
    const storage = window.browserML?.pipeline?.storage;
    if (!storage?.listDatasets) return [];
    try {
        return await storage.listDatasets();
    } catch (error) {
        console.warn('Could not list saved datasets:', error);
        return [];
    }
}

async function renderRecentDatasets() {
    const card = document.getElementById('recent-datasets');
    const list = document.getElementById('recent-datasets-list');
    if (!card || !list) return;
    // The sample has its own card and reloads in seconds, so it isn't listed.
    const datasets = (await listSavedDatasets())
        .filter(dataset => dataset.fileName !== SAMPLE_DATASET_FILE)
        .slice(0, MAX_RECENT_DATASETS);
    const currentId = window.browserML?.pipeline?.currentDatasetId;
    list.replaceChildren(...datasets.map(dataset => buildRecentDatasetRow(dataset, dataset.id === currentId)));
    card.hidden = datasets.length === 0;
}

function buildRecentDatasetRow(dataset, isCurrent) {
    const row = document.createElement('li');
    row.className = 'recent-dataset-row';

    const info = document.createElement('div');
    info.className = 'recent-dataset-info';
    const name = document.createElement('span');
    name.className = 'recent-dataset-name';
    name.textContent = dataset.fileName || 'Untitled dataset';
    name.title = name.textContent;
    const meta = document.createElement('span');
    meta.className = 'recent-dataset-meta';
    const count = Number(dataset.numDocuments) || 0;
    const when = dataset.timestamp
        ? new Date(dataset.timestamp).toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
        : '';
    meta.textContent = [`${count.toLocaleString()} document${count === 1 ? '' : 's'}`, when, isCurrent ? 'open now' : '']
        .filter(Boolean).join(' · ');
    info.append(name, meta);

    const actions = document.createElement('div');
    actions.className = 'recent-dataset-actions';
    const open = document.createElement('button');
    open.type = 'button';
    open.className = 'btn btn-secondary';
    open.textContent = isCurrent ? 'Back to it' : 'Open';
    open.addEventListener('click', () => openSavedDataset(dataset.id, open));
    actions.append(open);

    if (!isCurrent) {
        const remove = document.createElement('button');
        remove.type = 'button';
        remove.className = 'btn btn-outline recent-dataset-delete';
        remove.setAttribute('aria-label', `Delete ${name.textContent}`);
        remove.title = 'Delete';
        remove.innerHTML = '<i class="fas fa-trash-can" aria-hidden="true"></i>';
        remove.addEventListener('click', () => confirmDeleteSavedDataset(dataset, actions));
        actions.append(remove);
    }

    row.append(info, actions);
    return row;
}

function confirmDeleteSavedDataset(dataset, actions) {
    // Inline confirmation: deleting is permanent, and a native confirm() would
    // block the page.
    const previous = [...actions.childNodes];
    const prompt = document.createElement('span');
    prompt.textContent = 'Delete for good?';
    const confirm = document.createElement('button');
    confirm.type = 'button';
    confirm.className = 'btn btn-danger';
    confirm.textContent = 'Delete';
    const cancel = document.createElement('button');
    cancel.type = 'button';
    cancel.className = 'btn btn-secondary';
    cancel.textContent = 'Cancel';
    cancel.addEventListener('click', () => actions.replaceChildren(...previous));
    confirm.addEventListener('click', async () => {
        confirm.disabled = true;
        try {
            await window.browserML.pipeline.storage.deleteDataset(dataset.id);
            showToast(`Deleted ${dataset.fileName || 'dataset'}`, 'success');
        } catch (error) {
            showToast(`Could not delete: ${error.message}`, 'error');
        }
        renderRecentDatasets();
    });
    actions.replaceChildren(prompt, confirm, cancel);
    confirm.focus();
}

async function openSavedDataset(datasetId, button) {
    const pipeline = window.browserML?.pipeline;
    if (!pipeline) return;
    if (datasetId === pipeline.currentDatasetId) {
        activateTab('explore-tab');
        return;
    }
    const label = button.textContent;
    button.disabled = true;
    button.textContent = 'Opening…';
    try {
        await pipeline.loadDataset(datasetId);
        await updateVisualizationWithLoadedData({ metadataSchema: pipeline.currentDataset?.metadataSchema });
        await window.loadMetadataFromProcessedData?.();
        await window.populateRAGMetadataFields?.();
        activateTab('explore-tab');
    } catch (error) {
        console.error('Could not open saved dataset:', error);
        showToast(`Could not open dataset: ${error.message}`, 'error');
        button.disabled = false;
        button.textContent = label;
    }
}

function startNewDataset() {
    window.VectoriaWorkspace?.handleEscape?.();
    window.resetUploadForm?.();
    activateTab('upload-tab');
    window.scrollTo({ top: 0 });
    renderRecentDatasets();
    if (window.browserML?.pipeline?.currentDatasetId) {
        showToast('Your current dataset is saved. Reopen it from Recent datasets.', 'info');
    }
}

// Each sample load saves a fresh copy; keep only the one just loaded.
async function removeOlderSampleCopies() {
    const currentId = window.browserML?.pipeline?.currentDatasetId;
    const storage = window.browserML?.pipeline?.storage;
    if (!storage?.deleteDataset) return;
    const stale = (await listSavedDatasets())
        .filter(dataset => dataset.fileName === SAMPLE_DATASET_FILE && dataset.id !== currentId);
    for (const dataset of stale) {
        try { await storage.deleteDataset(dataset.id); } catch (_) { /* best effort */ }
    }
}

function initRecentDatasets() {
    document.getElementById('new-dataset-btn')?.addEventListener('click', startNewDataset);
    Promise.resolve(window.browserMLReady).then(renderRecentDatasets).catch(() => {});
    document.addEventListener('vectoria:dataset-changed', () => { renderRecentDatasets(); });
}

function spawnLogoBurst(logo, intensity) {
    const burst = document.createElement('span');
    burst.className = 'logo-burst';

    const size = 14 + intensity * 18;
    const width = Math.max(logo.clientWidth, 40);
    const height = Math.max(logo.clientHeight, 24);
    const x = 10 + Math.random() * Math.max(width - size - 10, 10);
    const y = height * (0.3 + Math.random() * 0.4);
    const rotation = (Math.random() * 36 - 18);
    const endRotation = rotation * (1.2 + intensity * 0.6);

    burst.style.setProperty('--logo-burst-size', `${size.toFixed(1)}px`);
    burst.style.setProperty('--logo-burst-x', `${x.toFixed(1)}px`);
    burst.style.setProperty('--logo-burst-y', `${y.toFixed(1)}px`);
    burst.style.setProperty('--logo-burst-rotate', `${rotation.toFixed(1)}deg`);
    burst.style.setProperty('--logo-burst-rotate-end', `${endRotation.toFixed(1)}deg`);
    burst.style.setProperty('--logo-burst-opacity', `${(0.35 + intensity * 0.5).toFixed(2)}`);

    logo.appendChild(burst);
    burst.addEventListener('animationend', () => burst.remove());
}

function initLogoEasterEgg() {
    const logo = document.querySelector('header .logo');
    if (!logo) return;

    if (logo.dataset.logoEasterEggBound === 'true') return;
    logo.dataset.logoEasterEggBound = 'true';

    if (!logo.hasAttribute('role')) {
        logo.setAttribute('role', 'button');
    }
    if (!logo.hasAttribute('tabindex')) {
        logo.tabIndex = 0;
    }

    let streak = 0;
    let lastClick = 0;
    let resetTimer = null;

    logo.addEventListener('click', () => {
        const now = performance.now();
        if (now - lastClick < 550) {
            streak += 1;
        } else {
            streak = 1;
        }
        lastClick = now;

        const level = Math.min(streak, 12);
        const intensity = level / 12;
        const scale = 1 + intensity * 0.6;
        const x = (Math.random() - 0.5) * (6 + intensity * 16);
        const y = -10 - intensity * 20;
        const rotate = (Math.random() - 0.5) * (6 + intensity * 14);
        const shadowY = Math.round(4 + intensity * 10);
        const shadowBlur = Math.round(12 + intensity * 26);
        const shadowAlpha = (0.18 + intensity * 0.18).toFixed(2);

        logo.style.setProperty('--logo-pop-scale', scale.toFixed(3));
        logo.style.setProperty('--logo-pop-x', `${x.toFixed(1)}px`);
        logo.style.setProperty('--logo-pop-y', `${y.toFixed(1)}px`);
        logo.style.setProperty('--logo-pop-x-back', `${(-x * 0.45).toFixed(1)}px`);
        logo.style.setProperty('--logo-pop-y-back', `${(-y * 0.2).toFixed(1)}px`);
        logo.style.setProperty('--logo-pop-scale-back', `${(1 + scale) / 2}`);
        logo.style.setProperty('--logo-pop-rotate', `${rotate.toFixed(1)}deg`);
        logo.style.setProperty('--logo-pop-shadow', `0 ${shadowY}px ${shadowBlur}px rgba(0, 0, 0, ${shadowAlpha})`);

        logo.classList.remove('logo-pop');
        void logo.offsetWidth;
        logo.classList.add('logo-pop');

        if (level >= 4) {
            spawnLogoBurst(logo, intensity);
        }

        clearTimeout(resetTimer);
        resetTimer = setTimeout(() => {
            streak = 0;
        }, 700);
    });

    logo.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            logo.click();
        }
    });
}

function scheduleLogoEasterEgg() {
    const start = () => {
        try {
            initLogoEasterEgg();
        } catch (error) {
            console.warn('Logo easter egg failed to initialize:', error);
        }
    };

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', start, { once: true });
    } else {
        start();
    }
}

// Initialize when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    initializeExportImportHandlers();
    initRecentDatasets();
    updateModelSetupModalModelNames();
});
scheduleLogoEasterEgg();

// ============================================================================
// End of vectoria.js - Log completion
// ============================================================================
