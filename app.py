import json
import random
import os
import glob
from datetime import datetime, timedelta
import networkx as nx
from flask import Flask, render_template, jsonify, request
from jinja2 import Environment, FileSystemLoader, select_autoescape
from markdown import markdown
from pathlib import Path

# --- LLM Imports ---
try:
    import openai
except ImportError:
    openai = None

try:
    import torch
    from transformers import pipeline
except ImportError:
    torch = None
    pipeline = None


# --- Env loading (explicit path) ---
from dotenv import load_dotenv
load_dotenv(dotenv_path=Path(__file__).with_name('.env'))
import re

# --- Configuration & Initialization ---
try:
    with open('config.json', 'r') as config_file:
        config = json.load(config_file)
except FileNotFoundError:
    print("WARNING: config.json not found. Using default values.")
    config = {
        "QUIZ_MCQ_COUNT": 3, "QUIZ_FILL_IN_BLANK_COUNT": 2,
        "llm": {"provider": "placeholder", "api_key_env_var": "OPENAI_API_KEY", "local_model_name": "Qwen/Qwen2.5-0.5B", "local_model_directory": "/data2/kenantang/.cache"}
    }

llm_config = config.get("llm", {})
local_model_directory = llm_config.get("local_model_directory", "")
if local_model_directory:
    os.environ['HF_HOME'] = local_model_directory
    os.environ['HF_DATASETS_CACHE'] = local_model_directory
    os.environ['TORCH_HOME'] = local_model_directory
    os.environ['VLLM_CACHE_ROOT'] = local_model_directory

GRAPH_SNAPSHOT_DIR = 'graph_snapshots'
QUIZ_HISTORY_DIR = 'quiz_history'
app = Flask(__name__)
os.makedirs(GRAPH_SNAPSHOT_DIR, exist_ok=True)
os.makedirs(QUIZ_HISTORY_DIR, exist_ok=True)
G = nx.Graph()


# === Quiz Mastery + History Helpers ==========================================
MASTERY_PATH = os.path.join(QUIZ_HISTORY_DIR, "mastery.json")

def _read_json(path, default):
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return default

def _write_json_atomic(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)

def load_mastery():
    """
    Mastery schema (by term):
    {
      "term": {
        "correct": int,
        "incorrect": int,
        "streak": int,        # consecutive correct
        "last_seen": "iso",
        "next_due": "iso"     # spaced repetition due date
      }, ...
    }
    """
    return _read_json(MASTERY_PATH, {})

def save_mastery(m):
    os.makedirs(QUIZ_HISTORY_DIR, exist_ok=True)
    _write_json_atomic(MASTERY_PATH, m)

def _now():
    return datetime.now()

def _iso(dt):
    return dt.isoformat(timespec="seconds")

def _parse_iso(s):
    try:
        # allow naive
        return datetime.fromisoformat(s)
    except Exception:
        return _now()

def _schedule_next(streak):
    """
    Very light SM-2 style growth:
      streak=0 -> 1 day; 1 -> 2 days; 2 -> 4 days; 3 -> 7 days; 4+ -> 14 days
    """
    days = [1, 2, 4, 7, 14]
    offset = days[min(streak, len(days)-1)]
    return _now().replace(microsecond=0) + timedelta(days=offset)

def update_mastery_from_quiz(results):
    """
    Enhanced mastery tracking with difficulty weighting
    """
    mastery = load_mastery()
    ts = _now()
    
    for answer in results.get("answers", []):
        term = (answer.get("correct_answer") or "").strip()
        if not term or term not in G:
            continue
            
        rec = mastery.get(term, {
            "correct": 0, 
            "incorrect": 0, 
            "streak": 0, 
            "last_seen": None, 
            "next_due": None,
            "total_exposure": 0,
            "accuracy_history": []
        })
        
        rec["total_exposure"] += 1
        was_correct = answer.get("correct", False)
        
        if was_correct:
            rec["correct"] += 1
            rec["streak"] += 1
        else:
            rec["incorrect"] += 1
            rec["streak"] = 0
            
        # Calculate current accuracy
        total_attempts = rec["correct"] + rec["incorrect"]
        current_accuracy = rec["correct"] / total_attempts if total_attempts > 0 else 0
        rec["accuracy_history"] = (rec.get("accuracy_history", []) + [current_accuracy])[-10:]  # Keep last 10
        
        rec["last_seen"] = _iso(ts)
        
        # Adaptive scheduling based on performance
        if rec["streak"] == 0:
            # Immediate retry for incorrect answers
            rec["next_due"] = _iso(ts + timedelta(hours=2))
        elif rec["streak"] == 1:
            rec["next_due"] = _iso(ts + timedelta(days=1))
        elif rec["streak"] == 2:
            rec["next_due"] = _iso(ts + timedelta(days=3))
        elif rec["streak"] == 3:
            rec["next_due"] = _iso(ts + timedelta(days=7))
        else:
            rec["next_due"] = _iso(ts + timedelta(days=14))
            
        mastery[term] = rec

    save_mastery(mastery)
def _due_terms(limit=50):
    """Return terms that are due now (or overdue), sorted by lowest streak/accuracy first."""
    mastery = load_mastery()
    now = _now()
    candidates = []
    for term, rec in mastery.items():
        if term not in G:  # skip if node is gone
            continue
        due = rec.get("next_due")
        if (not due) or (_parse_iso(due) <= now):
            correct = rec.get("correct", 0)
            incorrect = rec.get("incorrect", 0)
            attempts = correct + incorrect
            acc = (correct / attempts) if attempts else 0.0
            candidates.append((term, rec.get("streak", 0), acc, attempts))
    # sort by (lowest streak, lowest acc, highest attempts) to resurface the right stuff
    candidates.sort(key=lambda t: (t[1], t[2], -t[3]))
    return [c[0] for c in candidates[:limit]]

def _recent_terms_from_history(k=200):
    """Load recent answers to de-duplicate across quizzes (more robust than only per-session)."""
    files = sorted(glob.glob(os.path.join(QUIZ_HISTORY_DIR, "quiz_*.json")), reverse=True)
    out = []
    for fp in files[:10]:  # last 10 sessions
        try:
            data = _read_json(fp, {})
            for a in data.get("answers", []):
                ans = (a.get("correct_answer") or "").strip()
                if ans:
                    out.append(ans)
        except Exception:
            pass
    # keep the tail in insertion order
    seen, ordered = set(), []
    for t in reversed(out):
        if t not in seen:
            seen.add(t)
            ordered.append(t)
    return list(reversed(ordered))[:k]

def _sample_terms(n, avoid=set()):
    """Sample graph terms excluding 'avoid' list."""
    nodes = [n for n in G.nodes() if n not in avoid]
    random.shuffle(nodes)
    return nodes[:n]

def _mcq_from_term(term, k=4):
    desc = (G.nodes[term].get("title", {}) or {}).get("description") if term in G else None
    if not desc:
        desc = f"Select the correct match for “{term}”."
    # Distractors: neighbors’ names or same-tag peers if available
    neighbors = list(G.neighbors(term)) if term in G else []
    pool = set(neighbors)
    if len(pool) < (k-1):
        # augment with other random nodes
        more = _sample_terms((k-1)-len(pool), avoid={term} | set(neighbors))
        pool.update(more)
    opts = list(pool)[:(k-1)] + [term]
    random.shuffle(opts)
    q = {
        "type": "mcq",
        "question": f"Which term best fits: “{desc}”?",
        "options": opts,
        "answer": term,
        "rationale": f"The correct answer is the graph node “{term}”, which this description or neighborhood refers to."
    }
    return q

def _fib_from_term(term):
    desc = (G.nodes[term].get("title", {}) or {}).get("description") if term in G else None
    prompt = desc or f"Type the exact term that matches the concept."
    return {
        "type": "fill_in_blank",
        "question": prompt,
        "answer": term,
        "rationale": f"Spelling the exact node “{term}” reinforces retrieval."
    }

def _relation_mcq(term):
    # if there are labeled edges, ask about the most common label
    labels = []
    for u, v, d in G.edges(term, data=True):
        lab = (d.get("label") or "").strip()
        if lab:
            labels.append(lab)
    if not labels:
        return None
    from collections import Counter
    correct = Counter(labels).most_common(1)[0][0]
    # distractors: other labels in the whole graph
    all_labels = { (d.get("label") or "").strip() for _, _, d in G.edges(data=True) if (d.get("label") or "").strip() }
    all_labels.discard(correct)
    dists = list(all_labels)
    random.shuffle(dists)
    dists = (dists[:3] or ["Related","Similar","Opposed"])[:3]
    opts = dists + [correct]
    random.shuffle(opts)
    return {
        "type": "mcq",
        "question": f"What relation label most commonly connects “{term}” to its neighbors?",
        "options": opts,
        "answer": correct,
        "rationale": "Relation labels come from your graph edges; the most frequent label around this node is the key."
    }
# === End Helpers ==============================================================

# --- Assistant templating / history ---
env = Environment(
    loader=FileSystemLoader('templates'),
    autoescape=select_autoescape()
)
CONVO_DIR = 'assistant_history'
os.makedirs(CONVO_DIR, exist_ok=True)



# --- Simple assistant cache (JSON file) ---
CACHE_DIR = os.path.join(os.getcwd(), "cache")
CACHE_PATH = os.path.join(CACHE_DIR, "assistant_cache.json")
os.makedirs(CACHE_DIR, exist_ok=True)

def _load_cache():
    if not os.path.exists(CACHE_PATH):
        return {"definitions": {}, "new_words": {}, "qa": {}}
    try:
        with open(CACHE_PATH, "r") as f:
            return json.load(f)
    except Exception:
        return {"definitions": {}, "new_words": {}, "qa": {}}

def _save_cache(cache):
    tmp = CACHE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)
    os.replace(tmp, CACHE_PATH)

def cache_get(kind: str, key: str):
    c = _load_cache()
    return c.get(kind, {}).get(key)

def cache_put(kind: str, key: str, value):
    c = _load_cache()
    c.setdefault(kind, {})[key] = {"value": value, "ts": datetime.now().isoformat()}
    _save_cache(c)


# --- LLM client (OpenAI v1 SDK) ---
from openai import OpenAI

def build_llm_client(config: dict):
    llm_cfg = config.get("llm", {})
    provider = llm_cfg.get("provider", "openai")
    if provider != "openai":
        return None

    key_var = llm_cfg.get("api_key_env_var", "OPENAI_API_KEY")
    api_key = os.getenv(key_var)
    if not api_key:
        print(f"[LLM] Missing API key env var: {key_var}")
        return None

    client = OpenAI(api_key=api_key)
    model = llm_cfg.get("openai_model", "gpt-5-nano")

    class LLMWrapper:
        def __init__(self, client, model):
            self.client = client
            self.model = model

        def query(self, prompt: str) -> str:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )
            return resp.choices[0].message.content

    return LLMWrapper(client, model)

# Make sure `config` is loaded before this (your app already loads it).
llm_client = build_llm_client(config)

# --- LLM Wrapper Classes ---
class LLMWrapper:
    def query(self, prompt):
        raise NotImplementedError

class PlaceholderWrapper(LLMWrapper):
    def query(self, prompt):
        print("--- Using Placeholder LLM ---")
        response_text = f"This is a placeholder response for the following prompt:\n\n---\n{prompt}\n---\n\nTo use a real LLM, update your config.json and install the required libraries (e.g., 'openai' or 'transformers')."
        return response_text

class OpenAIWrapper(LLMWrapper):
    def __init__(self, api_key, model="gpt-4o-mini"):
        if not openai:
            raise ImportError("OpenAI library not installed. Please run 'pip install openai'.")
        self.client = openai.OpenAI(api_key=api_key)
        self.model = model
        print(f"--- Initialized OpenAI LLM with model: {self.model} ---")

    def query(self, prompt):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content


class TransformersWrapper(LLMWrapper):
    def __init__(self, model_name="Qwen/Qwen2.5-0.5B"):
        if not torch or not pipeline:
            raise ImportError("PyTorch or Transformers not installed. Please run 'pip install torch transformers accelerate'.")

        print(f"--- Loading local model: {model_name}. This may take some time... ---")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:

            self.pipe = pipeline("text-generation", model=model_name, torch_dtype=torch.bfloat16, device=device)
        except:
            print("!!!!")
            exit()
        print(f"--- Local model loaded successfully on device: {device} ---")

    def query(self, prompt):
        try:
            outputs = self.pipe(prompt, max_new_tokens=512, do_sample=True, temperature=0.7, top_k=50, top_p=0.95)
            return outputs[0]['generated_text']
        except Exception as e:
            return f"Error querying local model: {e}"

llm_client = PlaceholderWrapper() # Default

# --- Simple assistant cache (JSON file) ---
CACHE_DIR = os.path.join(os.getcwd(), "cache")
CACHE_PATH = os.path.join(CACHE_DIR, "assistant_cache.json")
os.makedirs(CACHE_DIR, exist_ok=True)

def _load_cache():
    if not os.path.exists(CACHE_PATH):
        return {"definitions": {}, "new_words": {}, "qa": {}}
    try:
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"definitions": {}, "new_words": {}, "qa": {}}

def _save_cache(cache):
    tmp = CACHE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)
    os.replace(tmp, CACHE_PATH)

def cache_get(kind: str, key: str):
    c = _load_cache()
    return c.get(kind, {}).get(key)

def cache_put(kind: str, key: str, value):
    c = _load_cache()
    c.setdefault(kind, {})[key] = {"value": value, "ts": datetime.now().isoformat()}
    _save_cache(c)

# --- LLM error helpers (stronger detection + logging) ---
def _is_quota_error(err: Exception) -> bool:
    # v1 SDK raises openai.RateLimitError for quota/rate issues
    try:
        from openai import RateLimitError
        if isinstance(err, RateLimitError):
            return True
    except Exception:
        pass
    s = (getattr(err, "message", None) or str(err) or "").lower()
    # Common substrings across SDKs / backends
    return (
        "insufficient_quota" in s
        or "exceeded your current quota" in s
        or "you exceeded your current quota" in s
        or "429" in s
        or "rate limit" in s
    )

def _is_model_not_found(err: Exception) -> bool:
    s = (getattr(err, "message", None) or str(err) or "").lower()
    return ("model" in s) and ("not found" in s or "does not exist" in s or "unknown model" in s)

def _friendly_quota_msg():
    return ("(Heads up) The AI service ran out of credits/limit for this project. "
            "I’ll use the built-in graph/dictionary until credits or limits are updated.")

# --- Build lightweight graph context for generic questions ---
def build_graph_context(question: str, max_nodes: int = 8, max_neighbors: int = 3) -> str:
    q = (question or "").lower()
    if not q or " " not in q:
        # For single-word queries, context rarely helps beyond define
        return ""

    # simple keyword matching over node label + description
    terms = set([t for t in re.findall(r"\w+", q) if len(t) > 2])
    scored = []
    for node in G.nodes:
        nd = G.nodes[node]
        text = f"{node} {json.dumps(nd, ensure_ascii=False)}".lower()
        score = sum(text.count(t) for t in terms)
        if score > 0:
            scored.append((score, node))

    if not scored:
        return ""

    scored.sort(reverse=True, key=lambda x: x[0])
    chosen = [n for _, n in scored[:max_nodes]]

    lines = []
    for n in chosen:
        nd = G.nodes[n]
        title = str(n)
        desc = ""
        try:
            desc = (nd.get("title") or {}).get("description", "") or nd.get("description", "") or ""
        except Exception:
            pass
        lines.append(f"- {title}: {desc}")
        # show a few neighbors to hint relations
        try:
            rels = list(G.neighbors(n))[:max_neighbors]
            for r in rels:
                lines.append(f"  • related: {r}")
        except Exception:
            pass

    return "\n".join(lines[:200])  # keep short


def initialize_llm():
    global llm_client
    llm_config = config.get("llm", {})
    provider = llm_config.get("provider", "placeholder")

    if provider == "openai":
        api_key = os.getenv(llm_config.get("api_key_env_var"))
        if api_key:
            llm_client = OpenAIWrapper(api_key=api_key, model=llm_config.get("openai_model", "gpt-4o-mini"))
        else:
            print(f"Warning: OpenAI provider selected but environment variable '{llm_config.get('api_key_env_var')}' not set. Using placeholder.")
    elif provider == "local":
        try:
            llm_client = TransformersWrapper(model_name=llm_config.get("local_model_name"))
        except (ImportError, Exception) as e:
            print(f"Warning: Could not initialize local model. {e}. Using placeholder.")
    else:
        print("--- Using Placeholder LLM ---")

# --- Graph Management & Helpers ---

def load_latest_snapshot():
    global G
    snapshot_files = sorted(glob.glob(os.path.join(GRAPH_SNAPSHOT_DIR, 'graph_*.json')))
    if snapshot_files:
        latest_snapshot = snapshot_files[-1]
        try:
            with open(latest_snapshot, 'r') as f:
                G = nx.node_link_graph(json.load(f))
            print(f"Loaded latest snapshot: {os.path.basename(latest_snapshot)}")
        except Exception as e:
            print(f"Error loading snapshot {latest_snapshot}: {e}. Starting fresh.")
            create_default_graph()
    else:
        print("No snapshots found. Creating a new default graph.")
        create_default_graph()
        save_snapshot()

def create_default_graph():
    global G
    G = nx.Graph()
    G.add_node("Pan", title={'tags': ['Food'], 'description': 'The Spanish word for **bread**.'}, click_count=0)
    G.add_node("빵", title={'tags': ['Food'], 'description': 'The Korean word for **bread**.'}, click_count=0)
    G.add_node("パン", title={'tags': ['Food'], 'description': 'The Japanese word for **bread**.'}, click_count=0)
    G.add_edge("Pan", "빵", label="Cognates", details={'tags': ['Same Root'], 'description': 'Both have the same Latin root.'})
    G.add_edge("빵", "パン", label="Cognates", details={'tags': ['Same Root'], 'description': 'Both have the same Portuguese root.'})
    G.add_edge("パン", "Pan", label="Cognates", details={'tags': ['Same Root'], 'description': 'Both have the same Latin root.'})

def save_snapshot():
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    filename = f"graph_{timestamp}.json"
    filepath = os.path.join(GRAPH_SNAPSHOT_DIR, filename)
    with open(filepath, 'w') as f:
        json.dump(nx.node_link_data(G), f, indent=4)
    print(f"Snapshot saved: {filename}")
    return filename

def format_details_to_html(details_data):
    if not isinstance(details_data, dict): return str(details_data)
    tags = details_data.get('tags', [])
    description_md = details_data.get('description', '')
    tags_html = ''.join(f'<span class="tag">{tag}</span>' for tag in tags)
    description_html = markdown(description_md) if description_md else '<p><em>No description.</em></p>'
    return f'<div class="tooltip-tags">{tags_html}</div><div class="tooltip-description">{description_html}</div>'

def to_visjs_format(graph):
    nodes = [{'id': n, 'label': n, 'title': format_details_to_html(d.get('title'))} for n, d in graph.nodes(data=True)]
    edges = [{'from': u, 'to': v, 'label': d.get('label', ''), 'title': format_details_to_html(d.get('details', {}))} for u, v, d in graph.edges(data=True)]
    return {'nodes': nodes, 'edges': edges}

def _save_user_q(question: str):
    ts = datetime.utcnow().strftime('%Y%m%d')
    with open(os.path.join(CONVO_DIR, f'history_{ts}.jsonl'), 'a', encoding='utf-8') as f:
        f.write(json.dumps({'ts': datetime.utcnow().isoformat()+'Z', 'q': question}) + '\n')

def _neighbors_with_labels(node_id: str):
    out = []
    for nb in G.neighbors(node_id):
        data = G.get_edge_data(node_id, nb) or {}
        out.append({'id': nb, 'label': data.get('label', '')})
    return out

def _first_best_match(q: str):
    ql = q.lower()
    # exact, then startswith, then substring
    for n in G.nodes():
        if n.lower() == ql:
            return n
    for n in G.nodes():
        if n.lower().startswith(ql):
            return n
    for n in G.nodes():
        if ql in n.lower():
            return n
    return None

def _tags_universe():
    tags = set()
    for _, data in G.nodes(data=True):
        tags.update((data.get('title') or {}).get('tags', []))
    return sorted(tags)



# === BEGIN: robust dictionary loader ===
BASE = Path(__file__).parent
DICT_PATH = BASE / 'data' / 'dictionary.json'

def load_dictionary():
    try:
        DICT_PATH.parent.mkdir(parents=True, exist_ok=True)
        if not DICT_PATH.exists():
            print(f"[dictionary] {DICT_PATH} not found — using empty dict.")
            return {}
        text = DICT_PATH.read_text(encoding='utf-8')
        if not text.strip():
            print(f"[dictionary] {DICT_PATH} is empty — using empty dict.")
            return {}
        try:
            data = json.loads(text)
            if not isinstance(data, dict):
                print(f"[dictionary] {DICT_PATH} is not a JSON object — using empty dict.")
                return {}
            return data
        except json.JSONDecodeError as e:
            print(f"[dictionary] Invalid JSON in {DICT_PATH}: {e} — using empty dict.")
            return {}
    except Exception as e:
        print(f"[dictionary] Could not read {DICT_PATH}: {e} — using empty dict.")
        return {}

DICTIONARY = load_dictionary()

def dict_define(term: str):
    """Case-insensitive lookup."""
    t = (term or '').strip()
    if not t:
        return None
    # direct match first
    hit = DICTIONARY.get(t)
    if hit is not None:
        return hit
    # case-insensitive fallback
    tl = t.lower()
    for k, v in DICTIONARY.items():
        if str(k).lower() == tl:
            return v
    return None
# === END: robust dictionary loader ===


def node_exists(node_id: str) -> bool:
    return node_id in G

def node_title(node_id: str) -> dict:
    if not node_exists(node_id): return {}
    raw = G.nodes[node_id].get('title', {})
    return raw if isinstance(raw, dict) else {'tags': [], 'description': str(raw)}

def tags_of_node(node_id: str):
    return node_title(node_id).get('tags', [])

def neighbors_of(node_id: str):
    if not node_exists(node_id): return []
    return sorted(list(G.neighbors(node_id)))

def degree_map():
    return { n: G.degree(n) for n in G.nodes() }

def top_hubs(k=10):
    dm = degree_map()
    return sorted(dm.items(), key=lambda x: x[1], reverse=True)[:k]

def nodes_by_tag(tag: str):
    tag = (tag or '').strip()
    return sorted([n for n in G.nodes() if tag in tags_of_node(n)])

def links_inside_tag(tag: str):
    tagset = set(nodes_by_tag(tag))
    out = []
    for u, v in G.edges():
        if u in tagset and v in tagset:
            out.append((u, v))
    return out

def find_path(a: str, b: str):
    if not (node_exists(a) and node_exists(b)): return None
    try:
        return nx.shortest_path(G, a, b)
    except nx.NetworkXNoPath:
        return None

def compare_terms(a: str, b: str):
    na = set(neighbors_of(a))
    nb = set(neighbors_of(b))
    return {
        "shared": sorted(na & nb),
        "unique_to_a": sorted(na - nb),
        "unique_to_b": sorted(nb - na),
        "def_a": dict_define(a) or node_title(a).get('description'),
        "def_b": dict_define(b) or node_title(b).get('description'),
    }

def learning_path_from(start: str, steps=5):
    if not node_exists(start): return []
    deg = degree_map()
    path = [start]
    seen = {start}
    cur = start
    for _ in range(steps):
        candidates = [n for n in neighbors_of(cur) if n not in seen]
        if not candidates: break
        candidates.sort(key=lambda x: deg.get(x, 0), reverse=True)
        nxt = candidates[0]
        path.append(nxt); seen.add(nxt); cur = nxt
    return path

def fallback_description(term: str):
    if not node_exists(term): return None
    return node_title(term).get('description')

def cloze_for_term(term: str, count=3):
    base = dict_define(term) or fallback_description(term)
    if not base: return []
    sentences = [s.strip() for s in str(base).split('.') if s.strip()]
    out = []
    for s in sentences[:count]:
        masked = s.replace(term, '_____')
        out.append({"question": masked, "answer": term})
    return out

def mcq_for_term(term: str, count=3):
    correct = dict_define(term) or fallback_description(term)
    if not correct: return []
    nbs = neighbors_of(term)[:6]
    distractors = []
    for nb in nbs:
        d = dict_define(nb) or fallback_description(nb)
        if d and d != correct:
            distractors.append(d)
    while len(distractors) < 6:
        distractors.append("Unrelated statement.")
    out = []
    import random
    for i in range(count):
        opts = [correct] + distractors[i:i+3]
        random.shuffle(opts)
        out.append({"question": f"What best defines '{term}'?", "options": opts, "answer": correct})
    return out
# === END: helpers ===

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/graph/full')
def get_full_graph():
    return jsonify({'raw_data': nx.node_link_data(G), 'vis_data': to_visjs_format(G)})

@app.route('/api/graph/snapshots/list')
def list_snapshots():
    snapshot_files = sorted(glob.glob(os.path.join(GRAPH_SNAPSHOT_DIR, 'graph_*.json')), reverse=True)
    return jsonify([os.path.basename(f) for f in snapshot_files])

@app.route('/api/graph/save_snapshot', methods=['POST'])
def save_snapshot_endpoint():
    filename = save_snapshot()
    return jsonify({'status': 'success', 'filename': filename})

@app.route('/api/graph/load_snapshot', methods=['POST'])
def load_snapshot_endpoint():
    global G
    filename = request.json.get('filename')
    if not filename or '..' in filename or os.path.sep in filename:
        return jsonify({'error': 'Invalid filename'}), 400
    filepath = os.path.join(GRAPH_SNAPSHOT_DIR, filename)
    try:
        with open(filepath, 'r') as f:
            G = nx.node_link_graph(json.load(f))
        print(f"Loaded snapshot: {filename}")
        return jsonify({'status': 'success', 'filename': filename})
    except Exception as e:
        return jsonify({'error': f'Could not load snapshot: {e}'}), 500

@app.route('/api/graph/nodes/list')
def get_node_list(): return jsonify(list(G.nodes()))

@app.route('/api/graph/tags/nodes')
def get_all_node_tags():
    all_tags = set()
    for _, data in G.nodes(data=True): all_tags.update(data.get('title', {}).get('tags', []))
    return jsonify(sorted(list(all_tags)))

@app.route('/api/graph/tags/edges')
def get_all_edge_tags():
    all_tags = set()
    for _, _, data in G.edges(data=True): all_tags.update(data.get('details', {}).get('tags', []))
    return jsonify(sorted(list(all_tags)))

@app.route('/api/graph/node/<node_id>')
def get_node_details(node_id):
    if node_id not in G: return jsonify({'error': 'Node not found'}), 404
    subgraph = G.subgraph(list(G.neighbors(node_id)) + [node_id])
    vis_data = to_visjs_format(subgraph)
    raw_title = G.nodes[node_id].get('title', {})
    if not isinstance(raw_title, dict): raw_title = {'tags': [], 'description': str(raw_title)}
    return jsonify({'vis_data': vis_data, 'focus_node_details': raw_title})

@app.route('/api/graph/node/<node_id>/increment_click', methods=['POST'])
def increment_node_click(node_id):
    if node_id not in G: return jsonify({'error': 'Node not found'}), 404
    G.nodes[node_id]['click_count'] = G.nodes[node_id].get('click_count', 0) + 1
    return jsonify({'status': 'success'})

@app.route('/api/graph/edge')
def get_edge_details():
    node1, node2 = request.args.get('node1'), request.args.get('node2')
    if not G.has_edge(node1, node2): return jsonify({'error': 'Edge not found'}), 404
    edge_data = G.edges[node1, node2]
    details = edge_data.get('details', {})
    if not isinstance(details, dict): details = {'tags': [], 'description': str(details)}
    return jsonify({'label': edge_data.get('label', ''), 'details': details})

# --- LLM-Powered Endpoints ---
@app.route('/api/llm/query', methods=['POST'])
def handle_llm_query():
    query_text = request.json.get('query')
    response = llm_client.query(query_text)
    return jsonify({'response': response})

@app.route('/api/llm/suggest_nodes', methods=['POST'])
def suggest_llm_nodes():
    node_id = request.json.get('node_id')
    if not node_id or node_id not in G:
        return jsonify({'error': 'Valid node ID is required'}), 400

    # 0) cached?
    cached = cache_get("new_words", node_id)
    if cached and isinstance(cached.get("value"), list) and cached["value"]:
        return jsonify(cached["value"])

    # 1) build prompt from graph
    node_details = G.nodes[node_id]
    description = ""
    try:
        description = node_details.get("title", {}).get("description", "") or node_details.get("description", "")
    except Exception:
        pass

    prompt = (
        f'Given a word "{node_id}" and its description "{description}", '
        "suggest 10 new, related words or short phrases (same language) that extend a learner's vocabulary. "
        "Ensure variety of parts of speech. "
        'Your answer MUST be a single JSON array of strings, no commentary.'
    )

    # 2) call LLM (or fallback to neighbors)
    if not llm_client:
        neighbors = list(G.neighbors(node_id))[:10]
        cache_put("new_words", node_id, neighbors)
        return jsonify(neighbors)

    try:
        response_text = llm_client.query(prompt)
    except Exception as e:
        if _is_quota_error(e):
            neighbors = list(G.neighbors(node_id))[:10]
            cache_put("new_words", node_id, neighbors)
            return jsonify(neighbors)
        return jsonify({'error': 'LLM unavailable right now'}), 503

    # 3) educator guardrail pass
    guardrail_prompt = f"""You are an expert language educator reviewing a list of words to ensure they are appropriate for learners aged 6 to 18.
Remove any clearly inappropriate words (sexual/profane/hate speech/graphic/drug-abuse/adult-only slang).
Return only the filtered list as a single JSON array of strings, with no explanation.

Here is the list of words:
{response_text}
"""
    try:
        filtered_text = llm_client.query(guardrail_prompt)
    except Exception as e:
        if _is_quota_error(e):
            # Attempt to parse original; else neighbors
            start = response_text.find('['); end = response_text.rfind(']') + 1
            if start != -1 and end > 0:
                try:
                    suggestions = json.loads(response_text[start:end])
                    cache_put("new_words", node_id, suggestions)
                    return jsonify(suggestions)
                except Exception:
                    pass
            neighbors = list(G.neighbors(node_id))[:10]
            cache_put("new_words", node_id, neighbors)
            return jsonify(neighbors)
        return jsonify({'error': 'LLM unavailable right now'}), 503

    # 4) parse JSON array safely
    start = filtered_text.find('[')
    end = filtered_text.rfind(']') + 1
    if start == -1 or end <= 0:
        return jsonify({'error': 'LLM did not return a JSON array'}), 500

    suggestions = json.loads(filtered_text[start:end])
    cache_put("new_words", node_id, suggestions)
    return jsonify(suggestions)

# --- Graph-only Assistant (Jinja2) ---
@app.route('/api/assistant/ask', methods=['POST'])
def assistant_ask():
    """
    Answer strictly from graph context via Jinja2; also saves user question.
    Body: { "question": "..." }
    """
    payload = request.get_json(silent=True) or {}
    question = (payload.get('question') or '').strip()
    if not question:
        return jsonify({'error': 'Question required'}), 400

    _save_user_q(question)

    focus = _first_best_match(question) or (max(G.nodes(), key=lambda n: G.degree(n)) if len(G.nodes()) else None)
    if not focus:
        return jsonify({'answer': "I don't see any nodes yet — please add words to the graph."})

    title = G.nodes[focus].get('title', {}) or {}
    description = title.get('description', '')
    neighbors = _neighbors_with_labels(focus)

    tmpl = env.get_template('assistant/answer_basic.j2')
    answer = tmpl.render(focus=focus, description=description, neighbors=neighbors)
    return jsonify({'answer': answer, 'focus': focus})

@app.route('/api/assistant/ask_structured', methods=['POST'])
def assistant_ask_structured():
    """
    Body examples:
      {"type":"define","term":"Pan"}
      {"type":"neighbors","focus":"Pan"}
      {"type":"hubs"}
      {"type":"group_by_tag"}
      {"type":"path","from":"Pan","to":"빵"}
      {"type":"tag_nodes","tag":"Food"}
      {"type":"tag_links","tag":"Same Root"}
      {"type":"compare","a":"Pan","b":"パン"}
      {"type":"learning_path","start":"Pan"}
      {"type":"quiz","focus":"Pan"}
      {"type":"cloze","focus":"Pan"}
    """
    data = request.get_json(silent=True) or {}
    qtype = (data.get('type') or '').strip()
    answer = None

    if qtype == 'define':
        term = (data.get('term') or '').strip()
        if not term:
            answer = "Please provide a term to define."
        else:
            # 1) cache
            cached = cache_get("definitions", term.lower())
            answer = cached["value"] if cached else None

            # 2) graph/dictionary
            if not answer:
                try:
                    answer = dict_define(term) or fallback_description(term)
                except Exception:
                    answer = None

            # 3) LLM fallback
            if not answer and llm_client:
                prompt = f"""Define the word "{term}" in one or two plain sentences for a language learner. If relevant, include ONE short example sentence using the word. Keep it concise."""
                try:
                    llm_text = llm_client.query(prompt)
                    answer = (llm_text or "").strip()
                    if answer:
                        cache_put("definitions", term.lower(), answer)
                except Exception as e:
                    print("[LLM define error]", repr(e))  # <- server log
                    if _is_quota_error(e):
                        answer = _friendly_quota_msg()
                    elif _is_model_not_found(e):
                        answer = ("The configured model isn’t enabled/available for this project. "
                                "Change llm.openai_model in config.json (e.g., to 'gpt-4o-mini' or 'gpt-4.1-nano') and restart.")
                    else:
                        answer = "Sorry, I couldn’t get an AI definition right now."

            if not answer:
                answer = f"No definition found for '{term}'."
    
    elif qtype in ("ask", "freeform", "general", "qa"):
        question = (data.get("question") or data.get("text") or "").strip()
        if not question:
            answer = "Please type a question."
        else:
            # 1) cache first
            cached = cache_get("qa", question.lower())
            answer = cached["value"] if cached else None

            # 2) build small graph context
            context = build_graph_context(question)

            # 3) LLM call with context (and cache)
            if not answer and llm_client:
                prompt = f"""You are a helpful tutor. If CONTEXT is relevant, use it; if not, answer generally.
    Prefer concise, clear explanations. Use short lists or steps only when helpful.

    CONTEXT:
    {context}

    QUESTION:
    {question}
    """
                try:
                    llm_text = llm_client.query(prompt)
                    answer = (llm_text or "").strip()
                    if answer:
                        cache_put("qa", question.lower(), answer)
                except Exception as e:
                    print("[LLM general QA error]", repr(e))
                    if _is_quota_error(e):
                        answer = _friendly_quota_msg()
                    elif _is_model_not_found(e):
                        answer = ("The configured model isn’t enabled/available for this project. "
                                "Change llm.openai_model in config.json (e.g., 'gpt-4o-mini' or 'gpt-4.1-nano') and restart.")
                    else:
                        # Fallback: no LLM; try to reply with graph context only
                        answer = ("I couldn’t reach the AI model just now. "
                                "Here’s what I found related in your graph:\n\n" + (context or "—"))

            if not answer:
                # No LLM + no context
                answer = "Sorry, I don’t have enough info to answer that yet."



    elif qtype == 'neighbors':
        focus = data.get('focus')
        answer = {"focus": focus, "neighbors": neighbors_of(focus)}

    elif qtype == 'hubs':
        answer = top_hubs(12)

    elif qtype == 'group_by_tag':
        groups = {}
        for n in G.nodes():
            for t in tags_of_node(n):
                groups.setdefault(t, []).append(n)
        answer = {k: sorted(v) for k, v in groups.items()}

    elif qtype == 'path':
        a, b = data.get('from'), data.get('to')
        answer = {"from": a, "to": b, "path": find_path(a, b)}

    elif qtype == 'tag_nodes':
        t = data.get('tag')
        answer = {"tag": t, "nodes": nodes_by_tag(t)}

    elif qtype == 'tag_links':
        t = data.get('tag')
        answer = {"tag": t, "links": links_inside_tag(t)}

    elif qtype == 'compare':
        a, b = data.get('a'), data.get('b')
        answer = compare_terms(a, b)

    elif qtype == 'learning_path':
        start = data.get('start')
        answer = {"start": start, "path": learning_path_from(start)}

    elif qtype == 'quiz':
        focus = data.get('focus')
        answer = {"mcq": mcq_for_term(focus, 3), "cloze": cloze_for_term(focus, 2)}

    elif qtype == 'cloze':
        focus = data.get('focus')
        answer = {"cloze": cloze_for_term(focus, 3)}

    else:
        # freeform fallback: "define X", "path from A to B"
        text = (data.get('prompt') or '').strip()
        if text.lower().startswith('define '):
            term = text.split(' ', 1)[1].strip()
            qtype = 'define'
            data['term'] = term
            answer = dict_define(term) or fallback_description(term) or f"No definition found for '{term}'."
        else:
            qtype = 'fallback'
            answer = {"message": "Not sure how to answer that yet."}

    html = env.get_template('assistant/answer_basic.j2').render(kind=qtype, result=answer, question=data)
    return html, 200, {'Content-Type': 'text/html'}

@app.route('/api/assistant/suggest_prompts', methods=['GET'])
def assistant_suggest_prompts():
    """
    Suggest query prompts rendered from templates, not by an LLM.
    Optional query params: node_id=...
    """
    node_id = request.args.get('node_id')
    if node_id and node_id not in G:
        return jsonify({'error': 'Node not found'}), 404

    if not node_id and len(G.nodes()):
        node_id = max(G.nodes(), key=lambda n: G.degree(n))

    neighbors = []
    tags = _tags_universe()
    if node_id:
        neighbors = [nb for nb in G.neighbors(node_id)]

    tmpl = env.get_template('assistant/prompt_ideas_ai.j2')
    suggestions = json.loads(tmpl.render(node=node_id, neighbors=neighbors, tags=tags))
    return jsonify({'suggestions': suggestions})

@app.route('/api/assistant/suggest_graph_prompts')
def suggest_graph_prompts():
    node_id = request.args.get('node_id')
    if not node_id and len(G.nodes()):
        node_id = max(G.nodes(), key=lambda n: G.degree(n))

    neighbors = []
    tags = _tags_universe()
    if node_id:
        neighbors = [nb for nb in G.neighbors(node_id)]

    tmpl = env.get_template('assistant/prompt_ideas_graph.j2')
    suggestions = json.loads(tmpl.render(node=node_id, neighbors=neighbors, tags=tags))
    return jsonify({'suggestions': suggestions})


def generate_quiz():
    """
    Enhanced quiz generation with better learning pedagogy:
    - Bloom's Taxonomy levels (remember, understand, apply)
    - Spaced repetition of difficult terms
    - Varied question types that test different skills
    - Contextual learning from graph relationships
    """
    TARGET = 8  # total questions
    random.seed()

    # Load mastery data to focus on struggling terms
    mastery = load_mastery()
    
    # Calculate difficulty scores for all terms
    term_difficulty = {}
    for term in G.nodes():
        m = mastery.get(term, {"correct": 0, "incorrect": 0, "streak": 0})
        total = m.get("correct", 0) + m.get("incorrect", 0)
        if total > 0:
            accuracy = m.get("correct", 0) / total
            # Lower accuracy = higher difficulty
            difficulty = 1 - accuracy
        else:
            difficulty = 0.5  # Neutral for unseen terms
        term_difficulty[term] = difficulty

    # Sort terms by difficulty (most difficult first)
    difficult_terms = sorted(term_difficulty.items(), key=lambda x: x[1], reverse=True)
    
    # Select terms: 50% difficult, 30% medium, 20% easy
    n_difficult = min(4, len([t for t in difficult_terms if t[1] > 0.7]))
    n_medium = min(2, len([t for t in difficult_terms if 0.3 <= t[1] <= 0.7]))
    n_easy = min(2, len([t for t in difficult_terms if t[1] < 0.3]))
    
    selected_terms = (
        [t[0] for t in difficult_terms[:n_difficult]] +
        [t[0] for t in difficult_terms[n_difficult:n_difficult + n_medium]] +
        [t[0] for t in difficult_terms[-n_easy:] if n_easy > 0]
    )
    
    # Ensure we have enough terms
    if len(selected_terms) < TARGET:
        all_terms = list(G.nodes())
        remaining = TARGET - len(selected_terms)
        additional = [t for t in all_terms if t not in selected_terms][:remaining]
        selected_terms.extend(additional)

    questions = []
    
    for term in selected_terms[:TARGET]:
        # Determine question type based on term properties and learning goals
        neighbors = list(G.neighbors(term))
        tags = node_title(term).get('tags', [])
        description = node_title(term).get('description', '')
        
        # Choose question type strategically
        if len(neighbors) >= 2 and random.random() < 0.4:
            # Relationship-based question (application)
            q = _create_relationship_question(term, neighbors)
        elif description and len(description) > 20 and random.random() < 0.3:
            # Contextual fill-in-blank (comprehension)
            q = _create_contextual_fib(term, description)
        elif len(tags) >= 1 and random.random() < 0.3:
            # Categorical question (analysis)
            q = _create_categorical_question(term, tags)
        else:
            # Standard definition question (remembering)
            q_type = random.choice(["mcq", "fib", "mcq"])  # Weight toward MCQ
            if q_type == "mcq":
                q = _create_enhanced_mcq(term, neighbors, tags)
            else:
                q = _create_enhanced_fib(term, description)
        
        if q and q.get("question") and q.get("answer"):
            questions.append(q)

    # Balance question types
    questions = _balance_question_types(questions)
    
    # Add explanations/rationales
    for q in questions:
        if "rationale" not in q:
            q["rationale"] = _generate_rationale(q)
    
    random.shuffle(questions)
    return jsonify(questions[:TARGET])

def _create_enhanced_mcq(term, neighbors, tags, k=4):
    """Create pedagogically better MCQs with plausible distractors"""
    description = node_title(term).get('description', '') or dict_define(term) or f"Related to {term}"
    
    # Build better distractors using graph relationships
    distractors = []
    
    # 1. Same-tag distractors
    same_tag_nodes = [n for n in G.nodes() if n != term and 
                     any(tag in tags for tag in node_title(n).get('tags', []))]
    distractors.extend(random.sample(same_tag_nodes, min(2, len(same_tag_nodes))))
    
    # 2. Neighbor-of-neighbors (semantically related but not direct)
    second_degree = set()
    for nb in neighbors:
        second_degree.update(list(G.neighbors(nb)))
    second_degree.discard(term)
    distractors.extend(random.sample(list(second_degree), min(1, len(second_degree))))
    
    # 3. Fill remaining with random nodes, avoiding obvious mismatches
    all_nodes = [n for n in G.nodes() if n != term and n not in distractors]
    if len(distractors) < k-1:
        needed = (k-1) - len(distractors)
        distractors.extend(random.sample(all_nodes, min(needed, len(all_nodes))))
    
    distractors = list(set(distractors))[:k-1]
    options = distractors + [term]
    random.shuffle(options)
    
    question_templates = [
        f"Which term is described as: \"{description}\"?",
        f"Select the word that matches this definition: \"{description}\"",
        f"Based on your vocabulary graph, which word fits this description: \"{description}\"?",
        f"Identify the term from its meaning: \"{description}\""
    ]
    
    return {
        "type": "mcq",
        "question": random.choice(question_templates),
        "options": options,
        "answer": term,
        "difficulty": "medium"
    }

def _create_enhanced_fib(term, description):
    """Create fill-in-blank questions with context clues"""
    if not description:
        description = f"A word related to {', '.join(list(G.neighbors(term))[:2])}"
    
    # Create cloze sentences from description
    sentences = [s.strip() for s in description.split('.') if s.strip()]
    if not sentences:
        return None
    
    base_sentence = random.choice(sentences)
    
    # Simple cloze: replace the term with blank
    if term in base_sentence:
        question_text = base_sentence.replace(term, "__________")
    else:
        # Create inference-based question
        question_text = f"__________: {base_sentence}"
    
    question_templates = [
        f"Complete the following: {question_text}",
        f"Fill in the blank: {question_text}",
        f"What word completes this statement? {question_text}"
    ]
    
    return {
        "type": "fill_in_blank", 
        "question": random.choice(question_templates),
        "answer": term,
        "difficulty": "easy"
    }

def _create_relationship_question(term, neighbors):
    """Create questions about graph relationships"""
    if len(neighbors) < 2:
        return None
    
    # Select a relationship to focus on
    neighbor = random.choice(neighbors)
    edge_data = G.edges[term, neighbor]
    relationship = edge_data.get('label', 'related to')
    
    question_types = [
        {
            "question": f"What is the relationship between '{term}' and '{neighbor}'?",
            "options": ["Synonyms", "Antonyms", "Related", "Cognates", "Translations"],
            "answer": relationship.capitalize(),
            "type": "mcq"
        },
        {
            "question": f"Which word is most closely related to '{term}'?",
            "options": random.sample([n for n in G.nodes() if n != term], 3) + [neighbor],
            "answer": neighbor,
            "type": "mcq"
        }
    ]
    
    q = random.choice(question_types)
    q["difficulty"] = "hard"
    return q

def _create_contextual_fib(term, description):
    """Create fill-in-blank from contextual sentences"""
    # Use LLM or pattern-based sentence creation
    neighbors = list(G.neighbors(term))[:3]
    context_words = ', '.join(neighbors) if neighbors else "related terms"
    
    sentences = [
        f"The word __________ appears in the context of {context_words}.",
        f"__________ is connected to words like {context_words} in the vocabulary network.",
        f"In the semantic network, __________ relates to {context_words}."
    ]
    
    return {
        "type": "fill_in_blank",
        "question": f"Complete this contextual sentence: {random.choice(sentences)}",
        "answer": term,
        "difficulty": "medium"
    }

def _create_categorical_question(term, tags):
    """Create questions about word categories/tags"""
    primary_tag = tags[0] if tags else "general"
    
    same_tag_nodes = [n for n in G.nodes() if n != term and 
                     primary_tag in node_title(n).get('tags', [])]
    
    if len(same_tag_nodes) >= 2:
        options = random.sample(same_tag_nodes, 2) + [term]
        random.shuffle(options)
        
        return {
            "type": "mcq",
            "question": f"Which word belongs to the '{primary_tag}' category?",
            "options": options,
            "answer": term,
            "difficulty": "easy"
        }
    
    return None

def _balance_question_types(questions):
    """Ensure good mix of question types and difficulties"""
    if not questions:
        return questions
    
    # Count current distribution
    type_count = {"mcq": 0, "fill_in_blank": 0}
    difficulty_count = {"easy": 0, "medium": 0, "hard": 0}
    
    for q in questions:
        type_count[q["type"]] = type_count.get(q["type"], 0) + 1
        difficulty_count[q.get("difficulty", "medium")] = difficulty_count.get(q.get("difficulty", "medium"), 0) + 1
    
    # Ideal distribution (adjustable)
    target_types = {"mcq": 0.6, "fill_in_blank": 0.4}  # 60% MCQ, 40% FIB
    target_difficulty = {"easy": 0.3, "medium": 0.5, "hard": 0.2}
    
    # This is a simple implementation - in production you'd want more sophisticated balancing
    return questions

def _generate_rationale(question):
    """Generate learning rationales for questions"""
    term = question["answer"]
    neighbors = list(G.neighbors(term))
    tags = node_title(term).get('tags', [])
    
    if question["type"] == "mcq":
        return f"This tests your knowledge of '{term}'. Remember it's connected to words like {', '.join(neighbors[:3])} and belongs to categories: {', '.join(tags)}."
    else:  # fill_in_blank
        return f"Fill-in-blank questions help reinforce the spelling and meaning of '{term}'. Practice recalling it from memory strengthens long-term retention."

# ==== QUIZ HELPERS (diversity, context, repeats, distractors) ====

RECENT_WORDS_FILE = os.path.join(QUIZ_HISTORY_DIR, "recent_words.json")
RECENT_WORDS_LIMIT = 40  # keep track of last 40 answers used

def _safe_lower(s):
    return (s or "").strip().lower()

def _answer_in_question(qobj):
    q = _safe_lower(qobj.get("question"))
    a = _safe_lower(qobj.get("answer"))
    return bool(a) and a in q

def _load_recent_words():
    try:
        if os.path.exists(RECENT_WORDS_FILE):
            with open(RECENT_WORDS_FILE, "r") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return data[-RECENT_WORDS_LIMIT:]
    except Exception:
        pass
    return []

def _save_recent_words(words):
    try:
        existing = _load_recent_words()
        merged = (existing + [w for w in words if w not in existing])[-RECENT_WORDS_LIMIT:]
        with open(RECENT_WORDS_FILE, "w") as f:
            json.dump(merged, f, indent=2, ensure_ascii=False)
    except Exception:
        pass

def _node_tags(n):
    return set((G.nodes[n].get("tags") or "").split(",")) if n in G else set()

def _node_desc(n):
    return G.nodes[n].get("description") or ""

def _neighbors(n):
    try:
        return list(G.neighbors(n))
    except Exception:
        return []

def _edges_with_labels():
    return [(u, v, d) for u, v, d in G.edges(data=True) if (d.get("label") or "").strip()]

def _same_tag_distractors(correct_node, k=3):
    """
    Pick distractor node titles that share at least one tag with the correct node,
    otherwise back off to global randoms. Excludes neighbors and the subject itself.
    """
    all_nodes = list(G.nodes())
    if not all_nodes:
        return []
    subject_tags = _node_tags(correct_node)
    neigh = set(_neighbors(correct_node))
    pool = [x for x in all_nodes if x != correct_node and x not in neigh]
    if subject_tags:
        tagged = [x for x in pool if _node_tags(x) & subject_tags]
        if len(tagged) >= k:
            random.shuffle(tagged)
            return tagged[:k]
    random.shuffle(pool)
    return pool[:k]

def _unique_sample(seq, k):
    seq = list(dict.fromkeys(seq))
    random.shuffle(seq)
    return seq[:k]

def _pick_variety_types(num):
    """
    Cycle a variety of types: mcq, fill_in_blank, true_false, relation_mcq
    """
    types = ["mcq", "fill_in_blank", "true_false", "relation_mcq"]
    out = []
    for i in range(num):
        out.append(types[i % len(types)])
    return out


@app.route('/api/quiz/generate')
def generate_quiz():
    """
    Builds a mixed quiz with spaced-repetition:
      - 40% due/struggling terms (from mastery.next_due or low streak/accuracy)
      - 40% neighborhood/new variety (avoids very recent terms)
      - 20% random serendipity
    Also adds short 'rationale' to each question for learning.
    """
    TARGET = 8  # total questions
    random.seed()

    # Pools
    due = _due_terms(limit=100)
    recent = set(_recent_terms_from_history(k=200))  # stronger de-dupe than "recent words"
    avoid = set(due) | recent

    # proportions
    n_due   = max(2, int(TARGET * 0.4))
    n_fresh = max(2, int(TARGET * 0.4))
    n_rand  = max(1, TARGET - n_due - n_fresh)

    # 1) Due/struggling terms
    due_terms = due[:n_due] if due else []
    # 2) Fresh neighborhood/new: sample nodes not in avoid; then expand to neighbors to keep it “topical”
    fresh_seeds = _sample_terms(n_fresh, avoid=avoid)
    fresh_terms = []
    for s in fresh_seeds:
        fresh_terms.append(s)
        # grab one neighbor to anchor context (if any)
        nbs = list(G.neighbors(s)) if s in G else []
        if nbs:
            fresh_terms.append(random.choice(nbs))
    fresh_terms = [t for t in fresh_terms if t not in recent][:n_fresh]

    # 3) Serendipity randoms
    rand_terms = _sample_terms(n_rand, avoid=avoid | set(fresh_terms) | set(due_terms))

    # Merge and unique while preserving order
    terms = []
    seen = set()
    for t in due_terms + fresh_terms + rand_terms:
        if t not in seen:
            seen.add(t)
            terms.append(t)

    # Build heterogeneous questions per term
    qtypes = ["mcq", "fill_in_blank", "relation_mcq"]
    questions, used_qtexts = [], set()
    for term in terms:
        for _ in range(3):  # try up to 3 shapes to reduce duplicates/leaks
            qt = random.choice(qtypes)
            if qt == "mcq":
                q = _mcq_from_term(term)
            elif qt == "relation_mcq":
                q = _relation_mcq(term) or _mcq_from_term(term)
            else:
                q = _fib_from_term(term)

            # guards: answer leak & duplicate prompt
            if (q["answer"] or "").lower() in (q["question"] or "").lower():
                continue
            if q["question"] in used_qtexts:
                continue

            questions.append(q)
            used_qtexts.add(q["question"])
            break

    if not questions:
        # extreme fallback to at least one random node
        term = _sample_terms(1)[0] if G.number_of_nodes() else "—"
        questions = [_mcq_from_term(term)]

    random.shuffle(questions)
    return jsonify(questions[:TARGET])



@app.route('/api/quiz/save_results', methods=['POST'])
def save_quiz_results():
    results = request.json or {}
    # 1) Persist the full session
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    filename = f"quiz_{timestamp}.json"
    filepath = os.path.join(QUIZ_HISTORY_DIR, filename)
    os.makedirs(QUIZ_HISTORY_DIR, exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # 2) Update per-term mastery (streak/next_due scheduling)
    try:
        update_mastery_from_quiz(results)
    except Exception as e:
        # keep non-fatal
        print("Mastery update error:", e)

    return jsonify({'status': 'success', 'message': f'Results saved to {filepath}', 'mastery_path': MASTERY_PATH})


@app.route('/api/graph/node/<node_id>/update', methods=['POST'])
def update_node_details(node_id):
    if node_id not in G: return jsonify({'error': 'Node not found'}), 404
    G.nodes[node_id]['title'] = request.json
    return jsonify({'status': 'success'})

@app.route('/api/graph/edge/update', methods=['POST'])
def update_edge_details():
    node1, node2 = request.args.get('node1'), request.args.get('node2')
    if not G.has_edge(node1, node2): return jsonify({'error': 'Edge not found'}), 404
    G.edges[node1, node2]['details'] = request.json.get('details')
    G.edges[node1, node2]['label'] = request.json.get('label')
    return jsonify({'status': 'success'})

@app.route('/api/graph/add_node', methods=['POST'])
def add_node():
    node_id = request.json.get('id')
    if not node_id: return jsonify({'error': 'Node ID is required'}), 400
    if G.has_node(node_id): return jsonify({'error': 'Node already exists'}), 409
    G.add_node(node_id, title={'tags': [], 'description': ''}, click_count=0)
    return jsonify({'status': 'success', 'node_id': node_id})

@app.route('/api/graph/remove_node', methods=['POST'])
def remove_node():
    node_id = request.json.get('id')
    if not node_id: return jsonify({'error': 'Node ID is required'}), 400
    if not G.has_node(node_id): return jsonify({'error': 'Node not found'}), 404
    G.remove_node(node_id)
    return jsonify({'status': 'success', 'node_id': node_id})

@app.route('/api/graph/add_edge', methods=['POST'])
def add_edge():
    node1, node2 = request.json.get('node1'), request.json.get('node2')
    if not all([node1, node2]): return jsonify({'error': 'Both node IDs are required'}), 400
    if not G.has_node(node1) or not G.has_node(node2): return jsonify({'error': 'One or both nodes do not exist'}), 404
    G.add_edge(node1, node2, label="", details={'tags': [], 'description': ''})
    return jsonify({'status': 'success', 'edge': [node1, node2]})

@app.route('/api/graph/remove_edge', methods=['POST'])
def remove_edge():
    node1, node2 = request.json.get('node1'), request.json.get('node2')
    if not all([node1, node2]): return jsonify({'error': 'Both node IDs are required'}), 400
    if not G.has_edge(node1, node2): return jsonify({'error': 'Edge does not exist'}), 404
    G.remove_edge(node1, node2)
    return jsonify({'status': 'success', 'edge': [node1, node2]})

@app.route('/api/graph/batch_add', methods=['POST'])
def batch_add_nodes():
    source_node, nodes_to_add = request.json.get('source_node'), request.json.get('nodes_to_add')
    if not all([source_node, nodes_to_add]): return jsonify({'error': 'Source node and nodes to add are required'}), 400
    if not G.has_node(source_node): return jsonify({'error': 'Source node does not exist'}), 404
    added_count = 0
    for node_name in nodes_to_add:
        if not G.has_node(node_name):
            G.add_node(node_name, title={'tags': [], 'description': f'Connected to {source_node}'}, click_count=0)
            G.add_edge(source_node, node_name, label="", details={'tags': [], 'description': 'Auto-generated connection'})
            added_count += 1
    return jsonify({'status': 'success', 'message': f'Added {added_count} new nodes and connected them to "{source_node}".'})

initialize_llm()
load_latest_snapshot()

if __name__ == '__main__':
    app.run(debug=True)