#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_test_data.py — Build graph snapshots with high-quality BabelNet data.

Modes:
  --mode=synthetic  (no BabelNet dependency; quick smoke test)
  --mode=babelnet   (official BabelNet Python API, online mode)

Prereqs for babelnet mode:
  - Python 3.8 environment
  - pip install babelnet networkx
  - babelnet_conf.yml in CWD with:
        RESTFUL_KEY: 'YOUR-KEY'
        RESTFUL_URL: 'https://babelnet.io/v9/service'

Performance controls (CLI):
  --languages EN,ES,FR,DE,IT     # which languages to include (default: EN,ES,FR,DE,IT)
  --words-per-lang 50            # target words per language (default 50)
  --intra-mode star|clique       # star = hub-and-spoke per synset (default), clique = all pairs
  --max-sem-edges 8              # cap semantic edges per synset (default 8)

Debug:
  export BN_DEBUG=1  # to print per-lemma/synset diagnostics
"""

import os
import re
import sys
import json
import argparse
import datetime as dt
from collections import defaultdict

import networkx as nx
from networkx.readwrite import json_graph

# ---------------------------
# Optional imports (only needed in --mode=babelnet)
# ---------------------------
BN_AVAILABLE = True
try:
    import babelnet as bn
    try:
        from babelnet import Language
    except Exception:
        from babelnet.language import Language
    try:
        from babelnet.pos import POS
    except Exception:
        POS = None
    try:
        from babelnet.data.relation import BabelPointer
    except Exception:
        BabelPointer = None
except Exception:
    BN_AVAILABLE = False
    bn = None
    Language = None
    POS = None
    BabelPointer = None

SNAPSHOT_DIR = "graph_snapshots"
os.makedirs(SNAPSHOT_DIR, exist_ok=True)

# Edge mapping keyed by *string* relation names
REL_MAP = {
    "SYNONYM":    {"label": "Synonym",  "tags": ["Synonym", "Similar"],            "desc": "Same synset (synonyms)"},
    "HYPERNYM":   {"label": "Category", "tags": ["Category", "Related"],           "desc": "Hypernym relation"},
    "HYPONYM":    {"label": "Category", "tags": ["Category", "Related"],           "desc": "Hyponym relation"},
    "DERIVATION": {"label": "Derived",  "tags": ["Derivation", "Word Formation"],  "desc": "Derivationally related"},
}
TRANSLATION_META = {"label":"Translation","tags":["Translation","Equivalent"],"desc":"Cross-lingual equivalent"}

LANG_TAG = {
    "EN":"English","ES":"Spanish","FR":"French","DE":"German","IT":"Italian",
    "PT":"Portuguese","RU":"Russian","JA":"Japanese","KO":"Korean",
    "ZH":"Chinese","AR":"Arabic","HI":"Hindi",
}

# ---------------------------
# Utilities
# ---------------------------
def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

def _node_id(lemma: str, lang_code: str) -> str:
    return _clean(lemma)

def _lang_tag(lang_obj_or_code) -> str:
    code = getattr(lang_obj_or_code, "name", None) or str(lang_obj_or_code)
    return LANG_TAG.get(code, code)

def _save_snapshot(G: nx.Graph, filename: str = None) -> str:
    if not filename:
        filename = f"graph_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    path = os.path.join(SNAPSHOT_DIR, filename)
    data = json_graph.node_link_data(G)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    return path

def _debug(msg: str):
    if os.getenv("BN_DEBUG") == "1":
        print(f"[BN] {msg}")

def _is_valid_single_word(lemma: str) -> bool:
    """Check if lemma is a valid single word (no spaces, underscores, hyphens, numbers)."""
    if not lemma:
        return False
    # Reject multi-word expressions
    if ' ' in lemma or '_' in lemma:
        return False
    # Reject hyphenated compounds (usually)
    if '-' in lemma:
        return False
    # Reject if contains digits (often codes or technical terms)
    if any(c.isdigit() for c in lemma):
        return False
    # Reject very short (typically abbreviations) or very long (often technical)
    if len(lemma) < 2 or len(lemma) > 12:
        return False
    # Reject if contains parentheses (often disambiguation markers)
    if '(' in lemma or ')' in lemma:
        return False
    return True

def _is_likely_uncommon(lemma: str, gloss: str) -> bool:
    """Check if the word/gloss suggests an uncommon or technical term."""
    lemma_lower = lemma.lower()
    gloss_lower = (gloss or "").lower()
    
    # Reject specific technical/rare indicators in glosses
    technical_indicators = [
        'album by', 'film by', 'directed by', 'released by', 'produced by',
        'tv series', 'television series', 'video game', 'manga', 'anime',
        'football club', 'basketball', 'soccer', 'band', 'musician',
        'protein', 'enzyme', 'gene', 'chemical', 'molecule', 'compound',
        'species of', 'genus', 'botanical', 'scientific name',
        'company', 'corporation', 'brand name', 'trademark',
        'district', 'province', 'municipality', 'prefecture',
        'season of', 'episode', 'chapter', 'extended play', 'ep',
        'novel by', 'book by', 'written by', 'author',
        'model', 'variant', 'version', 'edition',
        'slang', 'colloquial', 'informal', 'dialect', 'archaic', 'obsolete',
        'technical term', 'jargon', 'specialized',
        'rotating pointer', 'timepiece', 'clock hand',  # too specific
        'horse\'s manner', 'gait',  # too specific
        'university', 'college', 'institute', 'organization',
        'battle', 'war', 'military',
    ]
    
    for indicator in technical_indicators:
        if indicator in gloss_lower:
            return True
    
    # Reject glosses that are too specific/technical (very long descriptions)
    if len(gloss) > 200:
        return True
    
    # Reject glosses that are too short (often ambiguous or incomplete)
    if len(gloss) < 15:
        return True
    
    # Reject words with unusual characters
    if any(char in lemma for char in ['©', '®', '™', '†', '‡', '§', '¶', '•']):
        return True
    
    return False

def _simplify_gloss(gloss: str, lemma: str) -> str:
    """Create a simple, learner-friendly description from the gloss."""
    if not gloss:
        return f"Common word: {lemma}"
    
    # Keep only the first sentence for simplicity
    first_sentence = gloss.split('.')[0].strip()
    if first_sentence:
        # Limit length for readability
        if len(first_sentence) > 120:
            first_sentence = first_sentence[:120].rsplit(' ', 1)[0] + "..."
        return first_sentence
    
    return gloss[:120]

def _is_named_entity(syn) -> bool:
    """Check if synset represents a named entity (proper noun)."""
    try:
        # Check categories/domains for named entity indicators
        cats = syn.categories() if hasattr(syn, 'categories') else []
        for cat in cats:
            cat_str = str(cat).upper()
            if any(x in cat_str for x in ['PERSON', 'LOCATION', 'ORGANIZATION', 'PLACE']):
                return True
    except Exception:
        pass
    return False

# ---------------------------
# Synthetic generator (no deps)
# ---------------------------
def generate_synthetic():
    G = nx.Graph()
    def add(nid, lang, desc):
        G.add_node(nid, title={"tags":[lang], "description":desc}, click_count=0)
    add("bread (EN)", "English", "Bread, a staple food made of flour.")
    add("pan (ES)",   "Spanish", "Pan: bread in Spanish.")
    add("pain (FR)",  "French",  "Pain: bread in French.")
    add("food (EN)",  "English", "General category for edible items.")
    add("baker (EN)", "English", "A person who bakes bread.")
    G.add_edge("bread (EN)", "pan (ES)",  label="Translation",
               details={"tags":["Translation","Equivalent"],"description":"Cross-lingual equivalent"})
    G.add_edge("bread (EN)", "pain (FR)", label="Translation",
               details={"tags":["Translation","Equivalent"],"description":"Cross-lingual equivalent"})
    G.add_edge("bread (EN)", "food (EN)", label="Category",
               details={"tags":["Category","Related"],"description":"Hypernym relation"})
    G.add_edge("bread (EN)", "baker (EN)",label="Derived",
               details={"tags":["Derivation","Word Formation"],"description":"Derivationally related"})
    return G

# ---------------------------
# BabelNet helpers (Python API)
# ---------------------------
def _main_gloss_text(syn, preferred_lang):
    """Try preferred language first, then any gloss."""
    try:
        g = syn.main_gloss(preferred_lang)
        if g and g.gloss:
            return _clean(g.gloss)
    except Exception:
        pass
    try:
        gls = syn.glosses()
        if gls:
            return _clean(gls[0].gloss or "")
    except Exception:
        pass
    return ""

def _pointer_name(ptr) -> str:
    """Stable string for relation."""
    if ptr is None:
        return ""
    return (getattr(ptr, "name", None) or getattr(ptr, "symbol", None) or str(ptr)).upper()

def _process_synset_into_graph(G, syn, langs_enums, synset_to_nodes, max_total_nodes, total_nodes, nodes_per_lang, allowed_lang_codes):
    """
    Add nodes for a synset (via senses in requested languages) and return updated total_nodes.
    Only adds valid single-word entries that meet quality criteria.
    """
    # Skip named entities
    if _is_named_entity(syn):
        _debug(f"synset {syn.id}: skipped (named entity)")
        return total_nodes, nodes_per_lang

    # node description from gloss
    pref_lang = getattr(Language, "EN", None)
    gloss = _main_gloss_text(syn, pref_lang)
    
    # Skip if gloss indicates uncommon/technical term
    if _is_likely_uncommon("", gloss):
        _debug(f"synset {syn.id}: skipped (technical/uncommon gloss)")
        return total_nodes, nodes_per_lang

    # try senses()
    senses = []
    try:
        senses = list(syn.senses())
    except Exception:
        senses = []

    added_here = 0
    if not senses:
        # fallback: at least one sense per desired language via main_sense()
        for lang in langs_enums:
            try:
                ms = syn.main_sense(lang)
                if ms:
                    senses.append(ms)
            except Exception:
                continue

    for s in senses:
        if total_nodes >= max_total_nodes:
            break
        try:
            lang_obj = s.language
            lang_code = getattr(lang_obj, "name", str(lang_obj))
            lemma = s.normalized_lemma or s.full_lemma
            
            # STRICT FILTER: Only accept our target languages
            if lang_code not in allowed_lang_codes:
                _debug(f"  rejected '{lemma}' ({lang_code}): not in target languages {allowed_lang_codes}")
                continue
            
            if not lemma or not lang_code:
                continue
            
            # Quality checks
            if not _is_valid_single_word(lemma):
                _debug(f"  rejected '{lemma}' ({lang_code}): not a valid single word")
                continue
            
            # Check if word is likely uncommon/technical
            if _is_likely_uncommon(lemma, gloss):
                _debug(f"  rejected '{lemma}' ({lang_code}): uncommon/technical term")
                continue
            
            # Check if first character is uppercase (likely proper noun)
            if lemma[0].isupper():
                _debug(f"  rejected '{lemma}' ({lang_code}): starts with uppercase (likely proper noun)")
                continue
            
            nid = _node_id(lemma, lang_code)
            if nid in G:
                # still associate with this synset
                synset_to_nodes[str(syn.id)].append(nid)
                continue
            
            G.add_node(
                nid,
                title={
                    "tags": [_lang_tag(lang_obj)],
                    "description": _simplify_gloss(gloss, lemma),
                },
                click_count=0,
            )
            synset_to_nodes[str(syn.id)].append(nid)
            nodes_per_lang[lang_code] = nodes_per_lang.get(lang_code, 0) + 1
            total_nodes += 1
            added_here += 1
            _debug(f"  added '{lemma}' ({lang_code})")
        except Exception as e:
            _debug(f"  error processing sense: {e}")
            continue

    _debug(f"synset {syn.id}: +{added_here} nodes")
    return total_nodes, nodes_per_lang

# ---------------------------
# BabelNet generator (online mode)
# ---------------------------
def generate_from_babelnet(words_per_lang=50, languages=None,
                           intra_mode="star", max_sem_edges=8):
    if not BN_AVAILABLE:
        sys.exit(
            "BabelNet API is not available. Activate your py3.8 env and:\n"
            "  pip install babelnet networkx\n"
            "Also ensure babelnet_conf.yml is in the current directory."
        )

    # Parse languages list
    if not languages:
        languages = ["EN","FR","ES","JA","KO"]
    langs_enums = []
    for code in languages:
        try:
            langs_enums.append(getattr(Language, code))
        except Exception:
            pass

    # High-quality seed words: common, concrete nouns/verbs/adjectives
    # These are basic vocabulary words that should have good coverage
    quality_seeds = {
        "EN": [
            # Common nouns
            "water","food","house","book","tree","hand","eye","day","time","person",
            "child","woman","man","city","country","world","year","life","work","home",
            # Common verbs
            "eat","drink","walk","run","sleep","read","write","speak","think","know",
            "want","give","take","come","go","see","hear","feel","love","help",
            # Common adjectives
            "good","bad","big","small","hot","cold","new","old","happy","sad",
            "red","blue","green","fast","slow","high","low","long","short","easy"
        ],
        "FR": [
            "eau","nourriture","maison","livre","arbre","main","oeil","jour","temps","personne",
            "enfant","femme","homme","ville","pays","monde","année","vie","travail","maison",
            "manger","boire","marcher","courir","dormir","lire","écrire","parler","penser","savoir",
            "vouloir","donner","prendre","venir","aller","voir","entendre","sentir","aimer","aider",
            "bon","mauvais","grand","petit","chaud","froid","nouveau","vieux","heureux","triste",
            "rouge","bleu","vert","rapide","lent","haut","bas","long","court","facile"
        ],
        "ES": [
            "agua","comida","casa","libro","árbol","mano","ojo","día","tiempo","persona",
            "niño","mujer","hombre","ciudad","país","mundo","año","vida","trabajo","hogar",
            "comer","beber","caminar","correr","dormir","leer","escribir","hablar","pensar","saber",
            "querer","dar","tomar","venir","ir","ver","oír","sentir","amar","ayudar",
            "bueno","malo","grande","pequeño","caliente","frío","nuevo","viejo","feliz","triste",
            "rojo","azul","verde","rápido","lento","alto","bajo","largo","corto","fácil"
        ],
        "JA": [
            "水","食べ物","家","本","木","手","目","日","時間","人",
            "子供","女性","男性","都市","国","世界","年","生活","仕事","家",
            "食べる","飲む","歩く","走る","寝る","読む","書く","話す","思う","知る",
            "欲しい","与える","取る","来る","行く","見る","聞く","感じる","愛する","助ける",
            "良い","悪い","大きい","小さい","暑い","寒い","新しい","古い","幸せ","悲しい",
            "赤","青","緑","速い","遅い","高い","低い","長い","短い","簡単"
        ],
        "KO": [
            "물","음식","집","책","나무","손","눈","날","시간","사람",
            "아이","여자","남자","도시","나라","세계","년","생활","일","집",
            "먹다","마시다","걷다","달리다","자다","읽다","쓰다","말하다","생각하다","알다",
            "원하다","주다","가지다","오다","가다","보다","듣다","느끼다","사랑하다","돕다",
            "좋다","나쁘다","크다","작다","뜨겁다","춥다","새롭다","오래되다","행복하다","슬프다",
            "빨강","파랑","초록","빠르다","느리다","높다","낮다","길다","짧다","쉽다"
        ]
    }
    
    seeds_per_lang = {L: quality_seeds.get(L, []) for L in languages if L in quality_seeds}

    # Use noun, verb, and adjective POS
    poses = [POS.NOUN, POS.VERB, POS.ADJ] if POS is not None else None

    G = nx.Graph()
    synset_to_nodes = defaultdict(list)
    total_nodes = 0
    nodes_per_lang = {}
    seen_syn_ids = set()
    
    max_total_nodes = words_per_lang * len(languages)

    print(f"[info] Target: {words_per_lang} words per language across {len(languages)} languages")

    # 1) collect synsets from seeds and process them directly
    for L, lemmas in seeds_per_lang.items():
        if total_nodes >= max_total_nodes:
            break
        
        current_lang_count = nodes_per_lang.get(L, 0)
        if current_lang_count >= words_per_lang:
            print(f"[info] {L}: reached target ({current_lang_count} words)")
            continue
            
        try:
            from_lang_enum = getattr(Language, L)
        except Exception:
            continue

        for lemma in lemmas:
            if total_nodes >= max_total_nodes:
                break
            
            current_lang_count = nodes_per_lang.get(L, 0)
            if current_lang_count >= words_per_lang:
                break

            # ask for senses available in our desired languages
            try:
                synsets = bn.get_synsets(
                    lemma,
                    from_langs=[from_lang_enum],
                    to_langs=langs_enums if langs_enums else None,
                    poses=poses
                )
            except Exception:
                synsets = []

            if synsets:
                _debug(f"get_synsets: {lemma}/{L} -> {len(synsets)} synsets")
            else:
                _debug(f"NO synsets for {lemma}/{L}")

            # Take only the first synset (most common meaning)
            for syn in synsets[:1]:
                sid = str(getattr(syn, "id", ""))
                if not sid or sid in seen_syn_ids:
                    continue
                seen_syn_ids.add(sid)

                total_nodes, nodes_per_lang = _process_synset_into_graph(
                    G, syn, langs_enums, synset_to_nodes, max_total_nodes, total_nodes, nodes_per_lang, languages
                )
                if total_nodes >= max_total_nodes:
                    break

    if total_nodes == 0:
        print("[warn] No nodes created. Check BabelNet API configuration.")
        return G

    # Print statistics
    print(f"\n[info] Nodes created per language:")
    for lang in languages:
        count = nodes_per_lang.get(lang, 0)
        print(f"  {lang}: {count} words")

    # 2) intra-synset edges (Synonym vs Translation)
    def node_lang(n):
        tags = G.nodes[n].get("title", {}).get("tags", [])
        return tags[0] if tags else ""

    if intra_mode == "clique":
        for sid, nodes in synset_to_nodes.items():
            n = len(nodes)
            if n < 2:
                continue
            for i in range(n):
                for j in range(i + 1, n):
                    a, b = nodes[i], nodes[j]
                    if G.has_edge(a, b):
                        continue
                    la, lb = node_lang(a), node_lang(b)
                    meta = REL_MAP["SYNONYM"] if la == lb else TRANSLATION_META
                    G.add_edge(a, b, label=meta["label"], details={"tags": meta["tags"], "description": meta["desc"]})
    else:
        # STAR mode: center ↔ others
        for sid, nodes in synset_to_nodes.items():
            if len(nodes) < 2:
                continue
            center = nodes[0]
            for n in nodes[1:]:
                if G.has_edge(center, n):
                    continue
                la, lb = node_lang(center), node_lang(n)
                meta = REL_MAP["SYNONYM"] if la == lb else TRANSLATION_META
                G.add_edge(center, n, label=meta["label"],
                           details={"tags": meta["tags"], "description": meta["desc"]})

    # 3) outgoing semantic edges (hypernym/hyponym/derivation) — capped per synset
    MAX_SEM_EDGES_PER_SYNSET = int(max_sem_edges) if max_sem_edges is not None else 8

    for sid, src_nodes in synset_to_nodes.items():
        # fetch synset once by id to read relations; skip quietly on failure
        try:
            syn = bn.get_synset(sid)
            edges = list(syn.outgoing_edges())
        except Exception:
            continue

        wired = 0
        for e in edges:
            if wired >= MAX_SEM_EDGES_PER_SYNSET:
                break
            rel_name = _pointer_name(getattr(e, "pointer", None))
            tgt_sid = str(getattr(e, "id_target", ""))
            if not rel_name or not tgt_sid or rel_name not in REL_MAP:
                continue
            tgt_nodes = synset_to_nodes.get(tgt_sid)
            if not tgt_nodes:
                continue
            meta = REL_MAP[rel_name]
            # connect first node ↔ first node to stay sparse
            a = src_nodes[0]
            b = tgt_nodes[0]
            if a == b or G.has_edge(a, b):
                continue
            G.add_edge(a, b, label=meta["label"],
                       details={"tags": meta["tags"], "description": meta["desc"]})
            wired += 1
        _debug(f"relations from {sid}: +{wired} edges")

    # 4) Remove isolated nodes (nodes with no connections)
    isolated_nodes = list(nx.isolates(G))
    if isolated_nodes:
        print(f"\n[info] Removing {len(isolated_nodes)} isolated nodes with no connections")
        G.remove_nodes_from(isolated_nodes)
        
        # Update nodes_per_lang count
        for node in isolated_nodes:
            lang_tags = G.nodes.get(node, {}).get("title", {}).get("tags", [])
            if lang_tags:
                lang_name = lang_tags[0]
                # Map back to language code
                lang_code = None
                for code, name in LANG_TAG.items():
                    if name == lang_name:
                        lang_code = code
                        break
                if lang_code and lang_code in nodes_per_lang:
                    nodes_per_lang[lang_code] = max(0, nodes_per_lang[lang_code] - 1)
    
    # 5) Check connectivity and warn if graph is too fragmented
    if G.number_of_nodes() > 0:
        num_components = nx.number_connected_components(G)
        largest_component = max(nx.connected_components(G), key=len)
        largest_size = len(largest_component)
        
        print(f"\n[info] Graph connectivity:")
        print(f"  Connected components: {num_components}")
        print(f"  Largest component: {largest_size} nodes ({largest_size*100//G.number_of_nodes()}%)")
        
        if num_components > G.number_of_nodes() // 10:
            print(f"  [warn] Graph is fragmented - consider running with more seeds or different parameters")

    return G

# ---------------------------
# CLI
# ---------------------------
def main():
    ap = argparse.ArgumentParser(description="Generate graph snapshots for DIY-MKG")
    ap.add_argument("--mode", choices=["synthetic", "babelnet"], default="synthetic")
    ap.add_argument("--words-per-lang", type=int, default=50,
                    help="Target number of words per language (default: 50)")
    ap.add_argument("--outfile", type=str, default=None)

    ap.add_argument("--languages", type=str, default="EN,FR,ES,JA,KO",
                    help="Comma-separated language codes (e.g., EN,FR,ES,JA,KO)")
    ap.add_argument("--intra-mode", choices=["star", "clique"], default="star",
                    help="Intra-synset connection pattern (default star)")
    ap.add_argument("--max-sem-edges", type=int, default=8,
                    help="Max semantic edges per synset (default 8)")

    args = ap.parse_args()

    if args.mode == "synthetic":
        print("[Synthetic] Building tiny test graph …")
        G = generate_synthetic()
        out = _save_snapshot(G, args.outfile or "test_synthetic_small.json")
        print(f"[info] Nodes: {G.number_of_nodes()}  Edges: {G.number_of_edges()}")
        print(f"Saved: {out}")
        return

    # BabelNet mode
    langs = [c.strip().upper() for c in (args.languages or "").split(",") if c.strip()]
    print("[BabelNet] Building graph via official Python API (online mode) …")
    G = generate_from_babelnet(
        words_per_lang=args.words_per_lang,
        languages=langs,
        intra_mode=args.intra_mode,
        max_sem_edges=args.max_sem_edges,
    )
    print(f"\n[info] Total Nodes: {G.number_of_nodes()}  Edges: {G.number_of_edges()}")
    out = _save_snapshot(G, args.outfile or f"graph_babelnet_{args.words_per_lang}.json")
    print(f"Saved: {out}")

if __name__ == "__main__":
    main()