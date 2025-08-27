#!/usr/bin/env python3
"""
Large Dataset Generator for DIY-MKG Testing
Creates a realistic multilingual vocabulary graph with 3000+ nodes for performance testing.
"""

import json
import random
import networkx as nx
from datetime import datetime
import os

# Language data with realistic vocabulary
LANGUAGE_DATA = {
    'english': {
        'words': [
            # Food
            'apple', 'banana', 'orange', 'bread', 'milk', 'cheese', 'chicken', 'beef', 'fish', 'rice',
            'pasta', 'pizza', 'salad', 'soup', 'cake', 'cookie', 'chocolate', 'coffee', 'tea', 'water',
            'sandwich', 'burger', 'fries', 'potato', 'tomato', 'carrot', 'onion', 'garlic', 'pepper', 'salt',
            
            # Animals
            'dog', 'cat', 'horse', 'cow', 'pig', 'sheep', 'goat', 'chicken', 'duck', 'bird',
            'fish', 'whale', 'dolphin', 'shark', 'tiger', 'lion', 'elephant', 'monkey', 'bear', 'wolf',
            'rabbit', 'mouse', 'rat', 'snake', 'frog', 'butterfly', 'bee', 'spider', 'ant', 'fly',
            
            # Colors
            'red', 'blue', 'green', 'yellow', 'orange', 'purple', 'pink', 'brown', 'black', 'white',
            'gray', 'silver', 'gold', 'violet', 'indigo', 'turquoise', 'maroon', 'navy', 'lime', 'olive',
            
            # Body parts
            'head', 'face', 'eye', 'nose', 'mouth', 'ear', 'hair', 'neck', 'shoulder', 'arm',
            'hand', 'finger', 'chest', 'back', 'stomach', 'leg', 'knee', 'foot', 'toe', 'heart',
            
            # Family
            'mother', 'father', 'parent', 'child', 'son', 'daughter', 'brother', 'sister', 'grandmother',
            'grandfather', 'aunt', 'uncle', 'cousin', 'wife', 'husband', 'family', 'baby', 'adult',
            
            # House
            'house', 'home', 'room', 'kitchen', 'bedroom', 'bathroom', 'living room', 'door', 'window',
            'wall', 'floor', 'ceiling', 'roof', 'garden', 'garage', 'stairs', 'table', 'chair', 'bed',
            
            # Nature
            'tree', 'flower', 'grass', 'mountain', 'river', 'lake', 'ocean', 'forest', 'desert', 'island',
            'sun', 'moon', 'star', 'cloud', 'rain', 'snow', 'wind', 'fire', 'earth', 'water',
            
            # Time
            'morning', 'afternoon', 'evening', 'night', 'day', 'week', 'month', 'year', 'today', 'tomorrow',
            'yesterday', 'hour', 'minute', 'second', 'clock', 'watch', 'calendar', 'season', 'spring', 'summer',
            
            # Actions
            'run', 'walk', 'jump', 'swim', 'fly', 'eat', 'drink', 'sleep', 'wake', 'work',
            'play', 'read', 'write', 'speak', 'listen', 'see', 'hear', 'feel', 'think', 'know',
            
            # Objects
            'book', 'pen', 'pencil', 'paper', 'computer', 'phone', 'car', 'bicycle', 'train', 'plane',
            'boat', 'bus', 'truck', 'motorcycle', 'key', 'money', 'bag', 'box', 'bottle', 'cup'
        ],
        'tags': ['English', 'Germanic', 'Indo-European']
    },
    
    'spanish': {
        'words': [
            # Food (Spanish)
            'manzana', 'plátano', 'naranja', 'pan', 'leche', 'queso', 'pollo', 'carne', 'pescado', 'arroz',
            'pasta', 'pizza', 'ensalada', 'sopa', 'pastel', 'galleta', 'chocolate', 'café', 'té', 'agua',
            'bocadillo', 'hamburguesa', 'patatas', 'papa', 'tomate', 'zanahoria', 'cebolla', 'ajo', 'pimienta', 'sal',
            
            # Animals (Spanish)
            'perro', 'gato', 'caballo', 'vaca', 'cerdo', 'oveja', 'cabra', 'pollo', 'pato', 'pájaro',
            'pez', 'ballena', 'delfín', 'tiburón', 'tigre', 'león', 'elefante', 'mono', 'oso', 'lobo',
            'conejo', 'ratón', 'rata', 'serpiente', 'rana', 'mariposa', 'abeja', 'araña', 'hormiga', 'mosca',
            
            # Colors (Spanish)
            'rojo', 'azul', 'verde', 'amarillo', 'naranja', 'morado', 'rosa', 'marrón', 'negro', 'blanco',
            'gris', 'plata', 'oro', 'violeta', 'índigo', 'turquesa', 'granate', 'marino', 'lima', 'oliva',
            
            # Family (Spanish)
            'madre', 'padre', 'padre/madre', 'niño', 'hijo', 'hija', 'hermano', 'hermana', 'abuela',
            'abuelo', 'tía', 'tío', 'primo', 'esposa', 'esposo', 'familia', 'bebé', 'adulto',
            
            # Actions (Spanish)
            'correr', 'caminar', 'saltar', 'nadar', 'volar', 'comer', 'beber', 'dormir', 'despertar', 'trabajar',
            'jugar', 'leer', 'escribir', 'hablar', 'escuchar', 'ver', 'oír', 'sentir', 'pensar', 'saber'
        ],
        'tags': ['Spanish', 'Romance', 'Indo-European']
    },
    
    'french': {
        'words': [
            # Food (French)
            'pomme', 'banane', 'orange', 'pain', 'lait', 'fromage', 'poulet', 'viande', 'poisson', 'riz',
            'pâtes', 'pizza', 'salade', 'soupe', 'gâteau', 'biscuit', 'chocolat', 'café', 'thé', 'eau',
            
            # Animals (French)
            'chien', 'chat', 'cheval', 'vache', 'cochon', 'mouton', 'chèvre', 'poulet', 'canard', 'oiseau',
            'poisson', 'baleine', 'dauphin', 'requin', 'tigre', 'lion', 'éléphant', 'singe', 'ours', 'loup',
            
            # Colors (French)
            'rouge', 'bleu', 'vert', 'jaune', 'orange', 'violet', 'rose', 'brun', 'noir', 'blanc',
            
            # Family (French)
            'mère', 'père', 'parent', 'enfant', 'fils', 'fille', 'frère', 'sœur', 'grand-mère',
            'grand-père', 'tante', 'oncle', 'cousin', 'épouse', 'époux', 'famille', 'bébé', 'adulte',
            
            # Actions (French)
            'courir', 'marcher', 'sauter', 'nager', 'voler', 'manger', 'boire', 'dormir', 'réveiller', 'travailler'
        ],
        'tags': ['French', 'Romance', 'Indo-European']
    },
    
    'german': {
        'words': [
            # Food (German)
            'Apfel', 'Banane', 'Orange', 'Brot', 'Milch', 'Käse', 'Huhn', 'Fleisch', 'Fisch', 'Reis',
            'Nudeln', 'Pizza', 'Salat', 'Suppe', 'Kuchen', 'Keks', 'Schokolade', 'Kaffee', 'Tee', 'Wasser',
            
            # Animals (German)
            'Hund', 'Katze', 'Pferd', 'Kuh', 'Schwein', 'Schaf', 'Ziege', 'Huhn', 'Ente', 'Vogel',
            'Fisch', 'Wal', 'Delfin', 'Hai', 'Tiger', 'Löwe', 'Elefant', 'Affe', 'Bär', 'Wolf',
            
            # Colors (German)
            'rot', 'blau', 'grün', 'gelb', 'orange', 'lila', 'rosa', 'braun', 'schwarz', 'weiß',
            
            # Family (German)
            'Mutter', 'Vater', 'Eltern', 'Kind', 'Sohn', 'Tochter', 'Bruder', 'Schwester', 'Großmutter',
            'Großvater', 'Tante', 'Onkel', 'Cousin', 'Ehefrau', 'Ehemann', 'Familie', 'Baby', 'Erwachsener',
            
            # Actions (German)
            'laufen', 'gehen', 'springen', 'schwimmen', 'fliegen', 'essen', 'trinken', 'schlafen', 'aufwachen', 'arbeiten'
        ],
        'tags': ['German', 'Germanic', 'Indo-European']
    },
    
    'japanese': {
        'words': [
            # Food (Japanese)
            'りんご', 'バナナ', 'オレンジ', 'パン', 'ミルク', 'チーズ', 'チキン', '肉', '魚', 'ご飯',
            'パスタ', 'ピザ', 'サラダ', 'スープ', 'ケーキ', 'クッキー', 'チョコレート', 'コーヒー', '茶', '水',
            
            # Animals (Japanese)
            '犬', '猫', '馬', '牛', '豚', '羊', 'ヤギ', '鶏', 'アヒル', '鳥',
            '魚', 'クジラ', 'イルカ', 'サメ', 'トラ', 'ライオン', 'ゾウ', 'サル', 'クマ', 'オオカミ',
            
            # Colors (Japanese)
            '赤', '青', '緑', '黄色', 'オレンジ', '紫', 'ピンク', '茶色', '黒', '白',
            
            # Family (Japanese)
            '母', '父', '親', '子供', '息子', '娘', '兄弟', '姉妹', '祖母',
            '祖父', 'おば', 'おじ', 'いとこ', '妻', '夫', '家族', '赤ちゃん', '大人',
            
            # Actions (Japanese)
            '走る', '歩く', '跳ぶ', '泳ぐ', '飛ぶ', '食べる', '飲む', '寝る', '起きる', '働く'
        ],
        'tags': ['Japanese', 'Japonic', 'East Asian']
    },
    
    'korean': {
        'words': [
            # Food (Korean)
            '사과', '바나나', '오렌지', '빵', '우유', '치즈', '닭고기', '고기', '생선', '밥',
            '파스타', '피자', '샐러드', '수프', '케이크', '쿠키', '초콜릿', '커피', '차', '물',
            
            # Animals (Korean)
            '개', '고양이', '말', '소', '돼지', '양', '염소', '닭', '오리', '새',
            '물고기', '고래', '돌고래', '상어', '호랑이', '사자', '코끼리', '원숭이', '곰', '늑대',
            
            # Colors (Korean)
            '빨간색', '파란색', '초록색', '노란색', '주황색', '보라색', '분홍색', '갈색', '검은색', '흰색',
            
            # Family (Korean)
            '어머니', '아버지', '부모', '아이', '아들', '딸', '형제', '자매', '할머니',
            '할아버지', '이모', '삼촌', '사촌', '아내', '남편', '가족', '아기', '어른',
            
            # Actions (Korean)
            '달리다', '걷다', '뛰다', '수영하다', '날다', '먹다', '마시다', '자다', '일어나다', '일하다'
        ],
        'tags': ['Korean', 'Koreanic', 'East Asian']
    }
}

# Connection types for creating realistic edges
CONNECTION_TYPES = [
    {'label': 'Translation', 'tags': ['Translation', 'Equivalent'], 'description': 'Direct translation equivalent'},
    {'label': 'Cognate', 'tags': ['Cognate', 'Etymology'], 'description': 'Words sharing common origin'},
    {'label': 'Synonym', 'tags': ['Synonym', 'Similar'], 'description': 'Words with similar meaning'},
    {'label': 'Antonym', 'tags': ['Antonym', 'Opposite'], 'description': 'Words with opposite meaning'},
    {'label': 'Category', 'tags': ['Category', 'Related'], 'description': 'Words in the same category'},
    {'label': 'Compound', 'tags': ['Compound', 'Word Formation'], 'description': 'Part of compound word'},
    {'label': 'Derived', 'tags': ['Derivation', 'Word Formation'], 'description': 'Morphologically related'},
    {'label': 'Cultural', 'tags': ['Cultural', 'Context'], 'description': 'Culturally related concepts'}
]

def generate_expanded_vocabulary():
    """Generate additional vocabulary by creating variations and combinations."""
    expanded_data = {}
    
    for lang, data in LANGUAGE_DATA.items():
        expanded_words = data['words'].copy()
        
        # Add compound words and variations
        base_words = data['words'][:50]  # Use first 50 as base
        
        # Generate some compound-like variations
        if lang == 'english':
            compounds = [
                'apple tree', 'milk chocolate', 'fish market', 'dog house', 'car park',
                'book store', 'coffee shop', 'tea cup', 'water bottle', 'food court',
                'cat food', 'dog food', 'fish tank', 'bird cage', 'horse riding',
                'morning coffee', 'evening tea', 'night light', 'day time', 'work place'
            ]
            expanded_words.extend(compounds)
            
        elif lang == 'spanish':
            compounds = [
                'árbol de manzana', 'chocolate con leche', 'mercado de pescado', 'casa del perro',
                'tienda de libros', 'cafetería', 'taza de té', 'botella de agua', 'comida para gatos'
            ]
            expanded_words.extend(compounds)
            
        # Add numbered variations to reach target count
        base_count = len(expanded_words)
        target_per_language = 600  # Aim for ~600 words per language
        
        if base_count < target_per_language:
            for i in range(target_per_language - base_count):
                # Create variations with numbers/prefixes
                base_word = random.choice(base_words)
                if lang == 'english':
                    variations = [f"{base_word} {i+1}", f"big {base_word}", f"small {base_word}", 
                                f"old {base_word}", f"new {base_word}", f"good {base_word}"]
                else:
                    variations = [f"{base_word}_{i+1}", f"{base_word}_grande", f"{base_word}_pequeño"]
                
                expanded_words.append(random.choice(variations))
        
        expanded_data[lang] = {
            'words': expanded_words[:target_per_language],
            'tags': data['tags']
        }
    
    return expanded_data

def create_semantic_categories():
    """Create semantic categories for better edge generation."""
    return {
        'food': ['apple', 'banana', 'bread', 'milk', 'cheese', 'manzana', 'plátano', 'pan', 'leche', 'queso',
                'pomme', 'banane', 'pain', 'lait', 'fromage', 'Apfel', 'Banane', 'Brot', 'Milch', 'Käse',
                'りんご', 'バナナ', 'パン', 'ミルク', 'チーズ', '사과', '바나나', '빵', '우유', '치즈'],
        
        'animals': ['dog', 'cat', 'horse', 'perro', 'gato', 'caballo', 'chien', 'chat', 'cheval',
                   'Hund', 'Katze', 'Pferd', '犬', '猫', '馬', '개', '고양이', '말'],
        
        'colors': ['red', 'blue', 'green', 'rojo', 'azul', 'verde', 'rouge', 'bleu', 'vert',
                  'rot', 'blau', 'grün', '赤', '青', '緑', '빨간색', '파란색', '초록색'],
        
        'family': ['mother', 'father', 'child', 'madre', 'padre', 'niño', 'mère', 'père', 'enfant',
                  'Mutter', 'Vater', 'Kind', '母', '父', '子供', '어머니', '아버지', '아이'],
        
        'actions': ['run', 'walk', 'eat', 'correr', 'caminar', 'comer', 'courir', 'marcher', 'manger',
                   'laufen', 'gehen', 'essen', '走る', '歩く', '食べる', '달리다', '걷다', '먹다']
    }

def generate_large_dataset():
    """Generate a large dataset with 3000+ nodes and realistic connections."""
    print("Generating large test dataset...")
    
    # Create the graph
    G = nx.Graph()
    
    # Generate expanded vocabulary
    expanded_data = generate_expanded_vocabulary()
    semantic_categories = create_semantic_categories()
    
    all_words = []
    word_to_lang = {}
    word_to_category = {}
    
    # Add all words as nodes
    node_count = 0
    for lang, data in expanded_data.items():
        for word in data['words']:
            if node_count >= 3000:  # Stop at 3000 nodes
                break
                
            # Create realistic descriptions
            category = None
            for cat, cat_words in semantic_categories.items():
                if word in cat_words or any(base in word.lower() for base in cat_words[:10]):
                    category = cat
                    break
            
            if not category:
                category = 'general'
            
            description = f"The {lang.title()} word for a concept in the {category} category."
            if lang != 'english':
                description += f" Learned vocabulary item in {lang.title()}."
            
            # Add node
            G.add_node(word, 
                      title={
                          'tags': data['tags'] + [category.title()],
                          'description': description
                      },
                      click_count=random.randint(0, 10))
            
            all_words.append(word)
            word_to_lang[word] = lang
            word_to_category[word] = category
            node_count += 1
            
        if node_count >= 3000:
            break
    
    print(f"Added {len(all_words)} nodes")
    
    # Generate edges
    edge_count = 0
    target_edges = min(8000, len(all_words) * 3)  # Aim for ~3 edges per node
    
    print(f"Generating {target_edges} edges...")
    
    # 1. Translation pairs (highest priority)
    translation_pairs = []
    for category, cat_words in semantic_categories.items():
        # Group by meaning
        meaning_groups = {}
        for word in cat_words:
            if word in all_words:
                # Find the base meaning (use English as reference)
                base_meaning = word
                if word_to_lang[word] != 'english':
                    # Find English equivalent
                    eng_words = [w for w in cat_words if word_to_lang.get(w) == 'english']
                    if eng_words:
                        # Simple heuristic: find by position in category
                        word_idx = cat_words.index(word) if word in cat_words else 0
                        eng_idx = word_idx % len(eng_words)
                        base_meaning = eng_words[eng_idx]
                
                if base_meaning not in meaning_groups:
                    meaning_groups[base_meaning] = []
                meaning_groups[base_meaning].append(word)
        
        # Create translation edges
        for meaning, words in meaning_groups.items():
            if len(words) > 1:
                for i in range(len(words)):
                    for j in range(i + 1, len(words)):
                        if edge_count < target_edges:
                            connection = CONNECTION_TYPES[0]  # Translation
                            G.add_edge(words[i], words[j], 
                                     label=connection['label'],
                                     details={
                                         'tags': connection['tags'],
                                         'description': f"{connection['description']} between {word_to_lang[words[i]].title()} and {word_to_lang[words[j]].title()}"
                                     })
                            edge_count += 1
                            translation_pairs.append((words[i], words[j]))
    
    print(f"Added {edge_count} translation edges")
    
    # 2. Category-based connections
    for category, cat_words in semantic_categories.items():
        category_nodes = [w for w in cat_words if w in all_words]
        if len(category_nodes) > 1:
            # Connect some words within the same category
            num_connections = min(len(category_nodes) * 2, target_edges - edge_count)
            
            for _ in range(num_connections):
                if edge_count >= target_edges:
                    break
                    
                word1, word2 = random.sample(category_nodes, 2)
                if not G.has_edge(word1, word2):
                    connection = CONNECTION_TYPES[4]  # Category
                    G.add_edge(word1, word2,
                             label=connection['label'],
                             details={
                                 'tags': connection['tags'] + [category.title()],
                                 'description': f"Both words belong to the {category} category"
                             })
                    edge_count += 1
    
    print(f"Added category edges, total: {edge_count}")
    
    # 3. Language family connections (cognates)
    language_families = {
        'romance': ['spanish', 'french'],
        'germanic': ['english', 'german'],
        'east_asian': ['japanese', 'korean']
    }
    
    for family, languages in language_families.items():
        if len(languages) > 1:
            # Find words from these languages and create cognate connections
            family_words = {lang: [w for w in all_words if word_to_lang[w] == lang] for lang in languages}
            
            for _ in range(min(500, target_edges - edge_count)):
                if edge_count >= target_edges:
                    break
                    
                lang1, lang2 = random.sample(languages, 2)
                if family_words[lang1] and family_words[lang2]:
                    word1 = random.choice(family_words[lang1])
                    word2 = random.choice(family_words[lang2])
                    
                    if not G.has_edge(word1, word2):
                        connection = CONNECTION_TYPES[1]  # Cognate
                        G.add_edge(word1, word2,
                                 label=connection['label'],
                                 details={
                                     'tags': connection['tags'] + [family.title()],
                                     'description': f"Cognate relationship in {family} language family"
                                 })
                        edge_count += 1
    
    print(f"Added cognate edges, total: {edge_count}")
    
    # 4. Random semantic connections to ensure connectivity
    remaining_edges = target_edges - edge_count
    attempts = 0
    max_attempts = remaining_edges * 3
    
    while edge_count < target_edges and attempts < max_attempts:
        attempts += 1
        word1, word2 = random.sample(all_words, 2)
        
        if not G.has_edge(word1, word2):
            # Choose connection type based on words
            if word_to_category[word1] == word_to_category[word2]:
                connection = random.choice([CONNECTION_TYPES[2], CONNECTION_TYPES[4]])  # Synonym or Category
            elif word_to_lang[word1] == word_to_lang[word2]:
                connection = random.choice([CONNECTION_TYPES[2], CONNECTION_TYPES[6]])  # Synonym or Derived
            else:
                connection = random.choice([CONNECTION_TYPES[0], CONNECTION_TYPES[7]])  # Translation or Cultural
            
            G.add_edge(word1, word2,
                     label=connection['label'],
                     details={
                         'tags': connection['tags'],
                         'description': connection['description']
                     })
            edge_count += 1
    
    print(f"Final graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # Ensure the graph is connected
    if not nx.is_connected(G):
        print("Graph is not connected, adding bridge edges...")
        components = list(nx.connected_components(G))
        for i in range(len(components) - 1):
            # Connect components
            node1 = random.choice(list(components[i]))
            node2 = random.choice(list(components[i + 1]))
            
            connection = CONNECTION_TYPES[7]  # Cultural connection
            G.add_edge(node1, node2,
                     label=connection['label'],
                     details={
                         'tags': connection['tags'] + ['Bridge'],
                         'description': "Bridge connection to ensure graph connectivity"
                     })
    
    return G

def save_test_dataset(G, filename='test_graph_3000_nodes.json'):
    """Save the generated graph as a snapshot."""
    os.makedirs('graph_snapshots', exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    full_filename = f"graph_{timestamp}_{filename}"
    filepath = os.path.join('graph_snapshots', full_filename)
    
    # Convert to JSON format
    graph_data = nx.node_link_data(G)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(graph_data, f, indent=2, ensure_ascii=False)
    
    print(f"Test dataset saved to: {filepath}")
    print(f"Graph statistics:")
    print(f"  - Nodes: {G.number_of_nodes()}")
    print(f"  - Edges: {G.number_of_edges()}")
    print(f"  - Connected: {nx.is_connected(G)}")
    print(f"  - Average degree: {2 * G.number_of_edges() / G.number_of_nodes():.2f}")
    
    # Language distribution
    lang_counts = {}
    for node, data in G.nodes(data=True):
        tags = data.get('title', {}).get('tags', [])
        for tag in tags:
            if tag in ['English', 'Spanish', 'French', 'German', 'Japanese', 'Korean']:
                lang_counts[tag] = lang_counts.get(tag, 0) + 1
    
    print(f"  - Language distribution: {lang_counts}")
    
    return filepath

def create_performance_test_scenarios():
    """Create different sized datasets for performance testing."""
    print("\nCreating multiple test datasets for performance testing...")
    
    scenarios = [
        (500, "small"),
        (1500, "medium"), 
        (3000, "large"),
        (5000, "extra_large")
    ]
    
    for target_nodes, size_name in scenarios:
        print(f"\nGenerating {size_name} dataset with {target_nodes} nodes...")
        
        # Modify the generation to create different sizes
        original_expanded_data = generate_expanded_vocabulary()
        
        # Truncate data to target size
        truncated_data = {}
        nodes_per_lang = target_nodes // len(original_expanded_data)
        
        for lang, data in original_expanded_data.items():
            truncated_data[lang] = {
                'words': data['words'][:nodes_per_lang],
                'tags': data['tags']
            }
        
        # Create graph with truncated data
        G_test = nx.Graph()
        all_words = []
        word_to_lang = {}
        word_to_category = {}
        
        semantic_categories = create_semantic_categories()
        
        node_count = 0
        for lang, data in truncated_data.items():
            for word in data['words']:
                if node_count >= target_nodes:
                    break
                    
                category = 'general'
                for cat, cat_words in semantic_categories.items():
                    if word in cat_words or any(base in word.lower() for base in cat_words[:10]):
                        category = cat
                        break
                
                description = f"The {lang.title()} word for a concept in the {category} category."
                
                G_test.add_node(word, 
                              title={
                                  'tags': data['tags'] + [category.title()],
                                  'description': description
                              },
                              click_count=random.randint(0, 10))
                
                all_words.append(word)
                word_to_lang[word] = lang
                word_to_category[word] = category
                node_count += 1
            
            if node_count >= target_nodes:
                break
        
        # Add edges (proportional to nodes)
        target_edges = min(node_count * 2, node_count * 4)
        
        for _ in range(target_edges):
            if len(all_words) < 2:
                break
                
            word1, word2 = random.sample(all_words, 2)
            if not G_test.has_edge(word1, word2):
                connection = random.choice(CONNECTION_TYPES)
                G_test.add_edge(word1, word2,
                               label=connection['label'],
                               details={
                                   'tags': connection['tags'],
                                   'description': connection['description']
                               })
        
        # Save the test dataset
        filename = f"test_{size_name}_{target_nodes}_nodes.json"
        save_test_dataset(G_test, filename)

if __name__ == "__main__":
    print("DIY-MKG Large Dataset Generator")
    print("=" * 40)
    
    # Generate main test dataset
    print("Generating main 3000-node dataset...")
    G = generate_large_dataset()
    main_file = save_test_dataset(G)
    
    # Create additional test scenarios
    create_performance_test_scenarios()
    
    print("\n" + "=" * 40)
    print("Dataset generation complete!")
    print("\nTo use these datasets:")
    print("1. Run this script: python generate_test_data.py")
    print("2. Start your Flask app: python app.py")
    print("3. Use the 'Load Snapshot' feature to load any generated dataset")
    print("4. Test performance with different dataset sizes")
    
    print(f"\nMain dataset saved as: {os.path.basename(main_file)}")
    print("Additional test datasets created for performance comparison.")
    print("\nRecommended testing order:")
    print("1. test_small_500_nodes.json - Basic functionality")
    print("2. test_medium_1500_nodes.json - Mid-range performance") 
    print("3. test_large_3000_nodes.json - Target performance")
    print("4. test_extra_large_5000_nodes.json - Stress test")