# config.py - Pipeline'ın merkezi yapılandırması.

import os

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# LLM sağlayıcı ve API ayarları.
API_CONFIG = {
    'provider': os.environ.get('PROVIDER', 'openai'),
    'model': os.environ.get('OPENAI_MODEL', 'gpt-5.4'),
    'ollama_model': os.environ.get('OLLAMA_MODEL', 'qwen3.5:9b'),
    'ollama_base_url': os.environ.get('OLLAMA_BASE_URL', 'http://localhost:11434'),
    'temperature': float(os.environ.get('API_TEMPERATURE', 0.1)),
    'max_retries': int(os.environ.get('API_MAX_RETRIES', 3)),
    'initial_delay': float(os.environ.get('API_INITIAL_DELAY', 1.0)),
    'max_delay': float(os.environ.get('API_MAX_DELAY', 60.0)),
    'timeout': float(os.environ.get('API_TIMEOUT', 600.0)),
    'batch_size': int(os.environ.get('API_BATCH_SIZE', 10)),
}

def get_output_path(filename: str) -> str:
    """Dosya adını, OUTPUT_DIR tanımlıysa çıktı klasörüyle birleştirerek döndürür."""
    output_dir = os.environ.get('OUTPUT_DIR', '')
    if output_dir:
        return os.path.join(output_dir, filename)
    return filename

# Konu çıkarımı yöntemi.
EXTRACTOR = os.environ.get('EXTRACTOR', 'structured').lower()
if EXTRACTOR != 'structured':
    EXTRACTOR = 'structured'

_ARTICLE_TOPICS_FILENAMES = {
    'structured': 'makale_konulari.json',
}

# Girdi ve çıktı dosya yolları (tam veri için: INPUT_CSV=TK-BD-2021_2026.csv).
FILE_PATHS = {
    'input_csv': os.environ.get('INPUT_CSV', 'Test.csv'),
    'article_topics': get_output_path(_ARTICLE_TOPICS_FILENAMES[EXTRACTOR]),
    'unique_labels': get_output_path('tekil_konu_basliklari.json'),
    'final_dataset': get_output_path('nihai_veri_seti.json'),
    'ontology_data': get_output_path('ontoloji_iliskileri.json'),
    'upper_concept_manifest': get_output_path('ust_konular.json'),
    'schema_file': get_output_path('bilim_ontolojisi_sema.owl'),
    'output_ontology': get_output_path('tam_bilim_ontolojisi.owl'),
    'derived_relationships': get_output_path('turetilmis_iliskiler.json'),
    'new_concepts_review': get_output_path('yeni_kavram_incelemesi.json'),
    'ontology_data_merged': get_output_path('ontoloji_iliskileri_birlesik.json'),
    'article_topics_raw': get_output_path('makale_konulari_ham.json'),
    'variant_mapping': get_output_path('varyant_eslemesi.json'),
    'variant_review': get_output_path('varyant_incelemesi.json'),
    'verification_log_relations': get_output_path('hiyerarsi_dogrulama_iliski_cikarimi.json'),
    'verification_log_synonyms': get_output_path('hiyerarsi_dogrulama_esanlamli.json'),
    'verification_log_upper': get_output_path('hiyerarsi_dogrulama_ust_konu.json'),
    'semantic_synonyms': get_output_path('anlamsal_esanlamlilar.json'),
}

# Embedding modeli ayarları.
MODEL_CONFIG = {
    'sentence_transformer': 'emrecan/bert-base-turkish-cased-mean-nli-stsb-tr',
    'device': 'cuda' if (TORCH_AVAILABLE and torch.cuda.is_available()) else 'cpu',
}

def _env_bool(name: str, default: bool) -> bool:
    """Ortam değişkenini mantıksal değere çevirir; tanımlı değilse varsayılanı döndürür."""
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() not in ('0', 'false', 'no', 'off', '')


# Kümeleme ve hiyerarşi önerisi ayarları.
CLUSTERING_CONFIG = {
    'algorithm': 'kmeans',
    'min_cluster_size': 10,
    'random_state': 42,
    'n_init': 10,
    'cross_cluster_pass': False,
    'use_hierarchy_priors': _env_bool('USE_HIERARCHY_PRIORS', True),
    'prior_similarity_threshold': float(os.environ.get('PRIOR_SIMILARITY_THRESHOLD', 0.70)),
    'prior_nudge_weight': float(os.environ.get('PRIOR_NUDGE_WEIGHT', 0.0)),
}

# Üst kavram seçimi ayarları.
UPPER_CONCEPT_CONFIG = {
    'enabled': _env_bool('USE_UPPER_CONCEPTS', True),
    'min_articles': int(os.environ.get('UPPER_CONCEPT_MIN_ARTICLES', 2)),
    'similarity_threshold': float(os.environ.get('UPPER_CONCEPT_SIMILARITY_THRESHOLD', 0.70)),
}

# Yazımsal varyant birleştirme ayarları.
VARIANT_CONFIG = {
    'enabled': _env_bool('USE_VARIANT_MERGE', True),
    'auto_levels': [
        lvl.strip() for lvl in
        os.environ.get('VARIANT_AUTO_LEVELS', 'K0,K1,K2,K3,K4,K5a').split(',')
        if lvl.strip()
    ],
    'dictionary': os.environ.get('LABEL_DICTIONARY', 'etiket_sozlugu.json'),
}

# Hiyerarşi doğrulama ve iyileştirme ayarları.
HIERARCHY_REFINEMENT_CONFIG = {
    'verify_priors': _env_bool('VERIFY_PRIORS', True),
    'verify_upper_links': _env_bool('VERIFY_UPPER_LINKS', True),
    'upper_verify_top_k': int(os.environ.get('UPPER_VERIFY_TOP_K', 3)),
    'upper_verify_candidate_threshold': float(
        os.environ.get('UPPER_VERIFY_CANDIDATE_THRESHOLD', 0.60)
    ),
    'upper_verify_max_parents': int(os.environ.get('UPPER_VERIFY_MAX_PARENTS', 1)),
    'verify_batch_size': int(os.environ.get('VERIFY_BATCH_SIZE', 20)),
    'verify_confirm': _env_bool('VERIFY_CONFIRM', True),
    'verifier_writes_related': _env_bool('VERIFIER_WRITES_RELATED', False),
    'verify_on_error': os.environ.get('VERIFY_ON_ERROR', 'drop').strip().lower(),
    'shared_ancestor_fix': _env_bool('SHARED_ANCESTOR_FIX', True),
    'existing_parent_mode': os.environ.get('EXISTING_PARENT_MODE', 'llm').strip().lower(),
    'dedupe_new_uppers': _env_bool('DEDUPE_NEW_UPPERS', True),
    'new_upper_dedupe_threshold': float(os.environ.get('NEW_UPPER_DEDUPE_THRESHOLD', 0.92)),
    'second_layer': _env_bool('SECOND_LAYER', True),
    'second_layer_batch_size': int(os.environ.get('SECOND_LAYER_BATCH_SIZE', 25)),
    'semantic_synonyms': _env_bool('SEMANTIC_SYNONYMS', True),
    'transitive_reduction': _env_bool('TRANSITIVE_REDUCTION', True),
    'reduction_protect_pairwise': _env_bool('REDUCTION_PROTECT_PAIRWISE', True),
    'reduction_require_trusted_path': _env_bool('REDUCTION_REQUIRE_TRUSTED_PATH', False),
    'step6_orphans_only': _env_bool('STEP6_ORPHANS_ONLY', True),
    'synonym_candidates': _env_bool('SYNONYM_CANDIDATES', True),
    'synonym_candidate_threshold': float(os.environ.get('SYNONYM_CANDIDATE_THRESHOLD', 0.85)),
    'synonym_candidate_max': int(os.environ.get('SYNONYM_CANDIDATE_MAX', 300)),
}

# LEGACY_HIERARCHY=1 iken tüm hiyerarşi iyileştirmeleri kapatılır.
if _env_bool('LEGACY_HIERARCHY', False):
    HIERARCHY_REFINEMENT_CONFIG.update({
        'verify_priors': False,
        'verify_upper_links': False,
        'shared_ancestor_fix': False,
        'existing_parent_mode': 'auto',
        'dedupe_new_uppers': False,
        'second_layer': False,
        'semantic_synonyms': False,
        'transitive_reduction': False,
        'reduction_require_trusted_path': False,
        'step6_orphans_only': False,
        'synonym_candidates': False,
    })

# Veri okuma ayarları.
DATA_CONFIG = {
    'csv_separator': ';',
    'default_language': 'tr',
    'encoding': 'utf-8',
}

# Ontoloji ad alanı ve çıktı biçimi.
ONTOLOGY_CONFIG = {
    'namespace': 'http://bilim.ontolojisi.org/turkce#',
    'format': 'turtle',
}

# Günlük (log) ayarları.
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'file': get_output_path('islem_gunlugu.log'),
}

# Kurum adından kurum türünü belirleme kalıpları.
INSTITUTION_TYPE_PATTERNS: list = [
    ("üniversitesi", "Universite"),
    ("universitesi", "Universite"),
    ("üniversite", "Universite"),
    ("university", "Universite"),
    ("unıversıty", "Universite"),
    ("universität", "Universite"),
    ("yüksek teknoloji enstitüsü", "Universite"),
    ("meslek yüksekokulu", "MeslekYuksekokulu"),
    ("myo", "MeslekYuksekokulu"),
    ("yüksekokul", "MeslekYuksekokulu"),
    ("hastane", "Hastane"),
    ("araştırma ve uygulama merkezi", "ArastirmaMerkezi"),
    ("araştırmaları merkezi", "ArastirmaMerkezi"),
    ("araştırma merkezi", "ArastirmaMerkezi"),
    ("tübitak", "ArastirmaMerkezi"),
    ("ulakbim", "ArastirmaMerkezi"),
    ("derneği", "Dernek"),
    ("dernek", "Dernek"),
    ("başkanlığı", "KamuKurumu"),
    ("başkanlık", "KamuKurumu"),
    ("bakanlığı", "KamuKurumu"),
    ("bakanlık", "KamuKurumu"),
    ("müdürlüğü", "KamuKurumu"),
    ("genel müdürlük", "KamuKurumu"),
    ("belediye", "KamuKurumu"),
    ("municipality", "KamuKurumu"),
    ("kütüphanesi", "KamuKurumu"),
]

# Kurum hiyerarşisi (üniversite/fakülte/bölüm) anahtar kelimeleri.
INSTITUTION_HIERARCHY_KEYWORDS: dict = {
    "universite": ["üniversite", "university"],
    "fakulte": ["fakülte", "fakultesi", "faculty"],
    "bolum": ["bölüm", "bölümü", "anabilim dalı", "department"],
    "enstitu": ["enstitü", "enstitüsü", "institute"],
    "myo": ["meslek yüksekokulu", "yüksekokul", "myo"],
}

# Virgülsüz kurum adlarını bölmede kullanılan birim sonu kelimeleri.
INSTITUTION_SPLIT_TERMINATORS: list = [
    "üniversitesi", "üniversite", "university", "unıversıty",
    "fakültesi", "fakülte", "faculty",
    "enstitüsü", "enstitü", "institute",
    "yüksekokulu", "yüksekokul", "myo",
    "bölümü", "bölüm", "department",
    "dalı",
]

# Kurum bilgisinin yok sayıldığı değerler.
INSTITUTION_NULL_VALUES: set = {
    "bir kuruma bağlı değildir",
    "bilinmiyor",
    "yok",
    "",
}
