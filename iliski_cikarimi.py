# iliski_cikarimi.py - Konu etiketleri arasındaki broader/related ilişkilerini kümeleme ve LLM ile çıkarır (4. adım).

import os
import json
import time
from collections import defaultdict, Counter
from typing import List, Dict, Any, Optional, Tuple, Set

import numpy as np
import requests
from openai import OpenAI
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
import hdbscan

from config import (
    API_CONFIG, FILE_PATHS, MODEL_CONFIG,
    CLUSTERING_CONFIG, get_output_path,
    HIERARCHY_REFINEMENT_CONFIG,
)
from utils import (
    load_json_file, save_json_file, logger,
    exponential_backoff, validate_json_response,
    save_run_manifest, build_relationship_schema, relationships_from_llm,
)


RELATIONSHIP_EXTRACTION_SCHEMA: Dict[str, Any] = build_relationship_schema("relationship_extraction")

VALID_REL_TYPES: Set[str] = {"broader", "related"}
HIERARCHICAL_TYPES: Set[str] = {"broader"}


provider = API_CONFIG.get('provider', 'openai')
client: Optional[OpenAI] = None
if provider == 'openai':
    try:
        from apikey import OPENAI_API_KEY
        if not OPENAI_API_KEY or OPENAI_API_KEY == "YOUR_API_KEY_HERE":
            raise ValueError("OpenAI API key not properly configured in apikey.py")
        client = OpenAI(api_key=OPENAI_API_KEY)
        logger.info(f"🔵 Provider: OpenAI | Model: {API_CONFIG.get('model', 'gpt-4o')}")
    except Exception as e:
        client = None
        logger.warning(f"OpenAI client not initialized: {e}")
else:
    base_url = API_CONFIG.get('ollama_base_url')
    model = API_CONFIG.get('ollama_model')
    logger.info(f"🟢 Provider: Ollama | Model: {model} | URL: {base_url}")


class OntologyRelationshipExtractor:
    """Konu etiketlerini kümeleyip LLM ile broader/related ilişkilerini çıkarır."""

    def __init__(self, clustering_algorithm: Optional[str] = None):
        """Kümeleme ayarlarını ve ara veri alanlarını hazırlar."""
        self.clustering_algorithm = clustering_algorithm or CLUSTERING_CONFIG['algorithm']
        self.model: Optional[SentenceTransformer] = None
        self.embeddings = None
        self.labels: List[str] = []
        self.clusters: Dict[int, List[str]] = {}
        self.label_frequencies: Dict[str, int] = {}
        self.evidences: Dict[str, str] = {}
        self.priors: List[Dict[str, Any]] = []
        self.last_injection_count: int = 0
        self.last_injection_skipped_label: int = 0
        self.last_injection_skipped_exists: int = 0
        self.last_injection_skipped_cycle: int = 0
        self.last_prior_verification: Dict[str, int] = {}
        self.last_synonym_screen: Dict[str, Any] = {}
        self.last_nudge_count: int = 0


    def load_labels(self) -> bool:
        """Tekil konu etiketlerini ve sıklıklarını yükler."""
        self.labels = load_json_file(FILE_PATHS['unique_labels']) or []
        if not self.labels:
            logger.error("Failed to load labels")
            return False

        detailed_path = FILE_PATHS['unique_labels'].replace('.json', '_detayi.json')
        detailed = load_json_file(detailed_path)
        if isinstance(detailed, dict):
            freqs = detailed.get('label_frequencies') or {}
            if isinstance(freqs, dict):
                self.label_frequencies = {str(k): int(v) for k, v in freqs.items()}

        logger.info(f"Loaded {len(self.labels)} unique labels")
        return True

    def load_evidences(self) -> Dict[str, str]:
        """Her etiket için makalelerdeki en uzun bağlam (evidence) cümlesini yükler."""
        article_topics_path = FILE_PATHS['article_topics']
        data = load_json_file(article_topics_path) or []

        evidence_map: Dict[str, str] = {}
        for art in data:
            for t in art.get('topics', []) or []:
                if not isinstance(t, dict):
                    continue
                label = (t.get('label') or '').strip().lower()
                evidence = (t.get('evidence') or '').strip()
                if not label or not evidence:
                    continue
                if label not in evidence_map or len(evidence) > len(evidence_map[label]):
                    evidence_map[label] = evidence

        self.evidences = evidence_map
        logger.info(f"Loaded evidences for {len(evidence_map)} labels")
        return evidence_map

    def load_hierarchy_priors(self) -> List[Dict[str, Any]]:
        """Konu çıkarımı aşamasındaki broader/narrower önerilerini yükler."""
        if not CLUSTERING_CONFIG.get('use_hierarchy_priors', False):
            logger.info("Hierarchy priors disabled by config (use_hierarchy_priors=False)")
            self.priors = []
            return []

        article_topics_path = FILE_PATHS['article_topics']
        data = load_json_file(article_topics_path) or []

        threshold = float(CLUSTERING_CONFIG.get('prior_similarity_threshold', 0.70))
        seen: Dict[Tuple[str, str], Dict[str, Any]] = {}

        for art in data:
            for sug in art.get('hierarchy_suggestions', []) or []:
                if not isinstance(sug, dict):
                    continue
                broader = (sug.get('broader') or '').strip().lower()
                narrower = (sug.get('narrower') or '').strip().lower()
                try:
                    similarity = float(sug.get('similarity', 0) or 0)
                except (TypeError, ValueError):
                    similarity = 0.0
                confidence = (sug.get('confidence') or '').strip()

                if not broader or not narrower or broader == narrower:
                    continue
                if similarity < threshold:
                    continue

                pair_key = (broader, narrower)
                prev = seen.get(pair_key)
                if prev is None or similarity > prev['similarity']:
                    seen[pair_key] = {
                        "broader": broader,
                        "narrower": narrower,
                        "similarity": similarity,
                        "confidence": confidence,
                    }

        priors = list(seen.values())
        self.priors = priors
        logger.info(
            f"Loaded {len(priors)} unique hierarchy priors "
            f"(threshold>={threshold}) from {len(data)} articles"
        )
        return priors

    def create_embeddings(self) -> bool:
        """Etiketlerin embedding vektörlerini hesaplar."""
        try:
            logger.info("Initializing sentence transformer model...")
            self.model = SentenceTransformer(
                MODEL_CONFIG['sentence_transformer'],
                device=MODEL_CONFIG['device'],
            )
            logger.info("Creating embeddings for labels...")
            self.embeddings = self.model.encode(
                self.labels, show_progress_bar=True, batch_size=32,
            )
            logger.info(f"Created embeddings with shape: {self.embeddings.shape}")
            return True
        except Exception as e:
            logger.error(f"Failed to create embeddings: {e}")
            return False

    def perform_clustering(self) -> bool:
        """Etiketleri embedding benzerliğine göre kümeler."""
        try:
            num_labels = len(self.labels)

            if self.priors and CLUSTERING_CONFIG.get('use_hierarchy_priors'):
                self.embeddings = self._apply_prior_nudge(self.embeddings, self.priors)
                if self.last_nudge_count > 0:
                    logger.warning(
                        "Embeddings nudged before clustering; cluster boundaries "
                        "may differ from raw embeddings."
                    )
            else:
                self.last_nudge_count = 0

            if self.clustering_algorithm == 'hdbscan':
                logger.info("Performing HDBSCAN clustering...")
                clusterer = hdbscan.HDBSCAN(
                    min_cluster_size=max(2, num_labels // 50),
                    min_samples=2,
                    metric='euclidean',
                    cluster_selection_epsilon=0.0,
                    prediction_data=True,
                )
                cluster_labels = clusterer.fit_predict(self.embeddings)
                noise_count = int(np.sum(cluster_labels == -1))
                if noise_count > 0:
                    logger.warning(f"HDBSCAN found {noise_count} noise points")
                    cluster_labels = self._handle_noise_points(cluster_labels, clusterer)
            else:
                num_clusters = max(1, num_labels // CLUSTERING_CONFIG['min_cluster_size'])
                logger.info(f"Performing KMeans clustering with {num_clusters} clusters...")
                kmeans = KMeans(
                    n_clusters=num_clusters,
                    random_state=CLUSTERING_CONFIG['random_state'],
                    n_init=CLUSTERING_CONFIG['n_init'],
                )
                cluster_labels = kmeans.fit_predict(self.embeddings)

            self.clusters = {}
            for i, label in enumerate(self.labels):
                cid = int(cluster_labels[i])
                self.clusters.setdefault(cid, []).append(label)
            self.clusters = {k: v for k, v in self.clusters.items() if len(v) >= 2}

            logger.info(f"Created {len(self.clusters)} clusters with 2+ items")
            return True
        except Exception as e:
            logger.error(f"Clustering failed: {e}")
            return False

    def _handle_noise_points(
        self, cluster_labels: np.ndarray, clusterer: hdbscan.HDBSCAN
    ) -> np.ndarray:
        """HDBSCAN'ın gürültü olarak işaretlediği etiketleri en yakın kümeye atar."""
        noise_indices = np.where(cluster_labels == -1)[0]
        if len(noise_indices) == 0:
            return cluster_labels

        exemplars = clusterer.exemplars_
        cluster_centers = []
        for cluster_id in range(len(exemplars)):
            if len(exemplars[cluster_id]) > 0:
                center = np.mean(self.embeddings[exemplars[cluster_id]], axis=0)
                cluster_centers.append(center)

        for idx in noise_indices:
            point = self.embeddings[idx]
            distances = [np.linalg.norm(point - center) for center in cluster_centers]
            nearest_cluster = int(np.argmin(distances)) if distances else 0
            cluster_labels[idx] = nearest_cluster
        return cluster_labels


    def _apply_prior_nudge(
        self, embeddings: np.ndarray, priors: List[Dict[str, Any]]
    ) -> np.ndarray:
        """Önerilen hiyerarşi çiftlerinin embedding'lerini birbirine yaklaştırır."""
        nudge_weight = float(CLUSTERING_CONFIG.get('prior_nudge_weight', 0.30))

        if nudge_weight == 0:
            self.last_nudge_count = 0
            logger.info(
                f"Nudge skipped (weight=0); {len(priors)} priors not applied"
            )
            return embeddings

        label_to_idx = {lbl.lower().strip(): i for i, lbl in enumerate(self.labels)}

        nudged = embeddings.copy()
        applied = 0
        skipped_both = 0
        skipped_one = 0

        for prior in priors:
            b_idx = label_to_idx.get(prior['broader'])
            n_idx = label_to_idx.get(prior['narrower'])

            if b_idx is None and n_idx is None:
                skipped_both += 1
                continue
            if b_idx is None or n_idx is None:
                skipped_one += 1
                continue

            mean_vec = (nudged[b_idx] + nudged[n_idx]) / 2.0
            nudged[b_idx] = (1.0 - nudge_weight) * nudged[b_idx] + nudge_weight * mean_vec
            nudged[n_idx] = (1.0 - nudge_weight) * nudged[n_idx] + nudge_weight * mean_vec
            applied += 1

        self.last_nudge_count = applied
        logger.info(
            f"Nudge: {len(priors)} priors, {applied} applied, "
            f"{skipped_both} skipped (both labels not in pool), "
            f"{skipped_one} skipped (one label not in pool); "
            f"weight={nudge_weight}"
        )
        return nudged


    @exponential_backoff
    def extract_relationships_for_cluster(
        self, cluster_labels: List[str]
    ) -> Optional[List[Dict[str, Any]]]:
        """Bir kümedeki etiketler arasındaki ilişkileri LLM ile çıkarır."""
        cluster_with_evidence: List[Tuple[str, str]] = [
            (lbl, self.evidences.get(lbl.lower().strip(), ''))
            for lbl in cluster_labels
        ]
        prompt = self.create_relationship_prompt(cluster_with_evidence)
        provider_local = API_CONFIG.get('provider', 'openai')
        try:
            if provider_local == 'ollama':
                response_text = self._call_ollama(prompt)
            else:
                response_text = self._call_openai(prompt)

            response_data = validate_json_response(response_text)
            return relationships_from_llm(response_data)
        except Exception as e:
            logger.error(f"Failed to extract relationships ({provider_local}): {e}")
            raise

    def _call_ollama(self, prompt: str) -> str:
        """İstemi Ollama sunucusuna gönderir ve yanıt metnini döndürür."""
        base_url = API_CONFIG.get('ollama_base_url')
        model = API_CONFIG.get('ollama_model')
        url = f"{base_url}/api/chat"
        if not hasattr(OntologyRelationshipExtractor, '_logged_ollama'):
            logger.info(f"🟢 Ollama API çağrısı: Model={model}, URL={base_url}")
            OntologyRelationshipExtractor._logged_ollama = True
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Sen kütüphanecilik ve bilgi bilimi alanında uzman, "
                        "W3C SKOS standartlarına hakim bir ontoloji mühendisisin. "
                        "Anlamsal ilişki çıkarımı konusunda deneyimlisin ve "
                        "kontrollü kavram dağarcığı (controlled vocabulary) "
                        "oluşturmaya alışkınsın. Cevaplarını SADECE ve SADECE "
                        "istenen JSON formatında ver."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0},
        }
        resp = requests.post(url, json=payload, timeout=API_CONFIG['timeout'])
        resp.raise_for_status()
        data = resp.json()
        return data.get("message", {}).get("content", "")

    def _call_openai(self, prompt: str) -> str:
        """İstemi OpenAI'ye gönderir ve yanıt metnini döndürür."""
        if client is None:
            raise RuntimeError("OpenAI client not initialized and provider is openai")
        messages = [
            {
                "role": "system",
                "content": (
                    "Sen kütüphanecilik ve bilgi bilimi alanında uzman, "
                    "W3C SKOS standartlarına hakim bir ontoloji mühendisisin. "
                    "Anlamsal ilişki çıkarımı konusunda deneyimlisin ve "
                    "kontrollü kavram dağarcığı (controlled vocabulary) "
                    "oluşturmaya alışkınsın. Cevaplarını SADECE ve SADECE "
                    "istenen JSON formatında ver."
                ),
            },
            {"role": "user", "content": prompt},
        ]

        try:
            response = client.chat.completions.create(
                model=API_CONFIG['model'],
                messages=messages,
                response_format={"type": "json_schema", "json_schema": RELATIONSHIP_EXTRACTION_SCHEMA},
                temperature=0.0,
                timeout=API_CONFIG['timeout'],
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            logger.warning(f"json_schema response_format failed, falling back to json_object: {e}")

        response = client.chat.completions.create(
            model=API_CONFIG['model'],
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.0,
            timeout=API_CONFIG['timeout'],
        )
        return response.choices[0].message.content or ""


    def create_relationship_prompt(
        self, cluster_labels_with_evidence: List[Tuple[str, str]]
    ) -> str:
        """Küme içi broader/related ilişkileri için SKOS uyumlu istemi oluşturur."""
        lines = []
        labels_only: List[str] = []
        for idx, (label, evidence) in enumerate(cluster_labels_with_evidence, 1):
            labels_only.append(label)
            if evidence:
                ev = " ".join(evidence.split())
                if len(ev) > 220:
                    ev = ev[:217] + "..."
                lines.append(f'  {idx}. "{label}"  ⟶ bağlam: "{ev}"')
            else:
                lines.append(f'  {idx}. "{label}"')
        formatted_block = "\n".join(lines)
        labels_json = json.dumps(labels_only, indent=2, ensure_ascii=False)

        return f"""
# ROL
Sen kütüphanecilik ve bilgi bilimi alanında uzman, W3C SKOS standartlarına hakim, deneyimli bir ontoloji mühendisisin. Anlamsal indeksleme ve kontrollü kavram dağarcığı oluşturma konusunda deneyimlisin.

# GÖREV
Aşağıdaki KÜMEDE yer alan konu başlıkları arasında SKOS uyumlu anlamsal ilişkiler kur. Her başlığın yanında, başlığın kaynak akademik metinden alınmış kısa bağlam cümlesi (evidence) verilmiştir; bu bağlamı KARARLARINDA AKTIF KULLAN.

# İLİŞKİ TÜRLERİ (SADECE BU İKİSİ)
1. `broader` — Hiyerarşik 'IS-A' ilişkisi. `broader` listesine yazılır. **YÖN KURALI:** `genel` alanına daha genel kavramı, `ozel` alanına daha özel kavramı yaz (ozel ⊂ genel).
   - "X bir tür Y'dir" → `genel=Y`, `ozel=X`
   - Örnek: `{{"genel": "kütüphaneler", "ozel": "akademik kütüphaneler", "rationale": "..."}}` (akademik kütüphaneler bir tür kütüphanedir)
2. `related` — Hiyerarşik OLMAYAN, simetrik tematik/nedensel bağlantı. Aynı alanda işbirliği yapan kavramlar. `related` listesine yazılır; sıra önemsizdir.
   - Örnek: `{{"kavram_a": "bilgi okuryazarlığı", "kavram_b": "kütüphane hizmetleri", "rationale": "..."}}`

# KARAR TESTİ (her aday ilişki için)
İki kavram (A, B) arasında ilişki düşünürken sırayla şu testleri uygula:
1. **IS-A testi:** "B, A'nın bir türü müdür?" Evet ⟹ `broader` (genel=A, ozel=B). "A, B'nin bir türü müdür?" Evet ⟹ `broader` (genel=B, ozel=A).
2. **Eş-anlamlılık, örtüşme veya yazım varyantı** (tekil/çoğul, bitişik/ayrı yazım, "ve" bağlacı, şapka işareti) varsa ilişkiyi ÜRETME (synonym tipi bu modelde yoktur; bilgi kaybı tercih edilir).
3. **Parça-bütün (part-of) ilişkisi** ⟹ ilişkiyi ÜRETME (mereolojik ilişkiler bu modelde kapsam dışı).
4. **IS-A geçmezse ama bağlam cümlelerinde birlikte/etkileşimli geçiyorlarsa** ⟹ `related`. Araç-amaç, süreç-ürün, neden-sonuç veya bağlam-uygulama ilişkileri broader değildir.
5. **Hiçbiri uymuyorsa** ⟹ ilişki ÜRETME (boş geçmek bilgi uydurmaktan iyidir).

# ÖNCELİK KURALI
Aynı iki kavram çifti için hem broader hem related kurulabiliyorsa **broader'ı tercih et** ve related'ı üretme. (Hiyerarşi her zaman daha bilgilendiricidir.)

# DİĞER KURALLAR
- Sadece KÜMEDEKİ başlıklar arasında ilişki kur. Küme dışı kavram ÜRETME.
- `genel` ve `ozel` alanlarını TERS doldurmak ciddi bir hatadır; `genel` her zaman kapsayan kavramdır.
- Ad içermek tek başına broader gerekçesi DEĞİLDİR (örn. "kütüphane haftası" bir kütüphane türü değildir). Ancak IS-A testini geçiyorsa ve bir kavramın adı diğerininkini içeriyorsa (örn. "toplumsal etkileşim" / "çevrimiçi toplumsal etkileşim"), kısa ve yalın olan genel kavramdır; yönü ters seçme.
- Döngü oluşturma: (A genel, B özel), (B genel, C özel), (C genel, A özel) gibi zincirlerden kaçın.
- Her ilişkide kısa (en fazla 20 kelime) ve **bağlama dayalı** bir `rationale` yaz; mümkünse evidence cümlesindeki bir ifadeye işaret et.
- Şüphede kal: az ama yüksek güvenli ilişkiler, çok ama gürültülü ilişkilere tercih edilir.

# İŞLENECEK KÜME (etiket + bağlam evidence)
{formatted_block}

(Sadece label listesi referansı:
{labels_json}
)

# ÇIKTI FORMATI
Sadece JSON döndür. Hiçbir açıklama, önsöz veya markdown kod bloğu EKLEME. İlk karakter `{{`, son karakter `}}` olmalı.
Biçim: {{"broader": [{{"genel": "...", "ozel": "...", "rationale": "..."}}], "related": [{{"kavram_a": "...", "kavram_b": "...", "rationale": "..."}}]}}
İlişki yoksa ilgili liste boş olur: `[]`.

# JSON ÇIKTIN:
"""

    def create_cross_cluster_prompt(self, representatives: List[str]) -> str:
        """Küme temsilcileri arasındaki ilişkiler için istem oluşturur."""
        formatted_labels = json.dumps(representatives, indent=2, ensure_ascii=False)
        return f"""
# ROL
Sen W3C SKOS ve ontoloji mühendisliğine hakim bir uzmansın.

# GÖREV
Aşağıda farklı kavram kümelerinden seçilmiş üst-düzey temsilci konu başlıkları listesi var.
Bu temsilciler arasında SKOS Core uyumlu üst-düzey ilişkileri kur. Sadece iki tip kullanılabilir:
  - `broader`: `genel` alanı, `ozel` alanından daha genel bir kavramdır (ozel ⊂ genel).
  - `related`: hiyerarşik olmayan, tematik bağlantı (`kavram_a`, `kavram_b`; sıra önemsiz).

# KURALLAR
- Sadece listedeki başlıklar arasında ilişki kur.
- broader yönünü doğru ver: kapsayan kavram `genel`, kapsanan kavram `ozel`.
- Yazım varyantları tek başına (tekil/çoğul, bitişik/ayrı yazım, "ve" bağlacı, şapka) birbirinin üst kavramı değildir; broader üretme.
- Ad içermek tek başına broader gerekçesi DEĞİLDİR (örn. "kütüphane haftası" bir kütüphane türü değildir). Ancak IS-A testini geçiyorsa ve bir kavramın adı diğerininkini içeriyorsa (örn. "toplumsal etkileşim" / "çevrimiçi toplumsal etkileşim"), kısa ve yalın olan genel kavramdır; yönü ters seçme.
- Birlikte anılmak, araç-amaç, süreç-ürün veya bağlam-uygulama ilişkileri broader değildir; IS-A geçmezse related üret.
- Aynı çift için hem broader hem related kurulabiliyorsa broader'ı tercih et.
- Her ilişki için kısa rationale ekle.
- Döngü oluşturma.
- Cevabını SADECE şu JSON formatında ver: {{"broader": [{{"genel": "...", "ozel": "...", "rationale": "..."}}], "related": [{{"kavram_a": "...", "kavram_b": "...", "rationale": "..."}}]}}

# TEMSİLCİLER
{formatted_labels}

# JSON ÇIKTIN:
"""


    def validate_relationships(
        self,
        relationships: List[Dict[str, Any]],
        valid_labels: List[str],
        existing_hier_edges: Optional[Set[Tuple[str, str]]] = None,
    ) -> List[Dict[str, Any]]:
        """LLM'in döndürdüğü ilişkileri doğrular ve temizler."""
        if existing_hier_edges is None:
            existing_hier_edges = set()

        valid_label_set = set(valid_labels)
        valid_relationships: List[Dict[str, Any]] = []
        rationale_required = True

        local_hier_edges = set(existing_hier_edges)

        pair_types: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
        for rel in relationships:
            if all(k in rel for k in ('source', 'target', 'type')):
                pair_types[(rel['source'], rel['target'])].add(rel['type'])

        for rel in relationships:
            if not all(field in rel for field in ('source', 'target', 'type')):
                continue

            rel_type = rel['type']
            source = rel.get('source')
            target = rel.get('target')
            rationale = rel.get('rationale', '')

            if rel_type not in VALID_REL_TYPES:
                logger.warning(f"Invalid relationship type: {rel_type}")
                continue

            if not isinstance(source, str) or not isinstance(target, str):
                continue

            if source not in valid_label_set or target not in valid_label_set:
                logger.warning(
                    f"Relationship references unknown label: {source} -> {target}"
                )
                continue

            if source == target:
                logger.warning(f"Self-relationship detected: {source}")
                continue

            if rationale_required and (not isinstance(rationale, str) or not rationale.strip()):
                logger.warning(f"Empty rationale for {source} -[{rel_type}]-> {target}")
                continue

            pair_type_set = pair_types[(source, target)]
            if pair_type_set & HIERARCHICAL_TYPES and 'related' in pair_type_set:
                logger.warning(
                    f"Conflicting hierarchical+related pair: {source} <-> {target}"
                )

            if rel_type in HIERARCHICAL_TYPES:
                specific, general = target, source

                if self._would_create_cycle(local_hier_edges, specific, general):
                    logger.warning(
                        f"Cycle detected; skipping hierarchical edge: "
                        f"{specific} -> {general}"
                    )
                    continue
                local_hier_edges.add((specific, general))

            valid_relationships.append(rel)

        existing_hier_edges.update(local_hier_edges)
        return valid_relationships

    @staticmethod
    def _would_create_cycle(
        edges: Set[Tuple[str, str]], specific: str, general: str
    ) -> bool:
        """Yeni broader kenarı eklendiğinde hiyerarşide döngü oluşup oluşmayacağını kontrol eder."""
        if specific == general:
            return True
        adj: Dict[str, List[str]] = defaultdict(list)
        for s, g in edges:
            adj[s].append(g)
        visited: Set[str] = set()
        stack = [general]
        while stack:
            node = stack.pop()
            if node == specific:
                return True
            if node in visited:
                continue
            visited.add(node)
            stack.extend(adj.get(node, []))
        return False


    def _inject_missing_priors(
        self,
        existing_relationships: List[Dict[str, Any]],
        global_hier_edges: Set[Tuple[str, str]],
    ) -> List[Dict[str, Any]]:
        """LLM'in bulamadığı yüksek güvenli hiyerarşi önerilerini doğrulayarak ekler."""
        valid_label_set = {lbl.lower().strip() for lbl in self.labels}
        verify = bool(HIERARCHY_REFINEMENT_CONFIG.get('verify_priors'))

        existing_broader: Set[Tuple[str, str]] = set()
        existing_related: Set[frozenset] = set()
        for r in existing_relationships:
            s = (r.get('source') or '').lower().strip()
            t = (r.get('target') or '').lower().strip()
            if r.get('type') == 'broader':
                existing_broader.add((s, t))
            elif r.get('type') == 'related':
                existing_related.add(frozenset((s, t)))

        injected: List[Dict[str, Any]] = []
        candidates: List[Dict[str, Any]] = []
        skipped_label = 0
        skipped_exists = 0
        skipped_cycle = 0

        def _prior_rationale(prior: Dict[str, Any]) -> str:
            """Eklenen öneri için gerekçe metnini oluşturur."""
            return (
                f"Hierarchy prior from topic extraction stage "
                f"(similarity={prior['similarity']:.3f}, "
                f"confidence={prior['confidence']})"
            )

        for prior in self.priors:
            broader = prior['broader']
            narrower = prior['narrower']

            if broader not in valid_label_set or narrower not in valid_label_set:
                skipped_label += 1
                continue

            if (broader, narrower) in existing_broader:
                skipped_exists += 1
                continue

            if verify:
                candidates.append({
                    "general": broader,
                    "specific": narrower,
                    "origin": "prior",
                    "score": round(float(prior['similarity']), 4),
                    "_prior": prior,
                })
                continue

            specific, general = narrower, broader
            if self._would_create_cycle(global_hier_edges, specific, general):
                skipped_cycle += 1
                continue

            injected.append({
                "source": broader,
                "type": "broader",
                "target": narrower,
                "rationale": _prior_rationale(prior),
            })
            global_hier_edges.add((specific, general))
            existing_broader.add((broader, narrower))

        verdict_applied: Counter = Counter()
        if verify and candidates:
            from hiyerarsi_dogrulama import verify_pairs, save_verification_log
            decisions = verify_pairs(candidates, self.evidences, step="iliski_cikarimi")
            on_error = HIERARCHY_REFINEMENT_CONFIG.get('verify_on_error', 'drop')
            for d in decisions:
                prior = d.pop("_prior")
                verdict = d["karar"]
                base = _prior_rationale(prior)
                note = f"{base} | LLM doğrulaması: {verdict} — {d.get('gerekce', '')}"
                d["uygulandi"] = False

                if verdict == "hata" and on_error == "keep":
                    verdict = "broader"
                    note = f"{base} | LLM doğrulaması alınamadı; doğrulanmadan eklendi"

                if verdict in ("broader", "ters"):
                    general, specific = (
                        (d["general"], d["specific"]) if verdict == "broader"
                        else (d["specific"], d["general"])
                    )
                    if (general, specific) in existing_broader:
                        skipped_exists += 1
                        d["uygulama_notu"] = "zaten mevcut"
                        continue
                    if self._would_create_cycle(global_hier_edges, specific, general):
                        skipped_cycle += 1
                        d["uygulama_notu"] = "döngü"
                        continue
                    injected.append({
                        "source": general,
                        "type": "broader",
                        "target": specific,
                        "rationale": note,
                        "dogrulama": d["karar"],
                    })
                    global_hier_edges.add((specific, general))
                    existing_broader.add((general, specific))
                    d["uygulandi"] = True
                    verdict_applied[verdict] += 1
                elif verdict == "related":
                    if not HIERARCHY_REFINEMENT_CONFIG.get('verifier_writes_related'):
                        d["uygulama_notu"] = "related kararı kenar olarak yazılmadı"
                        continue
                    pair = frozenset((d["general"], d["specific"]))
                    if pair in existing_related:
                        d["uygulama_notu"] = "related zaten mevcut"
                        continue
                    injected.append({
                        "source": d["general"],
                        "type": "related",
                        "target": d["specific"],
                        "rationale": note,
                        "dogrulama": "related",
                    })
                    existing_related.add(pair)
                    d["uygulandi"] = True
                    verdict_applied["related"] += 1

            save_verification_log(
                FILE_PATHS['verification_log_relations'], "iliski_cikarimi", decisions
            )
            self.last_prior_verification = {
                **{f"karar.{k}": v for k, v in Counter(x["karar"] for x in decisions).items()},
                **{f"uygulanan.{k}": v for k, v in verdict_applied.items()},
                "aday": len(candidates),
            }

        self.last_injection_count = len(injected)
        self.last_injection_skipped_label = skipped_label
        self.last_injection_skipped_exists = skipped_exists
        self.last_injection_skipped_cycle = skipped_cycle

        logger.info(
            f"Prior injection: {len(self.priors)} priors loaded, "
            f"{len(injected)} added"
            f"{' (LLM-verified: ' + str(dict(verdict_applied)) + ')' if verify else ''}, "
            f"{skipped_label} skipped (label not in pool), "
            f"{skipped_exists} skipped (already exists), "
            f"{skipped_cycle} skipped (would create cycle)"
        )
        return injected


    def _similar_pairs(self, threshold: float) -> List[Tuple[int, int, float]]:
        """Embedding benzerliği eşiğin üzerinde olan tüm etiket çiftlerini döndürür."""
        E = np.asarray(self.embeddings, dtype=np.float32)
        norms = np.linalg.norm(E, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        U = E / norms
        n = len(U)
        out: List[Tuple[int, int, float]] = []
        block = 512
        for start in range(0, n, block):
            S = U[start:start + block] @ U.T
            rows, cols = np.nonzero(S >= threshold)
            for r, c in zip(rows.tolist(), cols.tolist()):
                i = start + r
                if c > i:
                    out.append((i, c, float(S[r, c])))
        return out

    def screen_synonym_candidates(self) -> None:
        """Benzerliği yüksek etiket çiftlerini eşanlamlılık için LLM'e doğrulatır."""
        cfg = HIERARCHY_REFINEMENT_CONFIG
        log_path = FILE_PATHS.get('verification_log_synonyms')
        from hiyerarsi_dogrulama import save_verification_log, verify_pairs
        if not cfg.get('synonym_candidates') or self.embeddings is None or len(self.labels) < 2:
            self.last_synonym_screen = {"enabled": False}
            if log_path:
                save_verification_log(log_path, "esanlamli_taramasi", [])
            return

        threshold = float(cfg.get('synonym_candidate_threshold', 0.85))
        cap = int(cfg.get('synonym_candidate_max', 300))
        calib_floor = min(threshold, 0.80)
        pairs = self._similar_pairs(calib_floor)
        dist = {
            f"cift_cos_ge_{t:.2f}": sum(1 for _, _, v in pairs if v >= t)
            for t in sorted({calib_floor, 0.85, 0.90, 0.95, threshold})
        }
        above = sorted((p for p in pairs if p[2] >= threshold), key=lambda p: (-p[2], p[0], p[1]))
        chosen = above[:cap]

        candidates: List[Dict[str, Any]] = []
        for i, j, v in chosen:
            a, b = self.labels[i], self.labels[j]
            general, specific = sorted((a, b), key=lambda x: (len(x), x))
            candidates.append({
                "general": general, "specific": specific,
                "origin": "esanlamli_taramasi", "score": round(v, 4),
            })
        logger.info(
            f"Eşanlamlı taraması: cosine>={threshold} {len(above)} çift; "
            f"{len(candidates)} aday LLM'e gönderiliyor (üst sınır {cap}) | dağılım {dist}"
        )
        decisions = verify_pairs(candidates, self.evidences, step="esanlamli_taramasi") if candidates else []
        for d in decisions:
            d["uygulandi"] = False
            d["uygulama_notu"] = (
                "K6 adayı (iliski_birlestirme)" if d.get("karar") == "es_anlamli"
                else "yalnız eşanlamlılık taraması; hiyerarşi kararı uygulanmaz"
            )
        if log_path:
            save_verification_log(log_path, "esanlamli_taramasi", decisions)
        self.last_synonym_screen = {
            "enabled": True,
            "esik": threshold,
            "esik_ustu_cift": len(above),
            "aday": len(candidates),
            **dist,
            **{f"karar.{k}": v for k, v in Counter(x["karar"] for x in decisions).items()},
        }


    def extract_all_relationships(self) -> List[Dict[str, Any]]:
        """Tüm kümeler için ilişki çıkarımını yürütür ve sonuçları birleştirir."""
        all_relationships: List[Dict[str, Any]] = []
        global_hier_edges: Set[Tuple[str, str]] = set()
        total_clusters = len(self.clusters)

        logger.info(f"Extracting relationships for {total_clusters} clusters...")

        with tqdm(total=total_clusters, desc="Processing clusters") as pbar:
            for cluster_id, cluster_labels in self.clusters.items():
                if len(cluster_labels) < 2:
                    pbar.update(1)
                    continue
                try:
                    relationships = self.extract_relationships_for_cluster(cluster_labels)
                    if relationships:
                        valid_relationships = self.validate_relationships(
                            relationships, cluster_labels, global_hier_edges
                        )
                        all_relationships.extend(valid_relationships)
                    time.sleep(API_CONFIG['initial_delay'])
                except Exception as e:
                    logger.error(f"Failed to process cluster {cluster_id}: {e}")
                pbar.update(1)

        if CLUSTERING_CONFIG.get('cross_cluster_pass'):
            cross_relationships = self.extract_cross_cluster_relationships(global_hier_edges)
            all_relationships.extend(cross_relationships)

        if self.priors and CLUSTERING_CONFIG.get('use_hierarchy_priors'):
            injected = self._inject_missing_priors(all_relationships, global_hier_edges)
            all_relationships.extend(injected)
            logger.info(f"Injected {len(injected)} hierarchy priors that LLM missed")
        else:
            self.last_injection_count = 0
            self.last_injection_skipped_label = 0
            self.last_injection_skipped_exists = 0
            self.last_injection_skipped_cycle = 0

        all_relationships = self.remove_duplicate_relationships(all_relationships)
        logger.info(f"Extracted {len(all_relationships)} unique relationships")
        return all_relationships

    def extract_cross_cluster_relationships(
        self, global_hier_edges: Set[Tuple[str, str]]
    ) -> List[Dict[str, Any]]:
        """Her kümeden temsilci seçip kümeler arası ilişkileri çıkarır."""
        if not self.clusters:
            return []

        logger.info("Running cross-cluster relationship pass...")

        representatives: List[str] = []
        for cid, members in self.clusters.items():
            if self.label_frequencies:
                ranked = sorted(
                    members,
                    key=lambda lbl: self.label_frequencies.get(lbl, 0),
                    reverse=True,
                )
            else:
                ranked = list(members)
            for lbl in ranked[:3]:
                if lbl not in representatives:
                    representatives.append(lbl)

        if len(representatives) < 2:
            return []

        try:
            prompt = self.create_cross_cluster_prompt(representatives)
            provider_local = API_CONFIG.get('provider', 'openai')
            response_text = (
                self._call_ollama(prompt)
                if provider_local == 'ollama'
                else self._call_openai(prompt)
            )
            response_data = validate_json_response(response_text)
            relationships = relationships_from_llm(response_data)
            return self.validate_relationships(relationships, representatives, global_hier_edges)
        except Exception as e:
            logger.error(f"Cross-cluster pass failed: {e}")
            return []

    @staticmethod
    def remove_duplicate_relationships(
        relationships: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Yinelenen ilişkileri kaldırır."""
        seen: Set[Tuple[str, str, str]] = set()
        unique: List[Dict[str, Any]] = []
        for rel in relationships:
            key = (rel['source'], rel['type'], rel['target'])
            if key not in seen:
                seen.add(key)
                unique.append(rel)
        return unique


    def generate_statistics(self, relationships: List[Dict[str, Any]]) -> Dict[str, Any]:
        """İlişki ve küme istatistiklerini üretir."""
        stats: Dict[str, Any] = {
            'total_relationships': len(relationships),
            'relationship_types': {},
            'most_connected_labels': {},
            'cluster_statistics': {
                'total_clusters': len(self.clusters),
                'avg_cluster_size': float(np.mean([len(c) for c in self.clusters.values()]))
                if self.clusters else 0,
                'max_cluster_size': max([len(c) for c in self.clusters.values()]) if self.clusters else 0,
                'min_cluster_size': min([len(c) for c in self.clusters.values()]) if self.clusters else 0,
            },
        }

        for rel in relationships:
            rel_type = rel['type']
            stats['relationship_types'][rel_type] = stats['relationship_types'].get(rel_type, 0) + 1

        connection_counts: Counter = Counter()
        for rel in relationships:
            connection_counts[rel['source']] += 1
            connection_counts[rel['target']] += 1
        stats['most_connected_labels'] = dict(connection_counts.most_common(10))
        return stats


def main():
    """İlişki çıkarımı adımını çalıştırır ve sonuçları kaydeder."""
    logger.info("Starting ontology relationship extraction...")

    provider_local = API_CONFIG.get('provider', 'openai')
    if provider_local == 'ollama':
        logger.info(
            f"🟢 API Configuration: Provider=Ollama | Model={API_CONFIG.get('ollama_model')} | "
            f"URL={API_CONFIG.get('ollama_base_url')}"
        )
    else:
        logger.info(f"🔵 API Configuration: Provider=OpenAI | Model={API_CONFIG.get('model', 'gpt-4o')}")

    extractor = OntologyRelationshipExtractor()

    if not extractor.load_labels():
        return
    extractor.load_evidences()
    extractor.load_hierarchy_priors()
    if not extractor.create_embeddings():
        return
    if not extractor.perform_clustering():
        return

    relationships = extractor.extract_all_relationships()
    extractor.screen_synonym_candidates()
    stats = extractor.generate_statistics(relationships)

    ontology_data = {
        "labels": extractor.labels,
        "relationships": relationships,
        "statistics": stats,
        "metadata": {
            "clustering_algorithm": extractor.clustering_algorithm,
            "total_labels": len(extractor.labels),
            "total_clusters": len(extractor.clusters),
            "cross_cluster_pass": bool(CLUSTERING_CONFIG.get('cross_cluster_pass')),
            "extraction_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    }

    output_filename = FILE_PATHS['ontology_data']
    if save_json_file(ontology_data, output_filename):
        logger.info(f"Saved ontology data to {output_filename}")

    stats_filename = output_filename.replace('.json', '_istatistikler.json')
    if save_json_file(stats, stats_filename):
        logger.info(f"Saved statistics to {stats_filename}")

    save_run_manifest(
        step_name="iliski_cikarimi",
        input_files=[FILE_PATHS['unique_labels']],
        output_files=[output_filename, stats_filename] + [
            p for p in [FILE_PATHS.get('verification_log_synonyms')]
            if p and os.path.exists(p)
        ],
        counts={
            'total_labels': len(extractor.labels),
            'total_clusters': len(extractor.clusters),
            'total_relationships': len(relationships),
            **{f"type.{k}": v for k, v in stats['relationship_types'].items()},
            'priors_loaded': len(extractor.priors),
            'priors_nudge_applied': extractor.last_nudge_count,
            'priors_injected_post_llm': extractor.last_injection_count,
            'priors_skipped_label_missing': extractor.last_injection_skipped_label,
            'priors_skipped_already_exists': extractor.last_injection_skipped_exists,
            'priors_skipped_cycle': extractor.last_injection_skipped_cycle,
            **{f"prior_dogrulama.{k}": v for k, v in extractor.last_prior_verification.items()},
            **{f"esanlamli_taramasi.{k}": v for k, v in extractor.last_synonym_screen.items()},
        },
        extra_config={
            'clustering_config': CLUSTERING_CONFIG,
            'verify_priors': bool(HIERARCHY_REFINEMENT_CONFIG.get('verify_priors')),
        },
        script="iliski_cikarimi.py",
        notes=(
            "İlişki türleri broader+related ile sınırlı. Promt güçlendirildi "
            "(karar testi, yön kuralı, öncelik kuralı). Etiketler evidence "
            "bağlamı ile zenginleştirildi. Konu çıkarımı aşamasındaki "
            "high-confidence hierarchy priors (similarity>=0.70) LLM sonrası "
            "post-injection ile entegre edildi. Üçlü ablation (off / "
            "nudge=0.30 / nudge=0) sonucu nudge=0 optimal bulundu; varsayılan "
            "değer 0.0 olarak ayarlandı (env: USE_HIERARCHY_PRIORS, "
            "PRIOR_SIMILARITY_THRESHOLD, PRIOR_NUDGE_WEIGHT)."
        ),
    )

    print("\n=== Relationship Extraction Summary ===")
    print(f"Total labels: {len(extractor.labels)}")
    print(f"Total clusters: {len(extractor.clusters)}")
    print(f"Total relationships: {len(relationships)}")
    print(f"\nRelationship types:")
    for rel_type, count in stats['relationship_types'].items():
        print(f"  - {rel_type}: {count}")
    print(f"\nMost connected labels:")
    for label, count in list(stats['most_connected_labels'].items())[:5]:
        print(f"  - {label}: {count} connections")


if __name__ == "__main__":
    main()
