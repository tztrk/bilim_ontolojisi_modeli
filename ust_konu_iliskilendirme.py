# ust_konu_iliskilendirme.py - Üst kavram katmanını seçer ve alt-üst hiyerarşi bağlantılarını kurar (5. adım).

import json
import os
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import requests
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from config import (
    API_CONFIG, FILE_PATHS, MODEL_CONFIG, UPPER_CONCEPT_CONFIG,
    HIERARCHY_REFINEMENT_CONFIG,
)
from utils import (
    load_json_file, save_json_file, logger,
    exponential_backoff, validate_json_response,
    save_run_manifest, build_relationship_schema, relationships_from_llm,
)


RELATIONSHIP_EXTRACTION_SCHEMA: Dict[str, Any] = build_relationship_schema(
    "upper_concept_relationship_extraction"
)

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


def _would_create_cycle(
    edges: Set[Tuple[str, str]], specific: str, general: str
) -> bool:
    """Yeni broader kenarı eklendiğinde hiyerarşide döngü oluşup oluşmayacağını kontrol eder."""
    if specific == general:
        return True
    adj: Dict[str, List[str]] = {}
    for s, g in edges:
        adj.setdefault(s, []).append(g)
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


class UpperConceptClusterer:
    """Üst kavramları seçip üst-üst ve alt-üst hiyerarşi bağlantılarını kurar."""

    def __init__(self):
        """Girdi ve ara veri alanlarını hazırlar."""
        self.model: Optional[SentenceTransformer] = None
        self.articles: List[Dict[str, Any]] = []
        self.alt_labels: List[str] = []
        self.upper_concepts: List[str] = []
        self.upper_frequencies: Dict[str, int] = {}
        self.alt_only_labels: List[str] = []
        self.embeddings: Optional[np.ndarray] = None
        self.label_to_idx: Dict[str, int] = {}

        self.candidate_pool_size: int = 0
        self.skipped_new_labels: int = 0
        self.last_upper_upper_broader: int = 0
        self.last_upper_upper_related: int = 0
        self.last_alt_ust_added: int = 0
        self.last_alt_ust_unmatched: int = 0
        self.last_alt_ust_duplicate: int = 0
        self.last_alt_ust_verification: Dict[str, int] = {}


    def load_inputs(self) -> bool:
        """Makale konularını ve tekil etiketleri yükler."""
        self.articles = load_json_file(FILE_PATHS['article_topics']) or []
        self.alt_labels = load_json_file(FILE_PATHS['unique_labels']) or []
        if not self.articles or not self.alt_labels:
            logger.error("Missing inputs: articles or unique_labels")
            return False
        logger.info(
            f"Loaded {len(self.articles)} articles and "
            f"{len(self.alt_labels)} unique labels"
        )
        return True


    def select_upper_concepts(self) -> List[str]:
        """Üst kavram ve alt disiplin eksenlerinde yeterince sık geçen etiketleri üst kavram olarak seçer."""
        min_n = int(UPPER_CONCEPT_CONFIG.get('min_articles', 2))
        freq: Counter = Counter()

        for art in self.articles:
            cands = art.get('candidates') or {}
            seen_in_article: Set[str] = set()
            for axis in ('ust_kavram', 'alt_disiplin'):
                for c in cands.get(axis, []) or []:
                    if not isinstance(c, dict):
                        continue
                    lbl = (c.get('label') or '').strip().lower()
                    if not lbl or lbl in seen_in_article:
                        continue
                    seen_in_article.add(lbl)
                    freq[lbl] += 1

        candidate_pool = {lbl for lbl, c in freq.items() if c >= min_n}
        self.candidate_pool_size = len(candidate_pool)

        alt_set = {lbl.lower().strip() for lbl in self.alt_labels}
        upper = sorted(candidate_pool & alt_set, key=lambda x: (-freq[x], x))

        self.skipped_new_labels = len(candidate_pool - alt_set)
        self.upper_concepts = upper
        self.upper_frequencies = {lbl: int(freq[lbl]) for lbl in upper}

        upper_set = set(upper)
        self.alt_only_labels = [
            lbl for lbl in self.alt_labels if lbl.lower().strip() not in upper_set
        ]

        logger.info(
            f"Upper concept selection (N≥{min_n}): "
            f"{self.candidate_pool_size} candidates, "
            f"{len(upper)} kept (in label pool), "
            f"{self.skipped_new_labels} skipped (MMR-excluded, not added)"
        )
        return upper


    def create_embeddings(self) -> bool:
        """Etiketlerin embedding vektörlerini hesaplar."""
        try:
            logger.info("Initializing sentence transformer model...")
            self.model = SentenceTransformer(
                MODEL_CONFIG['sentence_transformer'],
                device=MODEL_CONFIG['device'],
            )
            self.embeddings = self.model.encode(
                self.alt_labels, batch_size=32, show_progress_bar=True
            )
            self.label_to_idx = {
                lbl.lower().strip(): i for i, lbl in enumerate(self.alt_labels)
            }
            logger.info(f"Created embeddings with shape: {self.embeddings.shape}")
            return True
        except Exception as e:
            logger.error(f"Failed to create embeddings: {e}")
            return False


    def create_upper_concept_prompt(self) -> str:
        """Üst kavramlar arası ilişkiler için LLM istemini oluşturur."""
        lines = []
        for i, lbl in enumerate(self.upper_concepts, 1):
            n = self.upper_frequencies.get(lbl, 0)
            lines.append(f'  {i}. "{lbl}" (N={n})')
        formatted_block = "\n".join(lines)
        labels_json = json.dumps(self.upper_concepts, indent=2, ensure_ascii=False)

        return f"""
# ROL
Sen W3C SKOS ve bilgi bilimi alanında uzman bir ontoloji mühendisisin. Bilim-bilgi-belge-arşiv alanının üst-düzey disiplin ve kavram haritasını çıkarmakta deneyimlisin.

# GÖREV
Aşağıda akademik yayın havuzundan türetilmiş üst-düzey kavramlar ve disiplinler listesi bulunuyor. Bu kavramlar TÜM YAYIN HAVUZUNUN ÖZETİDİR — her biri en az 2 farklı yayında geçmiş, kontrollü kavram dağarcığının en üst seviyesini temsil eder. Yanlarındaki (N=...) değeri, kaç farklı yayında geçtiklerini gösterir. N yalnızca kavramın yaygınlığını gösterir; kavramın genel ya da özel olduğunu belirtmez.
Senin görevin SADECE bu üst kavramlar arasında SKOS Core uyumlu ilişkiler kurmak.

# ÜST-SEVİYE ÖZGÜN BAĞLAM
Bu seviyede:
  - İlişkiler GENİŞ KAPSAMLI olur. Üst seviyede disiplin-disiplin ilişkilerini değerlendir (örn. "bilgi ve belge yönetimi" broader "kütüphanecilik").
  - related ilişkileri kardeş disiplinler arasında olur (örn. "arşivcilik" related "müzecilik").
  - Hiçbir broader/related kuramazsan kavramı boş geç — üst seviyede AZ ama DOĞRU ilişki tercih edilir.

# İLİŞKİ TÜRLERİ (SADECE BU İKİSİ)
1. `broader` — A daha geniş bir disiplin/kavram alanı, B onun alt alanı. `broader` listesine yazılır. **YÖN KURALI:** genel=A (geniş), ozel=B (özel).
   ÖRNEK: {{"genel":"bilgi ve belge yönetimi","ozel":"kütüphanecilik","rationale":"..."}}
2. `related` — Hiyerarşik olmayan, kardeş/komşu disiplin ilişkisi. `related` listesine yazılır; sıra önemsizdir.
   ÖRNEK: {{"kavram_a":"arşivcilik","kavram_b":"belge yönetimi","rationale":"..."}}

# KARAR TESTİ
1. IS-A: "B, A'nın bir alt-alanı/türü müdür?" → broader (genel=A, ozel=B).
2. Kardeşlik veya yöntem paylaşımı: → related.
3. Yazım varyantı (tekil/çoğul, bitişik/ayrı yazım, "ve" bağlacı, şapka) → ilişki üretme.
4. Şüphe → ilişki üretme.

# YÖN KURALI
broader'da `genel` kapsayan (daha geniş), `ozel` kapsanan (daha özel) kavramdır. TERS YAZMAK ciddi hatadır. Yönü N değerine göre değil, kavramların anlamına göre belirle.

# ÖNCELİK
Aynı çift için hem broader hem related kurulabiliyorsa broader'ı tercih et.

# DİĞER KURALLAR
- Sadece listedeki kavramlar arasında ilişki kur. Liste dışı kavram ÜRETME.
- Ad içermek tek başına broader gerekçesi DEĞİLDİR (örn. "kütüphane haftası" bir kütüphane türü değildir). Ancak IS-A testini geçiyorsa ve bir kavramın adı diğerininkini içeriyorsa (örn. "toplumsal etkileşim" / "çevrimiçi toplumsal etkileşim"), kısa ve yalın olan genel kavramdır; yönü ters seçme.
- Birlikte anılmak, araç-amaç, süreç-ürün veya bağlam-uygulama ilişkileri broader değildir.
- Döngü oluşturma: (A genel, B özel), (B genel, C özel), (C genel, A özel) kabul edilemez.
- Her ilişkide kısa (en fazla 20 kelime) rationale yaz.
- Şüphede kal: az ama yüksek güvenli ilişkiler tercih edilir.

# ÜST-KAVRAM LİSTESİ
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

    @exponential_backoff
    def extract_upper_relationships(self) -> List[Dict[str, Any]]:
        """Üst kavramlar arasındaki broader/related ilişkilerini LLM ile çıkarır."""
        if len(self.upper_concepts) < 2:
            logger.warning("Upper concept pool too small for LLM call")
            return []
        prompt = self.create_upper_concept_prompt()
        provider_local = API_CONFIG.get('provider', 'openai')
        try:
            if provider_local == 'ollama':
                response_text = self._call_ollama(prompt)
            else:
                response_text = self._call_openai(prompt)
            data = validate_json_response(response_text)
            return relationships_from_llm(data)
        except Exception as e:
            logger.error(f"Failed to extract upper-concept relationships: {e}")
            raise

    def _call_ollama(self, prompt: str) -> str:
        """İstemi Ollama sunucusuna gönderir ve yanıt metnini döndürür."""
        base_url = API_CONFIG.get('ollama_base_url')
        model = API_CONFIG.get('ollama_model')
        url = f"{base_url}/api/chat"
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Sen kütüphanecilik ve bilgi bilimi alanında uzman, "
                        "W3C SKOS standartlarına hakim bir ontoloji mühendisisin. "
                        "Üst-düzey disiplin ve kavram haritalaması konusunda "
                        "deneyimlisin. Cevaplarını SADECE istenen JSON formatında ver."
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
                    "Üst-düzey disiplin ve kavram haritalaması konusunda "
                    "deneyimlisin. Cevaplarını SADECE istenen JSON formatında ver."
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


    def validate_upper_relationships(
        self,
        relationships: List[Dict[str, Any]],
        existing_hier_edges: Set[Tuple[str, str]],
    ) -> List[Dict[str, Any]]:
        """Üst kavram ilişkilerini doğrular ve döngü oluşturanları eler."""
        upper_set = set(self.upper_concepts)
        local_edges = set(existing_hier_edges)
        valid: List[Dict[str, Any]] = []

        for rel in relationships:
            if not all(k in rel for k in ('source', 'target', 'type')):
                continue
            rtype = rel['type']
            src = rel.get('source')
            tgt = rel.get('target')
            rat = rel.get('rationale', '')

            if rtype not in VALID_REL_TYPES:
                logger.warning(f"Upper LLM invalid type: {rtype}")
                continue
            if not isinstance(src, str) or not isinstance(tgt, str):
                continue
            if src not in upper_set or tgt not in upper_set:
                logger.warning(f"Upper LLM unknown label: {src} -> {tgt}")
                continue
            if src == tgt:
                continue
            if not isinstance(rat, str) or not rat.strip():
                logger.warning(f"Upper LLM empty rationale: {src} -[{rtype}]-> {tgt}")
                continue

            if rtype in HIERARCHICAL_TYPES:
                specific, general = tgt, src
                if _would_create_cycle(local_edges, specific, general):
                    logger.warning(
                        f"Upper LLM cycle; skipping: {specific} -> {general}"
                    )
                    continue
                local_edges.add((specific, general))

            valid.append(rel)

        existing_hier_edges.update(local_edges)
        return valid


    def build_alt_ust_links(
        self,
        existing_relationships: List[Dict[str, Any]],
        existing_hier_edges: Set[Tuple[str, str]],
    ) -> List[Dict[str, Any]]:
        """Alt etiketleri embedding benzerliğiyle en yakın üst kavrama bağlar."""
        if self.embeddings is None:
            logger.error("Embeddings not initialized")
            return []
        if not self.upper_concepts or not self.alt_only_labels:
            return []

        if HIERARCHY_REFINEMENT_CONFIG.get('verify_upper_links'):
            return self.build_verified_alt_ust_links(
                existing_relationships, existing_hier_edges
            )

        sim_threshold = float(UPPER_CONCEPT_CONFIG.get('similarity_threshold', 0.70))

        upper_indices = [
            self.label_to_idx[u.lower().strip()]
            for u in self.upper_concepts
            if u.lower().strip() in self.label_to_idx
        ]
        if not upper_indices:
            logger.error("Upper concepts not found in embedding index")
            return []
        upper_emb = self.embeddings[upper_indices]
        upper_norm = upper_emb / np.maximum(
            np.linalg.norm(upper_emb, axis=1, keepdims=True), 1e-12
        )

        existing_broader_pairs: Set[Tuple[str, str]] = set()
        for r in existing_relationships:
            if r.get('type') == 'broader':
                s = (r.get('source') or '').lower().strip()
                t = (r.get('target') or '').lower().strip()
                existing_broader_pairs.add((s, t))

        injected: List[Dict[str, Any]] = []
        unmatched = 0
        duplicate = 0

        for alt in self.alt_only_labels:
            alt_key = alt.lower().strip()
            alt_idx = self.label_to_idx.get(alt_key)
            if alt_idx is None:
                continue
            v = self.embeddings[alt_idx]
            v_norm = v / max(np.linalg.norm(v), 1e-12)
            sims = upper_norm @ v_norm
            best_pos = int(np.argmax(sims))
            best_sim = float(sims[best_pos])
            if best_sim < sim_threshold:
                unmatched += 1
                continue
            upper_label = self.upper_concepts[best_pos]
            pair = (upper_label.lower().strip(), alt_key)
            if pair in existing_broader_pairs:
                duplicate += 1
                continue
            specific, general = alt_key, upper_label.lower().strip()
            if _would_create_cycle(existing_hier_edges, specific, general):
                continue
            existing_hier_edges.add((specific, general))
            existing_broader_pairs.add(pair)
            injected.append({
                "source": upper_label,
                "type": "broader",
                "target": alt,
                "rationale": (
                    f"Upper-concept similarity link "
                    f"(cosine={best_sim:.3f}, upper N={self.upper_frequencies.get(upper_label, 0)})"
                ),
            })

        self.last_alt_ust_added = len(injected)
        self.last_alt_ust_unmatched = unmatched
        self.last_alt_ust_duplicate = duplicate

        logger.info(
            f"Alt→üst links: {len(self.alt_only_labels)} alt-only labels, "
            f"{len(injected)} added, "
            f"{duplicate} skipped (already broader), "
            f"{unmatched} unmatched (sim<{sim_threshold})"
        )
        return injected


    def build_verified_alt_ust_links(
        self,
        existing_relationships: List[Dict[str, Any]],
        existing_hier_edges: Set[Tuple[str, str]],
    ) -> List[Dict[str, Any]]:
        """Alt etiketler için en benzer üst kavram adaylarını seçip LLM ile doğrulatır."""
        from hiyerarsi_dogrulama import load_evidences, save_verification_log, verify_pairs

        cfg = HIERARCHY_REFINEMENT_CONFIG
        top_k = max(1, int(cfg.get('upper_verify_top_k', 3)))
        cand_thr = float(cfg.get('upper_verify_candidate_threshold', 0.60))
        max_parents = max(1, int(cfg.get('upper_verify_max_parents', 1)))
        on_error = cfg.get('verify_on_error', 'drop')

        upper_indices = [
            self.label_to_idx[u.lower().strip()]
            for u in self.upper_concepts
            if u.lower().strip() in self.label_to_idx
        ]
        upper_labels = [
            u for u in self.upper_concepts if u.lower().strip() in self.label_to_idx
        ]
        if not upper_indices:
            logger.error("Upper concepts not found in embedding index")
            return []
        upper_emb = self.embeddings[upper_indices]
        upper_norm = upper_emb / np.maximum(
            np.linalg.norm(upper_emb, axis=1, keepdims=True), 1e-12
        )

        existing_broader_pairs: Set[Tuple[str, str]] = set()
        existing_related: Set[frozenset] = set()
        for r in existing_relationships:
            s = (r.get('source') or '').lower().strip()
            t = (r.get('target') or '').lower().strip()
            if r.get('type') == 'broader':
                existing_broader_pairs.add((s, t))
            elif r.get('type') == 'related':
                existing_related.add(frozenset((s, t)))

        candidates: List[Dict[str, Any]] = []
        unmatched = 0
        duplicate = 0
        for alt in self.alt_only_labels:
            alt_key = alt.lower().strip()
            alt_idx = self.label_to_idx.get(alt_key)
            if alt_idx is None:
                continue
            v = self.embeddings[alt_idx]
            v_norm = v / max(np.linalg.norm(v), 1e-12)
            sims = upper_norm @ v_norm
            order = np.argsort(-sims)[:top_k]
            found = 0
            for pos in order:
                sim = float(sims[int(pos)])
                if sim < cand_thr:
                    break
                upper_label = upper_labels[int(pos)]
                ukey = upper_label.lower().strip()
                if (ukey, alt_key) in existing_broader_pairs or (alt_key, ukey) in existing_broader_pairs:
                    duplicate += 1
                    found += 1
                    continue
                candidates.append({
                    "general": upper_label,
                    "specific": alt,
                    "origin": "upper_sim",
                    "score": round(sim, 4),
                })
                found += 1
            if found == 0:
                unmatched += 1

        evidences = load_evidences(self.articles)
        decisions = verify_pairs(candidates, evidences, step="ust_konu_iliskilendirme") if candidates else []

        decisions.sort(key=lambda d: (d["specific"], -float(d.get("score") or 0)))
        injected: List[Dict[str, Any]] = []
        parents_added: Counter = Counter()
        applied: Counter = Counter()
        for d in decisions:
            verdict = d["karar"]
            d["uygulandi"] = False
            upper_label, alt = d["general"], d["specific"]
            ukey, akey = upper_label.lower().strip(), alt.lower().strip()
            base = (
                f"Upper-concept similarity link (cosine={float(d['score']):.3f}, "
                f"upper N={self.upper_frequencies.get(upper_label, 0)})"
            )
            note = f"{base} | LLM doğrulaması: {verdict} — {d.get('gerekce', '')}"
            if verdict == "hata" and on_error == "keep":
                verdict = "broader"
                note = f"{base} | LLM doğrulaması alınamadı; doğrulanmadan eklendi"

            if verdict == "broader":
                if parents_added[akey] >= max_parents:
                    d["uygulama_notu"] = f"alt başına üst sınırı ({max_parents}) dolu"
                    continue
                general, specific, src, tgt = ukey, akey, upper_label, alt
            elif verdict == "ters":
                general, specific, src, tgt = akey, ukey, alt, upper_label
            elif verdict == "related":
                if not cfg.get('verifier_writes_related'):
                    d["uygulama_notu"] = "related kararı kenar olarak yazılmadı"
                    continue
                pair = frozenset((ukey, akey))
                if pair in existing_related:
                    d["uygulama_notu"] = "related zaten mevcut"
                    continue
                existing_related.add(pair)
                injected.append({
                    "source": upper_label, "type": "related", "target": alt,
                    "rationale": note, "dogrulama": "related",
                })
                d["uygulandi"] = True
                applied["related"] += 1
                continue
            else:
                continue

            if (general, specific) in existing_broader_pairs:
                d["uygulama_notu"] = "zaten mevcut"
                continue
            if _would_create_cycle(existing_hier_edges, specific, general):
                d["uygulama_notu"] = "döngü"
                continue
            existing_hier_edges.add((specific, general))
            existing_broader_pairs.add((general, specific))
            injected.append({
                "source": src, "type": "broader", "target": tgt,
                "rationale": note, "dogrulama": d["karar"],
            })
            if verdict == "broader":
                parents_added[akey] += 1
            d["uygulandi"] = True
            applied[verdict] += 1

        if decisions:
            save_verification_log(
                FILE_PATHS['verification_log_upper'], "ust_konu_iliskilendirme", decisions
            )

        self.last_alt_ust_added = sum(1 for r in injected if r["type"] == "broader")
        self.last_alt_ust_unmatched = unmatched
        self.last_alt_ust_duplicate = duplicate
        self.last_alt_ust_verification = {
            "aday": len(candidates),
            **{f"karar.{k}": v for k, v in Counter(x["karar"] for x in decisions).items()},
            **{f"uygulanan.{k}": v for k, v in applied.items()},
        }
        logger.info(
            f"Alt→üst links (LLM-verified): {len(self.alt_only_labels)} alt-only labels, "
            f"{len(candidates)} candidates (top-{top_k}, cos>={cand_thr}), "
            f"applied={dict(applied)}, {duplicate} skipped (already broader), "
            f"{unmatched} labels without candidate"
        )
        return injected


def main():
    """Üst kavram ilişkilendirme adımını çalıştırır."""
    if not UPPER_CONCEPT_CONFIG.get('enabled', True):
        logger.info("Upper concept clustering disabled (USE_UPPER_CONCEPTS=0); skipping step.")
        save_json_file(
            {
                "skipped": True,
                "reason": "USE_UPPER_CONCEPTS=0",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            FILE_PATHS['upper_concept_manifest'],
        )
        return

    logger.info("Starting upper concept clustering (Yol B)...")
    extractor = UpperConceptClusterer()

    if not extractor.load_inputs():
        return
    extractor.select_upper_concepts()
    if len(extractor.upper_concepts) < 2:
        logger.warning(
            f"Upper concept pool size {len(extractor.upper_concepts)} < 2; "
            f"skipping LLM call and alt→üst linking."
        )
        save_json_file(
            {
                "skipped": True,
                "reason": "Upper pool < 2",
                "candidate_pool_size": extractor.candidate_pool_size,
                "upper_concept_count": len(extractor.upper_concepts),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            FILE_PATHS['upper_concept_manifest'],
        )
        return
    if not extractor.create_embeddings():
        return

    ontology = load_json_file(FILE_PATHS['ontology_data']) or {}
    existing_rels: List[Dict[str, Any]] = ontology.get('relationships', []) or []
    hier_edges: Set[Tuple[str, str]] = set()
    for r in existing_rels:
        if r.get('type') == 'broader':
            s = (r.get('source') or '').lower().strip()
            t = (r.get('target') or '').lower().strip()
            if s and t:
                hier_edges.add((t, s))

    raw_upper_rels = extractor.extract_upper_relationships()
    validated_upper = extractor.validate_upper_relationships(raw_upper_rels, hier_edges)
    broader_count = sum(1 for r in validated_upper if r['type'] == 'broader')
    related_count = sum(1 for r in validated_upper if r['type'] == 'related')
    extractor.last_upper_upper_broader = broader_count
    extractor.last_upper_upper_related = related_count
    logger.info(
        f"Upper-upper LLM: {len(raw_upper_rels)} raw → "
        f"{len(validated_upper)} validated "
        f"(broader={broader_count}, related={related_count})"
    )

    merged_rels = list(existing_rels) + validated_upper
    alt_ust_links = extractor.build_alt_ust_links(merged_rels, hier_edges)
    merged_rels.extend(alt_ust_links)

    seen: Set[Tuple[str, str, str]] = set()
    unique_rels: List[Dict[str, Any]] = []
    for r in merged_rels:
        key = (r['source'], r['type'], r['target'])
        if key not in seen:
            seen.add(key)
            unique_rels.append(r)

    ontology['relationships'] = unique_rels
    ontology['upper_concept_labels'] = extractor.upper_concepts
    metadata = ontology.get('metadata', {}) or {}
    metadata.update({
        'upper_concept_count': len(extractor.upper_concepts),
        'upper_concept_candidate_pool_size': extractor.candidate_pool_size,
        'upper_concept_skipped_new_labels': extractor.skipped_new_labels,
        'upper_concept_min_articles': int(UPPER_CONCEPT_CONFIG.get('min_articles', 2)),
        'upper_concept_similarity_threshold': float(
            UPPER_CONCEPT_CONFIG.get('similarity_threshold', 0.70)
        ),
        'hierarchy_layers': 2,
        'upper_link_verification': bool(HIERARCHY_REFINEMENT_CONFIG.get('verify_upper_links')),
        'upper_link_verification_counts': extractor.last_alt_ust_verification,
        'upper_concept_timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    type_counts: Dict[str, int] = {}
    for r in unique_rels:
        type_counts[r['type']] = type_counts.get(r['type'], 0) + 1
    if 'statistics' in ontology and isinstance(ontology['statistics'], dict):
        ontology['statistics']['relationship_types'] = type_counts
        ontology['statistics']['total_relationships'] = len(unique_rels)
    ontology['metadata'] = metadata

    save_json_file(ontology, FILE_PATHS['ontology_data'])
    logger.info(
        f"Merged into {FILE_PATHS['ontology_data']}: "
        f"{len(unique_rels)} total relationships "
        f"(broader={type_counts.get('broader', 0)}, related={type_counts.get('related', 0)})"
    )

    upper_manifest = {
        "upper_concept_count": len(extractor.upper_concepts),
        "upper_concept_labels": extractor.upper_concepts,
        "upper_concept_frequencies": extractor.upper_frequencies,
        "upper_concept_candidate_pool_size": extractor.candidate_pool_size,
        "upper_concept_skipped_new_labels": extractor.skipped_new_labels,
        "alt_only_label_count": len(extractor.alt_only_labels),
        "upper_concept_relationships_broader": broader_count,
        "upper_concept_relationships_related": related_count,
        "alt_ust_baglantilari": extractor.last_alt_ust_added,
        "alt_ust_eslesmeyen": extractor.last_alt_ust_unmatched,
        "alt_ust_duplicate_skipped": extractor.last_alt_ust_duplicate,
        "alt_ust_coverage_pct": (
            round(100.0 * extractor.last_alt_ust_added /
                  max(1, len(extractor.alt_only_labels)), 2)
        ),
        "config": {
            "min_articles": int(UPPER_CONCEPT_CONFIG.get('min_articles', 2)),
            "similarity_threshold": float(
                UPPER_CONCEPT_CONFIG.get('similarity_threshold', 0.70)
            ),
        },
        "extraction_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_json_file(upper_manifest, FILE_PATHS['upper_concept_manifest'])
    logger.info(f"Saved upper concept manifest: {FILE_PATHS['upper_concept_manifest']}")

    save_run_manifest(
        step_name="ust_konu_iliskilendirme",
        input_files=[FILE_PATHS['article_topics'], FILE_PATHS['unique_labels'],
                     FILE_PATHS['ontology_data']],
        output_files=[FILE_PATHS['ontology_data'], FILE_PATHS['upper_concept_manifest']],
        counts={
            'upper_concept_count': len(extractor.upper_concepts),
            'upper_concept_skipped_new_labels': extractor.skipped_new_labels,
            'upper_upper_broader': broader_count,
            'upper_upper_related': related_count,
            'alt_ust_baglantilari': extractor.last_alt_ust_added,
            'alt_ust_eslesmeyen': extractor.last_alt_ust_unmatched,
            'alt_ust_duplicate_skipped': extractor.last_alt_ust_duplicate,
            **{f"alt_ust_dogrulama.{k}": v for k, v in extractor.last_alt_ust_verification.items()},
            'merged_total_relationships': len(unique_rels),
            **{f"type.{k}": v for k, v in type_counts.items()},
        },
        extra_config={'upper_concept_config': UPPER_CONCEPT_CONFIG},
        script="ust_konu_iliskilendirme.py",
        notes=(
            "Yol B — iki katmanlı SKOS hiyerarşisi. Üst kavramlar mevcut "
            "etiket havuzundan seçildi (MMR'ca elenmiş etiketler eklenmedi). "
            "Tek LLM çağrısıyla üst-üst broader/related, cosine similarity ile "
            "alt-üst broader bağlantıları kuruldu. labels alanı 156 olarak "
            "korundu. (env: USE_UPPER_CONCEPTS, UPPER_CONCEPT_MIN_ARTICLES, "
            "UPPER_CONCEPT_SIMILARITY_THRESHOLD)"
        ),
    )

    print("\n=== Upper Concept Clustering Summary ===")
    print(f"Upper concepts: {len(extractor.upper_concepts)}  "
          f"(from {extractor.candidate_pool_size} candidates, "
          f"{extractor.skipped_new_labels} MMR-excluded)")
    print(f"Upper-upper LLM: broader={broader_count}, related={related_count}")
    print(f"Alt→üst links: {extractor.last_alt_ust_added} added, "
          f"{extractor.last_alt_ust_unmatched} unmatched "
          f"({upper_manifest['alt_ust_coverage_pct']}% coverage)")
    print(f"Merged total relationships: {len(unique_rels)} "
          f"(broader={type_counts.get('broader', 0)}, "
          f"related={type_counts.get('related', 0)})")


if __name__ == "__main__":
    main()
