"""Yapısal sorgulama, algoritmik skorlama ve MMR seçimiyle yayınlardan konu başlığı çıkarır (1. adım)."""

import sys
import json
from typing import List, Dict, Optional, Any, Tuple

import numpy as np
import pandas as pd
import requests
from openai import OpenAI
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

from config import API_CONFIG, FILE_PATHS, DATA_CONFIG, MODEL_CONFIG, get_output_path
from utils import (
    logger,
    exponential_backoff,
    validate_json_response,
    save_json_file,
    save_run_manifest,
)


CANDIDATE_SCHEMA: Dict[str, Any] = {
    "name": "candidate_extraction",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "candidates": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "ana_konu": {
                        "type": "array",
                        "maxItems": 3,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "label": {"type": "string"},
                                "evidence": {"type": "string"},
                            },
                            "required": ["label", "evidence"],
                        },
                    },
                    "ikincil_konular": {
                        "type": "array",
                        "maxItems": 3,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "label": {"type": "string"},
                                "evidence": {"type": "string"},
                            },
                            "required": ["label", "evidence"],
                        },
                    },
                    "kesisim_alani": {
                        "type": "array",
                        "maxItems": 2,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "label": {"type": "string"},
                                "evidence": {"type": "string"},
                            },
                            "required": ["label", "evidence"],
                        },
                    },
                    "ust_kavram": {
                        "type": "array",
                        "maxItems": 2,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "label": {"type": "string"},
                                "evidence": {"type": "string"},
                            },
                            "required": ["label", "evidence"],
                        },
                    },
                    "alt_kavram": {
                        "type": "array",
                        "maxItems": 3,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "label": {"type": "string"},
                                "evidence": {"type": "string"},
                            },
                            "required": ["label", "evidence"],
                        },
                    },
                    "alt_disiplin": {
                        "type": "array",
                        "maxItems": 2,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "label": {"type": "string"},
                                "evidence": {"type": "string"},
                            },
                            "required": ["label", "evidence"],
                        },
                    },
                    "yaklasim_perspektifi": {
                        "type": "array",
                        "maxItems": 2,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "label": {"type": "string"},
                                "evidence": {"type": "string"},
                            },
                            "required": ["label", "evidence"],
                        },
                    },
                },
                "required": [
                    "ana_konu", "ikincil_konular", "kesisim_alani",
                    "ust_kavram", "alt_kavram", "alt_disiplin",
                    "yaklasim_perspektifi",
                ],
            }
        },
        "required": ["candidates"],
    },
    "strict": True,
}


AXIS_NAMES = [
    "ana_konu", "ikincil_konular", "kesisim_alani",
    "ust_kavram", "alt_kavram", "alt_disiplin",
    "yaklasim_perspektifi",
]


SYSTEM_PROMPT = (
    "Sen kütüphanecilik ve bilgi bilimi alanında uzman, anlamsal indeksleme "
    "ve kontrollü kavram dağarcığı (controlled vocabulary) oluşturma "
    "konusunda deneyimli bir konu uzmanısın (subject matter expert). "
    "Görevin akademik yayınları yapısal olarak analiz edip aday konu "
    "başlıkları üretmektir. Cevaplarını SADECE ve SADECE istenen JSON "
    "formatında ver."
)


def create_candidate_prompt(article_text: str) -> str:
    """Yayın için yedi eksenli aday konu üretim istemini oluşturur."""
    return f"""
# GÖREV
Verilen akademik yayın metnini yapısal olarak analiz et ve 7 farklı eksende ADAY konu başlıkları üret. Bu aşamada SEÇİM yapma; her eksen için yayında dayanağı olan tüm uygun adayları listele. Seçim sonraki aşamada algoritmik olarak yapılacaktır.

# ANALİZ EKSENLERİ (7 SORU)

1. **ANA KONU (ana_konu):** Yayının merkezi olarak ele aldığı temel konu(lar) nedir? Bir yayında birden fazla merkezi tema olabilir.

2. **İKİNCİL KONULAR (ikincil_konular):** Yayında ana konunun yanında ele alınan, ondan farklı ama ilişkili başka konular var mı?

3. **KESİŞİM ALANI (kesisim_alani):** Yayın birden fazla alanın kesiştiği bir konuyu mu ele alıyor? Bu kesişimden doğan yerleşik bir kavram alanı var mı? (Örn: sağlık + bilişim = `sağlık bilişimi`)

4. **ÜST KAVRAM (ust_kavram):** Ana konunun ait olduğu daha geniş bir kavram alanı var mı? (Örn: `bilgi sistemleri` → `bilgi teknolojileri`)

5. **ALT KAVRAM (alt_kavram):** Ana konunun yayında özellikle vurgulanan bir alt türü/dalı var mı? (Örn: `bilgi sistemleri` → `sağlık bilgi sistemleri`)

6. **ALT-DİSİPLİN (alt_disiplin):** Yayın kütüphanecilik ve bilgi biliminin hangi alt-disiplininde değerlendirilebilir? Tipik alt-disiplinler: bilgi organizasyonu, bilgi erişimi, kullanıcı çalışmaları, koleksiyon yönetimi, dijital kütüphaneler, bilgi okuryazarlığı, bibliyometri, arşivcilik, sağlık bilişimi, hukuk bilgisi.

7. **YAKLAŞIM/PERSPEKTİF (yaklasim_perspektifi):** Yayının ana konuyu ele aldığı belirli bir yaklaşım veya bakış açısı var mı? (Örn: `politika perspektifi`, `kullanıcı perspektifi`, `teknik perspektif`)

# HER EKSEN İÇİN KURALLAR

- Her eksen için **0, 1, 2 veya 3 aday** üretebilirsin. Boş bırakmak meşrudur — dayanağı olmayan eksen boş liste (`[]`) olarak verilmelidir.
- Yapay olarak aday üretme. Metinde dayanak yoksa o eksen boş bırakılmalıdır.
- Aynı kavram birden fazla eksende çıkabilir; hatta TEŞVİK EDİLİR. Eğer bir kavram yayında merkezi öneme sahipse, hem ana_konu olarak hem ust_kavram olarak hem de alt_disiplin olarak listelenmelidir. Bu, kavramın merkeziliğini gösteren bir güven sinyalidir.
  - Örnek 1: "bilgi sistemleri" hem ana_konu hem ust_kavram olarak listelenebilir.
  - Örnek 2: "bilgi okuryazarlığı" hem ana_konu hem alt_disiplin olarak listelenebilir.
  - Örnek 3: "kullanıcı çalışmaları" hem alt_disiplin hem yaklasim_perspektifi olarak listelenebilir.
- Farklı eksenlerde aynı kavramı görmekten kaçınma; bu doğal ve istenen bir davranıştır.
- Her aday için label ve evidence olmak üzere iki alan zorunludur.

# LABEL KURALLARI

- 2-4 kelime uzunluğunda, küçük harfle yazılmış Türkçe başlık.
- Bağlayıcı işaret (tire —, kısa çizgi -, iki nokta :) KULLANMA. Hiyerarşik kavramlar varsa ayrı eksenlere (ust_kavram / alt_kavram) yerleştir.
- Kişi, kurum, yer, etkinlik adları YASAK. İstisna: metodolojiler, sistemler ve standartlar (örn. `dewey onlu sınıflama`, `marc formatı`, `açık erişim`, `rda standardı`).
- Cümle parçası DEĞİL, profesyonel alan terimi.
- "Bilgi", "çalışma", "araştırma" gibi tek başına aşırı genel terimler YASAK.

# EVIDENCE KURALLARI

- Evidence işlenen metinden **kelime kelime alıntı** (verbatim) olmalıdır.
- En fazla 15 kelime.
- Parafraz veya özet YASAK.
- Eğer label kavramsal sentez yoluyla üretildiyse (yani metinde aynen yer almıyorsa), evidence o kavramın metinde geçtiğini gösteren EN YAKIN alıntı olmalıdır.
- Evidence ile label arasında doğrudan veya türetilebilir bir anlam ilişkisi bulunmalıdır.

# DİL

- Tüm `label` değerleri TÜRKÇE olmalıdır.
- Metin İngilizce ifadeler içerse bile label Türkçe karşılığıyla verilmelidir.
- `evidence` alanı alıntı olduğu için orijinal dilde kalabilir.

# ÖRNEK

## Örnek giriş metni
"Üniversite Kütüphanelerinde Elektronik Veritabanı Kullanım Alışkanlıkları. Bu çalışma, Türkiye'deki devlet üniversitelerine bağlı kütüphanelerde lisansüstü öğrencilerin elektronik veritabanlarını kullanım alışkanlıklarını incelemiştir. Anket yöntemiyle 412 öğrenciden veri toplanmıştır. Bulgular, öğrencilerin büyük çoğunluğunun arama stratejileri konusunda yetersiz bilgi okuryazarlığı düzeyine sahip olduğunu göstermiştir. Açık erişim kaynaklarının ise yeterince tanınmadığı tespit edilmiştir."

## Örnek beklenen çıktı
{{
    "candidates": {{
        "ana_konu": [
            {{"label": "elektronik veritabanları", "evidence": "elektronik veritabanlarını kullanım alışkanlıklarını incelemiştir"}},
            {{"label": "veritabanı kullanım alışkanlıkları", "evidence": "Elektronik Veritabanı Kullanım Alışkanlıkları"}}
        ],
        "ikincil_konular": [
            {{"label": "bilgi okuryazarlığı", "evidence": "yetersiz bilgi okuryazarlığı düzeyine sahip olduğunu göstermiştir"}},
            {{"label": "açık erişim", "evidence": "Açık erişim kaynaklarının ise yeterince tanınmadığı tespit edilmiştir"}}
        ],
        "kesisim_alani": [],
        "ust_kavram": [
            {{"label": "elektronik kaynaklar", "evidence": "elektronik veritabanlarını kullanım"}}
        ],
        "alt_kavram": [],
        "alt_disiplin": [
            {{"label": "kullanıcı çalışmaları", "evidence": "lisansüstü öğrencilerin elektronik veritabanlarını kullanım alışkanlıklarını"}}
        ],
        "yaklasim_perspektifi": [
            {{"label": "kullanıcı perspektifi", "evidence": "412 öğrenciden veri toplanmıştır"}}
        ]
    }}
}}

# ÇIKTI FORMATI

Sadece JSON döndür. Hiçbir açıklama, önsöz, sonsöz veya markdown kod bloğu EKLEME. Cevabın ilk karakteri `{{` olmalı, son karakteri `}}` olmalıdır.

# İŞLENECEK METİN
{article_text}

# JSON ÇIKTIN:
"""


provider = API_CONFIG.get('provider', 'openai')
client: Optional[OpenAI] = None

if provider == 'openai':
    try:
        from apikey import OPENAI_API_KEY
    except ImportError:
        logger.error("apikey.py not found")
        sys.exit(1)
    if not OPENAI_API_KEY or OPENAI_API_KEY == "YOUR_API_KEY_HERE":
        logger.error("OpenAI API key not configured")
        sys.exit(1)
    client = OpenAI(api_key=OPENAI_API_KEY)
    logger.info(f"🔵 Provider: OpenAI | Model: {API_CONFIG.get('model', 'gpt-4o')}")
else:
    logger.info(
        f"🟢 Provider: Ollama | Model: {API_CONFIG.get('ollama_model')} | "
        f"URL: {API_CONFIG.get('ollama_base_url')}"
    )


def _call_openai(prompt: str) -> Optional[str]:
    """İstemi OpenAI'ye yapılandırılmış çıktı (Structured Outputs) ile gönderir."""
    assert client is not None
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    try:
        response = client.chat.completions.create(
            model=API_CONFIG['model'],
            messages=messages,
            response_format={"type": "json_schema", "json_schema": CANDIDATE_SCHEMA},
            temperature=API_CONFIG['temperature'],
            timeout=API_CONFIG['timeout'],
        )
        if response and response.choices and response.choices[0].message:
            return response.choices[0].message.content
    except Exception as e:
        logger.warning(f"json_schema failed, falling back to json_object: {e}")

    response = client.chat.completions.create(
        model=API_CONFIG['model'],
        messages=messages,
        response_format={"type": "json_object"},
        temperature=API_CONFIG['temperature'],
        timeout=API_CONFIG['timeout'],
    )
    if response and response.choices and response.choices[0].message:
        return response.choices[0].message.content
    return None


def _call_ollama(prompt: str) -> Optional[str]:
    """İstemi Ollama sunucusuna gönderir ve yanıt metnini döndürür."""
    base_url = API_CONFIG.get('ollama_base_url')
    model = API_CONFIG.get('ollama_model')
    url = f"{base_url}/api/chat"

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": API_CONFIG['temperature']},
    }
    resp = requests.post(url, json=payload, timeout=API_CONFIG['timeout'])
    resp.raise_for_status()
    data = resp.json()
    return data.get("message", {}).get("content") or None


@exponential_backoff
def generate_candidates(prompt: str) -> Optional[str]:
    """Yapılandırmadaki sağlayıcıyla aday konu başlıklarını üretir."""
    try:
        if provider == 'ollama':
            return _call_ollama(prompt)
        return _call_openai(prompt)
    except Exception as e:
        logger.error(f"API Error ({provider}): {e}")
        raise


class CandidateScorer:
    """Aday başlıkları çok eksenli bileşik skorla puanlar."""

    WEIGHT_RELEVANCE = 0.40
    WEIGHT_CONFIDENCE = 0.25
    WEIGHT_EVIDENCE = 0.20
    WEIGHT_DISTINCTIVENESS = 0.15

    def __init__(self, embedding_model: Optional[SentenceTransformer] = None):
        """Embedding modelini yükler."""
        if embedding_model is None:
            logger.info("Loading sentence transformer model...")
            embedding_model = SentenceTransformer(
                MODEL_CONFIG['sentence_transformer'],
                device=MODEL_CONFIG['device'],
            )
        self.model = embedding_model
        self._generic_baseline: Optional[np.ndarray] = None

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        """İki vektör arasındaki kosinüs benzerliğini hesaplar."""
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def set_generic_baseline(self, all_labels: List[str]) -> None:
        """Tüm etiketlerin ortalama embedding'ini genellik ölçütü için ayarlar."""
        if not all_labels:
            self._generic_baseline = None
            return
        embeddings = self.model.encode(all_labels, show_progress_bar=False)
        self._generic_baseline = np.mean(embeddings, axis=0)

    def score_candidate(
        self,
        candidate: Dict[str, str],
        axes_appearing_in: List[str],
        abstract_embedding: np.ndarray,
        article_text: str,
    ) -> Dict[str, Any]:
        """Bir aday başlık için tüm skor bileşenlerini hesaplar."""
        label = candidate.get("label", "")
        evidence = candidate.get("evidence", "")

        label_emb = self.model.encode([label], show_progress_bar=False)[0]
        evidence_emb = self.model.encode([evidence], show_progress_bar=False)[0]

        score_relevance = max(0.0, self._cosine(abstract_embedding, label_emb))

        score_confidence = len(axes_appearing_in) / len(AXIS_NAMES)

        verbatim_ok = evidence.strip().lower() in article_text.lower()
        score_verbatim = 0.7 if verbatim_ok else 0.0

        evidence_label_sim = max(0.0, self._cosine(evidence_emb, label_emb))
        score_semantic_link = 0.3 * evidence_label_sim

        score_evidence = score_verbatim + score_semantic_link

        if self._generic_baseline is not None:
            generic_sim = self._cosine(self._generic_baseline, label_emb)
            score_distinctiveness = max(0.0, score_relevance - generic_sim)
        else:
            score_distinctiveness = 0.5

        composite = (
            self.WEIGHT_RELEVANCE * score_relevance +
            self.WEIGHT_CONFIDENCE * score_confidence +
            self.WEIGHT_EVIDENCE * score_evidence +
            self.WEIGHT_DISTINCTIVENESS * score_distinctiveness
        )

        return {
            "label": label,
            "evidence": evidence,
            "axes_appearing_in": axes_appearing_in,
            "score_relevance": round(score_relevance, 4),
            "score_confidence": round(score_confidence, 4),
            "score_evidence": round(score_evidence, 4),
            "score_distinctiveness": round(score_distinctiveness, 4),
            "composite_score": round(composite, 4),
            "label_embedding": label_emb,
        }


def mmr_select(
    scored_candidates: List[Dict[str, Any]],
    target_count: int = 5,
    min_count: int = 3,
    lambda_param: float = 0.85,
    score_threshold: float = 0.25,
) -> List[Dict[str, Any]]:
    """Maximal Marginal Relevance (MMR) ile hem ilgili hem çeşitli başlıkları seçer."""
    if not scored_candidates:
        return []

    sorted_candidates = sorted(
        scored_candidates,
        key=lambda c: c["composite_score"],
        reverse=True,
    )

    selected: List[Dict[str, Any]] = []
    remaining = list(sorted_candidates)

    first = remaining.pop(0)
    first["mmr_rank"] = 1
    selected.append(first)

    while remaining and len(selected) < target_count:
        best_idx = -1
        best_mmr_score = -float('inf')

        for idx, candidate in enumerate(remaining):
            max_sim_to_selected = 0.0
            for sel in selected:
                sim = CandidateScorer._cosine(
                    candidate["label_embedding"],
                    sel["label_embedding"],
                )
                if sim > max_sim_to_selected:
                    max_sim_to_selected = sim

            mmr_score = (
                lambda_param * candidate["composite_score"] -
                (1 - lambda_param) * max_sim_to_selected
            )

            if mmr_score > best_mmr_score:
                best_mmr_score = mmr_score
                best_idx = idx

        if best_mmr_score < score_threshold and len(selected) >= min_count:
            break

        chosen = remaining.pop(best_idx)
        chosen["mmr_rank"] = len(selected) + 1
        chosen["mmr_score"] = round(best_mmr_score, 4)
        selected.append(chosen)

    return selected


def aggregate_candidates(candidates_by_axis: Dict[str, List[Dict[str, str]]]) -> List[Dict[str, Any]]:
    """Farklı eksenlerdeki adayları tek havuzda birleştirir."""
    aggregated: Dict[str, Dict[str, Any]] = {}

    for axis_name, candidate_list in candidates_by_axis.items():
        if not isinstance(candidate_list, list):
            continue
        for cand in candidate_list:
            if not isinstance(cand, dict):
                continue
            label = cand.get("label", "").strip().lower()
            evidence = cand.get("evidence", "").strip()
            if not label or not evidence:
                continue

            if label in aggregated:
                aggregated[label]["axes_appearing_in"].append(axis_name)
                if len(evidence) > len(aggregated[label]["evidence"]):
                    aggregated[label]["evidence"] = evidence
            else:
                aggregated[label] = {
                    "label": label,
                    "evidence": evidence,
                    "axes_appearing_in": [axis_name],
                }

    return list(aggregated.values())


def build_hierarchy_suggestions(
    selected_topics: List[Dict[str, Any]],
    candidates_by_axis: Dict[str, List[Dict[str, str]]],
    scorer: CandidateScorer,
) -> List[Dict[str, Any]]:
    """Seçilen başlıklar için broader/narrower önerileri üretir."""
    suggestions: List[Dict[str, Any]] = []

    selected_labels = {t["label"] for t in selected_topics}
    selected_embs = {t["label"]: t["label_embedding"] for t in selected_topics}

    ust_kavramlar = candidates_by_axis.get("ust_kavram") or []
    alt_kavramlar = candidates_by_axis.get("alt_kavram") or []

    for topic in selected_topics:
        topic_label = topic["label"]
        topic_emb = topic["label_embedding"]

        for uk in ust_kavramlar:
            uk_label = uk.get("label", "").strip().lower()
            if not uk_label or uk_label == topic_label or uk_label in selected_labels:
                continue
            uk_emb = scorer.model.encode([uk_label], show_progress_bar=False)[0]
            sim = scorer._cosine(topic_emb, uk_emb)

            if sim >= 0.50:
                confidence = "high" if sim >= 0.70 else "medium"
                suggestions.append({
                    "broader": uk_label,
                    "narrower": topic_label,
                    "similarity": round(sim, 4),
                    "confidence": confidence,
                    "source": "ust_kavram_axis",
                })

        for ak in alt_kavramlar:
            ak_label = ak.get("label", "").strip().lower()
            if not ak_label or ak_label == topic_label or ak_label in selected_labels:
                continue
            ak_emb = scorer.model.encode([ak_label], show_progress_bar=False)[0]
            sim = scorer._cosine(topic_emb, ak_emb)

            if sim >= 0.50:
                confidence = "high" if sim >= 0.70 else "medium"
                suggestions.append({
                    "broader": topic_label,
                    "narrower": ak_label,
                    "similarity": round(sim, 4),
                    "confidence": confidence,
                    "source": "alt_kavram_axis",
                })

    return suggestions


def process_article(
    row: pd.Series,
    scorer: CandidateScorer,
) -> Dict[str, Any]:
    """Tek bir yayın için aday üretimi, skorlama, seçim ve hiyerarşi önerisini yürütür."""
    article_id = str(row['id'])
    article_text = row['full_text']
    title = row.get('title', '')

    try:
        prompt = create_candidate_prompt(article_text)
        response_text = generate_candidates(prompt)

        if not response_text:
            return {
                "article_id": article_id,
                "title": title,
                "candidates": {},
                "scoring_details": [],
                "topics": [],
                "hierarchy_suggestions": [],
                "error": "Empty LLM response",
            }

        parsed = validate_json_response(response_text)
        if not parsed or "candidates" not in parsed:
            return {
                "article_id": article_id,
                "title": title,
                "candidates": {},
                "scoring_details": [],
                "topics": [],
                "hierarchy_suggestions": [],
                "error": "Invalid candidate JSON",
            }

        candidates_by_axis = parsed["candidates"]

        pool = aggregate_candidates(candidates_by_axis)
        if not pool:
            return {
                "article_id": article_id,
                "title": title,
                "candidates": candidates_by_axis,
                "scoring_details": [],
                "topics": [],
                "hierarchy_suggestions": [],
                "error": "No valid candidates after aggregation",
            }

        abstract_emb = scorer.model.encode([article_text], show_progress_bar=False)[0]
        scored = [
            scorer.score_candidate(
                {"label": c["label"], "evidence": c["evidence"]},
                c["axes_appearing_in"],
                abstract_emb,
                article_text,
            )
            for c in pool
        ]

        selected = mmr_select(scored, target_count=5, min_count=2)

        hierarchy_suggestions = build_hierarchy_suggestions(
            selected, candidates_by_axis, scorer
        )

        scoring_details_clean = []
        for s in scored:
            entry = {k: v for k, v in s.items() if k != "label_embedding"}
            entry["selected"] = any(t["label"] == s["label"] for t in selected)
            entry["mmr_rank"] = next(
                (t.get("mmr_rank") for t in selected if t["label"] == s["label"]),
                None,
            )
            scoring_details_clean.append(entry)

        topics_clean = [
            {
                "label": t["label"],
                "evidence": t["evidence"],
                "axes_appearing_in": t["axes_appearing_in"],
                "composite_score": t["composite_score"],
                "mmr_rank": t.get("mmr_rank"),
            }
            for t in selected
        ]

        return {
            "article_id": article_id,
            "title": title,
            "candidates": candidates_by_axis,
            "scoring_details": scoring_details_clean,
            "topics": topics_clean,
            "hierarchy_suggestions": hierarchy_suggestions,
        }

    except Exception as e:
        logger.error(f"Error processing article {article_id}: {e}")
        return {
            "article_id": article_id,
            "title": title,
            "candidates": {},
            "scoring_details": [],
            "topics": [],
            "hierarchy_suggestions": [],
            "error": str(e),
        }


def load_and_prepare_data() -> Optional[pd.DataFrame]:
    """CSV dosyasını okur ve yayın metnini (full_text) hazırlar."""
    try:
        df = pd.read_csv(
            FILE_PATHS['input_csv'],
            sep=DATA_CONFIG['csv_separator'],
            encoding=DATA_CONFIG['encoding'],
        )
        required_columns = ['id', 'title', 'abstract', 'keywords']
        missing = [c for c in required_columns if c not in df.columns]
        if missing:
            logger.error(f"Missing columns: {missing}")
            return None

        df['keywords'] = df['keywords'].fillna('').astype(str)
        df['title'] = df['title'].fillna('').astype(str)
        df['abstract'] = df['abstract'].fillna('').astype(str)
        df['full_text'] = (
            df['title'] + ". " +
            df['abstract'] + ". " +
            "Anahtar Kelimeler: " + df['keywords']
        )
        df['id'] = df['id'].astype(str)
        return df
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        return None


def main():
    """Konu çıkarımı adımını tüm yayınlar için çalıştırır."""
    logger.info("Starting structured topic extraction pipeline...")

    df = load_and_prepare_data()
    if df is None:
        return

    logger.info("Initializing embedding model for scoring...")
    embedding_model = SentenceTransformer(
        MODEL_CONFIG['sentence_transformer'],
        device=MODEL_CONFIG['device'],
    )
    scorer = CandidateScorer(embedding_model=embedding_model)

    all_results: List[Dict[str, Any]] = []
    all_labels_seen: List[str] = []
    successful = 0
    failed = 0

    total = len(df)
    logger.info(f"Processing {total} articles...")

    with tqdm(total=total, desc="Structured extraction", unit="article") as pbar:
        for _, row in df.iterrows():
            if all_labels_seen:
                scorer.set_generic_baseline(all_labels_seen)

            result = process_article(row, scorer)
            all_results.append(result)

            if result.get("topics") and not result.get("error"):
                successful += 1
                for t in result["topics"]:
                    all_labels_seen.append(t["label"])
            else:
                failed += 1

            pbar.update(1)
            pbar.set_postfix({"success": successful, "failed": failed})

    output_filename = FILE_PATHS['article_topics']
    save_json_file(all_results, output_filename)
    logger.info(f"Results saved to {output_filename}")
    logger.info(f"Summary: {successful} successful, {failed} failed")

    summary = {
        "total_articles": total,
        "successful_extractions": successful,
        "failed_extractions": failed,
        "success_rate": (successful / total * 100) if total else 0,
        "method": "structured_query_mmr_selection",
        "weights": {
            "relevance": CandidateScorer.WEIGHT_RELEVANCE,
            "confidence": CandidateScorer.WEIGHT_CONFIDENCE,
            "evidence": CandidateScorer.WEIGHT_EVIDENCE,
            "distinctiveness": CandidateScorer.WEIGHT_DISTINCTIVENESS,
        },
    }
    summary_filename = get_output_path("konu_cikarimi_ozeti.json")
    save_json_file(summary, summary_filename)

    save_run_manifest(
        step_name="konu_cikarimi",
        input_files=[FILE_PATHS['input_csv']],
        output_files=[output_filename, summary_filename],
        counts=summary,
        script="konu_cikarimi.py",
        notes=(
            "Yapısal sorgulama (7 eksen) + algoritmik kompozit skor + MMR seçim. "
            "MMR parametreleri: lambda=0.85, score_threshold=0.25, min_count=3. "
            "Eksen tekrarı kavram merkeziliği sinyali olarak teşvik edilmiştir."
        ),
    )


if __name__ == "__main__":
    main()
