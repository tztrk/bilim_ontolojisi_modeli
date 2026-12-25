# hiyerarsi_dogrulama.py - Hiyerarşi ve eşanlamlılık adaylarını bağlamlı LLM çağrılarıyla doğrular.

import os
import time
from collections import Counter
from typing import Any, Dict, List, Optional

import requests

from config import API_CONFIG, HIERARCHY_REFINEMENT_CONFIG
from utils import (
    exponential_backoff,
    load_json_file,
    logger,
    save_json_file,
    validate_json_response,
)


VERDICTS = ("broader", "ters", "related", "es_anlamli", "yok")
PROMPT_VERSION = "dogrulama-v2"
EVIDENCE_MAX_CHARS = 220

SYSTEM_PROMPT = (
    "Sen kütüphanecilik ve bilgi bilimi (LIS) alanında uzman, W3C SKOS ve "
    "ISO 25964 tezaurus ilkelerine hâkim bir ontoloji mühendisisin. Görevin, "
    "otomatik yöntemlerle önerilmiş hiyerarşi adaylarını titizlikle "
    "doğrulamaktır. Cevaplarını SADECE istenen JSON formatında ver."
)

VERIFY_SCHEMA: Dict[str, Any] = {
    "name": "hierarchy_verification",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "kararlar": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "no": {"type": "integer"},
                        "karar": {"type": "string", "enum": list(VERDICTS)},
                        "gerekce": {"type": "string"},
                    },
                    "required": ["no", "karar", "gerekce"],
                },
            }
        },
        "required": ["kararlar"],
    },
    "strict": True,
}


def load_evidences(article_topics: Any) -> Dict[str, str]:
    """Her etiket için makalelerdeki en uzun bağlam (evidence) cümlesini yükler."""
    data = load_json_file(article_topics) if isinstance(article_topics, str) else article_topics
    evidence_map: Dict[str, str] = {}
    for art in data or []:
        if not isinstance(art, dict):
            continue
        for t in art.get("topics", []) or []:
            if not isinstance(t, dict):
                continue
            label = (t.get("label") or "").strip().lower()
            evidence = (t.get("evidence") or "").strip()
            if not label or not evidence:
                continue
            if label not in evidence_map or len(evidence) > len(evidence_map[label]):
                evidence_map[label] = evidence
    return evidence_map


def _fmt_evidence(evidences: Dict[str, str], label: str) -> str:
    """Etiketin bağlam cümlesini isteme eklenecek kısa satıra dönüştürür."""
    ev = evidences.get((label or "").strip().lower(), "")
    if not ev:
        return ""
    ev = " ".join(ev.split())
    if len(ev) > EVIDENCE_MAX_CHARS:
        ev = ev[: EVIDENCE_MAX_CHARS - 3] + "..."
    return f'  ⟶ bağlam: "{ev}"'


def build_verification_prompt(batch: List[Dict[str, Any]], evidences: Dict[str, str]) -> str:
    """Aday üst-alt çiftlerini bağlam cümleleriyle birlikte doğrulatan istemi oluşturur."""
    lines: List[str] = []
    for i, cand in enumerate(batch, 1):
        lines.append(f"[{i}] ÜST ADAY: \"{cand['general']}\"{_fmt_evidence(evidences, cand['general'])}")
        lines.append(f"    ALT ADAY: \"{cand['specific']}\"{_fmt_evidence(evidences, cand['specific'])}")
    pairs_block = "\n".join(lines)
    return f"""# ROL
Sen W3C SKOS ve kütüphane/bilgi bilimi (LIS) konusunda uzman bir ontoloji mühendisisin.

# BAĞLAM
Aşağıdaki çiftler otomatik yöntemlerle (embedding benzerliği veya konu çıkarımı
aşamasındaki öneriler) "ÜST ADAY — ALT ADAY" hiyerarşi adayı olarak önerilmiştir.
Otomatik öneriler sık hata yapar: benzer adlı ama farklı türden kavramları, kardeş
kavramları ve ters yönleri hiyerarşi sanabilir. Görevin her çifti bağımsız olarak
doğrulamaktır. Başlıkların yanında, kaynak akademik metinden alınmış bağlam cümlesi
(varsa) verilmiştir; başlığın metinde hangi anlamda kullanıldığını buradan anla.

# ADAY ÇİFTLER
{pairs_block}

# KARAR SEÇENEKLERİ (her çift için TAM OLARAK BİRİ)
- "broader": "<ALT ADAY>, <ÜST ADAY>ın bir türü veya alt alanıdır" cümlesi doğru.
- "ters": "<ÜST ADAY>, <ALT ADAY>ın bir türü veya alt alanıdır" cümlesi doğru (yön ters).
- "es_anlamli": İki başlık AYNI kavramı adlandırıyor; biri diğerinin yerine her
  bağlamda anlam kaybı olmadan kullanılabilir (örn. eş anlamlı sözcük tercihi,
  Türkçe/yabancı karşılık). Biri diğerinden daha dar veya daha genişse eş anlamlı DEĞİLDİR.
- "related": Hiyerarşi yok ama aynı alanda doğrudan tematik bağ var (kardeş kavramlar,
  araç-amaç, süreç-ürün, kurum-hizmet, olgu-etki, yöntem-veri vb.).
- "yok": Anlamlı bir bağ yok.

# KURALLAR
- Şu durumlarda "broader" veya "ters" VERME:
  * biri diğerinin yönü, parçası, bileşeni, ölçütü, ilkesi, etiği, politikası, aracı,
    yöntemi, verisi, programı, etkinliği, çalışanı, mekânı veya algısıysa;
  * iki başlık farklı türden kavramlarsa: kurum/mekân ↔ hizmet/etkinlik,
    kişi/grup ↔ kurum, süreç/yöntem ↔ veri/nesne/belge, disiplin ↔ kurum;
  * yalnızca aynı sözcükleri paylaştıkları veya birlikte anıldıkları için benzer görünüyorlarsa.
- Ad benzerliği karar gerekçesi değildir; bağlamdaki anlama bak.
- Şüphedeysen "broader" verme; "related" veya "yok" seç. Yanlış hiyerarşi,
  eksik hiyerarşiden daha zararlıdır.
- Her çift için en fazla 20 kelimelik gerekçe yaz.
- "no" alanına çiftin köşeli parantez içindeki numarasını yaz; HER çift için bir karar ver.

# ÇIKTI (SADECE JSON)
{{"kararlar": [{{"no": 1, "karar": "broader|ters|related|es_anlamli|yok", "gerekce": "..."}}]}}
"""


def build_synonym_confirm_prompt(batch: List[Dict[str, Any]], evidences: Dict[str, str]) -> str:
    """İki etiketin eşanlamlı olup olmadığını teyit ettiren istemi oluşturur."""
    lines: List[str] = []
    for i, cand in enumerate(batch, 1):
        lines.append(f"[{i}] A: \"{cand['general']}\"{_fmt_evidence(evidences, cand['general'])}")
        lines.append(f"    B: \"{cand['specific']}\"{_fmt_evidence(evidences, cand['specific'])}")
    return f"""# ROL
Sen kütüphanecilik ve bilgi bilimi (LIS) alanında uzman bir tezaurus editörüsün.

# GÖREV
Aşağıdaki her çift için YALNIZCA A ve B başlıklarına bakarak karar ver: A ile B
AYNI kavramı mı adlandırıyor? Listede olmayan başka bir başlığı karara katma.

# ÇİFTLER
{chr(10).join(lines)}

# KARAR
- "es_anlamli": A ve B birebir aynı kavramdır; tezaurusta biri tercih edilen terim,
  diğeri onun alternatif adı (skos:altLabel) olabilir. Biri diğerinin yerine HER
  bağlamda anlam kaybı olmadan kullanılabilir.
- "broader": B, A'nın bir türü veya alt alanıdır.
- "ters": A, B'nin bir türü veya alt alanıdır.
- "related": Farklı ama ilişkili kavramlardır.
- "yok": Anlamlı bir bağ yoktur.
Biri daha dar, daha geniş, bir teknoloji/yöntem ile bir alan/disiplin ise eş anlamlı
DEĞİLDİR. Şüphedeysen "es_anlamli" verme.

# ÇIKTI (SADECE JSON)
{{"kararlar": [{{"no": 1, "karar": "es_anlamli|broader|ters|related|yok", "gerekce": "..."}}]}}
"""


_client = None


def _get_openai_client():
    """OpenAI istemcisini bir kez oluşturur ve sonraki çağrılar için saklar."""
    global _client
    if _client is not None:
        return _client
    from openai import OpenAI
    try:
        from apikey import OPENAI_API_KEY
    except Exception as exc:
        raise RuntimeError("apikey.py içinde OPENAI_API_KEY tanımlı olmalı.") from exc
    if not OPENAI_API_KEY or OPENAI_API_KEY == "YOUR_API_KEY_HERE":
        raise ValueError("OpenAI API key not properly configured in apikey.py")
    _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client


def _call_openai(prompt: str) -> str:
    """İstemi OpenAI'ye gönderir ve yanıt metnini döndürür."""
    client = _get_openai_client()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    try:
        response = client.chat.completions.create(
            model=API_CONFIG["model"],
            messages=messages,
            response_format={"type": "json_schema", "json_schema": VERIFY_SCHEMA},
            temperature=0.0,
            timeout=API_CONFIG["timeout"],
        )
        return response.choices[0].message.content or ""
    except Exception as e:
        logger.warning(f"Doğrulama: json_schema başarısız, json_object'e düşülüyor: {e}")
    response = client.chat.completions.create(
        model=API_CONFIG["model"],
        messages=messages,
        response_format={"type": "json_object"},
        temperature=0.0,
        timeout=API_CONFIG["timeout"],
    )
    return response.choices[0].message.content or ""


def _call_ollama(prompt: str) -> str:
    """İstemi Ollama sunucusuna gönderir ve yanıt metnini döndürür."""
    url = f"{API_CONFIG.get('ollama_base_url')}/api/chat"
    payload = {
        "model": API_CONFIG.get("ollama_model"),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0},
    }
    resp = requests.post(url, json=payload, timeout=API_CONFIG["timeout"])
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


@exponential_backoff
def call_llm(prompt: str) -> str:
    """Yapılandırmadaki sağlayıcıya göre OpenAI ya da Ollama çağrısı yapar."""
    if API_CONFIG.get("provider", "openai") == "ollama":
        return _call_ollama(prompt)
    return _call_openai(prompt)


def _parse_decisions(raw: str, batch_size: int) -> Optional[Dict[int, Dict[str, str]]]:
    """LLM yanıtındaki kararları çift numarasına göre sözlüğe çevirir."""
    data = validate_json_response(raw) if raw else None
    if not isinstance(data, dict):
        return None
    out: Dict[int, Dict[str, str]] = {}
    for item in data.get("kararlar") or []:
        if not isinstance(item, dict):
            continue
        try:
            no = int(item.get("no"))
        except (TypeError, ValueError):
            continue
        verdict = (item.get("karar") or "").strip().lower()
        if verdict not in VERDICTS or not (1 <= no <= batch_size):
            continue
        out[no] = {"karar": verdict, "gerekce": (item.get("gerekce") or "").strip()}
    return out or None


def _decide_batches(
    pairs: List[Dict[str, Any]],
    evidences: Dict[str, str],
    step: str,
    batch_size: int,
    prompt_builder,
    label: str,
) -> Dict[tuple, Dict[str, str]]:
    """Aday çiftleri paketler hâlinde LLM'e sorar ve kararları toplar."""
    decided: Dict[tuple, Dict[str, str]] = {}
    batches = [pairs[i:i + batch_size] for i in range(0, len(pairs), batch_size)]
    logger.info(
        f"{label} ({step}): {len(pairs)} benzersiz çift, "
        f"{len(batches)} LLM çağrısı (paket={batch_size})"
    )
    for bi, batch in enumerate(batches, 1):
        parsed: Optional[Dict[int, Dict[str, str]]] = None
        try:
            parsed = _parse_decisions(call_llm(prompt_builder(batch, evidences)), len(batch))
        except Exception as exc:
            logger.error(f"{label} paketi {bi}/{len(batches)} başarısız ({step}): {exc}")
        if parsed is None:
            logger.warning(f"{label} paketi {bi}/{len(batches)} kullanılamadı ({step})")
            parsed = {}
        for i, cand in enumerate(batch, 1):
            decided[(cand["general"], cand["specific"])] = parsed.get(i) or {
                "karar": "hata", "gerekce": "LLM kararı alınamadı"
            }
        time.sleep(API_CONFIG.get("initial_delay", 1.0))
    return decided


def verify_pairs(
    candidates: List[Dict[str, Any]],
    evidences: Dict[str, str],
    step: str,
    batch_size: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Aday hiyerarşi çiftlerini bağlamlı LLM kararlarıyla doğrular."""
    batch_size = batch_size or int(HIERARCHY_REFINEMENT_CONFIG.get("verify_batch_size", 20))

    unique: Dict[tuple, Dict[str, Any]] = {}
    for c in candidates:
        key = (c["general"], c["specific"])
        if key not in unique:
            unique[key] = c
    pairs = list(unique.values())

    decided = _decide_batches(
        pairs, evidences, step, batch_size, build_verification_prompt, "Doğrulama"
    )

    if HIERARCHY_REFINEMENT_CONFIG.get("verify_confirm", True):
        ters_keys = [k for k, v in decided.items() if v["karar"] == "ters"]
        if ters_keys:
            rev_pairs = [{"general": spec, "specific": gen} for gen, spec in ters_keys]
            rev = _decide_batches(
                rev_pairs, evidences, step, batch_size, build_verification_prompt, "Ters teyidi"
            )
            for gen, spec in ters_keys:
                second = rev[(spec, gen)]
                first = decided[(gen, spec)]
                confirmed = second["karar"] == "broader"
                decided[(gen, spec)] = {
                    "karar": "ters" if confirmed else ("related" if second["karar"] == "related" else "yok"),
                    "gerekce": first["gerekce"],
                    "ilk_karar": "ters",
                    "teyit": {"karar": second["karar"], "gerekce": second["gerekce"],
                              "onaylandi": confirmed},
                }
        syn_keys = [k for k, v in decided.items() if v["karar"] == "es_anlamli"]
        if syn_keys:
            syn_pairs = [{"general": g, "specific": sp} for g, sp in syn_keys]
            conf = _decide_batches(
                syn_pairs, evidences, step, batch_size, build_synonym_confirm_prompt,
                "Eş anlamlılık teyidi",
            )
            for key in syn_keys:
                second = conf[key]
                first = decided[key]
                confirmed = second["karar"] == "es_anlamli"
                decided[key] = {
                    "karar": "es_anlamli" if confirmed else "related",
                    "gerekce": first["gerekce"],
                    "ilk_karar": "es_anlamli",
                    "teyit": {"karar": second["karar"], "gerekce": second["gerekce"],
                              "onaylandi": confirmed},
                }

    out: List[Dict[str, Any]] = []
    for c in candidates:
        rec = dict(c)
        rec.update(decided[(c["general"], c["specific"])])
        rec["dogrulama_istem_surumu"] = PROMPT_VERSION
        out.append(rec)

    counts = Counter(r["karar"] for r in out)
    teyit = Counter(
        f"{r['ilk_karar']}:{'onay' if r['teyit']['onaylandi'] else 'ret'}"
        for r in out if r.get("teyit")
    )
    logger.info(f"Doğrulama sonucu ({step}): {dict(counts)} | teyit: {dict(teyit)}")
    return out


def save_verification_log(path: str, step: str, records: List[Dict[str, Any]]) -> None:
    """Doğrulama kararlarını kayıt dosyasına yazar."""
    clean = []
    for r in records:
        clean.append({
            k: v for k, v in r.items()
            if k in ("general", "specific", "origin", "score", "karar", "gerekce",
                     "ilk_karar", "teyit", "uygulandi", "uygulama_notu",
                     "dogrulama_istem_surumu")
        })
    save_json_file(
        {
            "step": step,
            "prompt_version": PROMPT_VERSION,
            "provider": API_CONFIG.get("provider"),
            "model": (API_CONFIG.get("ollama_model") if API_CONFIG.get("provider") == "ollama"
                      else API_CONFIG.get("model")),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "counts": dict(Counter(r.get("karar") for r in records)),
            "records": clean,
        },
        path,
    )


def load_synonym_decisions(paths: List[str]) -> List[Dict[str, Any]]:
    """Doğrulama kayıtlarından eşanlamlı kararlarını toplar."""
    out: List[Dict[str, Any]] = []
    for p in paths:
        data = load_json_file(p) if (p and os.path.exists(p)) else None
        if not isinstance(data, dict):
            continue
        for r in data.get("records") or []:
            if r.get("karar") == "es_anlamli" and r.get("general") and r.get("specific"):
                out.append({
                    "a": r["general"], "b": r["specific"],
                    "gerekce": r.get("gerekce", ""), "kaynak": data.get("step", ""),
                })
    return out
