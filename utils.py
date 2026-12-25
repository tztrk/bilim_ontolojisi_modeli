# utils.py - Pipeline genelinde kullanılan yardımcı fonksiyonlar.

import logging
import os
import time
import json
import re
import hashlib
from datetime import datetime
from typing import Optional, Dict, Any, List, Iterable
from config import LOGGING_CONFIG, API_CONFIG

def setup_logger(name: str = __name__) -> logging.Logger:
    """Yapılandırmaya göre günlük (logger) nesnesini kurar."""

    logger = logging.getLogger(name)

    level = getattr(logging, LOGGING_CONFIG['level'].upper(), logging.INFO)
    logger.setLevel(level)

    if logger.handlers:
        return logger

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)

    if LOGGING_CONFIG.get('file'):
        file_handler = logging.FileHandler(LOGGING_CONFIG['file'], encoding='utf-8')
        file_handler.setLevel(level)

        formatter = logging.Formatter(LOGGING_CONFIG['format'])
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    formatter = logging.Formatter(LOGGING_CONFIG['format'])
    console_handler.setFormatter(formatter)

    logger.addHandler(console_handler)

    return logger

logger = setup_logger('ontology_pipeline')


def exponential_backoff(func):
    """Başarısız çağrıları artan bekleme süreleriyle yeniden deneyen dekoratör."""
    def wrapper(*args, **kwargs):
        """Sarılan fonksiyonu yeniden deneme mantığıyla çağırır."""
        max_retries = API_CONFIG['max_retries']
        initial_delay = API_CONFIG['initial_delay']
        max_delay = API_CONFIG['max_delay']

        for attempt in range(max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                if attempt == max_retries - 1:
                    logger.error(f"Failed after {max_retries} attempts: {str(e)}")
                    raise

                delay = min(initial_delay * (2 ** attempt), max_delay)
                logger.warning(f"Attempt {attempt + 1} failed: {str(e)}. Retrying in {delay}s...")
                time.sleep(delay)

        return None
    return wrapper


def validate_json_response(response: str) -> Optional[Dict[str, Any]]:
    """LLM yanıtını temizleyip JSON olarak ayrıştırır."""
    if not response:
        logger.error("Empty response received")
        return None

    try:
        data = json.loads(response)
        return data
    except json.JSONDecodeError:
        try:
            cleaned = response.replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
            cleaned = re.sub(r'[\x00-\x1F\x7F]', lambda m: f'\\u{ord(m.group()):04x}', response)
            data = json.loads(cleaned)
            return data
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON response even after cleaning: {e}")
            logger.debug(f"Original response: {response[:200]}...")
            return None


def build_relationship_schema(name: str) -> Dict[str, Any]:
    """LLM ilişki çıktısı için JSON şemasını oluşturur."""
    def _item(fields: List[str]) -> Dict[str, Any]:
        """Verilen alanlardan oluşan JSON nesne şemasını döndürür."""
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {f: {"type": "string"} for f in fields},
            "required": fields,
        }

    return {
        "name": name,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "broader": {"type": "array", "items": _item(["genel", "ozel", "rationale"])},
                "related": {"type": "array", "items": _item(["kavram_a", "kavram_b", "rationale"])},
            },
            "required": ["broader", "related"],
        },
        "strict": True,
    }


def relationships_from_llm(data: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """LLM yanıtını {source, type, target, rationale} ilişki listesine çevirir."""
    if not isinstance(data, dict):
        return []

    out: List[Dict[str, Any]] = []
    if 'broader' in data or 'related' in data:
        for item in data.get('broader') or []:
            if isinstance(item, dict):
                out.append({
                    "source": item.get('genel'),
                    "type": "broader",
                    "target": item.get('ozel'),
                    "rationale": item.get('rationale', ''),
                })
        for item in data.get('related') or []:
            if isinstance(item, dict):
                out.append({
                    "source": item.get('kavram_a'),
                    "type": "related",
                    "target": item.get('kavram_b'),
                    "rationale": item.get('rationale', ''),
                })
        return out

    legacy = data.get('relationships')
    if isinstance(legacy, list):
        logger.warning(
            f"LLM yanıtı eski source/target biçiminde geldi ({len(legacy)} ilişki); "
            "olduğu gibi kabul edildi."
        )
        return [r for r in legacy if isinstance(r, dict)]
    return []


def to_uri_safe(text: str) -> Optional[str]:
    """Metni URI'de kullanılabilir biçime çevirir."""
    if not isinstance(text, str) or not text.strip():
        return None

    tr_char_map = {
        'ı': 'i', 'ö': 'o', 'ü': 'u', 
        'ş': 's', 'ç': 'c', 'ğ': 'g',
        'İ': 'I', 'Ö': 'O', 'Ü': 'U',
        'Ş': 'S', 'Ç': 'C', 'Ğ': 'G'
    }

    for tr_char, en_char in tr_char_map.items():
        text = text.replace(tr_char, en_char)

    text = re.sub(r'\s+', '_', text)
    text = re.sub(r'[^\w-]', '', text)

    return text.capitalize() if text else None


def normalize_institution(name: str, rules: Dict[str, str]) -> str:
    """Kurum adını kurallara göre normalize eder."""
    if not isinstance(name, str):
        return "Bilinmiyor"

    name_lower = name.lower().strip()

    for pattern, normalized in rules.items():
        if pattern in name_lower:
            return normalized

    return name.title()


def validate_required_fields(data: Dict[str, Any], required_fields: List[str]) -> bool:
    """Verideki zorunlu alanların varlığını kontrol eder."""
    missing_fields = []

    for field in required_fields:
        if field not in data or data[field] is None:
            missing_fields.append(field)

    if missing_fields:
        logger.warning(f"Missing required fields: {missing_fields}")
        return False

    return True


def safe_split(text: str, separator: str = ';') -> List[str]:
    """Metni boş ve None değerlere dikkat ederek böler."""
    if not isinstance(text, str):
        return []

    parts = text.split(separator)
    return [part.strip() for part in parts if part.strip()]


def create_progress_callback(desc: str):
    """Uzun işlemler için ilerleme bildirimi fonksiyonu oluşturur."""
    def callback(current: int, total: int):
        """İlerleme durumunu günlüğe yazar."""
        if total > 0:
            percentage = (current / total) * 100
            logger.info(f"{desc}: {current}/{total} ({percentage:.1f}%)")

    return callback


def load_json_file(filepath: str) -> Optional[Any]:
    """JSON dosyasını hata denetimiyle yükler."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        logger.error(f"File not found: {filepath}")
        return None
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in {filepath}: {e}")
        return None
    except Exception as e:
        logger.error(f"Error loading {filepath}: {e}")
        return None


def save_json_file(data: Any, filepath: str) -> bool:
    """Veriyi JSON dosyasına hata denetimiyle kaydeder."""
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"Data saved to {filepath}")
        return True
    except Exception as e:
        logger.error(f"Error saving to {filepath}: {e}")
        return False


def chunk_list(lst: List[Any], chunk_size: int) -> List[List[Any]]:
    """Listeyi belirtilen boyutta parçalara böler."""
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]


def normalize_institution_name(raw: str) -> str:
    """Kurum adını Türkçe karakterleri koruyarak baş harfleri büyük biçime çevirir."""
    if not isinstance(raw, str):
        return ""
    s = raw.strip()
    if not s:
        return ""
    s_lower = s.replace("İ", "i").replace("I", "ı").lower()
    parts = []
    for word in s_lower.split():
        if not word:
            continue
        first = word[0].upper() if word[0] != "i" else "İ"
        parts.append(first + word[1:])
    return " ".join(parts)


def detect_institution_type(name: str) -> Optional[str]:
    """Kurum adından kurum türünü (üniversite, hastane vb.) belirler."""
    from config import INSTITUTION_TYPE_PATTERNS
    if not isinstance(name, str) or not name.strip():
        return None
    lower = name.replace("İ", "i").replace("I", "ı").lower()
    for pattern, cls in INSTITUTION_TYPE_PATTERNS:
        if pattern in lower:
            return cls
    return None


_WORD_BOUNDARY_KEYWORDS: set = {"myo"}

_UNIVERSITY_INSTITUTE_MARKER = "yüksek teknoloji enstitüsü"


def _keyword_matches(keyword: str, text: str) -> bool:
    """Anahtar kelimeyi metinde arar; kısaltmalarda kelime sınırı uygular."""
    if keyword in _WORD_BOUNDARY_KEYWORDS:
        return re.search(rf"\b{re.escape(keyword)}\b", text) is not None
    return keyword in text


def _turkish_lower(text: str) -> str:
    """Metni Türkçe kurallarıyla küçük harfe çevirir."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def _split_uncommaed_institution(raw: str) -> List[str]:
    """Virgülsüz yazılmış kurum adını birim sonlarına göre parçalara ayırır."""
    from config import INSTITUTION_SPLIT_TERMINATORS

    if not isinstance(raw, str) or not raw.strip():
        return [raw]

    if _UNIVERSITY_INSTITUTE_MARKER in _turkish_lower(raw):
        return [raw]

    terminators = set(INSTITUTION_SPLIT_TERMINATORS)
    segments: List[str] = []
    current: List[str] = []

    for token in raw.split():
        current.append(token)
        key = re.sub(r"[^\w-]", "", _turkish_lower(token))
        if key in terminators:
            segments.append(" ".join(current))
            current = []

    if current:
        tail = " ".join(current)
        if segments:
            segments[-1] = f"{segments[-1]} {tail}"
        else:
            segments.append(tail)

    if len(segments) <= 1:
        return [raw]
    return segments


def parse_institution_hierarchy(raw: str) -> Dict[str, Optional[Any]]:
    """Kurum bilgisini üniversite, fakülte, enstitü ve bölüm gibi parçalara ayırır."""
    from config import (
        INSTITUTION_HIERARCHY_KEYWORDS,
        INSTITUTION_NULL_VALUES,
    )

    result: Dict[str, Optional[Any]] = {
        "universite": None,
        "fakulte": None,
        "bolum": None,
        "enstitu": None,
        "myo": None,
        "ana_kurum": None,
        "kurum_turu": None,
        "is_null": False,
    }

    if not isinstance(raw, str) or not raw.strip():
        result["is_null"] = True
        return result

    if raw.strip().lower() in INSTITUTION_NULL_VALUES:
        result["is_null"] = True
        return result

    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        result["is_null"] = True
        return result

    universite_keywords = INSTITUTION_HIERARCHY_KEYWORDS["universite"]

    if len(parts) == 1:
        single_lower = normalize_institution_name(parts[0]).lower()
        if any(kw in single_lower for kw in universite_keywords):
            parts = _split_uncommaed_institution(parts[0])

    fakulte_keywords = INSTITUTION_HIERARCHY_KEYWORDS["fakulte"]
    bolum_keywords = INSTITUTION_HIERARCHY_KEYWORDS["bolum"]
    enstitu_keywords = INSTITUTION_HIERARCHY_KEYWORDS["enstitu"]
    myo_keywords = INSTITUTION_HIERARCHY_KEYWORDS["myo"]

    for part in parts:
        normalized = normalize_institution_name(part)
        lower = normalized.lower()

        if (not result["universite"]
                and any(kw in lower for kw in universite_keywords)):
            result["universite"] = normalized
        elif (not result["fakulte"]
                and any(kw in lower for kw in fakulte_keywords)):
            result["fakulte"] = normalized
        elif (not result["enstitu"]
                and _UNIVERSITY_INSTITUTE_MARKER not in lower
                and any(kw in lower for kw in enstitu_keywords)):
            result["enstitu"] = normalized
        elif (not result["myo"]
                and any(_keyword_matches(kw, lower) for kw in myo_keywords)):
            result["myo"] = normalized
        elif (not result["bolum"]
                and any(kw in lower for kw in bolum_keywords)):
            result["bolum"] = normalized

    if result["universite"] is None:
        if result["enstitu"]:
            result["ana_kurum"] = result["enstitu"]
            result["enstitu"] = None
        elif result["myo"]:
            result["ana_kurum"] = result["myo"]
            result["myo"] = None

    if result["universite"]:
        result["ana_kurum"] = result["universite"]
    else:
        result["ana_kurum"] = normalize_institution_name(parts[0])

    result["kurum_turu"] = detect_institution_type(result["ana_kurum"])

    return result


def to_uri_safe_with_hash(text: str, prefix: str = "") -> Optional[str]:
    """URI'ye uygun metne kısa bir MD5 özeti ekler."""
    safe = to_uri_safe(text)
    if not safe:
        return None
    h = hashlib.md5(text.encode("utf-8")).hexdigest()[:4]
    base = f"{prefix}{safe}" if prefix else safe
    return f"{base}_{h}"


def file_sha256(path: str) -> Optional[str]:
    """Dosyanın SHA-256 özetini hesaplar; dosya yoksa None döndürür."""
    if not path or not os.path.exists(path):
        return None
    try:
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(65536), b''):
                h.update(chunk)
        return h.hexdigest()
    except Exception as e:
        logger.warning(f"Failed to hash {path}: {e}")
        return None


def _file_descriptor(path: str) -> Dict[str, Any]:
    """Dosyanın yolunu, özetini ve boyutunu içeren bir sözlük üretir."""
    descriptor: Dict[str, Any] = {"path": path}
    if path and os.path.exists(path):
        descriptor["sha256"] = file_sha256(path)
        try:
            descriptor["size_bytes"] = os.path.getsize(path)
        except OSError:
            pass
    else:
        descriptor["sha256"] = None
        descriptor["exists"] = False
    return descriptor


def save_run_manifest(
    step_name: str,
    input_files: Iterable[str],
    output_files: Iterable[str],
    extra_config: Optional[Dict[str, Any]] = None,
    counts: Optional[Dict[str, Any]] = None,
    notes: Optional[str] = None,
    script: Optional[str] = None,
) -> Optional[str]:
    """Adımın girdi, çıktı ve ayarlarını içeren künye dosyasını yazar."""
    try:
        from config import ONTOLOGY_CONFIG
    except Exception:
        ONTOLOGY_CONFIG = {"namespace": ""}

    manifest: Dict[str, Any] = {
        "step_name": step_name,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "provider": API_CONFIG.get("provider"),
        "model": (
            API_CONFIG.get("ollama_model")
            if API_CONFIG.get("provider") == "ollama"
            else API_CONFIG.get("model")
        ),
        "temperature": API_CONFIG.get("temperature"),
        "input_files": [_file_descriptor(p) for p in (input_files or [])],
        "output_files": [_file_descriptor(p) for p in (output_files or [])],
        "counts": counts or {},
        "script": script or "",
        "ontology_namespace": ONTOLOGY_CONFIG.get("namespace", ""),
        "notes": notes or "",
        "extra_config": extra_config or {},
    }

    out_files_list = list(output_files or [])
    target_dir = os.path.dirname(out_files_list[0]) if out_files_list else ""
    safe_step = re.sub(r"\W+", "_", step_name).strip("_") or "step"
    manifest_filename = f"{safe_step}_kunyesi.json"
    manifest_path = os.path.join(target_dir, manifest_filename) if target_dir else manifest_filename

    try:
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=2)
        logger.info(f"Run manifest saved to {manifest_path}")
        return manifest_path
    except Exception as e:
        logger.warning(f"Failed to save run manifest: {e}")
        return None
