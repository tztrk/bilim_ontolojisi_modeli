# konu_basligi_tekillestirme.py - Tekil konu etiketlerini çıkarır ve yazımsal varyantları birleştirir (2. adım).

import json
import logging
import os
import re
import shutil
import time
import unicodedata
from typing import List, Set, Dict, Any, Iterable, Optional, Tuple
from collections import Counter, defaultdict

from config import FILE_PATHS, VARIANT_CONFIG
from utils import load_json_file, save_json_file, logger, file_sha256


def extract_unique_labels(data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Makale verisinden tekil konu etiketlerini ve istatistiklerini çıkarır."""
    all_labels = []
    label_frequencies = Counter()
    articles_with_topics = 0
    total_topics = 0

    for article in data:
        if article.get("error") or not article.get("topics"):
            continue

        articles_with_topics += 1
        article_labels = []

        for topic in article["topics"]:
            if not isinstance(topic, dict) or "label" not in topic:
                logger.warning(f"Invalid topic structure in article {article.get('article_id', 'unknown')}")
                continue

            label = topic.get("label", "")

            if not isinstance(label, str) or not label.strip():
                continue

            normalized_label = label.lower().strip()

            normalized_label = ' '.join(normalized_label.split())

            if normalized_label:
                article_labels.append(normalized_label)
                label_frequencies[normalized_label] += 1
                total_topics += 1

        all_labels.extend(article_labels)

    unique_labels = sorted(list(set(all_labels)))

    statistics = {
        "total_articles": len(data),
        "articles_with_topics": articles_with_topics,
        "total_topics_extracted": total_topics,
        "unique_labels_count": len(unique_labels),
        "average_topics_per_article": round(total_topics / articles_with_topics, 2) if articles_with_topics > 0 else 0,
        "most_common_labels": label_frequencies.most_common(10)
    }

    return {
        "labels": unique_labels,
        "statistics": statistics,
        "label_frequencies": dict(label_frequencies)
    }


def validate_input_data(data: Any) -> bool:
    """Girdi verisinin yapısını doğrular."""
    if not isinstance(data, list):
        logger.error("Input data must be a list")
        return False

    if len(data) == 0:
        logger.warning("Input data is empty")
        return False

    sample_size = min(5, len(data))
    for i in range(sample_size):
        item = data[i]
        if not isinstance(item, dict):
            logger.error(f"Item at index {i} is not a dictionary")
            return False

        if "article_id" not in item:
            logger.warning(f"Item at index {i} missing 'article_id'")

    return True


def filter_quality_labels(labels: List[str], min_length: int = 2,
                          max_length: int = 50) -> List[str]:
    """Etiketleri kalite ölçütlerine göre filtreler."""
    quality_labels = []
    for label in labels:
        if len(label) < min_length or len(label) > max_length:
            continue
        if not any(c.isalpha() for c in label):
            continue
        quality_labels.append(label)
    return quality_labels


def generate_label_report(result: Dict[str, Any]) -> str:
    """Etiket çıkarımı sonuçları için okunabilir bir rapor üretir."""
    stats = result['statistics']

    report = f"""
=== LABEL EXTRACTION REPORT ===

Input Summary:
- Total articles processed: {stats['total_articles']}
- Articles with valid topics: {stats['articles_with_topics']}
- Success rate: {(stats['articles_with_topics'] / stats['total_articles'] * 100):.1f}%

Extraction Results:
- Total topics extracted: {stats['total_topics_extracted']}
- Unique labels found: {stats['unique_labels_count']}
- Average topics per article: {stats['average_topics_per_article']}

Top 10 Most Common Labels:
"""

    for i, (label, count) in enumerate(stats['most_common_labels'], 1):
        report += f"{i:2d}. '{label}' - {count} occurrences\n"

    return report


ALL_LEVELS: List[str] = ["K0", "K1", "K2", "K3", "K4", "K5a", "K5b"]
DEFAULT_AUTO_LEVELS: List[str] = ["K0", "K1", "K2", "K3", "K4", "K5a"]

RULE_DESCRIPTIONS: Dict[str, str] = {
    "K0": "büyük/küçük harf farkı",
    "K1": "şapka işareti farkı",
    "K2": "noktalama/tire farkı",
    "K3": "bitişik/ayrı yazım farkı",
    "K4": "'ve' bağlacı farkı",
    "K5a": "tekil/çoğul farkı",
    "K5b": "ek farkı",
    "sozluk": "etiket sözlüğü",
    "sozcuk": "sözcük yazımı sözlüğü",
}

_VOWELS = "aeıioöuü"


def normalize_label(label: str) -> str:
    """Etiketi karşılaştırma için normalize eder."""
    return " ".join(label.lower().strip().split())


def _tr_lower(s: str) -> str:
    """Metni Türkçe kurallarıyla küçük harfe çevirir ve boşlukları sadeleştirir."""
    s = unicodedata.normalize("NFC", s).replace("İ", "i").replace("I", "ı")
    return " ".join(s.lower().split())


def _strip_circumflex(s: str) -> str:
    """Şapkalı harfleri (â, î, û) şapkasız karşılıklarıyla değiştirir."""
    return s.replace("â", "a").replace("î", "i").replace("û", "u")


def _punct_to_space(s: str) -> str:
    """Noktalama işaretlerini boşluğa çevirir."""
    return " ".join(re.sub(r"[^\w\s]", " ", s).split())


def _drop_ve(s: str) -> str:
    """Metinden 've' bağlacını çıkarır."""
    return " ".join(t for t in s.split() if t != "ve")


def _plural_token(tok: str) -> Tuple[str, bool]:
    """Kelimedeki çoğul ve iyelik eklerini ayırarak kökü döndürür."""
    m = re.fullmatch(r"(.+)(lar|ler)(ı|i)", tok)
    if m:
        return m.group(1), True
    m = re.fullmatch(r"(.+)(lar|ler)", tok)
    if m:
        return m.group(1), False
    m = re.fullmatch(rf"(.+[{_VOWELS}])s(ı|i|u|ü)", tok)
    if m:
        return m.group(1), True
    m = re.fullmatch(rf"(.+[^{_VOWELS}])(ı|i|u|ü)", tok)
    if m and len(m.group(1)) >= 3:
        return m.group(1), True
    return tok, False


def _key_k5a(s: str) -> str:
    """Son kelimenin çoğul/iyelik ekini ayıran K5a eşleme anahtarını üretir."""
    toks = s.split()
    if not toks:
        return s
    stem, poss = _plural_token(toks[-1])
    return "".join(toks[:-1]) + "|" + stem + ("+P" if poss else "")


def _key_k5b(s: str) -> str:
    """Tüm kelimelerin eklerini ayıran K5b eşleme anahtarını üretir."""
    return "".join(_plural_token(t)[0] for t in s.split())


def level_keys(label: str) -> Dict[str, str]:
    """Bir etiket için tüm kural katmanlarının (K0–K5) eşleme anahtarlarını üretir."""
    k0 = _tr_lower(label)
    k1 = _strip_circumflex(k0)
    k2 = _punct_to_space(k1)
    nove = _drop_ve(k2)
    return {
        "K0": k0,
        "K1": k1,
        "K2": k2,
        "K3": k2.replace(" ", ""),
        "K4": nove.replace(" ", ""),
        "K5a": _key_k5a(nove),
        "K5b": _key_k5b(nove),
    }


class _UnionFind:
    """Varyant gruplarını oluşturmak için kullanılan birleşim-bul (union-find) yapısı."""
    def __init__(self, items: Iterable[str]):
        """Her öğeyi kendi grubunun kökü olarak başlatır."""
        self.parent = {i: i for i in items}

    def find(self, x: str) -> str:
        """Öğenin grup kökünü bulur."""
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        """İki öğenin gruplarını birleştirir."""
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def groups(self) -> List[List[str]]:
        """Birden fazla üyesi olan grupları döndürür."""
        out: Dict[str, List[str]] = defaultdict(list)
        for x in self.parent:
            out[self.find(x)].append(x)
        return [sorted(v) for v in out.values() if len(v) > 1]


def _union_by_levels(uf: _UnionFind, labels: List[str],
                     keys: Dict[str, Dict[str, str]], levels: List[str]) -> None:
    """Seçilen katmanlarda anahtarı aynı olan etiketleri aynı gruba koyar."""
    for lvl in levels:
        buckets: Dict[str, List[str]] = defaultdict(list)
        for lbl in labels:
            buckets[keys[lbl][lvl]].append(lbl)
        for members in buckets.values():
            for m in members[1:]:
                uf.union(members[0], m)


def _choose_preferred(group: List[str], freq: Dict[str, int],
                      label_dict: Dict[str, str]) -> str:
    """Bir varyant grubu içinden tercih edilecek etiketi seçer."""
    for lbl in group:
        target = label_dict.get(lbl)
        if target in group:
            return target
    dict_targets = set(label_dict.values())

    def rank(lbl: str):
        """Etiketin tercih sırasını belirleyen sıralama anahtarını döndürür."""
        return (
            -int(lbl in dict_targets),
            -int(" ve " in f" {lbl} "),
            -int(any(c in lbl for c in "âîû")),
            -lbl.count(" "),
            -freq.get(lbl, 0),
            lbl,
        )

    return sorted(group, key=rank)[0]


def _rule_between(a: str, b: str, keys: Dict[str, Dict[str, str]]) -> str:
    """İki etiketi aynı gruba sokan ilk kural katmanını döndürür."""
    for lvl in ALL_LEVELS:
        if keys[a][lvl] == keys[b][lvl]:
            return lvl
    return "karma"


def _rewrite_tokens(label: str, token_dict: Dict[str, str]) -> str:
    """Etiketteki kelimeleri sözlükteki karşılıklarıyla değiştirir."""
    if not token_dict:
        return label
    out = f" {label} "
    for src in sorted(token_dict, key=len, reverse=True):
        out = out.replace(f" {src} ", f" {token_dict[src]} ")
    return " ".join(out.split())


def build_variant_mapping(
    labels: Iterable[str],
    frequencies: Dict[str, int],
    dictionary: Optional[Dict[str, Any]] = None,
    auto_levels: Optional[List[str]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Varyant → tercih edilen etiket eşlemesini üretir."""
    dictionary = dictionary or {}
    label_dict = {normalize_label(k): normalize_label(v)
                  for k, v in (dictionary.get("etiket") or {}).items()}
    token_dict = {normalize_label(k): normalize_label(v)
                  for k, v in (dictionary.get("sozcuk") or {}).items()}
    auto = [lvl for lvl in (auto_levels or DEFAULT_AUTO_LEVELS) if lvl in ALL_LEVELS]
    review_levels = [lvl for lvl in ALL_LEVELS if lvl not in auto]

    raw_labels = sorted(set(labels))
    rewritten = {lbl: _rewrite_tokens(lbl, token_dict) for lbl in raw_labels}
    pool = sorted(set(rewritten.values()))
    pool_freq: Dict[str, int] = defaultdict(int)
    for lbl in raw_labels:
        pool_freq[rewritten[lbl]] += int(frequencies.get(lbl, 0))

    keys = {lbl: level_keys(lbl) for lbl in pool}

    uf = _UnionFind(pool)
    _union_by_levels(uf, pool, keys, auto)
    for src, dst in label_dict.items():
        if src in uf.parent and dst in uf.parent:
            uf.union(dst, src)
    auto_groups = uf.groups()

    preferred_of: Dict[str, str] = {}
    groups_out: List[Dict[str, Any]] = []
    for grp in auto_groups:
        pref = _choose_preferred(grp, pool_freq, label_dict)
        for m in grp:
            preferred_of[m] = pref
        groups_out.append({
            "preferred": pref,
            "members": {m: pool_freq.get(m, 0) for m in grp},
        })

    mapping: Dict[str, Dict[str, Any]] = {}
    for lbl in raw_labels:
        rw = rewritten[lbl]
        pref = preferred_of.get(rw, rw)
        if pref == lbl:
            continue
        if rw != lbl and pref == rw:
            rule = "sozcuk"
        elif label_dict.get(rw) == pref:
            rule = "sozluk"
        else:
            rule = _rule_between(rw, pref, keys)
        mapping[lbl] = {
            "preferred": pref,
            "rule": rule,
            "frequency": int(frequencies.get(lbl, 0)),
        }

    review_out: List[Dict[str, Any]] = []
    if review_levels:
        uf_all = _UnionFind(pool)
        _union_by_levels(uf_all, pool, keys, auto + review_levels)
        auto_sets = {frozenset(g) for g in auto_groups}
        for grp in uf_all.groups():
            if frozenset(grp) in auto_sets:
                continue
            review_out.append({
                "suggested_preferred": _choose_preferred(grp, pool_freq, label_dict),
                "members": {m: pool_freq.get(m, 0) for m in grp},
                "rule": next(
                    (lvl for lvl in ALL_LEVELS
                     if len({keys[m][lvl] for m in grp}) == 1),
                    "karma",
                ),
            })

    groups_out.sort(key=lambda g: g["preferred"])
    review_out.sort(key=lambda g: g["suggested_preferred"])
    return mapping, groups_out, review_out


def apply_variant_mapping(
    articles: List[Dict[str, Any]],
    preferred_of: Dict[str, str],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Makale kayıtlarındaki etiketleri tercih edilen biçime çevirir."""
    stats = {
        "topics_renamed": 0,
        "topics_merged_in_article": 0,
        "candidates_renamed": 0,
        "suggestions_renamed": 0,
        "suggestions_dropped_self": 0,
    }
    if not preferred_of:
        return articles, stats

    def lookup(label: Any) -> Optional[str]:
        """Etiketin tercih edilen karşılığını döndürür."""
        if not isinstance(label, str):
            return None
        return preferred_of.get(normalize_label(label))

    out: List[Dict[str, Any]] = []
    for art in articles:
        if not isinstance(art, dict):
            out.append(art)
            continue
        art = dict(art)

        topics = art.get("topics")
        if isinstance(topics, list):
            new_topics: List[Any] = []
            index_of: Dict[str, int] = {}
            for t in topics:
                if not isinstance(t, dict) or not isinstance(t.get("label"), str):
                    new_topics.append(t)
                    continue
                t = dict(t)
                pref = lookup(t["label"])
                if pref:
                    t["original_label"] = t["label"]
                    t["label"] = pref
                    stats["topics_renamed"] += 1
                key = normalize_label(t["label"])
                if key not in index_of:
                    index_of[key] = len(new_topics)
                    new_topics.append(t)
                    continue
                kept = new_topics[index_of[key]]
                if (t.get("composite_score") or 0) > (kept.get("composite_score") or 0):
                    t, kept = kept, t
                    new_topics[index_of[key]] = kept
                merged = list(kept.get("merged_from") or [])
                merged.append({
                    "label": t.get("original_label", t["label"]),
                    "evidence": t.get("evidence", ""),
                    "composite_score": t.get("composite_score"),
                    "mmr_rank": t.get("mmr_rank"),
                })
                kept["merged_from"] = merged
                stats["topics_merged_in_article"] += 1
            art["topics"] = new_topics

        cands = art.get("candidates")
        if isinstance(cands, dict):
            new_cands: Dict[str, Any] = {}
            for axis, items in cands.items():
                if not isinstance(items, list):
                    new_cands[axis] = items
                    continue
                new_items = []
                for c in items:
                    if isinstance(c, dict):
                        pref = lookup(c.get("label"))
                        if pref:
                            c = dict(c)
                            c["original_label"] = c["label"]
                            c["label"] = pref
                            stats["candidates_renamed"] += 1
                    new_items.append(c)
                new_cands[axis] = new_items
            art["candidates"] = new_cands

        sugs = art.get("hierarchy_suggestions")
        if isinstance(sugs, list):
            new_sugs = []
            for s in sugs:
                if not isinstance(s, dict):
                    new_sugs.append(s)
                    continue
                pb, pn = lookup(s.get("broader")), lookup(s.get("narrower"))
                if pb or pn:
                    s = dict(s)
                    if pb:
                        s["original_broader"] = s["broader"]
                        s["broader"] = pb
                    if pn:
                        s["original_narrower"] = s["narrower"]
                        s["narrower"] = pn
                    stats["suggestions_renamed"] += 1
                    if normalize_label(s["broader"]) == normalize_label(s["narrower"]):
                        stats["suggestions_dropped_self"] += 1
                        continue
                new_sugs.append(s)
            art["hierarchy_suggestions"] = new_sugs

        out.append(art)
    return out, stats


def _resolve_raw_article_topics() -> Optional[str]:
    """Varyant birleştirmesinin girdisi olan ham konu çıkarımı dosyasının yolunu belirler."""
    topics_path = FILE_PATHS['article_topics']
    raw_path = FILE_PATHS['article_topics_raw']
    if not os.path.exists(topics_path):
        return raw_path if os.path.exists(raw_path) else None

    previous = load_json_file(FILE_PATHS['variant_mapping']) if os.path.exists(
        FILE_PATHS['variant_mapping']) else None
    written_hash = ((previous or {}).get("metadata") or {}).get("article_topics_sha256")
    if os.path.exists(raw_path) and written_hash and file_sha256(topics_path) == written_hash:
        return raw_path

    shutil.copy2(topics_path, raw_path)
    logger.info(f"Konu çıkarımı çıktısı yedeklendi: {topics_path} -> {raw_path}")
    return raw_path


def _load_label_dictionary() -> Dict[str, Any]:
    """Elle düzenlenen etiket sözlüğünü (varsa) yükler."""
    path = VARIANT_CONFIG.get('dictionary') or ''
    if path and not os.path.isabs(path):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
    if not path or not os.path.exists(path):
        return {}
    data = load_json_file(path) or {}
    logger.info(f"Etiket sözlüğü yüklendi: {path}")
    return data if isinstance(data, dict) else {}


def merge_label_variants(data: List[Dict[str, Any]], raw_path: str) -> List[Dict[str, Any]]:
    """Yazımsal varyantları tercih edilen etiket altında birleştirir."""
    raw_result = extract_unique_labels(data)
    dictionary = _load_label_dictionary()
    mapping, groups, review = build_variant_mapping(
        raw_result['labels'],
        raw_result['label_frequencies'],
        dictionary=dictionary,
        auto_levels=VARIANT_CONFIG.get('auto_levels'),
    )
    preferred_of = {v: rec['preferred'] for v, rec in mapping.items()}
    canonical, apply_stats = apply_variant_mapping(data, preferred_of)

    save_json_file(canonical, FILE_PATHS['article_topics'])

    rule_counts = Counter(rec['rule'] for rec in mapping.values())
    save_json_file(
        {
            "metadata": {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "source_file": raw_path,
                "source_sha256": file_sha256(raw_path),
                "article_topics_sha256": file_sha256(FILE_PATHS['article_topics']),
                "auto_levels": VARIANT_CONFIG.get('auto_levels'),
                "dictionary_file": VARIANT_CONFIG.get('dictionary'),
                "dictionary_entries": {
                    k: len(v or {}) for k, v in dictionary.items() if isinstance(v, dict)
                },
                "labels_before": len(raw_result['labels']),
                "labels_after": len(extract_unique_labels(canonical)['labels']),
                "variant_count": len(mapping),
                "group_count": len(groups),
                "rule_counts": dict(rule_counts),
                "rule_descriptions": RULE_DESCRIPTIONS,
                "apply_stats": apply_stats,
            },
            "mapping": mapping,
            "groups": groups,
        },
        FILE_PATHS['variant_mapping'],
    )
    save_json_file(review, FILE_PATHS['variant_review'])

    logger.info(
        f"Varyant birleştirme: {len(mapping)} varyant, {len(groups)} grup "
        f"(kurallar: {dict(rule_counts)}); inceleme: {len(review)} grup"
    )
    for v, rec in sorted(mapping.items()):
        logger.info(f"  varyant [{rec['rule']}]: {v!r} -> {rec['preferred']!r}")
    logger.info(f"Varyant uygulaması: {apply_stats}")
    return canonical


def main():
    """Etiket tekilleştirme adımını çalıştırır ve çıktıları kaydeder."""
    logger.info("Starting unique label extraction...")

    input_filename = _resolve_raw_article_topics() or FILE_PATHS['article_topics']
    data = load_json_file(input_filename)

    if data is None:
        logger.error(f"Failed to load data from {input_filename}")
        return

    if not validate_input_data(data):
        logger.error("Input data validation failed")
        return

    logger.info(f"Loaded {len(data)} articles from {input_filename}")

    if VARIANT_CONFIG.get('enabled', True):
        data = merge_label_variants(data, input_filename)
    else:
        if input_filename != FILE_PATHS['article_topics']:
            shutil.copy2(input_filename, FILE_PATHS['article_topics'])
        save_json_file(
            {
                "metadata": {
                    "enabled": False,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "source_file": input_filename,
                    "article_topics_sha256": file_sha256(FILE_PATHS['article_topics']),
                },
                "mapping": {},
                "groups": [],
            },
            FILE_PATHS['variant_mapping'],
        )
        save_json_file([], FILE_PATHS['variant_review'])
        logger.info("Varyant birleştirme kapalı (USE_VARIANT_MERGE=0).")

    result = extract_unique_labels(data)

    original_count = len(result['labels'])
    result['labels'] = filter_quality_labels(result['labels'])
    filtered_count = original_count - len(result['labels'])

    if filtered_count > 0:
        logger.info(f"Filtered out {filtered_count} low-quality labels")

    result['statistics']['unique_labels_count'] = len(result['labels'])
    result['statistics']['filtered_labels_count'] = filtered_count

    report = generate_label_report(result)
    print(report)

    output_filename = FILE_PATHS['unique_labels']

    if save_json_file(result['labels'], output_filename):
        logger.info(f"Saved {len(result['labels'])} unique labels to {output_filename}")

    detailed_filename = output_filename.replace('.json', '_detayi.json')
    if save_json_file(result, detailed_filename):
        logger.info(f"Saved detailed results to {detailed_filename}")

    report_filename = output_filename.replace('.json', '_raporu.txt')
    try:
        with open(report_filename, 'w', encoding='utf-8') as f:
            f.write(report)
        logger.info(f"Saved report to {report_filename}")
    except Exception as e:
        logger.error(f"Failed to save report: {e}")


if __name__ == "__main__":
    main()
