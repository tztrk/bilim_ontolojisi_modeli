# iliski_birlestirme.py - Türetilmiş broader ilişkilerini döngü kontrolüyle ilişki verisine ekler (7. adım).

import argparse
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

from config import FILE_PATHS, HIERARCHY_REFINEMENT_CONFIG
from utils import (
    load_json_file,
    logger,
    save_json_file,
    save_run_manifest,
)


ORIGIN_TAG = "associative_derived"

DEFAULT_INCLUDE_CONFIDENCES: Set[str] = {
    "existing_parent",
    "llm_existing_label",
    "approved_new_concept",
    "second_layer",
}
PASSTHROUGH_FIELDS = ("kabul_kurali", "tekillestirme", "mevcut_ata_ipucu")
APPROVED_NEW_CONCEPT: str = "approved_new_concept"

SKIP_CONFIDENCES: Set[str] = {
    "needs_llm",
    "llm_error",
    "rejected_multi_theme",
    "llm_new_concept",
}


def _parse_args() -> argparse.Namespace:
    """Komut satırı argümanlarını okur."""
    parser = argparse.ArgumentParser(
        description=(
            "hiyerarsi_disi_ust_konular çıktısını ontology_data ile birleştirir. "
            "Birleşik graf üzerinde cycle + çoklu-ebeveyn analizi yapar. "
            "Çıktı FILE_PATHS['ontology_data_merged'] yoluna yazılır."
        )
    )
    parser.add_argument(
        "--ontology",
        default=None,
        help="Opsiyonel: ontology_data dosya yolu (varsayılan FILE_PATHS['ontology_data']).",
    )
    parser.add_argument(
        "--derived",
        default=None,
        help=(
            "Opsiyonel: türetilen ilişkiler dosyası "
            "(varsayılan FILE_PATHS['derived_relationships'])."
        ),
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Opsiyonel: çıktı dosya yolu (varsayılan FILE_PATHS['ontology_data_merged']).",
    )
    return parser.parse_args()


def _is_mergeable(record: Dict[str, Any]) -> Tuple[bool, str]:
    """Türetilmiş bir kaydın broader olarak birleştirilmeye uygun olup olmadığını kontrol eder."""
    if not isinstance(record, dict):
        return False, "not_dict"
    if record.get("type") != "broader":
        return False, "not_broader"
    if not record.get("source") or not record.get("target"):
        return False, "missing_endpoint"
    confidence = record.get("confidence")
    if confidence in SKIP_CONFIDENCES:
        return False, f"skip_confidence:{confidence}"
    if confidence is not None and confidence not in DEFAULT_INCLUDE_CONFIDENCES:
        return False, f"unknown_confidence:{confidence}"
    return True, ""


def _key_of(rel: Dict[str, Any]) -> Tuple[str, str, str]:
    """İlişkinin (kaynak, tür, hedef) anahtarını döndürür."""
    return (rel.get("source", ""), rel.get("type", ""), rel.get("target", ""))


def _normalize_hier_edges(
    relationships: List[Dict[str, Any]],
) -> Tuple[Set[Tuple[str, str]], Dict[str, Set[str]]]:
    """Tüm broader/narrower kenarlarını özelden genele yönüne çevirir."""
    edges: Set[Tuple[str, str]] = set()
    parents_of: Dict[str, Set[str]] = defaultdict(set)
    for rel in relationships:
        rtype = rel.get("type")
        s = rel.get("source")
        t = rel.get("target")
        if not s or not t or s == t:
            continue
        if rtype == "broader":
            general, specific = s, t
        elif rtype == "narrower":
            general, specific = t, s
        else:
            continue
        edges.add((specific, general))
        parents_of[specific].add(general)
    return edges, parents_of


def _would_create_cycle(
    edges: Set[Tuple[str, str]], specific: str, general: str
) -> bool:
    """Yeni broader kenarı eklendiğinde hiyerarşide döngü oluşup oluşmayacağını kontrol eder."""
    if specific == general:
        return True
    adj: Dict[str, List[str]] = defaultdict(list)
    for src, dst in edges:
        adj[src].append(dst)
    visited: Set[str] = set()
    stack: List[str] = [general]
    while stack:
        node = stack.pop()
        if node == specific:
            return True
        if node in visited:
            continue
        visited.add(node)
        stack.extend(adj.get(node, []))
    return False


def _build_broader_reachability(
    relationships: List[Dict[str, Any]],
) -> Dict[str, Set[str]]:
    """Her kavram için geçişli olarak ulaşılabilen tüm üst kavramları hesaplar."""
    edges, _parents = _normalize_hier_edges(relationships)
    adj: Dict[str, List[str]] = defaultdict(list)
    for specific, general in edges:
        adj[specific].append(general)

    ancestors: Dict[str, Set[str]] = defaultdict(set)
    for start in list(adj.keys()):
        visited: Set[str] = set()
        stack: List[str] = list(adj.get(start, []))
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            stack.extend(adj.get(node, []))
        ancestors[start] = visited
    return ancestors


def _drop_related_when_broader_exists(
    relationships: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Hiyerarşik bağı olan çiftler arasındaki related ilişkilerini kaldırır (SKOS S27)."""
    ancestors = _build_broader_reachability(relationships)

    def _hierarchically_connected(a: str, b: str) -> bool:
        """İki kavram arasında herhangi bir yönde geçişli broader bağı olup olmadığını kontrol eder."""
        return (b in ancestors.get(a, set())) or (a in ancestors.get(b, set()))

    kept: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    for rel in relationships:
        if rel.get("type") == "related":
            s, t = rel.get("source"), rel.get("target")
            if s and t and s != t and _hierarchically_connected(s, t):
                dropped.append({
                    "source": s,
                    "target": t,
                    "rationale": rel.get("rationale", ""),
                    "reason": "skos_disjoint_broader_transitive_present",
                })
                continue
        kept.append(rel)
    return kept, dropped


K6_RULE = "K6"
K6_DESCRIPTION = (
    "anlamsal eşanlamlı: hiyerarşi doğrulamasında LLM iki etiketin aynı kavramı "
    "adlandırdığına karar verdi"
)


def _load_label_frequencies() -> Dict[str, int]:
    """Etiketlerin yayın sıklıklarını yükler."""
    path = FILE_PATHS["unique_labels"].replace(".json", "_detayi.json")
    if not os.path.exists(path):
        return {}
    data = load_json_file(path) or {}
    freqs = data.get("label_frequencies") if isinstance(data, dict) else None
    return {str(k): int(v) for k, v in (freqs or {}).items()}


def build_synonym_mapping(
    pairs: List[Dict[str, Any]],
    label_set: Set[str],
    frequencies: Dict[str, int],
    upper_labels: Set[str],
) -> Dict[str, Dict[str, Any]]:
    """Eşanlamlı çiftlerinden varyant → tercih edilen etiket eşlemesi üretir."""
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        """Birleşim-bul (union-find) yapısında öğenin kök temsilcisini bulur."""
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    evidence: Dict[frozenset, Dict[str, Any]] = {}
    for p in pairs:
        a, b = p["a"], p["b"]
        if a == b or a not in label_set or b not in label_set:
            continue
        parent[find(a)] = find(b)
        evidence[frozenset((a, b))] = p

    groups: Dict[str, List[str]] = defaultdict(list)
    for x in list(parent):
        groups[find(x)].append(x)

    mapping: Dict[str, Dict[str, Any]] = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        preferred = sorted(
            members,
            key=lambda l: (-frequencies.get(l, 0), -int(l in upper_labels), len(l), l),
        )[0]
        for m in members:
            if m == preferred:
                continue
            ev = evidence.get(frozenset((m, preferred)))
            if ev is None:
                ev = next((v for k, v in evidence.items() if m in k), {})
            mapping[m] = {
                "preferred": preferred,
                "rule": K6_RULE,
                "frequency": frequencies.get(m, 0),
                "gerekce": ev.get("gerekce", ""),
                "kaynak": ev.get("kaynak", ""),
                "grup": sorted(members),
            }
    return mapping


def apply_synonym_mapping(
    relationships: List[Dict[str, Any]],
    mapping: Dict[str, Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """İlişkilerdeki eşanlamlı varyantları tercih edilen etiketle değiştirir."""
    def m(x: str) -> str:
        """Etiketin tercih edilen karşılığını döndürür."""
        return mapping[x]["preferred"] if x in mapping else x

    out: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str, str]] = set()
    related_seen: Set[frozenset] = set()
    hier_edges: Set[Tuple[str, str]] = set()
    stats = {"rewritten": 0, "self_loop": 0, "duplicate": 0, "cycle": 0}
    for rel in relationships:
        src, tgt, rtype = rel.get("source"), rel.get("target"), rel.get("type")
        new_src, new_tgt = m(src), m(tgt)
        changed = (new_src, new_tgt) != (src, tgt)
        if new_src == new_tgt:
            stats["self_loop"] += 1
            continue
        if rtype == "related":
            pair = frozenset((new_src, new_tgt))
            if pair in related_seen:
                stats["duplicate"] += 1
                continue
            related_seen.add(pair)
        key = (new_src, rtype, new_tgt)
        if key in seen:
            stats["duplicate"] += 1
            continue
        if rtype in ("broader", "narrower"):
            general, specific = (new_src, new_tgt) if rtype == "broader" else (new_tgt, new_src)
            if _would_create_cycle(hier_edges, specific, general):
                stats["cycle"] += 1
                logger.warning(
                    f"K6 yeniden yazımı döngü yaratıyor; kenar atlandı: "
                    f"{new_src!r} -[{rtype}]-> {new_tgt!r}"
                )
                continue
            hier_edges.add((specific, general))
        seen.add(key)
        if changed:
            rel = dict(rel)
            rel["source"], rel["target"] = new_src, new_tgt
            rel["k6_ozgun"] = {"source": src, "target": tgt}
            stats["rewritten"] += 1
        out.append(rel)
    return out, stats


def edge_source(rel: Dict[str, Any]) -> str:
    """Bir hiyerarşi kenarının hangi adımda üretildiğini döndürür."""
    if rel.get("origin") == ORIGIN_TAG:
        return "associative"
    rationale = rel.get("rationale") or ""
    if rationale.startswith("Hierarchy prior"):
        return "prior"
    if rationale.startswith("Upper-concept similarity"):
        return "upper_sim"
    return "llm_pair"


SOURCE_TRUST_ORDER = ("second_layer", "associative/unverified", "verified", "llm_pair")


def edge_trust(rel: Dict[str, Any]) -> int:
    """Hiyerarşi kenarının kaynağına göre güven düzeyini döndürür."""
    src = edge_source(rel)
    if src == "llm_pair":
        return 3
    if src in ("prior", "upper_sim"):
        verified = bool(rel.get("dogrulama")) or "LLM doğrulaması" in (rel.get("rationale") or "")
        return 2 if verified else 1
    if rel.get("confidence") == "second_layer":
        return 0
    return 1


def transitive_reduction(
    relationships: List[Dict[str, Any]],
    protect_sources: Optional[Set[str]] = None,
    require_trusted_path: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Başka bir broader yoluyla zaten çıkarsanabilen doğrudan broader kenarlarını kaldırır."""
    protect_sources = protect_sources or set()
    parents: Dict[str, Dict[str, int]] = defaultdict(dict)
    for rel in relationships:
        rtype = rel.get("type")
        if rtype == "broader":
            gen, spec = rel["source"], rel["target"]
        elif rtype == "narrower":
            gen, spec = rel["target"], rel["source"]
        else:
            continue
        t = edge_trust(rel)
        if t > parents[spec].get(gen, -1):
            parents[spec][gen] = t

    def alternative_path(spec: str, gen: str, min_trust: int) -> Optional[List[str]]:
        """Doğrudan kenar dışında alt kavramdan üst kavrama giden en kısa yolu bulur."""
        from collections import deque
        prev: Dict[str, Optional[str]] = {}
        q: "deque[str]" = deque()
        for p, t in parents.get(spec, {}).items():
            if p != gen and t >= min_trust and p not in prev:
                prev[p] = None
                q.append(p)
        while q:
            n = q.popleft()
            if n == gen:
                path = [n]
                while prev[path[-1]] is not None:
                    path.append(prev[path[-1]])
                return path + [spec]
            for p, t in parents.get(n, {}).items():
                if t >= min_trust and p not in prev:
                    prev[p] = n
                    q.append(p)
        return None

    kept: List[Dict[str, Any]] = []
    removed: List[Dict[str, Any]] = []
    for rel in relationships:
        rtype = rel.get("type")
        if rtype not in ("broader", "narrower"):
            kept.append(rel)
            continue
        gen, spec = (rel["source"], rel["target"]) if rtype == "broader" else (rel["target"], rel["source"])
        if edge_source(rel) in protect_sources:
            kept.append(rel)
            continue
        trust = edge_trust(rel)
        path = alternative_path(spec, gen, trust if require_trusted_path else -1)
        if path is not None:
            parents[spec].pop(gen, None)
            removed.append({
                "source": rel["source"], "type": rtype, "target": rel["target"],
                "rationale": rel.get("rationale", ""),
                "kaynak": edge_source(rel), "confidence": rel.get("confidence", ""),
                "guven": trust,
                "kalan_yol": path,
            })
            continue
        kept.append(rel)
    return kept, removed


def merge(
    ontology_data: Dict[str, Any],
    derived: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """İlişki verisini türetilmiş broader kayıtlarıyla döngü kontrolü yaparak birleştirir."""
    rels: List[Dict[str, Any]] = list(ontology_data.get("relationships", []) or [])
    labels: List[str] = list(ontology_data.get("labels", []) or [])
    label_set: Set[str] = set(labels)

    existing_keys: Set[Tuple[str, str, str]] = {_key_of(r) for r in rels}

    hier_edges, parents_of = _normalize_hier_edges(rels)

    initial_existing_broader_count = sum(
        1 for r in rels if r.get("type") == "broader"
    )
    initial_existing_narrower_count = sum(
        1 for r in rels if r.get("type") == "narrower"
    )

    added = 0
    skipped_duplicate = 0
    skipped_invalid = 0
    skipped_label_missing = 0
    skipped_cycle = 0
    new_labels_added = 0
    new_labels_set: Set[str] = set()
    derived_provenance_labels: Set[str] = set()
    multi_parent_introduced = 0
    multi_parent_targets: Set[str] = set()

    confidence_added: Dict[str, int] = defaultdict(int)

    for record in derived:
        ok, reason = _is_mergeable(record)
        if not ok:
            if reason.startswith("skip_confidence"):
                pass
            else:
                logger.debug(f"Derived record skipped ({reason}): {record}")
            skipped_invalid += 1
            continue

        source = record["source"]
        target = record["target"]
        confidence = record.get("confidence")

        if source == target:
            skipped_invalid += 1
            continue

        if confidence == APPROVED_NEW_CONCEPT and source:
            derived_provenance_labels.add(source)

        key = _key_of(record)
        if key in existing_keys:
            skipped_duplicate += 1
            continue

        if source not in label_set:
            if confidence == APPROVED_NEW_CONCEPT:
                labels.append(source)
                label_set.add(source)
                new_labels_added += 1
                new_labels_set.add(source)
                logger.info(
                    f"Yeni üst kavram havuza eklendi (approved_new_concept): {source!r}"
                )
            else:
                skipped_label_missing += 1
                logger.warning(
                    f"Source havuzda yok, atlandı: {source!r} -> {target!r} "
                    f"(confidence={confidence})"
                )
                continue
        if target not in label_set:
            skipped_label_missing += 1
            logger.warning(
                f"Target havuzda yok, atlandı: {source!r} -> {target!r} "
                f"(confidence={confidence})"
            )
            continue

        specific, general = target, source
        if _would_create_cycle(hier_edges, specific, general):
            skipped_cycle += 1
            logger.warning(
                f"CYCLE: broader kenarı atlandı ({source!r} -> {target!r}); "
                "birleşik graf üzerinde döngü oluşturuyor."
            )
            continue

        existing_parents = parents_of.get(specific, set())
        is_new_parent_for_target = bool(existing_parents) and (general not in existing_parents)
        if is_new_parent_for_target:
            multi_parent_introduced += 1
            multi_parent_targets.add(specific)
            logger.info(
                f"Çoklu-ebeveyn: {target!r} için yeni broader '{source}' eklendi "
                f"(önceki parents: {sorted(existing_parents)})"
            )

        merged_record: Dict[str, Any] = {
            "source": source,
            "type": "broader",
            "target": target,
            "rationale": record.get("rationale", ""),
            "origin": ORIGIN_TAG,
        }
        if confidence:
            merged_record["confidence"] = confidence
        for fld in PASSTHROUGH_FIELDS:
            if record.get(fld):
                merged_record[fld] = record[fld]

        rels.append(merged_record)
        existing_keys.add(key)
        hier_edges.add((specific, general))
        parents_of[specific].add(general)
        added += 1
        if confidence:
            confidence_added[confidence] += 1

    cfg = HIERARCHY_REFINEMENT_CONFIG
    synonym_mapping: Dict[str, Dict[str, Any]] = {}
    synonym_stats: Dict[str, Any] = {"enabled": bool(cfg.get("semantic_synonyms"))}
    upper_labels: List[str] = list(ontology_data.get("upper_concept_labels") or [])
    if cfg.get("semantic_synonyms"):
        from hiyerarsi_dogrulama import load_synonym_decisions
        pairs = load_synonym_decisions([
            FILE_PATHS.get("verification_log_relations"),
            FILE_PATHS.get("verification_log_upper"),
            FILE_PATHS.get("verification_log_synonyms"),
        ])
        synonym_mapping = build_synonym_mapping(
            pairs, label_set, _load_label_frequencies(), set(upper_labels)
        )
        synonym_stats["decisions"] = len(pairs)
        synonym_stats["variants_merged"] = len(synonym_mapping)
        if synonym_mapping:
            rels, rewrite_stats = apply_synonym_mapping(rels, synonym_mapping)
            synonym_stats.update(rewrite_stats)
            labels = [l for l in labels if l not in synonym_mapping]
            label_set = set(labels)
            derived_provenance_labels = {
                synonym_mapping[l]["preferred"] if l in synonym_mapping else l
                for l in derived_provenance_labels
            }
            upper_labels = list(dict.fromkeys(
                synonym_mapping[l]["preferred"] if l in synonym_mapping else l
                for l in upper_labels
            ))
            hier_edges, parents_of = _normalize_hier_edges(rels)
            for variant, rec in sorted(synonym_mapping.items()):
                logger.info(f"K6 eşanlamlı: {variant!r} -> {rec['preferred']!r}")

    final_targets_with_multi_parents = sum(
        1 for parents in parents_of.values() if len(parents) >= 2
    )

    initial_related_count = sum(1 for r in rels if r.get("type") == "related")
    rels, dropped_related = _drop_related_when_broader_exists(rels)
    if dropped_related:
        logger.info(
            f"SKOS disjointness: {len(dropped_related)} 'related' kenarı düştü "
            f"(aynı çift için 'broader' mevcut)."
        )
        for d in dropped_related[:5]:
            logger.info(
                f"  drop related: {d['source']!r} <-> {d['target']!r}"
            )
        if len(dropped_related) > 5:
            logger.info(
                f"  ... ve {len(dropped_related) - 5} diğer related kayıt daha düştü."
            )
    final_related_count = sum(1 for r in rels if r.get("type") == "related")

    reduction_removed: List[Dict[str, Any]] = []
    if cfg.get("transitive_reduction"):
        protect = {"llm_pair"} if cfg.get("reduction_protect_pairwise", True) else set()
        rels, reduction_removed = transitive_reduction(
            rels, protect,
            require_trusted_path=bool(cfg.get("reduction_require_trusted_path")),
        )
        logger.info(
            f"Transitive reduction: {len(reduction_removed)} gereksiz broader kenarı "
            f"kaldırıldı (broaderTransitive kapanışı değişmez)."
        )

    merged_data: Dict[str, Any] = dict(ontology_data)
    merged_data["labels"] = labels
    merged_data["relationships"] = rels
    if "upper_concept_labels" in ontology_data:
        merged_data["upper_concept_labels"] = upper_labels
    merged_data["derived_new_labels"] = sorted(derived_provenance_labels)

    metadata = dict(merged_data.get("metadata") or {})
    metadata["merged_associative_derived"] = {
        "derived_records_seen": len(derived),
        "added": added,
        "skipped_duplicate": skipped_duplicate,
        "skipped_invalid": skipped_invalid,
        "skipped_label_missing": skipped_label_missing,
        "skipped_cycle": skipped_cycle,
        "new_labels_added": new_labels_added,
        "multi_parent_introduced_by_derived": multi_parent_introduced,
        "final_targets_with_multi_parents": final_targets_with_multi_parents,
        "initial_broader_count": initial_existing_broader_count,
        "initial_narrower_count": initial_existing_narrower_count,
        "added_by_confidence": dict(confidence_added),
    }
    metadata["skos_disjointness_check"] = {
        "rule": "S27: skos:related disjoint with skos:broaderTransitive (transitive check)",
        "check_scope": "direct_and_transitive_broader_chains",
        "initial_related_count": initial_related_count,
        "final_related_count": final_related_count,
        "dropped_related_count": len(dropped_related),
        "dropped_related_records": dropped_related,
    }
    metadata["semantic_synonyms_k6"] = {
        **synonym_stats,
        "mapping": {v: r["preferred"] for v, r in sorted(synonym_mapping.items())},
    }
    metadata["transitive_reduction"] = {
        "enabled": bool(cfg.get("transitive_reduction")),
        "protected_sources": (["llm_pair"] if cfg.get("reduction_protect_pairwise", True) else []),
        "require_trusted_path": bool(cfg.get("reduction_require_trusted_path")),
        "trust_order_low_to_high": list(SOURCE_TRUST_ORDER),
        "removed_count": len(reduction_removed),
        "removed_records": reduction_removed,
    }
    merged_data["metadata"] = metadata
    merged_data["_semantic_synonym_mapping"] = synonym_mapping

    stats = {
        "added": added,
        "skipped_duplicate": skipped_duplicate,
        "skipped_invalid": skipped_invalid,
        "skipped_label_missing": skipped_label_missing,
        "skipped_cycle": skipped_cycle,
        "new_labels_added": new_labels_added,
        "multi_parent_introduced_by_derived": multi_parent_introduced,
        "final_targets_with_multi_parents": final_targets_with_multi_parents,
        "total_relationships_after_merge": len(rels),
        "total_labels_after_merge": len(labels),
        "added_by_confidence": dict(confidence_added),
        "skos_dropped_related": len(dropped_related),
        "initial_related_count": initial_related_count,
        "final_related_count": final_related_count,
        "k6_variants_merged": len(synonym_mapping),
        "transitive_reduction_removed": len(reduction_removed),
    }
    return merged_data, stats


def main() -> None:
    """Birleştirme adımını çalıştırır ve sonucu kaydeder."""
    args = _parse_args()
    onto_path = args.ontology or FILE_PATHS["ontology_data"]
    derived_path = args.derived or FILE_PATHS["derived_relationships"]
    out_path = args.output or FILE_PATHS["ontology_data_merged"]

    logger.info(
        f"iliski_birlestirme başlıyor (ontology={onto_path}, derived={derived_path}, "
        f"output={out_path})"
    )

    ontology_data = load_json_file(onto_path)
    if not ontology_data:
        logger.error(f"Ontology data yüklenemedi: {onto_path}")
        return
    if "labels" not in ontology_data or "relationships" not in ontology_data:
        logger.error(
            f"Ontology data beklenen şemada değil (labels/relationships eksik): {onto_path}"
        )
        return

    derived = load_json_file(derived_path)
    if derived is None:
        logger.error(f"Derived relationships yüklenemedi: {derived_path}")
        return
    if not isinstance(derived, list):
        logger.error(
            f"Derived relationships listesi bekleniyordu, alınan: {type(derived).__name__}"
        )
        return

    merged, stats = merge(ontology_data, derived)

    synonym_mapping = merged.pop("_semantic_synonym_mapping", {}) or {}
    import time as _time
    save_json_file(
        {
            "metadata": {
                "enabled": bool(HIERARCHY_REFINEMENT_CONFIG.get("semantic_synonyms")),
                "timestamp": _time.strftime("%Y-%m-%d %H:%M:%S"),
                "rule_descriptions": {K6_RULE: K6_DESCRIPTION},
            },
            "mapping": synonym_mapping,
        },
        FILE_PATHS["semantic_synonyms"],
    )

    if not save_json_file(merged, out_path):
        logger.error("Merged ontology data kaydedilemedi.")
        return

    logger.info(
        f"Merge tamamlandı: {stats['added']} eklendi "
        f"({stats['added_by_confidence']}); "
        f"{stats['skipped_duplicate']} duplicate, "
        f"{stats['skipped_cycle']} cycle, "
        f"{stats['skipped_label_missing']} etiket eksik, "
        f"{stats['skipped_invalid']} geçersiz."
    )
    logger.info(
        f"Birleşik graf: {stats['multi_parent_introduced_by_derived']} adımda "
        f"yeni çoklu-ebeveyn yaratıldı; final çoklu-ebeveyn target sayısı: "
        f"{stats['final_targets_with_multi_parents']}."
    )
    logger.info(
        f"Toplam ilişki (merged): {stats['total_relationships_after_merge']} | "
        f"toplam etiket (merged): {stats['total_labels_after_merge']} "
        f"(yeni eklenen etiket: {stats['new_labels_added']})"
    )
    logger.info(
        f"SKOS disjointness: related {stats['initial_related_count']} -> "
        f"{stats['final_related_count']} (düşen: {stats['skos_dropped_related']})."
    )

    save_run_manifest(
        step_name="iliski_birlestirme",
        input_files=[onto_path, derived_path],
        output_files=[out_path, FILE_PATHS["semantic_synonyms"]],
        counts=stats,
        extra_config={
            "include_confidences": sorted(DEFAULT_INCLUDE_CONFIDENCES),
            "skip_confidences": sorted(SKIP_CONFIDENCES),
            "semantic_synonyms": bool(HIERARCHY_REFINEMENT_CONFIG.get("semantic_synonyms")),
            "transitive_reduction": bool(HIERARCHY_REFINEMENT_CONFIG.get("transitive_reduction")),
        },
        script="iliski_birlestirme.py",
        notes=(
            "Hiyerarşi üç kaynaktan birleşir: hierarchy_suggestions (post-injection), "
            "iliski_cikarimi, hiyerarsi_disi_ust_konular. Cycle ve çoklu-ebeveyn "
            "kontrolü BİRLEŞİK graf üzerinde yapılır (yalnız yeni kenarlar değil). "
            "approved_new_concept (theme_count=='single' yeni kavram) etiketleri "
            "otomatik kabul edilir; üst kavram havuzda yoksa labels'a eklenir. "
            "Cycle yaratan kenarlar KESİNLİKLE eklenmez ve loglanır; "
            "owl_sema_doldur.add_inferred_triples (broaderTransitive kapanışı) güvende. "
            "Veriden bağımsız: hiçbir kavram/dosya hardcode edilmez."
        ),
    )


if __name__ == "__main__":
    main()
